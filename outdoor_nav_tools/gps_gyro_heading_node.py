#!/usr/bin/env python3
"""
gps_gyro_heading_node.py

ROS 2 (Jazzy) node that estimates vehicle heading relative to
geographic East, in the ENU convention (0 rad = East, positive = CCW,
i.e. East->North->West->South), by:

  1. Computing a coarse heading from pairs of consecutive GPS fixes
     (sensor_msgs/NavSatFix), using a local flat-earth (equirectangular)
     approximation that is accurate over the short baselines involved.
  2. Fusing that GPS-derived heading with the integrated yaw rate from
     a gyroscope (sensor_msgs/Imu, angular_velocity.z) using a
     complementary filter. The gyro gives a smooth, high-rate estimate
     between GPS updates; the GPS heading corrects the slow drift that
     integrating a gyro alone would accumulate.

Frame / sign convention
------------------------
ENU: X = East, Y = North, Z = Up.
Heading angle "theta" is measured from the East axis, positive
counter-clockwise (standard math angle convention), so:
    theta = 0      -> pointing East
    theta = pi/2   -> pointing North
    theta = pi     -> pointing West
    theta = -pi/2  -> pointing South

IMU assumption: mounted per REP-103 (x-forward, y-left, z-up). A
positive angular_velocity.z is then a CCW rotation about the Up axis,
which matches the sign convention above, so no extra sign flip is
needed when integrating angular_velocity.z. If your IMU is mounted
differently, adjust `self.gyro_sign` accordingly.

GPS heading is only computed (and used to correct the filter) when two
consecutive fixes are separated by more than `min_gps_distance`
meters. Below that threshold, GPS bearing is dominated by fix noise,
so the reference fix is simply held until enough displacement has
accumulated.

Heading unwrapping / 180-degree ambiguity resolution
-------------------------------------------------------
The GPS-pair bearing (course-over-ground) only tells you the line the
vehicle moved along, not which end of that line is "front" -- so it's
ambiguous by exactly 180 degrees between forward and reverse driving.
Rather than requiring an external direction sensor (e.g. wheel
odometry) to resolve this, the node exploits the fact that the
gyro-propagated heading is already a trustworthy short-term estimate,
and the vehicle cannot instantaneously snap its heading by ~180 deg.
So of the two candidates {course_over_ground, course_over_ground+pi},
it picks whichever is closer to the current heading estimate before
fusing. This is standard phase-unwrapping logic and needs no odometry
input at all.

Caveat: this trick resolves ambiguity *relative to an existing
trusted estimate*. On the very first GPS correction (before any
heading estimate exists) there is nothing to unwrap against -- GPS +
gyro alone cannot tell whether that first motion was forward or
backward. The node assumes forward on that first correction and logs
a warning; if your vehicle's first tracked motion might be backward,
that initial heading will be off by 180 deg until something else
corrects it.

Rotation-in-place handling (skid-steer)
-----------------------------------------
Unwrapping only resolves the forward/backward sign ambiguity; it does
NOT help when the vehicle is actually rotating during the interval
between two fixes (e.g. a skid-steer in-place turn, possibly with
slip-induced creep in the translation) -- in that case the course-over-
ground doesn't correspond to either candidate, it's just noise. To
guard against this, the node tracks the gyro's yaw rate (inertial, so
unaffected by wheel slip) and skips the GPS correction whenever the
filtered yaw rate exceeded `max_yaw_rate_for_correction` at ANY point
during the current inter-fix interval -- not just at the instant the
next fix happens to arrive. Checking only the instantaneous rate at
evaluation time would let a bearing computed across a path that curved
partway through (e.g. a slow, slightly uneven turn whose rate briefly
dips below the threshold) slip through as if it were a straight-line
measurement, contaminating an otherwise-clean gyro-integrated estimate
with noise. When a correction is skipped for this reason, the
reference fix is reset to the current position (rather than left in
place) so the next attempt starts from a fresh baseline instead of
accumulating an ever-longer distance that spans across the rotation.

Published topics
-----------------
  ~/heading             (std_msgs/Float64)                heading, radians, ENU (0=East, CCW+)
  ~/heading_deg         (std_msgs/Float64)                heading, degrees, ENU (0=East, CCW+)
  ~/heading_quaternion  (geometry_msgs/QuaternionStamped)  same heading as a yaw-only quaternion
  ~/heading_imu         (sensor_msgs/Imu)                  same heading, as an Imu message (orientation +
                                                              angular_velocity.z only) -- for use as a
                                                              navsat_transform_node / EKF yaw source

Subscribed topics
------------------
  <gps_topic>   (sensor_msgs/NavSatFix)  default: "gps/fix"
  <imu_topic>   (sensor_msgs/Imu)        default: "imu/data"

Parameters
----------
  gps_topic                    (string)  default "gps/fix"
  imu_topic                     (string)  default "imu/data"
  min_gps_distance              (double)  default 1.0    [m]     min displacement between fixes to trust GPS bearing
  max_yaw_rate_for_correction   (double)  default 0.05   [rad/s] skip GPS correction if |filtered gyro yaw rate| exceeds this
  complementary_alpha           (double)  default 0.98   weight given to the gyro-propagated heading at each GPS update
                                                            (1-alpha) is the weight given to the new GPS heading
  frame_id                      (string)  default "base_link"
  gyro_sign                     (double)  default 1.0    flip to -1.0 if your IMU's +Z is not CCW-about-Up
  imu_yaw_variance               (double)  default 0.01   [rad^2] yaw variance reported on ~/heading_imu's orientation_covariance
  gyro_lowpass_time_constant     (double)  default 0.2    [s]     low-pass filter time constant applied to the gyro
                                                            rate before integration. 0.0 disables filtering (raw rate
                                                            used as-is). Raise this if your gyro is noisy/oscillating
                                                            (e.g. some simulated IMUs) and the integrated heading is
                                                            jumping around; lower it (or set to 0) if you need faster
                                                            response and your gyro is already clean.
  gyro_deadband_rad_s            (double)  default 0.0    [rad/s] ignore |rate| below this threshold entirely before
                                                            filtering/integration. 0.0 disables (no deadband).
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import NavSatFix, Imu
from std_msgs.msg import Float64
from geometry_msgs.msg import QuaternionStamped

# WGS-84 equatorial radius (m). Fine for the small local displacements
# used here; no need for a full geodesic/ellipsoid solution.
R_EARTH = 6378137.0


def normalize_angle(angle: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quat(yaw: float):
    """Build a pure-yaw quaternion (x, y, z, w) from an angle."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def gps_delta_enu(lat1, lon1, lat2, lon2):
    """
    Local flat-earth approximation of the displacement from (lat1,lon1)
    to (lat2,lon2), expressed in meters in the local ENU plane.
    Valid for short baselines (up to a few km).
    """
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    lat_avg = 0.5 * (lat1_r + lat2_r)

    d_north = dlat * R_EARTH
    d_east = dlon * R_EARTH * math.cos(lat_avg)
    return d_east, d_north


class GpsGyroHeadingNode(Node):

    def __init__(self):
        super().__init__('gps_gyro_heading_node')

        # ---- parameters ----
        self.declare_parameter('gps_topic', 'gps/fix')
        self.declare_parameter('imu_topic', 'imu/data')
        self.declare_parameter('min_gps_distance', 1.0)
        self.declare_parameter('max_yaw_rate_for_correction', 0.05)
        self.declare_parameter('complementary_alpha', 0.98)
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('gyro_sign', 1.0)
        self.declare_parameter('imu_yaw_variance', 0.01)  # rad^2, ~5.7 deg 1-sigma; tune to taste
        self.declare_parameter('gyro_lowpass_time_constant', 0.2)  # seconds; 0.0 disables filtering
        self.declare_parameter('gyro_deadband_rad_s', 0.0)         # rad/s; ignore |rate| below this, 0.0 disables

        gps_topic = self.get_parameter('gps_topic').value
        imu_topic = self.get_parameter('imu_topic').value
        self.min_gps_distance = float(self.get_parameter('min_gps_distance').value)
        self.max_yaw_rate_for_correction = float(self.get_parameter('max_yaw_rate_for_correction').value)
        self.alpha = float(self.get_parameter('complementary_alpha').value)
        self.frame_id = self.get_parameter('frame_id').value
        self.gyro_sign = float(self.get_parameter('gyro_sign').value)
        self.imu_yaw_variance = float(self.get_parameter('imu_yaw_variance').value)
        self.gyro_lowpass_tau = float(self.get_parameter('gyro_lowpass_time_constant').value)
        self.gyro_deadband = float(self.get_parameter('gyro_deadband_rad_s').value)

        # ---- state ----
        self.heading = 0.0                 # current fused ENU heading estimate [rad]
        self.heading_initialized = False   # becomes True once first GPS heading is available

        self.last_gps_fix = None           # (lat, lon) of the reference fix used for bearing
        self.last_imu_time = None          # rclpy Time of previous IMU sample
        self.last_yaw_rate = 0.0           # most recent gyro angular_velocity.z [rad/s], for the rotation gate
        self.filtered_yaw_rate = 0.0       # low-pass-filtered version of the above, used for integration
        self.rotated_since_last_fix = False  # True if |filtered_yaw_rate| exceeded the gate threshold
                                              # at ANY point since last_gps_fix was set -- see gate fix below

        # ---- I/O ----
        self.gps_sub = self.create_subscription(
            NavSatFix, gps_topic, self.gps_callback, qos_profile_sensor_data)
        self.imu_sub = self.create_subscription(
            Imu, imu_topic, self.imu_callback, qos_profile_sensor_data)

        self.heading_pub = self.create_publisher(Float64, '~/heading', 10)
        self.heading_deg_pub = self.create_publisher(Float64, '~/heading_deg', 10)
        self.quat_pub = self.create_publisher(QuaternionStamped, '~/heading_quaternion', 10)
        self.imu_pub = self.create_publisher(Imu, '~/heading_imu', 10)

        self.get_logger().info(
            f'gps_gyro_heading_node started. gps_topic="{gps_topic}", imu_topic="{imu_topic}", '
            f'min_gps_distance={self.min_gps_distance} m, alpha={self.alpha}, '
            f'gyro_lowpass_time_constant={self.gyro_lowpass_tau}s, gyro_deadband_rad_s={self.gyro_deadband}. '
            f'Publishing ~/heading_imu (sensor_msgs/Imu) for use as a navsat_transform_node yaw source.'
        )

    # ------------------------------------------------------------------
    # IMU: high-rate propagation of the heading estimate via gyro
    # ------------------------------------------------------------------
    def imu_callback(self, msg: Imu):
        now = rclpy.time.Time.from_msg(msg.header.stamp) if msg.header.stamp.sec or msg.header.stamp.nanosec \
            else self.get_clock().now()

        if self.last_imu_time is None:
            self.last_imu_time = now
            return

        dt = (now - self.last_imu_time).nanoseconds * 1e-9
        self.last_imu_time = now

        if dt <= 0.0 or dt > 1.0:
            # Skip bogus/huge dt (e.g. first sample, clock jump, dropped stream)
            return

        yaw_rate = self.gyro_sign * msg.angular_velocity.z

        # Deadband: ignore very small readings entirely (pure noise around
        # zero on a stationary/slow-changing platform).
        rate_for_integration = yaw_rate
        if self.gyro_deadband > 0.0 and abs(rate_for_integration) < self.gyro_deadband:
            rate_for_integration = 0.0

        # Low-pass filter: smooths a noisy/oscillating raw rate (e.g. a
        # simulated IMU with an unrealistically noisy gyro model, or genuine
        # high-frequency mechanical vibration) before it gets integrated.
        # Without this, integrating a rate that swings rapidly between large
        # positive and negative values produces a heading that jumps around
        # wildly even though the true underlying rotation is small or zero --
        # this is exactly what raw, unfiltered integration is vulnerable to.
        # tau=0 disables filtering entirely (pass raw rate through).
        if self.gyro_lowpass_tau > 0.0:
            filter_gain = dt / (self.gyro_lowpass_tau + dt)
            self.filtered_yaw_rate += filter_gain * (rate_for_integration - self.filtered_yaw_rate)
        else:
            self.filtered_yaw_rate = rate_for_integration

        # last_yaw_rate feeds the rotation gate in gps_callback, which is
        # meant to detect genuine sustained rotation (e.g. a skid-steer
        # in-place turn), not noise spikes -- so it uses the FILTERED rate,
        # not the raw one. Using the raw rate here would mean noise alone
        # (as in the plot that motivated this fix) could keep the gate
        # permanently tripped, silently disabling all GPS corrections.
        self.last_yaw_rate = self.filtered_yaw_rate

        # Latch: remember if the vehicle rotated at ANY point during the
        # current inter-fix interval, not just at the instant the next fix
        # happens to arrive. Checking only the instantaneous rate at
        # evaluation time lets a GPS-pair bearing computed across a path
        # that curved partway through (e.g. a slow, slightly uneven turn
        # whose rate briefly dips below the threshold) slip through as if
        # it were a straight-line measurement -- this is what produces a
        # noisy correction landing on top of an otherwise-clean gyro
        # integration during genuine turns. Reset in gps_callback whenever
        # the reference fix is advanced, so it always reflects "since the
        # current reference fix was set".
        if abs(self.filtered_yaw_rate) > self.max_yaw_rate_for_correction:
            self.rotated_since_last_fix = True

        if self.heading_initialized:
            self.heading = normalize_angle(self.heading + self.filtered_yaw_rate * dt)
            self.publish_heading(msg.header.stamp)
        # else: wait for the first GPS-derived heading before publishing anything

    # ------------------------------------------------------------------
    # GPS: low-rate correction of heading using consecutive fixes
    # ------------------------------------------------------------------
    def gps_callback(self, msg: NavSatFix):
        lat, lon = msg.latitude, msg.longitude

        if self.last_gps_fix is None:
            self.last_gps_fix = (lat, lon)
            self.rotated_since_last_fix = False
            return

        lat0, lon0 = self.last_gps_fix
        d_east, d_north = gps_delta_enu(lat0, lon0, lat, lon)
        distance = math.hypot(d_east, d_north)

        if distance < self.min_gps_distance:
            # Not enough displacement yet to get a reliable bearing;
            # keep the old reference fix and wait for more motion.
            return

        if self.rotated_since_last_fix:
            # The vehicle rotated at some point during this interval (not
            # necessarily right now) -- course-over-ground computed across
            # it doesn't correspond to a single stable body heading, so
            # discard this comparison entirely. Reset the reference fix to
            # the current position (rather than leaving the old one in
            # place) so the next attempt starts from a fresh, uncontaminated
            # baseline instead of accumulating an ever-longer distance that
            # spans across the rotation.
            self.last_gps_fix = (lat, lon)
            self.rotated_since_last_fix = False
            return

        course_over_ground = math.atan2(d_north, d_east)  # ENU, 0=East, CCW+

        if not self.heading_initialized:
            # No prior estimate to unwrap against yet: GPS + gyro alone
            # cannot tell forward from backward on this very first fix.
            # We assume forward. If the vehicle's first tracked motion is
            # actually backward, this will be off by 180 deg until
            # something else corrects it.
            self.heading = course_over_ground
            self.heading_initialized = True
            self.get_logger().warning(
                f'Heading initialized from first GPS pair: '
                f'{math.degrees(course_over_ground):.1f} deg (ENU, from East). '
                f'Assuming this motion was forward -- if it was actually reverse, '
                f'heading will be off by 180 deg.'
            )
        else:
            # Resolve the forward/reverse (180 deg) ambiguity in course-over-
            # ground by picking whichever candidate is closer to the current
            # gyro-propagated heading -- the vehicle can't have snapped its
            # heading by ~180 deg since the last correction.
            candidate_a = course_over_ground
            candidate_b = normalize_angle(course_over_ground + math.pi)
            err_a = normalize_angle(candidate_a - self.heading)
            err_b = normalize_angle(candidate_b - self.heading)
            gps_heading = candidate_a if abs(err_a) <= abs(err_b) else candidate_b

            # Complementary filter update, using the shortest angular distance
            # between the gyro-propagated heading and the disambiguated GPS heading.
            error = normalize_angle(gps_heading - self.heading)
            self.heading = normalize_angle(self.heading + (1.0 - self.alpha) * error)

        # Advance the reference fix so the next bearing is computed from
        # here, and reset the rotation latch for the new interval.
        self.last_gps_fix = (lat, lon)
        self.rotated_since_last_fix = False

        self.publish_heading(msg.header.stamp)

    # ------------------------------------------------------------------
    def publish_heading(self, stamp):
        h = Float64()
        h.data = self.heading
        self.heading_pub.publish(h)

        hd = Float64()
        hd.data = math.degrees(self.heading)
        self.heading_deg_pub.publish(hd)

        qx, qy, qz, qw = yaw_to_quat(self.heading)

        q = QuaternionStamped()
        q.header.stamp = stamp
        q.header.frame_id = self.frame_id
        # Yaw-only quaternion (roll = pitch = 0) representing rotation of
        # `frame_id` about Z (Up) by `self.heading` from the East axis.
        q.quaternion.x = qx
        q.quaternion.y = qy
        q.quaternion.z = qz
        q.quaternion.w = qw
        self.quat_pub.publish(q)

        # sensor_msgs/Imu output, for plugging directly into
        # robot_localization's navsat_transform_node (or an EKF/UKF node)
        # as the yaw source. angular_velocity.z is populated with the real
        # last gyro reading (this node has one); orientation_covariance[8]
        # (yaw variance) is a single fixed value via imu_yaw_variance, since
        # this node's heading is a single continuously-blended complementary-
        # filter estimate, not a discrete "which source produced this
        # sample" like the RTK-primary variant.
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.frame_id
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        imu.orientation_covariance[0] = 1000.0  # roll: unknown/unused
        imu.orientation_covariance[4] = 1000.0  # pitch: unknown/unused
        imu.orientation_covariance[8] = self.imu_yaw_variance
        imu.angular_velocity.z = self.last_yaw_rate
        imu.angular_velocity_covariance[0] = 1000.0
        imu.angular_velocity_covariance[4] = 1000.0
        imu.angular_velocity_covariance[8] = 0.01
        imu.linear_acceleration_covariance[0] = -1.0  # not populated
        self.imu_pub.publish(imu)


def main(args=None):
    rclpy.init(args=args)
    node = GpsGyroHeadingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
