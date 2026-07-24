#!/usr/bin/env python3
"""
gps_only_heading_node.py

ROS 2 node that estimates heading using GPS position fixes ONLY -- no IMU,
no gyro, no fusion with any other sensor. Intended for vehicles that don't
have an RTK dual-antenna heading source and are not meant to be fused with
inertial data (see note below on why this is a separate node rather than a
mode of gps_gyro_heading_node).

What this actually measures
------------------------------
With only position fixes, the only thing computable is COURSE OVER GROUND:
the direction the GPS antenna moved between two fixes. That is NOT the same
thing as vehicle body orientation in general:

  - If the vehicle drives forward, course-over-ground == body heading (to
    within slip/crab angle).
  - If the vehicle drives in REVERSE, course-over-ground is exactly 180 deg
    from the actual body heading -- and this node has no way to know which
    case it's in. There is no gyro here to disambiguate against (that trick
    needs an independent short-term-trustworthy heading estimate, which is
    exactly what this node is defined not to have).
  - If the vehicle is stationary or rotating in place, there's no reliable
    signal at all -- consecutive fixes are dominated by GPS position noise,
    not real displacement.

If you need correct heading during reverse driving or in-place rotation,
you need either the RTK dual-antenna heading (ublox_relposned_heading_node)
or a gyro-fused estimate (gps_gyro_heading_node) -- this node is
deliberately the "no other sensor available" fallback, not a general
solution.

Frame / sign convention
------------------------
ENU: X = East, Y = North. Heading "theta" measured from East, positive CCW:
    theta = 0      -> pointing/moving East
    theta = pi/2   -> pointing/moving North
    theta = pi     -> pointing/moving West
    theta = -pi/2  -> pointing/moving South
Same convention as ublox_relposned_heading_node and gps_gyro_heading_node,
so outputs from all three are directly comparable.

Noise handling
---------------
Two consecutive fixes are only used to compute a bearing if they're more
than `min_gps_distance` meters apart -- below that, GPS position noise
dominates and the bearing would be garbage. Below that threshold, the last
published heading is simply held (not re-published) until enough
displacement accumulates.

Optionally, set `use_windowed_fit` to true to compute the heading from a
straight-line fit (via total least squares / PCA on the local ENU
displacements) over the last `window_size` fixes instead of just the two
most recent. This is more robust at low speed / high GPS-rate-relative-to-
speed setups, where consecutive-pair bearings are dominated by fix jitter
even after clearing min_gps_distance, at the cost of being a bit smoother
(delayed) in response to genuine, fast heading changes.

Published topics
-----------------
  ~/heading             (std_msgs/Float64)                heading, radians, ENU (0=East, CCW+)
  ~/heading_deg         (std_msgs/Float64)                heading, degrees, ENU (0=East, CCW+)
  ~/heading_quaternion  (geometry_msgs/QuaternionStamped)  same heading as a yaw-only quaternion

Subscribed topics
------------------
  <gps_topic>   (sensor_msgs/NavSatFix)  default: "gps/fix"

Parameters
----------
  gps_topic         (string)  default "gps/fix"
  min_gps_distance   (double)  default 1.0   [m] min displacement between the two points used for a bearing
  use_windowed_fit    (bool)    default False
  window_size         (int)     default 5     number of recent fixes used when use_windowed_fit is True
  frame_id            (string)  default "base_link"
"""

import math
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import NavSatFix, Imu
from std_msgs.msg import Float64
from geometry_msgs.msg import QuaternionStamped

R_EARTH = 6378137.0


def normalize_angle(angle: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quat(yaw: float):
    """Build a pure-yaw quaternion (x, y, z, w) from an angle."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def gps_delta_enu(lat1, lon1, lat2, lon2):
    """Local flat-earth approximation of displacement (lat1,lon1)->(lat2,lon2)
    in meters, ENU. Valid for short baselines (up to a few km)."""
    lat1_r = math.radians(lat1)
    lat2_r = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    lat_avg = 0.5 * (lat1_r + lat2_r)
    d_north = dlat * R_EARTH
    d_east = dlon * R_EARTH * math.cos(lat_avg)
    return d_east, d_north


def principal_direction(points_enu):
    """Total-least-squares (PCA) best-fit direction through a set of local
    ENU (east, north) points, returned as an angle in the same ENU
    convention (0=East, CCW+). Uses the 2x2 covariance matrix's dominant
    eigenvector, which for 2D reduces to a closed-form solution.

    Only the *line* through the points is determined this way (a PCA best
    fit direction is sign-ambiguous by 180 deg on its own), so the returned
    angle is then resolved to point from the first to the last sample in
    the window, to at least be consistent with "the way the window moved".
    """
    n = len(points_enu)
    mean_e = sum(p[0] for p in points_enu) / n
    mean_n = sum(p[1] for p in points_enu) / n

    s_ee = sum((p[0] - mean_e) ** 2 for p in points_enu)
    s_nn = sum((p[1] - mean_n) ** 2 for p in points_enu)
    s_en = sum((p[0] - mean_e) * (p[1] - mean_n) for p in points_enu)

    # Dominant eigenvector angle of [[s_ee, s_en], [s_en, s_nn]]
    theta = 0.5 * math.atan2(2.0 * s_en, s_ee - s_nn)

    # theta and theta+pi both describe the same line; pick the one that
    # points from the first sample toward the last sample in the window.
    d_east = points_enu[-1][0] - points_enu[0][0]
    d_north = points_enu[-1][1] - points_enu[0][1]
    net_dir = math.atan2(d_north, d_east)

    candidate_a = theta
    candidate_b = normalize_angle(theta + math.pi)
    err_a = abs(normalize_angle(candidate_a - net_dir))
    err_b = abs(normalize_angle(candidate_b - net_dir))
    return candidate_a if err_a <= err_b else candidate_b


class GpsOnlyHeadingNode(Node):

    def __init__(self):
        super().__init__('gps_only_heading_node')

        self.declare_parameter('gps_topic', 'gps/fix')
        self.declare_parameter('min_gps_distance', 1.0)
        self.declare_parameter('use_windowed_fit', False)
        self.declare_parameter('window_size', 5)
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('imu_yaw_variance', 0.03)  # rad^2, ~10 deg 1-sigma; tune to taste

        gps_topic = self.get_parameter('gps_topic').value
        self.min_gps_distance = float(self.get_parameter('min_gps_distance').value)
        self.use_windowed_fit = bool(self.get_parameter('use_windowed_fit').value)
        self.window_size = int(self.get_parameter('window_size').value)
        self.frame_id = self.get_parameter('frame_id').value
        self.imu_yaw_variance = float(self.get_parameter('imu_yaw_variance').value)

        if self.window_size < 2:
            raise ValueError('window_size must be >= 2')

        # ---- state ----
        self.heading = 0.0
        self.heading_initialized = False
        self.last_gps_fix = None                       # (lat, lon), for the pairwise (non-windowed) path
        self.window = deque(maxlen=self.window_size)    # (east, north) in a local ENU frame, for the windowed path
        self.window_origin = None                       # (lat0, lon0) the window's local ENU frame is centered on

        self.gps_sub = self.create_subscription(
            NavSatFix, gps_topic, self.gps_callback, qos_profile_sensor_data)

        self.heading_pub = self.create_publisher(Float64, '~/heading', 10)
        self.heading_deg_pub = self.create_publisher(Float64, '~/heading_deg', 10)
        self.quat_pub = self.create_publisher(QuaternionStamped, '~/heading_quaternion', 10)
        self.imu_pub = self.create_publisher(Imu, '~/heading_imu', 10)

        self.get_logger().info(
            f'gps_only_heading_node started. gps_topic="{gps_topic}", '
            f'min_gps_distance={self.min_gps_distance} m, '
            f'use_windowed_fit={self.use_windowed_fit}'
            + (f', window_size={self.window_size}' if self.use_windowed_fit else '')
            + '. Publishing ~/heading_imu (sensor_msgs/Imu) for use as a '
              'navsat_transform_node yaw source.'
            + ' NOTE: this reports course-over-ground, not body orientation -- '
              'will be 180 deg wrong during reverse driving, and unreliable while '
              'stationary or rotating in place. No gyro is used to guard against either.'
        )

    # ------------------------------------------------------------------
    def gps_callback(self, msg: NavSatFix):
        lat, lon = msg.latitude, msg.longitude

        if self.use_windowed_fit:
            self._windowed_update(lat, lon, msg.header.stamp)
        else:
            self._pairwise_update(lat, lon, msg.header.stamp)

    # ------------------------------------------------------------------
    def _pairwise_update(self, lat, lon, stamp):
        if self.last_gps_fix is None:
            self.last_gps_fix = (lat, lon)
            return

        lat0, lon0 = self.last_gps_fix
        d_east, d_north = gps_delta_enu(lat0, lon0, lat, lon)
        distance = math.hypot(d_east, d_north)

        if distance < self.min_gps_distance:
            # Not enough displacement to trust a bearing -- hold last value.
            return

        self.heading = math.atan2(d_north, d_east)
        self.heading_initialized = True
        self.last_gps_fix = (lat, lon)
        self.publish_heading(stamp)

    # ------------------------------------------------------------------
    def _windowed_update(self, lat, lon, stamp):
        if self.window_origin is None:
            self.window_origin = (lat, lon)

        lat0, lon0 = self.window_origin
        d_east, d_north = gps_delta_enu(lat0, lon0, lat, lon)
        self.window.append((d_east, d_north))

        if len(self.window) < self.window_size:
            return

        pts = list(self.window)
        # Only bother fitting if the window actually spans real distance,
        # not just noise around one spot.
        span = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if span < self.min_gps_distance:
            return

        self.heading = principal_direction(pts)
        self.heading_initialized = True
        self.publish_heading(stamp)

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
        q.quaternion.x = qx
        q.quaternion.y = qy
        q.quaternion.z = qz
        q.quaternion.w = qw
        self.quat_pub.publish(q)

        # sensor_msgs/Imu output, for plugging directly into
        # robot_localization's navsat_transform_node (or an EKF/UKF node)
        # as the yaw source. Only orientation is meaningful here -- this
        # node has no gyro or accelerometer, so angular_velocity and
        # linear_acceleration are left at zero with covariance[0] = -1,
        # which is the standard REP-145 way of saying "this field is not
        # populated, ignore it" (robot_localization respects this).
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.frame_id
        imu.orientation.x = qx
        imu.orientation.y = qy
        imu.orientation.z = qz
        imu.orientation.w = qw
        imu.orientation_covariance[0] = 1000.0   # roll: unknown/unused
        imu.orientation_covariance[4] = 1000.0   # pitch: unknown/unused
        imu.orientation_covariance[8] = self.imu_yaw_variance
        imu.angular_velocity_covariance[0] = -1.0
        imu.linear_acceleration_covariance[0] = -1.0
        self.imu_pub.publish(imu)


def main(args=None):
    rclpy.init(args=args)
    node = GpsOnlyHeadingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
