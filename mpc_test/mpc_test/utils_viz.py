#把数组数据封装成 ROS 消息（Path/Odometry/Quaternion）
import math
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped, Quaternion
from std_msgs.msg import Header
import numpy as np

def yaw_to_quat(yaw: float) -> Quaternion:
    # roll=pitch=0
    q = Quaternion()
    q.w = math.cos(yaw * 0.5)
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    return q

def path_from_xy_yaw(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, frame_id: str='map') -> Path:
    path = Path()
    path.header.frame_id = frame_id
    path.header.stamp = Header().stamp  # will be overwritten by publisher
    for xi, yi, yiw in zip(x, y, yaw):
        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.pose.position.x = float(xi)
        ps.pose.position.y = float(yi)
        ps.pose.position.z = 0.0
        ps.pose.orientation = yaw_to_quat(float(yiw))
        path.poses.append(ps)
    return path

def path_from_xy(x: np.ndarray, y: np.ndarray, frame_id: str='map') -> Path:
    yaw = np.zeros_like(x)
    return path_from_xy_yaw(x, y, yaw, frame_id)

def odom_from_state(x, y, yaw, v, frame_id='map', child_frame_id='base_link') -> Odometry:
    odom = Odometry()
    odom.header.frame_id = frame_id
    odom.child_frame_id = child_frame_id
    odom.pose.pose.position.x = float(x)
    odom.pose.pose.position.y = float(y)
    odom.pose.pose.position.z = 0.0
    odom.pose.pose.orientation = yaw_to_quat(float(yaw))
    odom.twist.twist.linear.x = float(v)
    odom.twist.twist.angular.z = float(v)  # placeholder; true yaw_rate published separately if needed
    return odom

