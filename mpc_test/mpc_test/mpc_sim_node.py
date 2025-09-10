import os
import math
import atexit
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy

from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import Twist, PoseStamped
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from mpc_test.mpc_core import MPCCore, Params
from mpc_test.utils_viz import path_from_xy_yaw, odom_from_state, yaw_to_quat

# 非交互式绘图后端，便于在节点退出时直接保存 PNG
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class MPCSimNode(Node):
    def __init__(self):
        super().__init__('mpc_sim_node')
        # 可配置参数
        self.declare_parameter('target_speed_kmh', 9.0)
        self.declare_parameter('dt', 0.2)
        self.declare_parameter('T', 10)
        self.declare_parameter('brake_zone_pct', 0.10)

        # 订阅 /mpc/path（持久化 QoS，匹配 path_generator）
        qos = QoSProfile(depth=1)
        qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.sub_path = self.create_subscription(Path, '/mpc/path', self.on_path, qos)

        # 发布
        self.pub_pred  = self.create_publisher(Path, '/mpc/pred_path', 10)
        self.pub_odom  = self.create_publisher(Odometry, '/mpc/odom', 10)
        self.pub_cmd   = self.create_publisher(Twist, '/mpc/cmd_debug', 10)  # 仅用于调试(rqt_plot)
        self.pub_track = self.create_publisher(Path, '/mpc/track', 10)       # 真正运行轨迹“尾巴”
        self.br = TransformBroadcaster(self)

        # 状态
        self.mpc = None
        self.timer = None
        self.sim_time = 0.0

        # ==== 指标记录（运行时累积，结束后落盘 & 画图）====
        self.metrics = {
            't': [], 'x': [], 'y': [], 'yaw': [],
            'v': [], 'a_cmd': [], 'delta_cmd': [], 'delta_deg': [],
            'lat_err': [], 'target_speed': [], 'yaw_rate': []
        }
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(base_dir, 'data')
        os.makedirs(self.data_dir, exist_ok=True)
        self._saved = False
        atexit.register(self._on_exit)

        # 轨迹累计用于 /mpc/track
        self.track_x, self.track_y, self.track_yaw = [], [], []

        self.get_logger().info('MPCSimNode ready, waiting for /mpc/path ...')

    def on_path(self, msg: Path):
        if len(msg.poses) < 5:
            self.get_logger().warn('Received /mpc/path too short, ignore.')
            return

        cx = np.array([p.pose.position.x for p in msg.poses], dtype=float)
        cy = np.array([p.pose.position.y for p in msg.poses], dtype=float)
        cyaw = np.arctan2(np.gradient(cy), np.gradient(cx))  # 路径没有显式 yaw，这里数值求

        # 同步 MPC 参数
        Params.target_speed = float(self.get_parameter('target_speed_kmh').value) / 3.6
        Params.dt = float(self.get_parameter('dt').value)
        Params.T  = int(self.get_parameter('T').value)

        self.mpc = MPCCore(cx, cy, cyaw,
                           brake_zone_pct=float(self.get_parameter('brake_zone_pct').value))

        # 只启动一次定时器
        if self.timer is None:
            self.timer = self.create_timer(Params.dt, self.on_timer)
            self.get_logger().info('MPC started: dt=%.3f, T=%d, target=%.2f m/s' %
                                   (Params.dt, Params.T, Params.target_speed))

    def on_timer(self):
        if self.mpc is None:
            return

        out = self.mpc.step()
        self.sim_time += Params.dt

        # 发布 odom
        odom = odom_from_state(out['x'], out['y'], out['yaw'], out['v'])
        now = self.get_clock().now().to_msg()
        odom.header.stamp = now
        self.pub_odom.publish(odom)

        # TF map->base_link
        t = TransformStamped()
        t.header.stamp = now
        t.header.frame_id = 'map'
        t.child_frame_id = 'base_link'
        t.transform.translation.x = float(out['x'])
        t.transform.translation.y = float(out['y'])
        t.transform.translation.z = 0.0
        t.transform.rotation = odom.pose.pose.orientation
        self.br.sendTransform(t)

        # 预测路径（滚动窗口）
        pred_path = path_from_xy_yaw(out['pred_x'], out['pred_y'], out['pred_yaw'], frame_id='map')
        pred_path.header.stamp = now
        for p in pred_path.poses:
            p.header.stamp = now
        self.pub_pred.publish(pred_path)

        # 真正运行轨迹（累积“尾巴”）
        self.track_x.append(out['x'])
        self.track_y.append(out['y'])
        self.track_yaw.append(out['yaw'])
        track = Path()
        track.header.frame_id = 'map'
        track.header.stamp = now
        for xi, yi, yiw in zip(self.track_x, self.track_y, self.track_yaw):
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.header.stamp = now
            ps.pose.position.x = float(xi)
            ps.pose.position.y = float(yi)
            ps.pose.position.z = 0.0
            ps.pose.orientation = yaw_to_quat(float(yiw))
            track.poses.append(ps)
        self.pub_track.publish(track)

        # 调试控制量
        tw = Twist()
        tw.linear.x  = float(out['a_cmd'])      # 用 linear.x 暂存加速度
        tw.angular.z = float(out['delta_cmd'])  # 用 angular.z 暂存后轮转角(弧度)
        self.pub_cmd.publish(tw)

        # ==== 指标累积 ====
        self.metrics['t'].append(self.sim_time)
        self.metrics['x'].append(out['x'])
        self.metrics['y'].append(out['y'])
        self.metrics['yaw'].append(out['yaw'])
        self.metrics['v'].append(out['v'])
        self.metrics['a_cmd'].append(out['a_cmd'])
        self.metrics['delta_cmd'].append(out['delta_cmd'])
        self.metrics['delta_deg'].append(math.degrees(out['delta_cmd']))
        self.metrics['lat_err'].append(out['lat_err'])
        self.metrics['target_speed'].append(out['target_speed'])
        self.metrics['yaw_rate'].append(out['yaw_rate'])

        if out['done']:
            self.get_logger().info('Goal reached. Stopping timer & saving metrics.')
            self.timer.cancel()
            self.finish_and_save()

    # ============ 保存 CSV 与画图 ============
    def finish_and_save(self):
        if self._saved:
            return
        if len(self.metrics['t']) < 2:
            self.get_logger().warn('No enough samples to save metrics.')
            self._saved = True
            return

        # 文件名（带时间戳）
        stamp = self.get_clock().now().to_msg().sec
        csv_path = os.path.join(self.data_dir, f'metrics_{stamp}.csv')
        png_path = os.path.join(self.data_dir, f'metrics_{stamp}.png')

        # 写 CSV
        import csv
        fields = ['t','x','y','yaw','v','a_cmd','delta_cmd','delta_deg','lat_err','target_speed','yaw_rate']
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(fields)
            for i in range(len(self.metrics['t'])):
                w.writerow([self.metrics[k][i] for k in fields])

        # 画图
        t = np.array(self.metrics['t'])
        v = np.array(self.metrics['v'])
        tgt = np.array(self.metrics['target_speed'])
        err = np.array(self.metrics['lat_err'])
        delta_deg = np.array(self.metrics['delta_deg'])

        plt.figure(figsize=(12, 8))

        # 1) 速度
        ax1 = plt.subplot(3, 1, 1)
        ax1.plot(t, v, label='Speed (m/s)')
        ax1.plot(t, tgt, linestyle='--', label='Target (m/s)')
        ax1.set_ylabel('Speed (m/s)')
        ax1.grid(True); ax1.legend(loc='best')

        # 2) 横向误差
        ax2 = plt.subplot(3, 1, 2)
        ax2.plot(t, err, label='Lateral Error (m)')
        ax2.set_ylabel('Lat Err (m)')
        ax2.grid(True); ax2.legend(loc='best')

        # 3) 后轮转角（度）
        ax3 = plt.subplot(3, 1, 3)
        ax3.plot(t, delta_deg, label='Rear Steer (deg)')
        ax3.set_xlabel('Time (s)'); ax3.set_ylabel('Steer (deg)')
        ax3.grid(True); ax3.legend(loc='best')

        plt.tight_layout()
        plt.savefig(png_path, dpi=150)
        plt.close()

        self._saved = True
        self.get_logger().info(f'Metrics saved: CSV={csv_path}')
        self.get_logger().info(f'Plot saved:    PNG={png_path}')

    def _on_exit(self):
        # 程序被中断时也尽量把已有数据落盘
        if not self._saved and len(self.metrics['t']) >= 2:
            try:
                self.get_logger().info('Process exiting, saving metrics...')
            except Exception:
                pass
            try:
                self.finish_and_save()
            except Exception:
                pass


def main():
    rclpy.init()
    node = MPCSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

