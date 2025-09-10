# -*- coding: utf-8 -*-
import os
import math
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from mpc_test.utils_viz import path_from_xy
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy


# -----------------------------
# Helpers
# -----------------------------
# [MOD] 段拼接时去掉重复端点，避免相邻段出现相同点导致梯度/yaw异常
def _append(xs, ys, x_new, y_new, eps=1e-9):
    if len(xs) > 0 and len(x_new) > 0:
        if abs(x_new[0] - xs[-1]) < eps and abs(y_new[0] - ys[-1]) < eps:
            x_new = x_new[1:]
            y_new = y_new[1:]
    xs.extend(x_new)
    ys.extend(y_new)

# [MOD] 路径生成后再次去重，保险起见清掉重合点
def _dedup(x, y, eps=1e-9):
    x = np.asarray(x)
    y = np.asarray(y)
    keep = np.r_[True, np.hypot(np.diff(x), np.diff(y)) > eps]
    return x[keep], y[keep]

# [MOD] 计算平滑后的航向：梯度 -> atan2 -> unwrap -> 移动平均
def _yaw_smooth(cx, cy, window=5):
    dx = np.gradient(cx)
    dy = np.gradient(cy)
    yaw = np.unwrap(np.arctan2(dy, dx))
    if window and window > 1:
        kernel = np.ones(int(window), dtype=float)
        kernel /= kernel.sum()
        yaw = np.convolve(yaw, kernel, mode='same')
    return yaw


class PathGeneratorNode(Node):
    def __init__(self):
        super().__init__('path_generator')
        self.declare_parameter('line_length', 60.0)
        self.declare_parameter('turn_radius', 20.0)
        self.declare_parameter('resolution', 1.0)
        self.declare_parameter('wheelbase', 4.318)  # must match MPC
        self.declare_parameter('yaw_smooth_window', 5)  # [MOD] 航向平滑窗口

        # ✅ 持久化 QoS（latched 效果）
        qos = QoSProfile(depth=1)
        qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        qos.reliability = QoSReliabilityPolicy.RELIABLE
        self.pub = self.create_publisher(Path, '/mpc/path', qos)

        # 一次性定时器：发布一次后停止
        self.timer = self.create_timer(1.0, self.on_timer)

        # generate once
        self.cx_front, self.cy_front, self.cyaw = self.generate_path()
        self.save_npz(self.cx_front, self.cy_front, self.cyaw)
        self.get_logger().info('Path generated & saved, publishing /mpc/path')

    def generate_path(self):
        line_length = float(self.get_parameter('line_length').value)
        turn_radius = float(self.get_parameter('turn_radius').value)
        resolution  = float(self.get_parameter('resolution').value)
        wheelbase   = float(self.get_parameter('wheelbase').value)
        yaw_win     = int(self.get_parameter('yaw_smooth_window').value)

        path_x_rear = []
        path_y_rear = []

        # ---------- Line 1 → ----------
        p_start_L1 = np.array([0.0, 0.0])
        p_end_L1   = p_start_L1 + np.array([line_length, 0.0])
        n = max(2, round(line_length / resolution))
        line1_x = np.linspace(p_start_L1[0], p_end_L1[0], n)
        line1_y = np.linspace(p_start_L1[1], p_end_L1[1], n)
        _append(path_x_rear, path_y_rear, line1_x, line1_y)  # [MOD] 用 _append 去重复端点
        last = np.array([line1_x[-1], line1_y[-1]])

        # ---------- U-turn（半圆，一段法） ----------
        # [MOD] 用“单段半圆”替代“两段四分之一圆”，避免中间拼接点
        n_half = max(3, round((math.pi * turn_radius) / resolution))
        center_u = last + np.array([0.0, turn_radius])
        theta_u  = np.linspace(-math.pi/2, math.pi/2, n_half)  # 单调递增
        arc_u_x  = center_u[0] + turn_radius * np.cos(theta_u)
        arc_u_y  = center_u[1] + turn_radius * np.sin(theta_u)
        _append(path_x_rear, path_y_rear, arc_u_x, arc_u_y)
        last = np.array([arc_u_x[-1], arc_u_y[-1]])

        # ---------- Line 2 ← ----------
        p_start_L2 = last
        p_end_L2   = p_start_L2 - np.array([line_length, 0.0])
        n = max(2, round(line_length / resolution))
        line2_x = np.linspace(p_start_L2[0], p_end_L2[0], n)
        line2_y = np.linspace(p_start_L2[1], p_end_L2[1], n)
        _append(path_x_rear, path_y_rear, line2_x, line2_y)
        last = np.array([line2_x[-1], line2_y[-1]])

        # ---------- Half circle（第二个半圆，一段法） ----------
        # 与原逻辑保持方向一致：从 3π/2 → π/2
        n_half2  = max(3, round((math.pi * turn_radius) / resolution))
        center_h = last + np.array([0.0, turn_radius])
        theta_h  = np.linspace(3*math.pi/2, math.pi/2, n_half2)
        arc_h_x  = center_h[0] + turn_radius * np.cos(theta_h)
        arc_h_y  = center_h[1] + turn_radius * np.sin(theta_h)
        _append(path_x_rear, path_y_rear, arc_h_x, arc_h_y)
        last = np.array([arc_h_x[-1], arc_h_y[-1]])

        # ---------- Line 4 → ----------
        p_start_L4 = last
        p_end_L4   = p_start_L4 + np.array([line_length, 0.0])
        n = max(2, round(line_length / resolution))
        line4_x = np.linspace(p_start_L4[0], p_end_L4[0], n)
        line4_y = np.linspace(p_start_L4[1], p_end_L4[1], n)
        _append(path_x_rear, path_y_rear, line4_x, line4_y)

        # ---------- 后处理：去重 & 航向平滑 & 前轴平移 ----------
        cx_rear = np.array(path_x_rear, dtype=float)
        cy_rear = np.array(path_y_rear, dtype=float)
        cx_rear, cy_rear = _dedup(cx_rear, cy_rear)  # [MOD] 再次去重（保险）

        cyaw = _yaw_smooth(cx_rear, cy_rear, window=yaw_win)  # [MOD] 平滑后的航向
        cx_front = cx_rear + wheelbase * np.cos(cyaw)         # [MOD] 先平滑再平移到前轴
        cy_front = cy_rear + wheelbase * np.sin(cyaw)

        return cx_front, cy_front, cyaw

    def save_npz(self, cx, cy, cyaw):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(pkg_dir, 'data')
        os.makedirs(data_dir, exist_ok=True)
        save_path = os.path.join(data_dir, 's_curve_path.npz')
        np.savez(save_path, cx=cx, cy=cy, cyaw=cyaw)
        self.get_logger().info(f'Path npz saved: {save_path}')

    def on_timer(self):
        path_msg = path_from_xy(self.cx_front, self.cy_front, frame_id='map')
        now = self.get_clock().now().to_msg()
        path_msg.header.stamp = now
        for p in path_msg.poses:
            p.header.stamp = now
        self.pub.publish(path_msg)

        # [MOD] 发布一次就停（配合 Transient Local，新订阅者仍可拿到这帧）
        self.get_logger().info('Published /mpc/path once (transient), stopping timer.')
        self.timer.cancel()


def main():
    rclpy.init()
    node = PathGeneratorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
