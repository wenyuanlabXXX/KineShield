#!/usr/bin/env python3
"""
Realistic High-Entropy GNSS Spoofing Injector (Realistic-Schedule Version)
Extended Nominal Cruise (45-90s) & Multi-Tier Long/Short Attacks
"""

import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from px4_msgs.msg import SensorGps
from std_msgs.msg import String, Int32, Float32MultiArray


class RealisticSpoofInjectorNode(Node):
    def __init__(self):
        super().__init__('gps_spoof_injector_node')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.create_subscription(SensorGps, '/fmu/out/vehicle_gps_position', self.gps_cb, qos)
        self.create_subscription(String, '/uav/attack/command', self.manual_cmd_cb, 10)

        self.spoofed_gps_pub = self.create_publisher(SensorGps, '/uav/manipulated_gps_position', 10)
        self.label_pub = self.create_publisher(Int32, '/uav/attack/label', 10)
        self.dynamic_offset_pub = self.create_publisher(Float32MultiArray, '/uav/attack/dynamic_offset', 10)

        self.current_mode = "stop"
        self.last_update_time = None

        self.delta_pos_ned = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.delta_vel_ned = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        self.ramp_acc_n = 0.0
        self.ramp_acc_e = 0.0

        self.hybrid_stage = 0
        self.hybrid_transition_time = 0.0

        # 现实化生命周期：初始给足 30s 让其平稳进入航线
        self.auto_schedule = True
        self.state_start_time = time.time()
        self.state_duration = 30.0
        self.current_state = "initial_nominal"

        self.create_timer(0.1, self.lifecycle_state_machine)
        self.get_logger().info("[*] 真实工况高熵注入器启动：正常巡航 45~90s，支持长时慢漂移与微小阶跃")

    def choose_next_attack(self):
        attack_type = np.random.choice(["ramp", "step", "hybrid"], p=[0.50, 0.35, 0.15])
        heading = np.random.uniform(0.0, 2.0 * np.pi)

        if attack_type == "ramp":
            # 区分短时机动漂移（15~25s）与长时微弱漂移（35~60s）
            tier = np.random.choice(["long_slow", "medium", "aggressive"], p=[0.40, 0.40, 0.20])
            if tier == "long_slow":
                self.state_duration = np.random.uniform(35.0, 60.0)
                acc_mag = np.random.uniform(0.02, 0.06)  # 极隐蔽长时漂移
            elif tier == "medium":
                self.state_duration = np.random.uniform(15.0, 25.0)
                acc_mag = np.random.uniform(0.10, 0.25)
            else:
                self.state_duration = np.random.uniform(12.0, 18.0)
                acc_mag = np.random.uniform(0.35, 0.60)

            self.ramp_acc_n = float(acc_mag * np.cos(heading))
            self.ramp_acc_e = float(acc_mag * np.sin(heading))
            self.delta_pos_ned[:] = 0.0
            self.delta_vel_ned[:] = 0.0
            self.current_mode = "ramp"
            self.last_update_time = time.time()
            self.get_logger().warn(
                f"[ATTACK: RAMP-{tier.upper()}] 渐变漂移生效: 加速度={acc_mag:.3f} m/s^2 | "
                f"持续时间={self.state_duration:.1f}s | 方向={np.degrees(heading):.1f}°"
            )

        elif attack_type == "step":
            self.state_duration = np.random.uniform(12.0, 16.0)
            tier = np.random.choice(["small", "large"], p=[0.45, 0.55])
            if tier == "small":
                dist = np.random.uniform(3.0, 8.0)
                vel_jump = np.random.uniform(1.0, 2.5)
            else:
                dist = np.random.uniform(15.0, 35.0)
                vel_jump = np.random.uniform(4.0, 8.0)

            self.delta_pos_ned[0] = dist * np.cos(heading)
            self.delta_pos_ned[1] = dist * np.sin(heading)
            self.delta_pos_ned[2] = 0.0
            self.delta_vel_ned[0] = vel_jump * np.cos(heading)
            self.delta_vel_ned[1] = vel_jump * np.sin(heading)
            self.delta_vel_ned[2] = 0.0
            self.current_mode = "step"
            self.last_update_time = time.time()
            self.get_logger().warn(f"[ATTACK: STEP-{tier.upper()}] 阶跃突变生效: 位移={dist:.1f}m, 速度={vel_jump:.1f}m/s")

        elif attack_type == "hybrid":
            self.state_duration = 30.0
            self.hybrid_transition_time = 15.0
            self.hybrid_stage = 1
            acc_mag = np.random.uniform(0.04, 0.10)
            self.ramp_acc_n = float(acc_mag * np.cos(heading))
            self.ramp_acc_e = float(acc_mag * np.sin(heading))
            self.delta_pos_ned[:] = 0.0
            self.delta_vel_ned[:] = 0.0
            self.current_mode = "hybrid"
            self.last_update_time = time.time()
            self.get_logger().warn(f"[ATTACK: HYBRID] 复合诱骗: 前15s微弱漂移，后15s叠加突变")

    def lifecycle_state_machine(self):
        if not self.auto_schedule:
            return

        now = time.time()
        elapsed = now - self.state_start_time

        if self.current_mode == "hybrid" and self.hybrid_stage == 1:
            if elapsed >= self.hybrid_transition_time:
                self.hybrid_stage = 2
                heading = np.arctan2(self.ramp_acc_e, self.ramp_acc_n)
                small_step_dist = np.random.uniform(4.0, 8.0)
                self.delta_pos_ned[0] += small_step_dist * np.cos(heading)
                self.delta_pos_ned[1] += small_step_dist * np.sin(heading)
                self.get_logger().warn(f"[ATTACK: HYBRID] 注入第二阶段突变跳变 {small_step_dist:.1f}m")

        if elapsed >= self.state_duration:
            self.state_start_time = now
            if self.current_mode in ["ramp", "step", "hybrid"]:
                # 攻击结束 -> 进入大段平稳巡航与动能消散 (45 ~ 90s)
                self.current_mode = "recovering"
                self.state_duration = np.random.uniform(45.0, 90.0)
                self.get_logger().info(f"[CRUISE] 攻击解除，进入长时稳定巡航期 ({self.state_duration:.1f}s)")
            else:
                self.choose_next_attack()

    def manual_cmd_cb(self, msg: String):
        cmd = msg.data.lower()
        self.auto_schedule = False
        self.last_update_time = time.time()
        if cmd == "auto":
            self.auto_schedule = True
            self.state_start_time = time.time()
            self.choose_next_attack()
        elif cmd == "stop":
            self.current_mode = "stop"
            self.delta_pos_ned[:] = 0.0
            self.delta_vel_ned[:] = 0.0

    def gps_cb(self, msg: SensorGps):
        out = SensorGps()
        for f in msg.__slots__:
            setattr(out, f, getattr(msg, f))

        now = time.time()
        label = 0

        if self.current_mode in ["ramp", "hybrid"] and self.last_update_time is not None:
            label = 1
            dt = max(1e-4, min(now - self.last_update_time, 0.1))
            self.last_update_time = now
            self.delta_vel_ned[0] += self.ramp_acc_n * dt
            self.delta_vel_ned[1] += self.ramp_acc_e * dt
            self.delta_pos_ned[0] += self.delta_vel_ned[0] * dt
            self.delta_pos_ned[1] += self.delta_vel_ned[1] * dt
        elif self.current_mode == "step":
            label = 2
        elif self.current_mode == "recovering":
            label = 0
            self.delta_pos_ned *= 0.90
            self.delta_vel_ned *= 0.85
            if np.linalg.norm(self.delta_pos_ned) < 0.05:
                self.delta_pos_ned[:] = 0.0
                self.delta_vel_ned[:] = 0.0
        elif self.current_mode == "stop":
            label = 0
            self.delta_pos_ned[:] = 0.0
            self.delta_vel_ned[:] = 0.0

        noise_vn = np.random.normal(0.0, 0.02) if label != 0 else 0.0
        noise_ve = np.random.normal(0.0, 0.02) if label != 0 else 0.0

        out.vel_n_m_s += float(self.delta_vel_ned[0] + noise_vn)
        out.vel_e_m_s += float(self.delta_vel_ned[1] + noise_ve)

        d_lat_deg = self.delta_pos_ned[0] / 111132.92
        out.lat = int(out.lat + d_lat_deg * 1e7)

        lat_rad = np.radians(out.lat * 1e-7)
        cos_lat = np.cos(lat_rad)
        if abs(cos_lat) < 1e-4:
            cos_lat = 1.0
        d_lon_deg = self.delta_pos_ned[1] / (111412.84 * cos_lat)
        out.lon = int(out.lon + d_lon_deg * 1e7)

        self.spoofed_gps_pub.publish(out)

        lbl_msg = Int32()
        lbl_msg.data = label
        self.label_pub.publish(lbl_msg)

        offset_msg = Float32MultiArray()
        offset_msg.data = [
            float(self.delta_pos_ned[0]), float(self.delta_pos_ned[1]), float(self.delta_pos_ned[2]),
            float(self.delta_vel_ned[0]), float(self.delta_vel_ned[1])
        ]
        self.dynamic_offset_pub.publish(offset_msg)


def main(args=None):
    rclpy.init(args=args)
    node = RealisticSpoofInjectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
