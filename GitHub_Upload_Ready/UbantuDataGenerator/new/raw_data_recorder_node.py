#!/usr/bin/env python3
import os
import re
import glob
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import Int32, Float32MultiArray
from px4_msgs.msg import (
    SensorGps,
    VehicleLocalPosition,
    SensorCombined,
    VehicleAttitude,
    ActuatorMotors
)


class RawFlightDataRecorder(Node):
    def __init__(self):
        super().__init__('raw_flight_data_recorder')

        self.save_dir = os.path.expanduser("~/px4_ros_ws/raw_datasets")
        os.makedirs(self.save_dir, exist_ok=True)

        self.flight_counter = self.detect_next_chunk_id()
        self.get_logger().info(f"[*] 增强数据记录器已启动，从第 {self.flight_counter:03d} 架次开始录制！")

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.raw_buffer = []
        # 单架次 6000 帧（严格 5 分钟大航线连续采样）
        self.target_samples_per_chunk = 6000

        self.current_label = 0
        self.active_offset_norm = 0.0

        self.latest_data = {
            'imu_acc': [0.0, 0.0, -9.80665],
            'imu_gyro': [0.0, 0.0, 0.0],
            'attitude_q': [1.0, 0.0, 0.0, 0.0],
            'gps_vel_ned': [0.0, 0.0, 0.0],
            'gps_lat': 0.0,
            'gps_lon': 0.0,
            'gps_alt': 0.0,
            'baro_vz': 0.0,
            'ekf_pos_innov': 0.0,
            'ekf_vel_innov': 0.0,
            'motor_pwm_sum': 0.0
        }
        self.has_received_gps = False

        self.create_subscription(SensorGps, '/uav/manipulated_gps_position', self.gps_cb, 10)
        self.create_subscription(SensorCombined, '/fmu/out/sensor_combined', self.sensor_cb, qos_profile)
        self.create_subscription(VehicleAttitude, '/fmu/out/vehicle_attitude', self.attitude_cb, qos_profile)
        self.create_subscription(VehicleLocalPosition, '/fmu/out/vehicle_local_position', self.local_pos_cb, qos_profile)
        self.create_subscription(ActuatorMotors, '/fmu/out/actuator_motors', self.motors_cb, qos_profile)
        self.create_subscription(Int32, '/uav/attack/label', self.label_cb, 10)
        self.create_subscription(Float32MultiArray, '/uav/attack/dynamic_offset', self.offset_cb, 10)

        # 严格 20Hz 循环
        self.timer = self.create_timer(0.05, self.sample_loop)

    def detect_next_chunk_id(self):
        files = glob.glob(os.path.join(self.save_dir, "raw_flight_chunk_*.npz"))
        if not files:
            return 1
        max_id = 0
        for f in files:
            m = re.search(r"raw_flight_chunk_(\d+)\.npz", f)
            if m:
                max_id = max(max_id, int(m.group(1)))
        return max_id + 1

    def label_cb(self, msg: Int32):
        self.current_label = int(msg.data)

    def offset_cb(self, msg: Float32MultiArray):
        self.active_offset_norm = float(np.linalg.norm(msg.data[:2]))

    def gps_cb(self, msg: SensorGps):
        self.latest_data['gps_vel_ned'] = [msg.vel_n_m_s, msg.vel_e_m_s, msg.vel_d_m_s]
        self.latest_data['gps_lat'] = msg.lat * 1e-7
        self.latest_data['gps_lon'] = msg.lon * 1e-7
        self.latest_data['gps_alt'] = msg.alt * 1e-3
        self.has_received_gps = True

    def sensor_cb(self, msg: SensorCombined):
        self.latest_data['imu_acc'] = list(msg.accelerometer_m_s2)
        self.latest_data['imu_gyro'] = list(msg.gyro_rad)

    def attitude_cb(self, msg: VehicleAttitude):
        self.latest_data['attitude_q'] = list(msg.q)

    def local_pos_cb(self, msg: VehicleLocalPosition):
        self.latest_data['baro_vz'] = msg.vz
        self.latest_data['ekf_pos_innov'] = float(np.hypot(msg.eph, msg.epv))
        self.latest_data['ekf_vel_innov'] = float(msg.evh)

    def motors_cb(self, msg: ActuatorMotors):
        self.latest_data['motor_pwm_sum'] = float(np.sum(msg.control[:4]))

    def sample_loop(self):
        if not self.has_received_gps:
            return

        current_time = float(self.get_clock().now().nanoseconds * 1e-9)
        d = self.latest_data

        raw_row = [
            d['imu_acc'][0], d['imu_acc'][1], d['imu_acc'][2],
            d['imu_gyro'][0], d['imu_gyro'][1], d['imu_gyro'][2],
            d['attitude_q'][0], d['attitude_q'][1],
            d['attitude_q'][2], d['attitude_q'][3],
            d['gps_vel_ned'][0], d['gps_vel_ned'][1], d['gps_vel_ned'][2],
            d['gps_lat'], d['gps_lon'], d['gps_alt'],
            d['baro_vz'],
            d['ekf_pos_innov'], d['ekf_vel_innov'],
            d['motor_pwm_sum'],
            current_time,
            float(self.current_label),
            float(self.flight_counter)
        ]

        self.raw_buffer.append(raw_row)

        # 核心保护逻辑：帧数达标，且必须非攻击（label==0）且残余偏置完全衰减完成时才保存
        if len(self.raw_buffer) >= self.target_samples_per_chunk:
            if self.current_label == 0 and self.active_offset_norm < 0.1:
                self.save_chunk()
            else:
                # 若攻击未完成，打印等待日志并继续录制几秒
                if len(self.raw_buffer) % 200 == 0:
                    self.get_logger().warn(
                        f"[*] 目标帧数已达 ({len(self.raw_buffer)} 帧)，正等待当前攻击完全结束进入纯净巡航以保存切片..."
                    )

    def save_chunk(self):
        chunk_file = os.path.join(self.save_dir, f"raw_flight_chunk_{self.flight_counter:03d}.npz")
        raw_array = np.array(self.raw_buffer, dtype=np.float64)

        np.savez_compressed(chunk_file, raw_data=raw_array)

        labels = raw_array[:, 21].astype(int)
        bincounts = np.bincount(labels, minlength=3)
        self.get_logger().info(
            f"[✓] 纯净切片已安全落盘: {os.path.basename(chunk_file)} | "
            f"总帧数={raw_array.shape[0]} ({raw_array.shape[0]*0.05:.1f}s) | "
            f"分布: Normal={bincounts[0]} ({bincounts[0]/len(labels)*100:.1f}%), "
            f"Ramp={bincounts[1]} ({bincounts[1]/len(labels)*100:.1f}%), "
            f"Step={bincounts[2]} ({bincounts[2]/len(labels)*100:.1f}%)"
        )

        self.raw_buffer.clear()
        self.flight_counter += 1


def main(args=None):
    rclpy.init(args=args)
    node = RawFlightDataRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if len(node.raw_buffer) > 0:
            node.save_chunk()
        node.get_logger().info("[!] 录制安全退出")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
