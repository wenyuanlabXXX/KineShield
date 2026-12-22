#!/usr/bin/env python3
"""High-Diversity Closed-Loop Trajectory Generator (600m Extended Radius)
Supports long-distance sustained cruise runs and robust offset pullback.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand
from std_msgs.msg import Float32MultiArray
import numpy as np


class ClosedLoopTrajectoryNode(Node):
    def __init__(self):
        super().__init__('trajectory_generator_node')
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10)

        self.offboard_pub = self.create_publisher(OffboardControlMode, '/fmu/in/offboard_control_mode', qos)
        self.setpoint_pub = self.create_publisher(TrajectorySetpoint, '/fmu/in/trajectory_setpoint', qos)
        self.command_pub = self.create_publisher(VehicleCommand, '/fmu/in/vehicle_command', qos)

        self.create_subscription(Float32MultiArray, '/uav/attack/dynamic_offset', self.offset_cb, 10)

        self.current_pos = np.array([0.0, 0.0, -10.0])
        self.nominal_target_wp = np.array([0.0, 0.0, -10.0])
        self.target_speed = 11.0
        self.current_heading = 0.0
        self.dt = 0.05
        self.cycle_count = 0
        self.active_offset_pos = np.array([0.0, 0.0, 0.0])

        self.pick_new_waypoint()
        self.timer = self.create_timer(self.dt, self.control_loop)
        self.get_logger().info("[*] 600米大空域航迹引擎就绪，大段平飞巡航已启用")

    def offset_cb(self, msg: Float32MultiArray):
        self.active_offset_pos[0] = msg.data[0]
        self.active_offset_pos[1] = msg.data[1]
        self.active_offset_pos[2] = msg.data[2]

    def send_vehicle_command(self, command, param1=0.0, param2=0.0):
        cmd = VehicleCommand()
        cmd.timestamp = int(self.get_clock().now().nanoseconds * 1e-3)
        cmd.command = command
        cmd.param1 = param1
        cmd.param2 = param2
        cmd.target_system = 1
        cmd.target_component = 1
        cmd.from_external = True
        self.command_pub.publish(cmd)

    def pick_new_waypoint(self):
        dist_from_origin = np.linalg.norm(self.current_pos[:2])

        # 安全边界放宽至 600m
        if dist_from_origin > 600.0:
            target_angle = np.arctan2(-self.current_pos[1], -self.current_pos[0])
            self.current_heading = target_angle + np.random.uniform(-0.1, 0.1)
            leg_length = np.random.uniform(250.0, 400.0)
            self.target_speed = np.random.uniform(10.0, 13.0)
            self.get_logger().info(f"[RETURN] 距离原点 {dist_from_origin:.1f}m，平滑大回航向心直道")
        else:
            roll_dice = np.random.rand()
            if roll_dice < 0.65:
                # 65% 概率执行 200~450 米的长距离大平飞直道（持续 20~40 秒）
                self.current_heading += np.random.uniform(-0.06, 0.06)
                leg_length = np.random.uniform(200.0, 450.0)
                self.target_speed = np.random.uniform(11.0, 14.0)
            else:
                # 35% 概率执行机动拐弯，提供丰富姿态
                turn_angle = np.random.choice([-1.0, 1.0]) * np.random.uniform(np.pi / 4, np.pi / 2)
                self.current_heading += turn_angle
                leg_length = np.random.uniform(80.0, 160.0)
                self.target_speed = np.random.uniform(8.5, 11.0)

        dx = leg_length * np.cos(self.current_heading)
        dy = leg_length * np.sin(self.current_heading)
        target_z = np.clip(self.current_pos[2] + np.random.uniform(-5.0, 5.0), -30.0, -8.0)

        self.nominal_target_wp = np.array([self.current_pos[0] + dx, self.current_pos[1] + dy, target_z])

    def control_loop(self):
        self.cycle_count += 1
        if self.cycle_count % 100 == 0:
            self.get_logger().info(
                f"[*] 航迹运行中: X={self.current_pos[0]:.1f}, Y={self.current_pos[1]:.1f}, 目标距离={np.linalg.norm(self.nominal_target_wp - self.current_pos):.1f}m"
            )

        msg_mode = OffboardControlMode()
        msg_mode.position = True
        msg_mode.timestamp = int(self.get_clock().now().nanoseconds * 1e-3)
        self.offboard_pub.publish(msg_mode)

        if self.cycle_count == 40:
            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
            self.get_logger().warn("[AUTO-PILOT] 电机已解锁")
        elif self.cycle_count == 50:
            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
            self.get_logger().warn("[AUTO-PILOT] Offboard 模式已激活")

        delta = self.nominal_target_wp - self.current_pos
        dist = np.linalg.norm(delta)

        if dist < 6.0:
            self.pick_new_waypoint()
            delta = self.nominal_target_wp - self.current_pos
            dist = np.linalg.norm(delta)

        step_dist = self.target_speed * self.dt
        if dist > step_dist:
            direction = delta / dist
            self.current_pos += direction * step_dist
            nominal_yaw = np.arctan2(direction[1], direction[0])
        else:
            self.current_pos = self.nominal_target_wp.copy()
            nominal_yaw = 0.0

        # 闭环反向做功补偿
        real_sp_pos = self.current_pos - self.active_offset_pos
        if np.linalg.norm(self.active_offset_pos[:2]) > 1.0:
            target_yaw = np.arctan2(-self.active_offset_pos[1], -self.active_offset_pos[0])
        else:
            target_yaw = nominal_yaw

        msg_sp = TrajectorySetpoint()
        msg_sp.position = [float(real_sp_pos[0]), float(real_sp_pos[1]), float(real_sp_pos[2])]
        msg_sp.yaw = float(target_yaw)
        msg_sp.timestamp = int(self.get_clock().now().nanoseconds * 1e-3)
        self.setpoint_pub.publish(msg_sp)


def main(args=None):
    rclpy.init(args=args)
    node = ClosedLoopTrajectoryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
