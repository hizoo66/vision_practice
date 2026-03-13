#!/usr/bin/env python3
import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo
from trai_interface.msg import TomatoTarget
from trai_interface.topics import (
    CAMERA_DEPTH_CAMERA_INFO,
    PERCEPTION_CROP_CANDIDATES_RAW,
    PERCEPTION_TOMATO_CENTER_POSITION,
    PERCEPTION_TOMATO_STEM_ANGLE,
    PERCEPTION_TOMATO_STEM_CENTER_POSITION,
)
from trai_utils.file_logger import setup_file_logging


def calculate_roll_angle(tomato_center, stem_center):
    """토마토와 줄기 중심점으로 roll 각도를 계산한다."""
    t_cx, t_cy = tomato_center
    s_cx, s_cy = stem_center
    
    dx = s_cx - t_cx
    dy = s_cy - t_cy
    
    angle = np.degrees(np.arctan2(dx, -dy))
    return float(angle)


def calculate_pitch_angle(tomato_top, tomato_center_y, stem_bottom):
    """토마토 대비 줄기 하단 위치로 pitch를 계산한다."""
    distance = stem_bottom - tomato_top
    max_distance = tomato_center_y - tomato_top
    
    if max_distance <= 0:
        return 0.0
    
    angle = (distance / max_distance) * 90.0
    angle = max(0.0, min(90.0, angle))
    return float(angle)


class TomatoPoseEstimatorNode(Node):
    """토마토 stem angle 및 position 추정 노드"""

    def __init__(self):
        super().__init__(
            "tomato_pose_estimator_node",
            automatically_declare_parameters_from_overrides=True,
        )

        self.model_type = self._require_parameter("model_type")
        self._enabled = self.model_type == "tomato"
        if not self._enabled:
            self.get_logger().warn(
                "TomatoPoseEstimatorNode는 tomato 모델 전용입니다. "
                f"현재 model_type={self.model_type}"
            )
            return

        # 카메라 intrinsics
        self.camera_intrinsics = None

        # 토픽 이름은 trai_interface.topics에서 관리
        self.input_target_topic = PERCEPTION_CROP_CANDIDATES_RAW
        self.camera_info_topic = CAMERA_DEPTH_CAMERA_INFO
        self.stem_angle_topic = PERCEPTION_TOMATO_STEM_ANGLE
        self.stem_center_position_topic = (
            PERCEPTION_TOMATO_STEM_CENTER_POSITION
        )
        self.tomato_center_position_topic = PERCEPTION_TOMATO_CENTER_POSITION

        # 구독
        self.create_subscription(
            TomatoTarget, self.input_target_topic, self.on_target, 10
        )

        if self.camera_info_topic:
            self.create_subscription(
                CameraInfo, self.camera_info_topic, self.on_camera_info, 1
            )

        # 발행
        self.pub_stem_angle = self.create_publisher(
            Vector3Stamped, self.stem_angle_topic, 10
        )
        
        self.pub_stem_center_position = self.create_publisher(
            Vector3Stamped, self.stem_center_position_topic, 10
        )
        
        self.pub_tomato_center_position = self.create_publisher(
            Vector3Stamped, self.tomato_center_position_topic, 10
        )

        self.file_logger = setup_file_logging(
            self,
            "perception",
            "tomato_pose_estimator.log",
            auto_time_methods=False,
        )

        self.get_logger().info("TomatoPoseEstimatorNode ready")

    def _require_parameter(self, name: str):
        """YAML로 전달된 파라미터를 강제 조회한다."""
        if not self.has_parameter(name):
            raise RuntimeError(
                f"Required parameter '{name}' is missing. "
                "Set it in config YAML."
            )
        param = self.get_parameter(name)
        if param.type_ == Parameter.Type.NOT_SET:
            raise RuntimeError(
                f"Parameter '{name}' is not set. Set it in config YAML."
            )
        return param.value

    def on_camera_info(self, msg: CameraInfo):
        """CameraInfo에서 intrinsic 파라미터를 저장한다."""
        if self.camera_intrinsics is None:
            self.camera_intrinsics = {
                "fx": msg.k[0],
                "fy": msg.k[4],
                "cx": msg.k[2],
                "cy": msg.k[5],
            }
            self.get_logger().info(
                f"Camera intrinsics: fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}, "
                f"cx={msg.k[2]:.1f}, cy={msg.k[5]:.1f}"
            )

    def pixel_to_3d_mm(self, pixel_x, pixel_y, depth_m):
        """픽셀 좌표와 depth를 3D mm 좌표로 변환한다."""
        if self.camera_intrinsics is None or depth_m is None or depth_m <= 0:
            return 0.0, 0.0, 0.0
        
        intr = self.camera_intrinsics
        z_mm = depth_m * 1000.0
        x_mm = (pixel_x - intr["cx"]) * z_mm / intr["fx"]
        y_mm = (pixel_y - intr["cy"]) * z_mm / intr["fy"]
        return x_mm, y_mm, z_mm

    def on_target(self, msg: TomatoTarget):
        """TomatoTarget으로 각도와 3D 위치를 발행한다."""
        if not self._enabled:
            return

        stem_detected = int(getattr(msg, "stem_area_px", 0) or 0) > 0
        if stem_detected:
            # 각도 발행
            roll_deg = float(getattr(msg, "roll_deg", 0.0))
            pitch_deg = float(getattr(msg, "pitch_deg", 0.0))

            angle_msg = Vector3Stamped()
            angle_msg.header = msg.pose.header
            angle_msg.vector.x = float(pitch_deg)
            angle_msg.vector.y = float(roll_deg)
            angle_msg.vector.z = 0.0
            self.pub_stem_angle.publish(angle_msg)

            pixel_x = msg.pose.pose.position.x
            pixel_y = msg.pose.pose.position.y
            depth_m = msg.pose.pose.position.z

            cam_x_mm, cam_y_mm, cam_z_mm = self.pixel_to_3d_mm(
                pixel_x, pixel_y, depth_m
            )

            position_msg = Vector3Stamped()
            position_msg.header = msg.pose.header
            position_msg.header.frame_id = "tcp_link"
            position_msg.vector.x = -cam_x_mm
            position_msg.vector.y = cam_z_mm
            position_msg.vector.z = -cam_y_mm
            self.pub_stem_center_position.publish(position_msg)

        tomato_px = getattr(msg, "tomato_center_px_depth", None)
        if tomato_px is not None:
            t_cam_x_mm, t_cam_y_mm, t_cam_z_mm = self.pixel_to_3d_mm(
                float(tomato_px.x),
                float(tomato_px.y),
                float(tomato_px.z),
            )
            tomato_position_msg = Vector3Stamped()
            tomato_position_msg.header = msg.pose.header
            tomato_position_msg.header.frame_id = "tcp_link"
            tomato_position_msg.vector.x = -t_cam_x_mm
            tomato_position_msg.vector.y = t_cam_z_mm
            tomato_position_msg.vector.z = t_cam_y_mm
            self.pub_tomato_center_position.publish(tomato_position_msg)


def main(args=None):
    """노드 초기화 및 spin 루프 실행"""
    rclpy.init(args=args)
    node = TomatoPoseEstimatorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
