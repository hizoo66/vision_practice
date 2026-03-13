"""YOLO 기반 작물 감지 노드"""

import threading
import time
from collections import deque

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Int32
from trai_interface.msg import CucumberTarget, TomatoTarget
from trai_interface.srv import SetCropType
from trai_interface.topics import (
    CAMERA_COLOR_IMAGE,
    CAMERA_DEPTH_CAMERA_INFO,
    CAMERA_DEPTH_IMAGE,
    PERCEPTION_CROP_CANDIDATES_RAW,
    PERCEPTION_CROP_DEPTH_IMAGE,
    PERCEPTION_CROP_LINE_CROSS_COUNT,
    PERCEPTION_CROP_SEGMENTATION_OVERLAY,
    PERCEPTION_CROP_START_DETECTION,
    PERCEPTION_SET_CROP_TYPE_SERVICE,
)
from trai_utils.file_logger import setup_file_logging

from trai_perception.crop_detector.line_cross_counter import LineCrossCounter
from trai_perception.crop_detector.runtime import (
    build_yolo_model,
    default_model_filename,
    load_impl,
    resolve_inference_device,
    resolve_model_path,
)


# =============================================================================
# 메인 노드 클래스
# =============================================================================

class CropDetectorNode(Node):
    """YOLO로 작물 후보를 감지하고 결과를 발행한다.
    mode 값에 따라 cucumber/tomato 구현체를 선택한다."""

    def __init__(self):
        super().__init__(
            "crop_detector_node",
            automatically_declare_parameters_from_overrides=True,
        )
        self.cv_bridge = CvBridge()

        self._load_parameters()
        self._init_impl_and_model()
        self._init_buffers()
        self._init_pub_sub()
        self._init_logging()
        self._start_worker()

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

    # -------------------------------------------------------------------------
    # 초기화 헬퍼
    # -------------------------------------------------------------------------

    def _load_parameters(self):
        """모든 파라미터 로드"""
        self.mode = str(
            self._require_parameter("crop_detector.mode")
        ).strip().lower()
        self.detection_enabled = bool(
            self._require_parameter("crop_detector.start_enabled")
        )
        self.min_detection_interval = float(
            self._require_parameter("crop_detector.min_detection_interval")
        )
        self.confidence_threshold = float(
            self._require_parameter("crop_detector.confidence_threshold")
        )
        self.max_inference_size = int(
            self._require_parameter("crop_detector.max_inference_dim")
        )
        self.inference_device = str(
            self._require_parameter("crop_detector.inference_device")
        )
        self.use_half = bool(self._require_parameter("crop_detector.half"))
        self.batch_size = int(self._require_parameter("crop_detector.batch"))
        self.model_filename = str(
            self._require_parameter("crop_detector.model_filename")
        ).strip()

        self.color_topic = CAMERA_COLOR_IMAGE
        self.depth_topic = CAMERA_DEPTH_IMAGE
        self.camera_info_topic = CAMERA_DEPTH_CAMERA_INFO
        self.start_topic = PERCEPTION_CROP_START_DETECTION
        self.candidates_topic = PERCEPTION_CROP_CANDIDATES_RAW
        self.overlay_topic = PERCEPTION_CROP_SEGMENTATION_OVERLAY
        self.depth_image_topic = PERCEPTION_CROP_DEPTH_IMAGE
        self.line_count_topic = PERCEPTION_CROP_LINE_CROSS_COUNT

        axis = str(
            self._require_parameter("crop_detector.cross_line_axis")
        ).strip().lower()
        self.cross_line_axis = axis if axis in ("x", "y") else "x"
        self.cross_line_ratio = float(
            self._require_parameter("crop_detector.cross_line_ratio")
        )
        self.cross_line_ratio = max(0.0, min(1.0, self.cross_line_ratio))
        self.cross_line_deadband_px = float(
            self._require_parameter("crop_detector.cross_line_deadband_px")
        )
        self.cross_track_max_distance_px = float(
            self._require_parameter("crop_detector.cross_track_max_distance_px")
        )
        self.cross_track_timeout_sec = float(
            self._require_parameter("crop_detector.cross_track_timeout_sec")
        )
        self.cross_count_cooldown_sec = float(
            self._require_parameter("crop_detector.cross_count_cooldown_sec")
        )

        self.depth_scale = float(self._require_parameter("camera.depth_scale"))
        self.min_mask_pixels = int(self._require_parameter("crop.min_mask_pixels"))
        self.max_depth_m = float(self._require_parameter("crop.max_depth_m"))
        self.expand_px = int(self._require_parameter("crop.expand_px"))
        self.endpoint_radius = int(self._require_parameter("crop.endpoint_radius"))
        self.depth_weight = float(self._require_parameter("crop.depth_weight"))
        self.inference_device = resolve_inference_device(self.inference_device)

    def _init_impl_and_model(self):
        """구현체 및 모델 초기화"""
        self.impl = load_impl(self, self.mode)

        if not self.model_filename:
            self.model_filename = default_model_filename(self.mode)

        model_path = resolve_model_path("trai_perception", self.model_filename)
        self.get_logger().info(f"[{self.mode}] Model: {model_path}")
        self.yolo_model = build_yolo_model(model_path, self.inference_device)

        if self.inference_device.startswith("cuda"):
            self.get_logger().info(
                f"[{self.mode}] Model loaded to {self.inference_device}"
            )

        self.get_logger().info(
            f"[{self.mode}] YOLO config: device={self.inference_device}, "
            f"half={self.use_half}, batch={self.batch_size}, "
            f"imgsz={self.max_inference_size}, "
            f"conf={self.confidence_threshold}"
        )

        self.model_lock = threading.Lock()
        self.is_switching_model = False

    def _init_buffers(self):
        """버퍼 및 상태 초기화"""
        self.latest_frame = deque(maxlen=1)
        self.color_frame_lock = threading.Lock()

        self.latest_depth = deque(maxlen=1)
        self.depth_frame_lock = threading.Lock()

        self.overlay_frame_lock = threading.Lock()
        self.latest_overlay_image = None
        self.last_detection_time = 0.0
        self.first_inference = True
        self.line_counter = LineCrossCounter(
            axis=self.cross_line_axis,
            ratio=self.cross_line_ratio,
            deadband_px=self.cross_line_deadband_px,
            max_distance_px=self.cross_track_max_distance_px,
            track_timeout_sec=self.cross_track_timeout_sec,
            count_cooldown_sec=self.cross_count_cooldown_sec,
        )

    def _init_pub_sub(self):
        """Publisher/Subscriber 초기화"""
        qos_img = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.create_subscription(Image, self.color_topic, self.color_cb, 10)
        self.create_subscription(Image, self.depth_topic, self.depth_cb, 10)
        self.create_subscription(Bool, self.start_topic, self.start_cb, 10)

        if self.camera_info_topic:
            self.create_subscription(
                CameraInfo, self.camera_info_topic, self.camera_info_cb, 1
            )

        self.overlay_pub = self.create_publisher(
            Image, self.overlay_topic, qos_img
        )
        self.depth_pub = self.create_publisher(
            Image, self.depth_image_topic, qos_img
        )
        self.line_count_pub = self.create_publisher(
            Int32, self.line_count_topic, 10
        )
        self._publish_line_cross_count()

        self.target_pub = None
        if self.candidates_topic:
            self.target_pub = self.create_publisher(
                CucumberTarget, self.candidates_topic, 10
            )

        self.set_crop_type_srv = self.create_service(
            SetCropType,
            PERCEPTION_SET_CROP_TYPE_SERVICE,
            self.handle_set_crop_type,
        )

    def _init_logging(self):
        """로깅 초기화 및 구현체 init 호출"""
        self.file_logger = setup_file_logging(
            self, "perception", "crop_detector.log", auto_time_methods=False
        )
        self.file_logger.info(f"ready: mode={self.mode}")
        self.file_logger.info(
            "line-cross: "
            f"topic={self.line_count_topic}, axis={self.cross_line_axis}, "
            f"ratio={self.cross_line_ratio:.2f}, "
            f"deadband_px={self.cross_line_deadband_px:.1f}"
        )

        if hasattr(self.impl, "init") and callable(getattr(self.impl, "init")):
            self.impl.init(self)

    def _start_worker(self):
        """워커 스레드 시작"""
        self.worker_running = True
        threading.Thread(target=self.worker_loop, daemon=True).start()

    # -------------------------------------------------------------------------
    # 콜백 함수
    # -------------------------------------------------------------------------

    def start_cb(self, msg: Bool):
        """감지 시작/정지 플래그 갱신"""
        self.detection_enabled = bool(msg.data)

    def color_cb(self, msg: Image):
        """컬러 프레임 저장 및 오버레이 publish"""
        color_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")

        with self.color_frame_lock:
            self.latest_frame.append((color_image, msg.header))

        with self.overlay_frame_lock:
            overlay_image = (
                self.latest_overlay_image
                if self.latest_overlay_image is not None
                else color_image
            )

        overlay_msg = self.cv_bridge.cv2_to_imgmsg(overlay_image, "bgr8")
        overlay_msg.header = msg.header
        self.overlay_pub.publish(overlay_msg)

    def depth_cb(self, msg: Image):
        """depth 프레임 저장 및 publish"""
        depth_image = self.cv_bridge.imgmsg_to_cv2(
            msg, desired_encoding="passthrough"
        )
        with self.depth_frame_lock:
            self.latest_depth.append((depth_image, msg.header))
        self.depth_pub.publish(msg)

    def camera_info_cb(self, msg: CameraInfo):
        """CameraInfo를 impl로 위임"""
        if hasattr(self.impl, "on_camera_info"):
            self.impl.on_camera_info(self, msg)

    # -------------------------------------------------------------------------
    # 서비스 핸들러
    # -------------------------------------------------------------------------

    def handle_set_crop_type(self, request, response):
        """작물 타입 변경 서비스 처리"""
        crop_type = request.crop_type.strip().lower()

        if not crop_type or crop_type in ("", "--", "none"):
            self.detection_enabled = False
            response.success = True
            response.message = "Detection disabled"
            self.get_logger().info(response.message)
            self.file_logger.info(response.message)
            return response

        if crop_type not in ["cucumber", "tomato"]:
            response.success = False
            response.message = (
                f"잘못된 타입: {crop_type} "
                "(cucumber/tomato만 가능)"
            )
            self.get_logger().warn(response.message)
            return response

        if crop_type == self.mode and self.detection_enabled:
            response.success = True
            response.message = f"이미 {crop_type} 모드로 동작 중"
            self.get_logger().info(response.message)
            return response

        try:
            old_mode = self.mode
            self.mode = crop_type
            self.get_logger().info(f"모드 변경: {old_mode} -> {crop_type}")

            self.is_switching_model = True
            time.sleep(0.1)

            with self.model_lock:
                self.impl = load_impl(self, self.mode)
                self.get_logger().info(f"impl 로드 완료: {self.mode}")

                model_filename = default_model_filename(self.mode)
                self.get_logger().info(f"모델 로드: {model_filename}")
                model_path = resolve_model_path(
                    "trai_perception", model_filename
                )
                self.get_logger().info(f"모델 경로: {model_path}")

                if hasattr(self, "yolo_model"):
                    del self.yolo_model
                self.yolo_model = build_yolo_model(
                    model_path, self.inference_device
                )

                if self.inference_device.startswith("cuda"):
                    self.get_logger().info(
                        f"모델을 {self.inference_device}로 이동"
                    )

                self.get_logger().info(
                    f"모델 로드 성공: {model_filename}"
                )

                if hasattr(self.impl, "init"):
                    try:
                        self.impl.init(self)
                        self.get_logger().info("초기화 완료")
                    except Exception as e:
                        self.get_logger().warn(f"초기화 경고: {e}")

                if self.target_pub is not None:
                    self.destroy_publisher(self.target_pub)
                    self.target_pub = None

                if self.candidates_topic:
                    if self.mode == "cucumber":
                        msg_type = CucumberTarget
                    else:
                        msg_type = TomatoTarget
                    self.target_pub = self.create_publisher(
                        msg_type, self.candidates_topic, 10
                    )
                    self.get_logger().info(f"Publisher 재생성: {self.mode}")

            with self.overlay_frame_lock:
                self.latest_overlay_image = None
            self.first_inference = True
            self.is_switching_model = False

            self.detection_enabled = True

            response.success = True
            response.message = (
                f"모드 변경 성공: {old_mode} -> {crop_type}"
            )
            self.get_logger().info(response.message)
            self.file_logger.info(response.message)

        except Exception as e:
            response.success = False
            response.message = f"모드 변경 실패: {str(e)}"
            self.get_logger().error(response.message)
            self.file_logger.error(response.message)

        return response

    # -------------------------------------------------------------------------
    # 워커 루프
    # -------------------------------------------------------------------------

    def pop_latest_color_frame(self):
        """최신 컬러 프레임 추출"""
        with self.color_frame_lock:
            if self.latest_frame:
                return self.latest_frame.pop()
            return None, None

    def pop_latest_depth_frame(self):
        """최신 depth 프레임 추출"""
        with self.depth_frame_lock:
            if self.latest_depth:
                return self.latest_depth.pop()
            return None, None

    def worker_loop(self):
        """감지 워커 루프 (주기적 추론 및 결과 발행)"""
        while self.worker_running and rclpy.ok():
            if self.is_switching_model:
                time.sleep(0.01)
                continue

            color_image, header = self.pop_latest_color_frame()
            if color_image is None:
                time.sleep(0.005)
                continue

            if not self.detection_enabled:
                with self.overlay_frame_lock:
                    self.latest_overlay_image = color_image.copy()
                time.sleep(0.005)
                continue

            now = time.monotonic()
            if (now - self.last_detection_time) < self.min_detection_interval:
                time.sleep(0.002)
                continue

            depth_raw, _ = self.pop_latest_depth_frame()

            if self.first_inference:
                self.file_logger.info(
                    f"추론 시작: mode={self.mode}, "
                    f"conf={self.confidence_threshold}, "
                    f"imgsz={self.max_inference_size}, "
                    f"device={self.inference_device}"
                )
                self.first_inference = False

            with self.model_lock:
                if not hasattr(self, "yolo_model"):
                    time.sleep(0.01)
                    continue

                results = self.yolo_model.predict(
                    color_image,
                    conf=self.confidence_threshold,
                    imgsz=self.max_inference_size,
                    device=self.inference_device,
                    half=self.use_half,
                    batch=self.batch_size,
                    verbose=False,
                )
            self.last_detection_time = now

            if not results:
                continue

            try:
                out = self.impl.process(
                    self, results[0], color_image, depth_raw, header
                )
            except Exception as e:
                self.get_logger().error(f"impl.process 에러: {e}")
                out = {"overlay_bgr": color_image, "targets": []}

            overlay = out.get("overlay_bgr", color_image)
            targets = out.get("targets", []) or []

            frame_h, frame_w = color_image.shape[:2]
            if self.line_counter.update(targets, frame_w, frame_h):
                self._publish_line_cross_count()

            if overlay is not None:
                with self.overlay_frame_lock:
                    self.latest_overlay_image = overlay

            if self.target_pub and targets:
                for t in targets:
                    self.target_pub.publish(t)

    def _publish_line_cross_count(self):
        """현재 라인 통과 카운트를 publish한다."""
        self.line_count_pub.publish(self.line_counter.make_count_msg())


def main(args=None):
    """노드 초기화 및 spin 루프 실행"""
    rclpy.init(args=args)
    node = CropDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.worker_running = False
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
