"""공통 crop detector 유틸 함수."""

import numpy as np

from trai_perception.crop_detector.runtime import safe_cv2_resize_mask


def extract_yolo_arrays(yolo_result):
    """YOLO 결과에서 boxes/masks 배열을 추출한다."""
    boxes = yolo_result.boxes
    masks = yolo_result.masks
    if boxes is None or masks is None:
        return None

    class_names = yolo_result.names or {}
    class_ids = boxes.cls.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    mask_array = masks.data.cpu().numpy()
    count = min(len(class_ids), mask_array.shape[0])

    return class_names, class_ids, confs, xyxy, mask_array, count


def build_mask_u8(mask_logits, frame_hw):
    """마스크 logits를 프레임 크기의 uint8 이진 마스크로 변환한다."""
    h, w = frame_hw
    mask = (mask_logits > 0.5).astype(np.uint8) * 255
    mask = safe_cv2_resize_mask(mask, (h, w))
    return mask.astype(np.uint8)
