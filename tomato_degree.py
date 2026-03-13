# 정적 이미지에서 토마토 꼭지 각도 추출
import numpy as np
import cv2
import os
from pathlib import Path
from ultralytics import YOLO


CLASS_COLORS = {
    "tomato": (0, 255, 0),
    "stem": (255, 0, 255),
    "leaf": (0, 0, 255),
}

# 이미지 파일 및 YOLO 모델 로딩
def load_images_from_directory(img_dir):
    """Load all images from a directory.
    Returns a list of (image, filename) tuples.
    """
    images = []
    for file in os.listdir(img_dir):
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(img_dir, file)
            img = cv2.imread(img_path)
            if img is not None:
                images.append((img, file))
    return images

def load_yolo_model(model_path):
    """Load YOLO model."""
    return YOLO(model_path)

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


# YOLO mask를 프레임 크기에 맞게 안전하게 보정 (nearest neighbor)
def safe_cv2_resize_mask(mask_u8, target_hw):
    """Resize mask to target HxW while preserving nearest neighbors."""
    if mask_u8 is None:
        return None
    h, w = target_hw
    return cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

def build_mask_u8(mask_logits, frame_hw):
    """마스크 logits를 프레임 크기의 uint8 이진 마스크로 변환한다."""
    h, w = frame_hw
    mask = (mask_logits > 0.5).astype(np.uint8) * 255
    mask = safe_cv2_resize_mask(mask, (h, w))
    return mask.astype(np.uint8)

def apply_depth_noise_cut(mask_u8, depth_m, max_depth_m=0.5, min_depth_m=1e-6):
    """max_depth_m 초과 픽셀 제거"""
    if mask_u8 is None or depth_m is None:
        return mask_u8
    if mask_u8.shape[:2] != depth_m.shape[:2]:
        return mask_u8

    max_m = float(max_depth_m) if float(max_depth_m) > 0 else float("inf")
    valid = (depth_m > float(min_depth_m)) & (depth_m <= max_m)

    out = mask_u8.copy()
    out[(mask_u8 > 0) & (~valid)] = 0
    return out


def mask_median_depth(mask_u8, depth_m, sample_step=6, max_depth_m=0.5):
    """마스크 영역의 median depth 계산"""
    if mask_u8 is None or depth_m is None:
        return None
    if mask_u8.shape[:2] != depth_m.shape[:2]:
        return None

    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        return None

    if sample_step > 1 and xs.size > sample_step:
        idx = np.arange(0, xs.size, sample_step)
        xs = xs[idx]
        ys = ys[idx]

    zs = depth_m[ys, xs]
    max_m = float(max_depth_m) if float(max_depth_m) > 0 else float("inf")
    valid = (zs > 1e-6) & (zs <= max_m)
    zs = zs[valid]
    if zs.size == 0:
        return None

    return float(np.median(zs))


def _center_sort_key(item):
    """center 좌표 기준 정렬 키"""
    c = item.get("center")
    return (c[0], c[1]) if c else (1e9, 1e9)


def extract_instances(
    yolo_result,
    frame_hw,
    depth_m,
    min_mask_pixels,
    max_valid_depth_m,
    class_conf_th,
):
    """YOLO 결과에서 tomato/stem 인스턴스를 추출한다."""
    h, w = frame_hw
    tomatoes = []
    stems = []

    extracted = extract_yolo_arrays(yolo_result)
    if extracted is None:
        return tomatoes, stems
    class_names, class_ids, confs, xyxy, mask_array, count = extracted

    for i in range(count):
        label = class_names.get(int(class_ids[i]), "crop")
        name = str(label).lower().replace("-", "_").replace(" ", "_")
        
        if "tomato" not in name and "stem" not in name:
            continue
        if "leaf" in name:
            continue

        conf = float(confs[i])
        if "tomato" in name and conf < class_conf_th.get("tomato", 0.0):
            continue
        if "stem" in name and conf < class_conf_th.get("stem", 0.0):
            continue

        x1, y1, x2, y2 = xyxy[i]
        x1 = int(max(0, min(w-1, x1)))
        y1 = int(max(0, min(h-1, y1)))
        x2 = int(max(0, min(w-1, x2)))
        y2 = int(max(0, min(h-1, y2)))
        
        if x2 <= x1 or y2 <= y1:
            continue

        bbox = (x1, y1, x2, y2)
        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

        mask = build_mask_u8(mask_array[i], (h, w))

        if int(np.count_nonzero(mask)) < int(min_mask_pixels):
            continue

        if depth_m is not None:
            mask = apply_depth_noise_cut(
                mask,
                depth_m,
                max_depth_m=max_valid_depth_m,
            )
            if np.count_nonzero(mask) == 0:
                continue

        med_depth = None
        if depth_m is not None:
            med_depth = mask_median_depth(
                mask,
                depth_m,
                max_depth_m=max_valid_depth_m,
            )

        item = {
            "bbox": bbox,
            "center": center,
            "mask": mask,
            "depth": med_depth,
            "conf": conf,
        }
        
        if "tomato" in name:
            tomatoes.append(item)
        else:
            stems.append(item)

    tomatoes.sort(key=_center_sort_key)
    stems.sort(key=_center_sort_key)
    return tomatoes, stems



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

def match_tomato_stem_by_distance(tomatoes, stems):
    """tomato와 stem을 중심점 거리 기반으로 1대1 매칭"""
    if not tomatoes or not stems:
        return []

    candidates = []
    for t_idx, tomato in enumerate(tomatoes):
        t_center = tomato["center"]
        t_bbox = tomato["bbox"]
        
        for s_idx, stem in enumerate(stems):
            s_center = stem["center"]
            s_bbox = stem["bbox"]
            
            dx = t_center[0] - s_center[0]
            dy = t_center[1] - s_center[1]
            dist_sq = dx * dx + dy * dy
            
            roll = calculate_roll_angle(t_center, s_center)
            pitch = calculate_pitch_angle(t_bbox[1], t_center[1], s_bbox[3])
            
            candidates.append(
                {
                    "t_idx": t_idx,
                    "s_idx": s_idx,
                    "dist_sq": dist_sq,
                    "roll": roll,
                    "pitch": pitch,
                }
            )

    candidates.sort(key=lambda x: x["dist_sq"])

    matched_t = set()
    matched_s = set()
    groups = []

    for c in candidates:
        t_idx = c["t_idx"]
        s_idx = c["s_idx"]
        if t_idx in matched_t or s_idx in matched_s:
            continue

        matched_t.add(t_idx)
        matched_s.add(s_idx)
        groups.append(
            {
                "gid": len(groups) + 1,
                "t_idx": t_idx,
                "s_idx": s_idx,
                "roll": c["roll"],
                "pitch": c["pitch"],
                "match_score": 1.0 / (1.0 + c["dist_sq"] ** 0.5),
            }
        )

    return groups


def build_targets(groups, tomatoes, stems, header, w, h):
    """매칭된 그룹에서 TomatoTarget 리스트 생성"""
    targets = []

    for g in groups:
        node._tomato_seq += 1

        tomato = tomatoes[g["t_idx"]]
        stem = stems[g["s_idx"]]

        t_center = tomato.get("center")
        t_depth = tomato.get("depth")
        s_center = stem.get("center")
        s_depth = stem.get("depth")
        
        if t_center is None or s_center is None:
            continue

        # stem 픽셀/깊이를 pose에 저장
        pose = PoseStamped()
        pose.header = header
        pose.header.frame_id = "camera_link"
        pose.pose.orientation.w = 1.0
        pose.pose.position.x = float(s_center[0])
        pose.pose.position.y = float(s_center[1])
        pose.pose.position.z = (
            float(s_depth) if s_depth is not None else 0.0
        )

        target = TomatoTarget()
        target.target_id = f"tomato_g{g['gid']}_{node._tomato_seq}"
        target.pose = pose
        target.tomato_center_px_depth = Point(
            x=float(t_center[0]),
            y=float(t_center[1]),
            z=float(t_depth) if t_depth is not None else 0.0,
        )

        tomato_mask = tomato.get("mask")
        tomato_area = (
            int(np.count_nonzero(tomato_mask))
            if tomato_mask is not None
            else 0
        )

        stem_mask = stem.get("mask")
        stem_area = (
            int(np.count_nonzero(stem_mask))
            if stem_mask is not None
            else 0
        )

        target.confidence = float(tomato.get("conf", 0.0))
        target.tomato_area_px = int(tomato_area)
        target.stem_area_px = int(stem_area)
        target.match_score = float(g.get("match_score", 0.0))
        target.roll_deg = float(g.get("roll", 0.0))
        target.pitch_deg = float(g.get("pitch", 0.0))

        if stem_mask is not None:
            mask_msg = node._tomato_bridge.cv2_to_imgmsg(stem_mask, "mono8")
            mask_msg.header = header
            target.stem_mask = mask_msg
        else:
            target.stem_mask = Image()

        targets.append(target)

    return targets


def build_tomato_only_target(node, tomatoes, header):
    """stem 미검출 시 tomato 단독 타겟 1개 생성"""
    best_tomato = None
    best_key = None
    for tomato in tomatoes:
        depth = tomato.get("depth")
        conf = float(tomato.get("conf", 0.0))
        has_depth = 1 if (depth is not None and float(depth) > 0.0) else 0
        depth_key = float(depth) if has_depth else float("inf")
        key = (-has_depth, depth_key, -conf)
        if best_key is None or key < best_key:
            best_key = key
            best_tomato = tomato

    if best_tomato is None:
        return None

    t_center = best_tomato.get("center")
    t_depth = best_tomato.get("depth")
    if t_center is None:
        return None

    node._tomato_seq += 1

    pose = PoseStamped()
    pose.header = header
    pose.header.frame_id = "camera_link"
    pose.pose.orientation.w = 1.0
    # stem 미검출 상태에서는 tomato center를 pose에 사용
    pose.pose.position.x = float(t_center[0])
    pose.pose.position.y = float(t_center[1])
    pose.pose.position.z = float(t_depth) if t_depth is not None else 0.0

    target = TomatoTarget()
    target.target_id = f"tomato_only_{node._tomato_seq}"
    target.pose = pose
    target.tomato_center_px_depth = Point(
        x=float(t_center[0]),
        y=float(t_center[1]),
        z=float(t_depth) if t_depth is not None else 0.0,
    )

    tomato_mask = best_tomato.get("mask")
    tomato_area = (
        int(np.count_nonzero(tomato_mask))
        if tomato_mask is not None
        else 0
    )

    target.confidence = float(best_tomato.get("conf", 0.0))
    target.tomato_area_px = int(tomato_area)
    target.stem_area_px = 0
    target.match_score = 0.0
    target.roll_deg = 0.0
    target.pitch_deg = 0.0
    target.stem_mask = Image()
    return target


def draw_bbox(img, bbox, color, thickness=3):
    """바운딩 박스 그리기"""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def draw_center_marker(img, center, color, radius=7):
    """중심점 마커 그리기"""
    cv2.circle(img, center, radius, color, -1, cv2.LINE_AA)

def make_overlay(frame, tomatoes, stems, groups):
    """bbox 시각화 및 각도 표시"""
    overlay = frame.copy()

    # bbox 그리기
    for t in tomatoes:
        draw_bbox(overlay, t["bbox"], CLASS_COLORS["tomato"], 4)
        draw_center_marker(overlay, t["center"], CLASS_COLORS["tomato"])
    
    for s in stems:
        draw_bbox(overlay, s["bbox"], CLASS_COLORS["stem"], 3)
        draw_center_marker(overlay, s["center"], CLASS_COLORS["stem"])
    
    # 매칭된 그룹의 각도 표시
    if groups:
        draw_groups_with_angles(overlay, groups, tomatoes, stems)
    
    return overlay


def draw_groups_with_angles(img, groups, tomatoes, stems):
    """매칭된 그룹의 각도 시각화"""
    for g in groups:
        tomato = tomatoes[g["t_idx"]]
        stem = stems[g["s_idx"]]
        
        t_center = tomato["center"]
        s_center = stem["center"]
        s_bbox = stem["bbox"]
        
        # 토마토-줄기 연결선 (얇은 점선)
        cv2.line(img, t_center, s_center, (255, 255, 255), 1, cv2.LINE_AA)
        
        # 줄기 하단 기준선 (더 얇게)
        h, w = img.shape[:2]
        left_x = max(0, s_center[0] - 30)
        right_x = min(w - 1, s_center[0] + 30)
        cv2.line(
            img,
            (left_x, s_bbox[3]),
            (right_x, s_bbox[3]),
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
        
        # 각도 텍스트
        roll_text = f"R:{g['roll']:.1f}"
        pitch_text = f"P:{g['pitch']:.1f}"
        
        text_x = t_center[0] + 10
        roll_y = t_center[1] - 40
        pitch_y = t_center[1] - 20
        
        # 텍스트 배경
        for text, y_pos in [(roll_text, roll_y), (pitch_text, pitch_y)]:
            text_size = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )[0]
            cv2.rectangle(
                img,
                (text_x - 2, y_pos - text_size[1] - 2),
                (text_x + text_size[0] + 2, y_pos + 2),
                (0, 0, 0),
                -1,
            )

        cv2.putText(
            img,
            roll_text,
            (text_x, roll_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            pitch_text,
            (text_x, pitch_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
def draw_mask_contour(img, mask_u8, color, thickness=2):
    """uint8 binary mask의 외곽선을 이미지에 그린다."""
    if mask_u8 is None:
        return

    mask_bin = (mask_u8 > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)

def make_overlay(frame, tomatoes, stems, groups):
    """bbox + center + mask contour + angle 시각화"""
    overlay = frame.copy()

    # tomato 시각화
    for t in tomatoes:
        draw_bbox(overlay, t["bbox"], CLASS_COLORS["tomato"], 3)
        draw_center_marker(overlay, t["center"], CLASS_COLORS["tomato"], radius=6)
        draw_mask_contour(overlay, t.get("mask"), CLASS_COLORS["tomato"], thickness=2)

    # stem 시각화
    for s in stems:
        draw_bbox(overlay, s["bbox"], CLASS_COLORS["stem"], 2)
        draw_center_marker(overlay, s["center"], CLASS_COLORS["stem"], radius=5)
        draw_mask_contour(overlay, s.get("mask"), CLASS_COLORS["stem"], thickness=2)

    # 매칭 결과 각도 표시
    if groups:
        draw_groups_with_angles(overlay, groups, tomatoes, stems)

    return overlay
# ─────────────────────────────────────────

IMAGE_DIR = r"tomato_dataset\side_images"
MODEL_PATH = r"model\runs_no_aug\segment\train\weights\best_augx.pt"
SAVE_DIR = r"tomato_dataset\visualized"

def build(img_dir, model_path, save_dir=SAVE_DIR):
    os.makedirs(save_dir, exist_ok=True)
    imgs = load_images_from_directory(img_dir)
    model = load_yolo_model(model_path)

    for img, filename in imgs:
        print(f"Processing: {filename}")

        yolo_result = model(img)[0]
        tomatoes, stems = extract_instances(
            yolo_result,
            frame_hw=img.shape[:2],
            depth_m=None,
            min_mask_pixels=100,
            max_valid_depth_m=0.5,
            class_conf_th={"tomato": 0.0, "stem": 0.0},
        )

        groups = []
        if tomatoes and stems:
            groups = match_tomato_stem_by_distance(tomatoes, stems)
            overlay = make_overlay(img, tomatoes, stems, groups)
            save_path = os.path.join(save_dir, filename)
            ok = cv2.imwrite(save_path, overlay)
            if ok:
                print(f"Saved: {save_path}")
            else:
                print(f"Failed to save: {save_path}")


    """
        targets = []
        if groups:
            targets = build_targets(node, groups, tomatoes, stems, header, w, h)
        elif tomatoes:
            tomato_only = build_tomato_only_target(node, tomatoes, header)
            if tomato_only is not None:
                targets = [tomato_only]
       
        # 최적 target 하나만 선택
        best_target = select_best_target(targets) if targets else None
        result_targets = [best_target] if best_target else []

        # bbox overlay 생성
        overlay = make_overlay(color_bgr, tomatoes, stems, groups)
        return {"overlay_bgr": overlay, "targets": result_targets}
"""
build(IMAGE_DIR, MODEL_PATH)