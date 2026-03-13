import cv2

import numpy as np

from pathlib import Path

from ultralytics import YOLO



# ─────────────────────────────────────────r
# 설정 (본인 환경에 맞게 수정)

# ─────────────────────────────────────────

MODEL_PATH  = r"model\runs_no_aug\segment\train\weights\best_augx.pt"
INPUT_PATH  = r"tomato_dataset\side_images"
OUTPUT_DIR  = r"tomato_dataset\results2"
CONF_THRESH = 0.7
IOU_THRESH  = 0.45
IMG_SIZE    = 640



CLASS_COLORS = {

    0: (0,   80, 255),

    1: (0,  200,  50),

    2: (30, 160, 255),

}

CLASS_NAMES = {0: "leaf", 1: "stem", 2: "tomato"}

MASK_ALPHA  = 0.45



# ─────────────────────────────────────────





def draw_segmentation(image: np.ndarray, result) -> np.ndarray:

    """결과 하나(result)를 원본 이미지에 오버레이해서 반환."""

    overlay = image.copy()

    h, w = image.shape[:2]



    if result.masks is None:

        print("  [!] 감지된 객체 없음")

        return image



    masks  = result.masks.data.cpu().numpy()

    boxes  = result.boxes

    cls_ids = boxes.cls.cpu().numpy().astype(int)

    confs   = boxes.conf.cpu().numpy()



    for i, (mask, cls_id, conf) in enumerate(zip(masks, cls_ids, confs)):

        color = CLASS_COLORS.get(cls_id, (200, 200, 200))



        # 마스크를 원본 해상도로 리사이즈

        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        binary_mask  = (mask_resized > 0.5).astype(np.uint8)



        # 색상 채우기

        colored = np.zeros_like(image, dtype=np.uint8)

        colored[binary_mask == 1] = color

        overlay = cv2.addWeighted(overlay, 1.0, colored, MASK_ALPHA, 0)



        # 컨투어 외곽선

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        cv2.drawContours(overlay, contours, -1, color, 2)



        # 레이블

        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

        label = f"{CLASS_NAMES.get(cls_id, cls_id)} {conf:.2f}"

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

        cv2.rectangle(overlay, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), color, -1)

        cv2.putText(overlay, label, (x1 + 2, y1 - baseline - 2),

                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)



    return overlay





def run_inference():

    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)

    input_path = Path(INPUT_PATH)



    if input_path.is_dir():

        exts = {".png"}

        image_paths = [p for p in input_path.iterdir() if p.suffix.lower() in exts]

    else:

        image_paths = [input_path]



    for img_path in image_paths:

        image = cv2.imread(str(img_path))

        if image is None:

            continue



        results = model.predict(

            source=str(img_path),

            imgsz=IMG_SIZE,

            conf=CONF_THRESH,

            iou=IOU_THRESH,

            retina_masks=True,

            verbose=False,

        )



        vis = draw_segmentation(image, results[0])



        save_path = output_dir / f"{img_path.stem}_seg{img_path.suffix}"

        cv2.imwrite(str(save_path), vis)



if __name__ == "__main__":

    run_inference()


# side images에서 4장 사용가능(12, 17, 19, 13)