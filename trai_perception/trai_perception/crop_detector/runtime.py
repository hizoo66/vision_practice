"""Runtime helpers for crop detector node."""

import importlib
import os
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


def resolve_inference_device(requested: str) -> str:
    """Normalize inference device string."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available but required for inference!")

    req = (requested or "").strip().lower()
    if req == "cpu":
        return "cpu"
    if req in ("cuda", "gpu", "0") or "cuda" in req:
        return req if "cuda:" in req else "cuda"
    return "cuda"


def resolve_model_path(pkg_name: str, model_filename: str) -> Path:
    """Find model path by environment and package share candidates."""
    from ament_index_python.packages import get_package_share_directory

    candidate_paths = []
    env_model_path = os.environ.get("TRAI_MODEL_PATH")
    if env_model_path:
        p = Path(env_model_path)
        candidate_paths.append(p if p.suffix else p / model_filename)

    env_model_dir = os.environ.get("TRAI_MODEL_DIR")
    if env_model_dir:
        candidate_paths.append(Path(env_model_dir) / model_filename)

    share_dir = Path(get_package_share_directory(pkg_name))
    for root in [share_dir] + list(share_dir.parents):
        candidate_paths.append(root / "model" / model_filename)

    for candidate in candidate_paths:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"Model not found: {model_filename}. "
        f"Tried: {', '.join(str(p) for p in candidate_paths)}"
    )


def safe_cv2_resize_mask(mask_u8, target_hw):
    """Resize mask to target HxW while preserving nearest neighbors."""
    if mask_u8 is None:
        return None
    th, tw = target_hw
    if mask_u8.shape[:2] == (th, tw):
        return mask_u8
    return cv2.resize(mask_u8, (tw, th), interpolation=cv2.INTER_NEAREST)


def load_impl(node, mode: str):
    """Load mode-specific impl module, fallback to dummy impl."""
    if mode == "cucumber":
        mod_name = "trai_perception.cucumber.cucumber_impl"
    elif mode == "tomato":
        mod_name = "trai_perception.tomato.tomato_impl"
    else:
        mod_name = f"trai_perception.{mode}.{mode}_impl"

    try:
        return importlib.import_module(mod_name)
    except Exception as exc:
        node.get_logger().error(f"impl 로드 실패: {mod_name} ({exc})")

        class _Dummy:
            @staticmethod
            def init(dummy_node):
                return None

            @staticmethod
            def process(dummy_node, yolo_result, color_bgr, depth_raw, header):
                return {"overlay_bgr": color_bgr, "targets": []}

        return _Dummy()


def default_model_filename(mode: str) -> str:
    """Return default model filename for mode."""
    return "cucumber.pt" if mode == "cucumber" else "11n-50_best(tomato).pt"


def build_yolo_model(model_path: Path, inference_device: str):
    """Build YOLO model and move to CUDA device when requested."""
    model = YOLO(str(model_path))
    if inference_device.startswith("cuda"):
        model.to(inference_device)
    return model
