import numpy as np
from ultralytics import YOLO
from config import config

model = None
active_classes = []
class_map = {}


def _extract_model_names(m):
    if m is None:
        return []

    names = getattr(m, "names", None)
    if isinstance(names, dict):
        try:
            return [str(v) for _, v in sorted(names.items(), key=lambda kv: int(kv[0]))]
        except Exception:
            return [str(v) for v in names.values()]
    if isinstance(names, (list, tuple)):
        return [str(v) for v in names]

    inner = getattr(m, "model", None)
    inner_names = getattr(inner, "names", None) if inner is not None else None
    if isinstance(inner_names, dict):
        try:
            return [str(v) for _, v in sorted(inner_names.items(), key=lambda kv: int(kv[0]))]
        except Exception:
            return [str(v) for v in inner_names.values()]
    if isinstance(inner_names, (list, tuple)):
        return [str(v) for v in inner_names]

    return []


def load_model(path: str):
    global model, class_map
    try:
        loaded = YOLO(path, task="detect")
        names = _extract_model_names(loaded)
        model = loaded
        class_map = {name: i for i, name in enumerate(names)}
        print(f"[DETECTION] Модель загружена: {path}")
        return True
    except Exception as e:
        model = None
        class_map = {}
        print(f"[DETECTION] Ошибка: {e}")
        return False


def set_classes(classes: list):
    global active_classes
    active_classes = classes or []


def get_available_classes():
    return _extract_model_names(model)


def _runtime_confidence_threshold() -> float:
    return float(getattr(config, "detection_confidence_threshold", 0.55))


def _runtime_max_detections() -> int:
    return int(getattr(config, "max_detections", 6))


def _bbox_area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_aspect(bbox):
    x1, y1, x2, y2 = bbox
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    return w / h


def _bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 1e-6 else 0.0


def _center_distance(a, b):
    return float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _passes_shape_filter(t_type: str, bbox, frame_area: float, conf: float) -> bool:
    area = _bbox_area(bbox)
    if area <= 1e-6:
        return False
    area_frac = area / max(frame_area, 1.0)
    aspect = _bbox_aspect(bbox)

    max_area_frac = float(getattr(config, "max_box_area_fraction", 0.55))
    if area_frac > max_area_frac:
        return False

    if t_type == "HEAD":
        min_area = float(getattr(config, "min_head_box_area", 14.0))
        min_frac = float(getattr(config, "min_head_box_fraction", 0.00045))
        max_frac = float(getattr(config, "max_head_box_fraction", 0.12))
        min_aspect = float(getattr(config, "head_min_aspect", 0.45))
        max_aspect = float(getattr(config, "head_max_aspect", 1.85))
        min_conf = float(getattr(config, "head_detection_confidence_floor", 0.4))
    else:
        min_area = float(getattr(config, "min_body_box_area", 30.0))
        min_frac = float(getattr(config, "min_body_box_fraction", 0.0012))
        max_frac = float(getattr(config, "max_body_box_fraction", 0.65))
        min_aspect = float(getattr(config, "body_min_aspect", 0.22))
        max_aspect = float(getattr(config, "body_max_aspect", 1.25))
        min_conf = float(getattr(config, "body_detection_confidence_floor", 0.35))

    if conf < min_conf:
        return False
    if area < min_area:
        return False
    if area_frac < min_frac or area_frac > max_frac:
        return False
    if aspect < min_aspect or aspect > max_aspect:
        return False
    return True


def _postfilter_targets(targets):
    if not targets:
        return []
    iou_dup = float(getattr(config, "duplicate_iou_threshold", 0.62))
    center_dup = float(getattr(config, "duplicate_center_distance", 10.0))
    keep = []
    for tgt in sorted(targets, key=lambda t: (t["confidence"], -t["dist"]), reverse=True):
        duplicate = False
        for kept in keep:
            if tgt["type"] != kept["type"]:
                continue
            if tgt.get("cls_id") != kept.get("cls_id"):
                continue
            if _bbox_iou(tgt["bbox"], kept["bbox"]) >= iou_dup or _center_distance(tgt["pos"], kept["pos"]) <= center_dup:
                duplicate = True
                break
        if not duplicate:
            keep.append(tgt)
    max_after_filter = int(getattr(config, "max_targets_after_filter", max(1, len(keep))))
    return keep[:max_after_filter]


def find_best_target(frame, head_classes=None, body_classes=None, fov_radius=None):
    if model is None:
        return []

    h, w = frame.shape[:2]
    mid_x, mid_y = w / 2, h / 2
    frame_area = float(h * w)
    confidence_threshold = _runtime_confidence_threshold()
    max_detections = _runtime_max_detections()

    try:
        results = model.predict(
            frame,
            imgsz=h,
            conf=confidence_threshold,
            verbose=False,
            max_det=max_detections,
        )
    except Exception:
        return []

    if not results or not results[0].boxes:
        return []

    boxes = results[0].boxes
    targets = []

    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item()) if hasattr(boxes, "conf") else 1.0
        x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[i].tolist()]
        bbox = (x1, y1, x2, y2)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dist = float(np.hypot(cx - mid_x, cy - mid_y))
        if fov_radius and dist > fov_radius:
            continue

        t_type = None
        if cls_id in (head_classes or []):
            t_type = "HEAD"
        elif cls_id in (body_classes or []):
            t_type = "BODY"
        else:
            continue

        if not _passes_shape_filter(t_type, bbox, frame_area, conf):
            continue

        targets.append({
            "pos": (cx, cy),
            "type": t_type,
            "dist": dist,
            "confidence": conf,
            "bbox": bbox,
            "cls_id": cls_id,
        })

    return _postfilter_targets(targets)
