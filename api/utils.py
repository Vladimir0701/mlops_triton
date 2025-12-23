from __future__ import annotations
from io import BytesIO

from typing import Optional, Dict, Any, List, Tuple
import numpy as np
from PIL import Image


CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def letterbox(
    img: Image.Image,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[Image.Image, float, Tuple[float, float]]:

    w0, h0 = img.size
    w1, h1 = new_shape

    r = min(w1 / w0, h1 / h0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))  # (w, h)

    img_resized = img.resize(new_unpad, Image.BILINEAR)

    dw = (w1 - new_unpad[0]) / 2
    dh = (h1 - new_unpad[1]) / 2

    new_img = Image.new("RGB", (w1, h1), color)
    new_img.paste(img_resized, (int(round(dw)), int(round(dh))))

    return new_img, r, (dw, dh)


def preprocess_image_to_nchw_fp32(
    image_bytes: bytes,
    img_size: Tuple[int, int] = (640, 640),
) -> Tuple[np.ndarray, Tuple[int, int], float, Tuple[float, float]]:

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    orig_size = img.size  # (w, h)

    img_lb, ratio, (dw, dh) = letterbox(img, new_shape=img_size)
    arr = np.asarray(img_lb).astype(np.float32) / 255.0  # HWC, 0..1

    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return arr, orig_size, ratio, (dw, dh)


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    union = np.maximum(area1 + area2 - inter, 1e-9)
    return inter / union


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> List[int]:

    if boxes.size == 0:
        return []

    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        ious = _iou_one_to_many(boxes[i], boxes[rest])
        rest = rest[ious < iou_thres]
        order = rest

    return keep


def _normalize_output_to_84xN(out0: np.ndarray) -> np.ndarray:

    if out0.ndim == 2:
        if out0.shape[0] == 84:
            return out0
        if out0.shape[1] == 84:
            return out0.T
        raise ValueError(f"Неожиданная форма out0: {out0.shape}")

    if out0.ndim == 3:
        # Берём первый элемент батча
        x = out0[0]
        if x.shape[0] == 84:
            return x
        if x.shape[1] == 84:
            return x.T
        raise ValueError(f"Неожиданная форма out0 (batched): {out0.shape}")

    raise ValueError(f"Неожиданная размерность out0: {out0.ndim}")


def postprocess_yolo_det(
    out0: np.ndarray,
    orig_size: Tuple[int, int],
    img_size: Tuple[int, int],
    ratio: float,
    dwdh: Tuple[float, float],
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
) -> List[Dict[str, Any]]:

    pred = _normalize_output_to_84xN(out0)  # [84, N]
    boxes_cxcywh = pred[0:4, :].T  # [N,4]
    class_probs = pred[4:, :]      # [80,N]

    cls_ids = np.argmax(class_probs, axis=0)            # [N]
    cls_scores = class_probs[cls_ids, np.arange(class_probs.shape[1])]  # [N]

    mask = cls_scores >= conf_thres
    if not np.any(mask):
        return []

    boxes_cxcywh = boxes_cxcywh[mask]
    cls_ids = cls_ids[mask]
    cls_scores = cls_scores[mask]

    # cxcywh -> xyxy (в letterbox координатах)
    cx = boxes_cxcywh[:, 0]
    cy = boxes_cxcywh[:, 1]
    w = boxes_cxcywh[:, 2]
    h = boxes_cxcywh[:, 3]

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    # NMS по всем классам вместе (для простоты домашки)
    keep_idx = nms(boxes_xyxy, cls_scores.astype(np.float32), iou_thres=iou_thres)
    boxes_xyxy = boxes_xyxy[keep_idx]
    cls_ids = cls_ids[keep_idx]
    cls_scores = cls_scores[keep_idx]

    # Маппинг обратно в оригинал (с учётом padding и ratio)
    dw, dh = dwdh
    orig_w, orig_h = orig_size

    boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - dw) / max(ratio, 1e-9)
    boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - dh) / max(ratio, 1e-9)

    # clamp
    boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, orig_w)
    boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, orig_w)
    boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, orig_h)
    boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, orig_h)

    detections: List[Dict[str, Any]] = []
    for (bx, by, bx2, by2), score, cls in zip(boxes_xyxy, cls_scores, cls_ids):
        detections.append(
            {
                "x1": float(bx),
                "y1": float(by),
                "x2": float(bx2),
                "y2": float(by2),
                "score": float(score),
                "cls": int(cls),
                "label": CLASS_NAMES[int(cls)] if 0 <= int(cls) < len(CLASS_NAMES) else None,
            }
        )

    return detections

def mask_bbox(mask_2d: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask_2d > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max())
    y2 = int(ys.max())
    return x1, y1, x2, y2


def mask_to_rle(mask_2d: np.ndarray) -> Dict[str, Any]:
    h, w = mask_2d.shape
    flat = (mask_2d.astype(np.uint8).ravel() > 0).astype(np.uint8)

    counts: List[int] = []
    prev = 0
    run = 0
    for v in flat:
        if v == prev:
            run += 1
        else:
            counts.append(run)
            run = 1
            prev = int(v)
    counts.append(run)

    return {"size": [h, w], "counts": counts}