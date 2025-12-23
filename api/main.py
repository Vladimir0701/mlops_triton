from __future__ import annotations

import os
from typing import List, Dict, Any

import numpy as np
import requests
import tritonclient.http as httpclient
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from utils import preprocess_image_to_nchw_fp32, postprocess_yolo_det, mask_bbox, mask_to_rle

app = FastAPI()

# tritonclient ждёт URL без схемы (host:port)
TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
DEFAULT_MODEL = os.getenv("TRITON_MODEL_NAME", "yolo_det")

IMG_SIZE = (640, 640)  # (W, H)

_triton_client: httpclient.InferenceServerClient | None = None
_model_outputs_cache: Dict[str, List[str]] = {}


def _get_triton_client() -> httpclient.InferenceServerClient:
    global _triton_client
    if _triton_client is None:
        _triton_client = httpclient.InferenceServerClient(url=TRITON_URL)
    return _triton_client


def _http_base() -> str:
    if TRITON_URL.startswith("http://") or TRITON_URL.startswith("https://"):
        return TRITON_URL
    return f"http://{TRITON_URL}"


def _get_model_outputs(model_name: str) -> List[str]:

    if model_name in _model_outputs_cache:
        return _model_outputs_cache[model_name]

    url = f"{_http_base()}/v2/models/{model_name}/config"
    r = requests.get(url, timeout=5)
    if r.status_code != 200:
        raise HTTPException(status_code=500, detail=f"Не смог получить config модели {model_name}: {r.text}")

    cfg = r.json()
    outputs = [o["name"] for o in cfg.get("output", [])]
    if not outputs:
        raise HTTPException(status_code=500, detail=f"У модели {model_name} нет outputs в config")

    _model_outputs_cache[model_name] = outputs
    return outputs


def _infer_triton(model_name: str, batch_nchw: np.ndarray) -> Dict[str, np.ndarray]:

    client = _get_triton_client()

    inputs = []
    inp = httpclient.InferInput("images", batch_nchw.shape, "FP32")
    inp.set_data_from_numpy(batch_nchw)
    inputs.append(inp)

    outputs = []
    for out_name in _get_model_outputs(model_name):
        outputs.append(httpclient.InferRequestedOutput(out_name))

    resp = client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
    result: Dict[str, np.ndarray] = {}
    for out_name in _get_model_outputs(model_name):
        result[out_name] = resp.as_numpy(out_name)
    return result


@app.get("/health")
def health() -> Dict[str, Any]:
    """
    Быстрая проверка, что API жив.
    """
    return {"status": "ok", "triton_url": TRITON_URL, "default_model": DEFAULT_MODEL}


@app.post("/infer")
async def infer(
    image: UploadFile = File(...),
    model_name: str = Form(default=None),
) -> JSONResponse:
    # Один файл -> один infer

    model = model_name or DEFAULT_MODEL

    image_bytes = await image.read()
    chw, orig_size, ratio, dwdh = preprocess_image_to_nchw_fp32(
        image_bytes=image_bytes,
        img_size=IMG_SIZE,
    )

    batch = np.expand_dims(chw, axis=0).astype(np.float32)  # [1,3,H,W]
    outputs = _infer_triton(model_name=model, batch_nchw=batch)

    # Для yolo_det делаем bbox
    if model == "yolo_det":
        out0 = outputs.get("output0")
        if out0 is None:
            raise HTTPException(status_code=500, detail="Нет output0 в ответе Triton")

        dets = postprocess_yolo_det(
            out0=out0,
            orig_size=orig_size,
            img_size=IMG_SIZE,
            ratio=ratio,
            dwdh=dwdh,
            conf_thres=0.25,
            iou_thres=0.45,
        )
        return JSONResponse(
            {
                "model_name": model,
                "num_detections": len(dets),
                "detections": dets,
            }
        )

    # Пока для остальных моделей вернём формы выходов (на следующих шагах сделаем seg/ensemble)
    shapes = {k: list(v.shape) for k, v in outputs.items()}
    return JSONResponse({"model_name": model, "outputs": shapes})


@app.post("/infer_batch")
async def infer_batch(
    images: List[UploadFile] = File(...),
    model_name: str = Form(default=None),
) -> JSONResponse:
    # Батч-запрос: список файлов -> один infer на весь батч.

    model = model_name or DEFAULT_MODEL
    if len(images) < 1:
        raise HTTPException(status_code=400, detail="Пустой список images")

    chw_list = []
    meta = []

    for f in images:
        b = await f.read()
        chw, orig_size, ratio, dwdh = preprocess_image_to_nchw_fp32(b, img_size=IMG_SIZE)
        chw_list.append(chw)
        meta.append({"orig_size": orig_size, "ratio": ratio, "dwdh": dwdh})

    batch = np.stack(chw_list, axis=0).astype(np.float32)  # [N,3,H,W]
    outputs = _infer_triton(model_name=model, batch_nchw=batch)

    if model == "yolo_det":
        out0 = outputs.get("output0")
        if out0 is None:
            raise HTTPException(status_code=500, detail="Нет output0 в ответе Triton")

        # Для простоты: разбираем каждый элемент батча отдельно
        detections_per_image = []
        for i in range(len(images)):
            dets = postprocess_yolo_det(
                out0=out0[i] if out0.ndim == 3 else out0,  # если Triton вернул [B,84,N]
                orig_size=meta[i]["orig_size"],
                img_size=IMG_SIZE,
                ratio=meta[i]["ratio"],
                dwdh=meta[i]["dwdh"],
                conf_thres=0.25,
                iou_thres=0.45,
            )
            detections_per_image.append(dets)

        return JSONResponse(
            {
                "model_name": model,
                "batch_size": len(images),
                "detections": detections_per_image,
            }
        )

    shapes = {k: list(v.shape) for k, v in outputs.items()}
    return JSONResponse({"model_name": model, "batch_size": len(images), "outputs": shapes})


@app.post("/infer_ensemble")
async def infer_ensemble(
    image: UploadFile = File(...),
) -> JSONResponse:
    model = "yolo_ensemble"

    image_bytes = await image.read()
    chw, orig_size, ratio, dwdh = preprocess_image_to_nchw_fp32(
        image_bytes=image_bytes,
        img_size=IMG_SIZE,
    )

    batch = np.expand_dims(chw, axis=0).astype(np.float32)  # [1,3,640,640]
    outputs = _infer_triton(model_name=model, batch_nchw=batch)

    # 1) Детекция
    det_out = outputs.get("det_output0")
    if det_out is None:
        raise HTTPException(status_code=500, detail="Нет det_output0 в ответе Triton")

    dets = postprocess_yolo_det(
        out0=det_out[0] if det_out.ndim == 3 else det_out,
        orig_size=orig_size,
        img_size=IMG_SIZE,
        ratio=ratio,
        dwdh=dwdh,
        conf_thres=0.25,
        iou_thres=0.45,
    )

    # 2) Сегментация
    seg_mask = outputs.get("seg_mask")
    seg_area = outputs.get("seg_area")
    if seg_mask is None or seg_area is None:
        raise HTTPException(status_code=500, detail="Нет seg_mask/seg_area в ответе Triton")

    # seg_area: [B,1] int32
    area_value = int(seg_area[0][0]) if seg_area.ndim >= 2 else int(seg_area[0])

    # seg_mask: [B,1,640,640] uint8 -> берём [640,640]
    m = seg_mask[0, 0].astype(np.uint8)
    bbox = mask_bbox(m)
    rle = mask_to_rle(m)

    score = float(area_value) / float(640 * 640)  # простейший score

    seg_items = []
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        seg_items.append(
            {
                "cls": 0,
                "label": "foreground",
                "score": score,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "rle": rle,
            }
        )

    return JSONResponse(
        {
            "model_name": model,
            "det_num": len(dets),
            "detections": dets,
            "seg": {
                "mask_shape": list(seg_mask.shape),
                "area": area_value,
                "items": seg_items,
            },
        }
    )

