import sys
import json
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


API_URL = "http://localhost:8080/infer"


def _load_font(size: int = 18):
    # Пытаемся найти системный шрифт; если не получится — используем дефолтный.
    for p in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/Library/Fonts/Arial.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 visualize_det.py <image_path>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print(f"File not found: {img_path}")
        sys.exit(1)

    # Запрос в FastAPI
    with img_path.open("rb") as f:
        r = requests.post(API_URL, files={"image": (img_path.name, f, "image/jpeg")}, timeout=120)

    if r.status_code != 200:
        print("HTTP", r.status_code)
        print(r.text)
        sys.exit(1)

    data = r.json()
    detections = data.get("detections", [])

    # Рисуем боксы
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _load_font(18)

    for det in detections:
        x1 = float(det["x1"])
        y1 = float(det["y1"])
        x2 = float(det["x2"])
        y2 = float(det["y2"])
        score = float(det.get("score", 0.0))
        label = str(det.get("label", det.get("cls", "cls")))

        # Прямоугольник
        draw.rectangle([x1, y1, x2, y2], width=3)

        # Подпись
        text = f"{label} {score:.2f}"
        tw, th = draw.textbbox((0, 0), text, font=font)[2:]
        tx, ty = x1, max(0, y1 - th - 4)
        draw.rectangle([tx, ty, tx + tw + 8, ty + th + 4], fill="white")
        draw.text((tx + 4, ty + 2), text, fill="black", font=font)

    out_path = img_path.with_name(f"{img_path.stem}_pr{img_path.suffix}")
    img.save(out_path, quality=95)

    print("Saved:", out_path)
    print("Model:", data.get("model_name"))
    print("Num detections:", data.get("num_detections", len(detections)))
    print(json.dumps(detections, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()