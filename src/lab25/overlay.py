"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("box must contain 4 numeric coordinates")
    if img_w <= 0 or img_h <= 0:
        raise ValueError("img_w and img_h must be positive integers")
    x1, y1, x2, y2 = (float(v) for v in box)
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    if px1 > px2:
        px1, px2 = px2, px1
    if py1 > py2:
        py1, py2 = py2, py1
    return [px1, py1, px2, py2]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")

    w, h = im.size
    draw = ImageDraw.Draw(im)
    line_w = max(3, int(round(min(w, h) * 0.006)))
    font_size = max(12, int(round(min(w, h) * 0.03)))
    font = _load_font(font_size)
    pad = max(3, line_w)

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        rx1 = max(0, min(w - 1, x1))
        ry1 = max(0, min(h - 1, y1))
        rx2 = max(rx1, min(w - 1, x2))
        ry2 = max(ry1, min(h - 1, y2))
        draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=line_w)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bg_w = tw + 2 * pad
        bg_h = th + 2 * pad
        ly1 = ry1 - bg_h if ry1 >= bg_h else ry1
        lx1 = max(0, min(w - bg_w, rx1))
        draw.rectangle([lx1, ly1, min(w - 1, lx1 + bg_w), min(h - 1, ly1 + bg_h)], fill=color)
        draw.text((lx1 + pad, ly1 + pad - tb[1]), label, fill=(255, 255, 255), font=font)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        cap_pad = max(4, pad)
        draw.rectangle(
            [0, 0, min(w - 1, tw + 2 * cap_pad), min(h - 1, th + 2 * cap_pad)],
            fill=(0, 0, 0),
        )
        draw.text((cap_pad, cap_pad - tb[1]), caption, fill=(255, 255, 255), font=font)

    im.save(out, format="PNG")
    return out
