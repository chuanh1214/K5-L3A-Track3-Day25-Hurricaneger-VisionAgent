"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # probe thật: mean IoU 0.515, cao nhất trong 6 giả thuyết
INFERRED_ORDER = "xyxy"  # yxyx chỉ đạt 0.184


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    from lab25.probe import convert_with

    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise ValueError("Chưa chốt quy ước: điền INFERRED_SCALE và INFERRED_ORDER theo probe thật.")
    return convert_with(raw_box, img_w, img_h, INFERRED_SCALE, INFERRED_ORDER)
