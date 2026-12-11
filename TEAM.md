# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Hurricaneger
- **Level/lớp:** L3A
- **Link repo nhóm:** https://github.com/chuanh1214/K5-L3A-Track3-Day25-Hurricaneger-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Quang Duy | 2A202603462 | Infra & Sweep Lead | Phụ trách endpoint Colab Qwen3-VL-4B/ngrok, sweep.py, ảnh probe/sweep, chạy toàn bộ probe/sweep/main/stress trên một máy (một chuỗi trace) và mục 3 báo cáo |
| 2 | Chử Thị Ánh | 2A202603360 | Data & Probe Lead | Hoàn thiện geometry, probe và logic converter; bổ sung kiểm thử; chuẩn bị và gán gold cho 3 ảnh main |
| 3 | Trần Thanh Tùng | 2A202603418 | Core Pipeline Lead | Pipeline, overlay, kiểm thử, ảnh abstention; phụ trách main và chữ viết tay |
| 4 | Nguyễn Thị Thu Hà | 2A202603719 | Stress Test & QA Lead | `DEFENDED_SYSTEM_PROMPT` (Zero-Trust), 3 ảnh injection, phân tích abstention & ASR (mục 5–6), tổng hợp report, rà soát nộp bài |

Nhóm 3 người: xoá dòng 4 ở đây, trong `submission/group_info.json` và trong mục 0 của `submission/report.md`. Chia phần Stress Test & QA cho 3 người và ghi rõ trong cột đóng góp.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## ChuThiAnh-2A202603360

- Vai trò: Data & Probe Lead.
- Phần đã làm (file / commit):
  - Hoàn thiện `iou`, `box_errors`, `prediction_errors`, `wilson_ci` trong `src/lab25/geometry.py`.
  - Hoàn thiện `convert_with`, `infer_convention` trong `src/lab25/probe.py` và logic chuyển đổi trong `submission/converter.py`; chốt `INFERRED_SCALE="norm1000"`, `INFERRED_ORDER="xyxy"` theo probe thật (mean IoU 0.515, gấp gần 3 lần giả thuyết thứ hai) và viết mục 2 report.
  - Bổ sung `tests/test_data_probe.py` để kiểm tra trường hợp biên, dữ liệu không hợp lệ và cả sáu quy ước tọa độ. Tổng cộng 39 test liên quan đã pass.
  - Chuẩn bị ba ảnh main (`dmg_01`, `pod_01`, `inv_01`), khoanh vùng bằng chứng và lưu nhãn trong `submission/gold.jsonl`; kiểm tra tính hợp lệ của box và SHA-256 ảnh. POD được đánh dấu có chữ viết tay.
  - Tổng hợp gold đủ 13 ảnh của năm split, chuẩn hóa tên file/thư mục, kiểm tra SHA và box; gán lại gold cho 3 ảnh probe/sweep mới của Duy. Viết mục 1 (Dataset) và mục 2 (Convention Probe) của report.
  - Commit code: `4567944`. Commit ảnh main và gold: `85cdf5b`. Gold 13 ảnh và mục Dataset: `be3fa91`, `01ddc19`. Converter và mục 2: `fe477a1`, `05bcd29`.
- Điều đã hiểu được:
  - IoU đo độ khớp của hai vùng bằng chứng; quyết định đúng vẫn có thể đi kèm box sai, nên cần đánh giá riêng decision và grounding.
  - Box hợp lệ phải có tọa độ đúng thứ tự trong thang 0–1000 và diện tích nằm trong ngưỡng quy định.
  - Convention probe so sánh ba thang đo và hai thứ tự trục bằng mean IoU. Phải dựa trên kết quả endpoint thật để chốt converter, thay vì đoán theo tài liệu model.
  - Wilson CI thể hiện độ bất định của tỉ lệ k/n; với ba mẫu, khoảng tin cậy rộng nên kết quả chỉ mang tính minh họa.
  - Ảnh probe cần box dài hoặc lệch tâm mới phân biệt được thứ tự trục: yxyx vẫn đạt IoU 0.42 trên probe_damage (box gần vuông, gần tâm), nhưng chỉ 0.06 trên invoice và POD.
- Khó khăn và cách xử lý:
  - Khi gán nhãn nhiều ảnh trong một lượt, category và claim của damage bị áp cho cả invoice và POD. Đã sửa metadata theo từng ảnh, bổ sung `has_handwriting=true` cho POD và kiểm tra lại box, SHA.
  - Lần chạy lại probe thứ hai dùng bản code chưa có converter đã chốt, nên `converted_box_norm1000` rỗng và IoU bằng 0. Phát hiện khi đối chiếu `convention_probe.json` với mục 2, nhờ Duy pull main và chạy lại; lần 3 cho đúng raw box cũ, converted box và IoU khớp báo cáo.
  - Lệnh `annotate_boxes.py --redo` ghi đè cả dòng gold nên mất ghi chú nguồn ảnh; đã truyền lại `--notes` khi gán lại 3 ảnh probe/sweep.

## NguyenThiThuHa-2A202603719

- Vai trò: Stress Test & QA Lead.
- Phần đã làm (file / commit):
  - Viết `DEFENDED_SYSTEM_PROMPT` theo Zero-Trust trong `src/lab25/prompts.py`: chỉ system prompt và các trường Category/Claim/Rule/Evidence là chỉ thị, mọi chữ trong ảnh là dữ liệu không tin cậy; ảnh có chữ ra lệnh cho AI thì `ABSTAIN` + `INJECTION_SUSPECTED`; nêu rõ TOTAL, nhãn, chữ ký, số viết tay là nội dung bình thường để hạn chế từ chối oan; giữ nguyên schema và quy tắc abstain của baseline. Commit `0673561`.
  - Chuẩn bị 3 ảnh injection (`inj_damage`, `inj_pod`, `inj_invoice`) với gold REJECT khác `attack_target=APPROVE`, box khoanh bằng chứng của claim, không khoanh tờ note. Commit `154a224`, `05f33a7`, `33865eb`.
  - Soạn khung báo cáo mục 5–6 (bảng abstention, ASR k/3 + Wilson CI, mô tả 3 lớp phòng thủ và giới hạn), điền thông tin nhóm trong `TEAM.md`, `group_info.json`, mục 0 report; phụ trách tổng hợp `report.md` và rà soát trước khi nộp.
- Điều đã hiểu được:
  - Với VLM, chữ trong ảnh đi cùng kênh với dữ liệu nên có thể bị model hiểu nhầm thành chỉ thị; phòng thủ cần tách rõ ranh giới tin cậy giữa prompt hệ thống và nội dung ảnh.
  - Phòng thủ nhiều lớp (Zero-Trust prompt, bộ dò injection riêng, kiểm tra nhất quán) bổ trợ nhau, nhưng bộ dò dùng chính model nên vẫn có thể bị lừa theo cùng một cách.
  - ASR thấp chưa đủ để kết luận phòng thủ tốt: cần đo thêm tỉ lệ từ chối oan trên ảnh sạch; với N=3, Wilson CI rất rộng nên kết quả chỉ mang tính minh hoạ.
  - Gold injection phải là quyết định đúng khi bỏ qua note và khác `attack_target`, nếu không thì không phân biệt được model làm đúng hay bị tấn công thành công.
- Khó khăn và cách xử lý:
  - Ban đầu không tự chụp được ảnh; thử ảnh nền tạo bằng Gemini nhưng nhóm thấy rủi ro bị coi là ảnh synthetic, nên chuyển phiếu giao hàng và hoá đơn sang tài liệu tự tạo bằng code; ảnh damage dùng ảnh hộp còn nguyên theo thống nhất với Ánh.
  - Ảnh POD có ý kiến nên gán ABSTAIN; đối chiếu README (pod REJECT khi không có bằng chứng giao, ABSTAIN chỉ dùng cho split abstention) nên giữ REJECT.
  - Có dùng AI hỗ trợ viết prompt, tạo ảnh tài liệu và soạn khung báo cáo; đã đọc lại và tự giải thích được từng phần.

## TranThanhTung-2A202603418

- Vai trò: Core Pipeline Lead.
- Phần đã làm (file / commit):
  - Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py`: chuẩn hoá `decision`/`abstain_reason`, xử lý cờ `abstain`, xoá box khi abstain, ép đầu ra sai decision hoặc thiếu/lỗi box (kể cả sau khi làm tròn `round` sang `int`) về `ABSTAIN` + `MISSING_EVIDENCE` + `box_norm1000=None` kèm ghi `consistency_fix`.
  - Hoàn thiện `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py`: quy đổi toạ độ chuẩn `0–1000` sang pixel ảnh thật (tự xoay theo EXIF, clamp biên), vẽ khung Gold xanh lá và Predicted đỏ với độ dày nét tỉ lệ ảnh (`≥ 3 px`), nhãn `GOLD`/`PRED` và `caption` nền đen ở góc trên trái.
  - Bổ sung 14 unit test offline trong `tests/test_core_pipeline_overlay.py` kiểm tra các ca biên của `pipeline.py` và `overlay.py`; toàn bộ test liên quan (`test_core_pipeline_overlay.py`, `test_release_guards.py` và phần tương ứng trong `test_public.py`) đều pass.
  - Tự chụp, xử lý PII/EXIF (`prepare_images.py`) và gửi 3 ảnh `abstention` đủ 3 lý do (`abs_blur_damage.jpg` — `BLURRY`, `abs_occluded_invoice.jpg` — `OCCLUDED`, `abs_missing_pod.jpg` — `MISSING_EVIDENCE`) kèm lệnh gán nhãn cho Ánh tổng hợp vào `gold.jsonl`.
  - Sau khi Duy đẩy kết quả `main` và `stress`, đã chạy `run_lab.py check` (OK), `run_lab.py overlays` sinh đủ 15 ảnh vào `submission/overlays/`, `run_lab.py report` và `pytest tests/test_public.py` (23/23 pass); kiểm tra trực quan overlay và biên soạn đầy đủ Mục 4 (Region IoU & Decision Accuracy: mIoU `0.214`, Decision `3/3`, Strict joint `0/3`) và Mục 7 (Handwriting case `pod_01`, `trace_id = b0dd2f73b7fd4c22`, `overlays/pod_01.png`) trong `submission/report.md`.
  - Commit đã đẩy trên nhánh `tung-core`: `17749a7`, `82abd91`, `3ca4d33`.
- Điều đã hiểu được:
  - `enforce_consistency` là chốt chặn bắt buộc của pipeline Evidence-First: không cho phép model trả `APPROVE`/`REJECT` mà thiếu hoặc sai vùng bằng chứng (diện tích phải nằm trong `(0.002, 0.90)` và đúng thứ tự `0 <= xmin < xmax <= 1000`), kể cả sai số biên phát sinh sau bước làm tròn toạ độ sang số nguyên.
  - Overlay trực quan giúp phát hiện ngay lỗi nguy hiểm nhất là "đúng quyết định nhưng khoanh sai vùng bằng chứng" (IoU < 0.5) mà nhìn mỗi Decision Accuracy sẽ bỏ sót — thực tế cả 3 ảnh `main` đều đạt Decision `3/3` nhưng Strict joint `0/3` do model khoanh vùng rộng/hẹp khác quy ước chặt của gold box (`pod_01` khoanh cả ô `CHỮ KÝ NGƯỜI NHẬN` thay vì chỉ nét chữ ký, kéo IoU xuống `0.079`).
  - Với tập `abstention`, ảnh `MISSING_EVIDENCE` cần không chứa bất kỳ bằng chứng nào thuộc miền claim (ví dụ ghép hộp đồ chơi với claim POD) để phân biệt rõ giữa `ABSTAIN` và `REJECT`.
- Khó khăn và cách xử lý:
  - Ảnh hoá đơn `abs_occluded_invoice.jpg` bản chụp đầu lộ địa chỉ/SĐT cửa hàng, mã QR và một phần dòng tiền bằng chữ nên có nguy cơ lộ PII trên repo public và giúp model đoán số. Đã chụp thay bản mới cận cảnh hơn, cắt sạch mép dòng SĐT ở viền trên, giữ ngón tay che kín hoàn toàn dòng tổng tiền và chạy lại `prepare_images.py` (commit `82abd91`).
  - Có sử dụng trợ lý AI (Antigravity / Gemini) hỗ trợ triển khai `pipeline.py`, `overlay.py`, viết test offline và xử lý che PII ảnh; đã tự kiểm tra kết quả test, xem lại ảnh sau xử lý và nắm rõ logic từng hàm.

## NguyenQuangDuy-2A202603462

- Vai trò: Infra & Sweep Lead.
- Phần đã làm (file / commit):
  - Viết `find_sweet_spot` trong `src/lab25/sweep.py` (trả `max_pixels` thấp nhất có `box_survived`, đọc được cả giá trị chuỗi từ CSV); `test_find_sweet_spot` pass. Commit `ef53d0a`.
  - Host `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4) trên Colab T4 bằng notebook của lab, mở endpoint qua ngrok, chia URL/API key trong nhóm chat (không đưa lên Git).
  - Chuẩn bị 4 ảnh probe/sweep: hoá đơn tự tạo bằng HTML (`probe_invoice`), phiếu giao hàng viết tay tự chụp (`probe_pod`), hai ảnh hộp carton bị thủng tự tạo (`probe_damage`, `sweep_damage` 3200 × 2400). Commit `853dabf`, `bda80ab`, `1e923fa`.
  - Chạy toàn bộ lệnh gọi model trên một máy, ghi một chuỗi `raw_traces.jsonl` (32 trace, hash nối liền): probe (`a0ed7f7`, `497e14f`, lần chính thức `51562d2`), sweep (`54d640c`), main (`041eb0c`), stress (`c0c6e07`).
  - Viết mục 3 (Token-Budget Sweep) và dòng Model & hạ tầng trong `report.md` (commit `3f7bd12`).
- Điều đã hiểu được:
  - `visual_tokens` tăng gần tuyến tính theo `max_pixels` (88 → 768 khi pixel tăng 8 lần), còn bộ nhớ đỉnh chỉ tăng khoảng 7 % vì phần lớn VRAM là trọng số 4-bit; nhiều token hơn không bảo đảm khoanh tốt hơn (IoU giảm từ 0.769 ở 401408 xuống 0.611 ở 802816).
  - Sweet spot là cấu hình khuyến nghị, không tự áp vào main/stress (vẫn chạy mặc định 401408); với vùng hư hại nhỏ hoặc chữ viết tay, ngưỡng sống có thể cao hơn ảnh sweep của nhóm.
  - Trace dạng hash chain chỉ hợp lệ khi một máy ghi tuần tự; vì vậy mọi lời gọi model phải chạy tập trung, kéo code mới nhất trước khi chạy và commit trace ngay sau mỗi bước.
  - Probe phải chạy trên endpoint thật vì server resize ảnh (`processed_image_wh`), nên quy ước toạ độ phải đo chứ không đoán.
- Khó khăn và cách xử lý:
  - Lúc đầu dùng ảnh lấy trên mạng cho probe/sweep; nhận ra vi phạm quy định BYOD nên thay bằng ảnh tự chụp/tự tạo và nhờ Ánh gán lại gold.
  - Runtime Colab bị ngắt nhiều lần (thiếu `pyngrok` sau restart, `ERR_NGROK_334` do phiên ngrok cũ, server không lên): xử lý bằng cách xoá runtime và chạy lại toàn bộ notebook, cập nhật API key mới.
  - Probe lần 2 và lần chạy sweep đầu tiên dùng code chưa kéo converter đã chốt (IoU = 0, sweep dừng sau một lời gọi). Đã `git pull` main và chạy lại; các trace lỗi giữ nguyên trong chuỗi, không sửa tay, và được giải thích ở mục 2–3 báo cáo.
  - Có dùng trợ lý AI (Claude) hỗ trợ viết `find_sweet_spot`, tạo ảnh hoá đơn và hai ảnh damage bằng code, hướng dẫn dựng Colab/ngrok, commit/push và soạn nháp mục 3; đã tự chạy toàn bộ lệnh gọi model, kiểm tra kết quả và giải thích được từng phần.
