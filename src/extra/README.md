# Thí nghiệm bổ sung cho Chương 3

## Cài đặt
Chép cả thư mục này vào `face_privacy_thesis/src/extra/` (cạnh các tệp `src/run_*.py`). Chỉ cần NumPy
(Matplotlib tùy chọn, để vẽ hình). Các script đọc `embeddings/curated/{normalized_embeddings,labels,splits}.npy`
và ghi kết quả vào `results/tables/` và `results/figures/`.

## Chạy (từ thư mục gốc dự án, trong .venv)
    python src/extra/ext1_cross_version_attack.py      # ~1-2 phút
    python src/extra/ext3_template_only_wrongkey.py    # vài giây
    python src/extra/ext4_verification_ci.py           # ~1-2 phút
    python src/extra/ext2_multiversion_arm.py          # ~8-10 phút (5 seed x 5 phiên bản)

**Lần đầu chạy**, xem hai dòng đầu của log:
`[data] splits.npy: {...}` và `Enrollment=..., Probe=...`. Giá trị đúng phải xấp xỉ 785 / 786.
Nếu script in CẢNH BÁO hoặc số bị ngược, chạy lại với `--enroll-value <giá trị ứng với Enrollment>`.

## Mỗi script trả lời câu hỏi gì
| Script | Câu hỏi | Tệp kết quả chính |
|---|---|---|
| ext1 | Embedding khôi phục từ rò rỉ v1 có qua được hệ thống v2 (đã đổi khóa) không? | `ext1_cross_version_attack_summary.csv`, `ext1_cross_version_attack.png` |
| ext2 | Ghép khóa của m phiên bản thì khôi phục tốt hơn bao nhiêu? (m=1 là tấn công mục 3.3.3) | `ext2_multiversion_arm_summary.csv`, `ext2_multiversion_arm.png` |
| ext3 | Chỉ lộ mẫu, thử nhiều khóa ngẫu nhiên: hạng và Rank-1? | `ext3_template_only_wrongkey_summary.csv` |
| ext4 | Holdout tách theo danh tính, CI bootstrap, khóa chung và khóa riêng | `ext4_verification_ci_summary.csv` |

## Bằng chứng cần gửi lại
1. Toàn bộ log terminal của từng script (copy cả đoạn "Tổng hợp").
2. Các tệp `*_summary.csv` (và tệp CSV chi tiết nếu tiện) và các hình PNG trong `results/figures/ext*`.
3. Ảnh chụp các hàm sau (mỗi hàm vừa một màn hình, dùng cho hình chèn trong báo cáo):
   - `common.py`: `_ridge_solve` + `rp_reconstruct` + `bio_reconstruct`, và `evaluate_system`
   - `ext1_cross_version_attack.py`: `run_seed`
   - `ext2_multiversion_arm.py`: `run_seed`
   - `ext3_template_only_wrongkey.py`: `ranks_from_similarity`
   - `ext4_verification_ci.py`: `bootstrap_ci`
4. Phiên bản thư viện (`pip list | grep -i -E "numpy|matplotlib"`) và kiểu máy/CPU chính xác.

## Ghi chú phương pháp
- **Ngưỡng:** phân vị 99,9% của phân bố điểm impostor gộp chung (FMR mục tiêu 0,1%), chấp nhận khi điểm > ngưỡng.
  Ở ext1, `ASR_control` (dùng vector tấn công của người khác) phải xấp xỉ 0,001. Nếu cao hơn hẳn, báo lại.
- **ext1:** biến thể `same_images` giống mục 3.3.4 d); biến thể `new_images` tạo v2 từ ảnh khác (thực tế hơn).
- **ext2, chính quy hóa ridge (λ = 0,1):** giả nghịch đảo thuần sập tại m·128 = 512 (hệ vuông, kém điều kiện), nên
  cosine tụt giả tạo ở m=4. Ridge nhỏ tránh artifact này. λ chọn trước, không dò theo đáp án; ở m=1 kết quả gần như
  trùng giả nghịch đảo (`--ridge 0` để kiểm tra).
- **Khóa:** script tự sinh khóa bằng `default_rng([seed, danh_tính, phiên_bản, loại])`, KHÔNG dùng khóa thật trong
  `config/keys`. Vì vậy các con số sẽ lệch nhẹ so với bảng cũ ở mục 3.3 (cùng phân phối, khác thể hiện ngẫu nhiên).
  Khi viết lại chương, nên dùng số mới của ext4 cho phần hiệu năng để các bảng nhất quán.
- Biểu quyết đa số BioHashing: >50% phiếu thì bit = 1 (với 5 ảnh là ≥3 phiếu; số ảnh chẵn thì hòa -> 0).
