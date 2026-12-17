# ĐỒ ÁN TỐT NGHIỆP
# NGHIÊN CỨU CÁC PHƯƠNG PHÁP BIẾN ĐỔI KHÔNG KHẢ NGHỊ NHẰM ĐẢM BẢO TÍNH RIÊNG TƯ CHO HỆ THỐNG XÁC THỰC KHUÔN MẶT

## 1. Giới thiệu

Dự án triển khai và đánh giá các phương pháp bảo vệ mẫu sinh trắc học khuôn mặt dựa trên Face Embedding.

Hai phương pháp được nghiên cứu:

- **Random Projection (RP):** Chiếu vector đặc trưng 512 chiều xuống không gian có số chiều thấp hơn bằng ma trận biến đổi.
- **BioHashing:** Biến đổi vector đặc trưng thành chuỗi bit nhị phân thông qua phép chiếu và lượng tử hóa.

Phương pháp đối chứng:

- **Baseline:** Sử dụng trực tiếp Face Embedding 512 chiều, không áp dụng phép biến đổi bảo vệ.

Mô hình trích xuất đặc trưng sử dụng InsightFace với bộ mô hình `buffalo_l`.

Dự án được tổ chức thành bốn kịch bản thực nghiệm:

1. Đánh giá hiệu năng xác thực khuôn mặt.
2. Đánh giá rủi ro khi mẫu sinh trắc học bị rò rỉ.
3. Đánh giá khả năng thu hồi, cấp lại và chống liên kết mẫu.
4. Xây dựng và kiểm thử ứng dụng xác thực khuôn mặt.

---

## 2. Cấu trúc thư mục dự án

```text
face_privacy_thesis/
│
├── app/                       # Ứng dụng xác thực khuôn mặt
│   ├── app.py                 # Giao diện Streamlit
│   ├── face_engine.py         # Trích xuất đặc trưng khuôn mặt
│   ├── biometric_core.py      # Xử lý sinh trắc học và xác thực
│   ├── attack_demo.py         # Minh họa tấn công
│   ├── reconstruction_demo.py # Minh họa khôi phục đặc trưng
│   └── renewal_ui.py          # Giao diện thu hồi và cấp lại mẫu
│
├── src/                       # Các chương trình thực nghiệm
│   ├── extract_embeddings.py  # Trích xuất Face Embedding
│   ├── check_identity_consistency.py
│   ├── run_baseline.py
│   ├── run_random_projection.py
│   ├── run_biohashing.py
│   ├── evaluate_verification_metrics_128.py
│   ├── attack_baseline_leak.py
│   ├── plot_verification_results.py
│   ├── plot_leakage_results.py
│   ├── plot_renewal_results.py
│   │
│   └── extra/                 # Các thực nghiệm mở rộng
│       ├── common.py
│       ├── ext1_cross_version_attack.py
│       ├── ext2_multiversion_arm.py
│       ├── ext3_template_only_wrongkey.py
│       └── ext4_verification_ci.py
│
├── tests/                     # Kiểm thử thuật toán
│
├── data/                      # Dữ liệu ảnh LFW
│   ├── raw/                   # Ảnh gốc
│   ├── processed/             # Manifest và dữ liệu kiểm tra ảnh
│   └── attack_candidates/     # Ảnh ứng viên phục vụ kịch bản tấn công
│
├── embeddings/                # Face Embedding
│   ├── curated/               # Bộ dữ liệu thực nghiệm chính
│   └── ...
│
├── config/                    # Cấu hình và khóa biến đổi
│   └── keys/
│
├── attack_data/               # Dữ liệu phục vụ mô phỏng tấn công
│   ├── leak_v1/
│   ├── leak_key_v1/
│   ├── scenarios/
│   └── candidate_embeddings/
│
├── storage/                   # Mẫu sinh trắc học đã đăng ký
│   ├── accounts/
│   ├── baseline/
│   ├── random_projection/
│   └── biohashing/
│
├── experiment2_backups/       # Bản sao dữ liệu thực nghiệm
│
├── results/                   # Kết quả thực nghiệm
│   ├── tables/                # Bảng CSV và dữ liệu NPZ
│   └── figures/               # Biểu đồ
│       └── thesis/            # Biểu đồ sử dụng trong luận văn
│
├── trash/                     # Các file và phiên bản cũ
│
├── .streamlit/                # Cấu hình Streamlit
├── requirements_demo.txt      # Danh sách thư viện
└── README.md                  # Tài liệu hướng dẫn
```

Lưu ý: Các tên thư mục và file trên là tên hiện tại của dự án. Không tự ý đổi tên hoặc di chuyển vì nhiều chương trình đang sử dụng đường dẫn tương đối.

---

## 3. Chuẩn bị môi trường thực nghiệm

### 3.1. Yêu cầu môi trường

- Hệ điều hành: macOS.
- Python: sử dụng môi trường ảo `.venv`.
- NumPy.
- OpenCV.
- InsightFace.
- ONNX Runtime.
- Scikit-learn.
- Matplotlib.
- Streamlit.

### 3.2. Kích hoạt môi trường ảo

Mở Terminal:

```bash
cd ~/face_privacy_thesis

source .venv/bin/activate
```

Kiểm tra phiên bản Python:

```bash
python --version
```

### 3.3. Cài đặt thư viện

```bash
pip install -r requirements_demo.txt
```

Kiểm tra các thư viện quan trọng:

```bash
python -c "import numpy, cv2, insightface, sklearn, matplotlib, streamlit; print('Environment OK')"
```

Nếu thiếu thư viện phục vụ thực nghiệm, cài đặt bổ sung theo lỗi import thực tế.

**Lưu ý:** Không sử dụng Python hệ thống nếu môi trường `.venv` đã được cấu hình đầy đủ. Các chương trình thực nghiệm cần chạy trong cùng môi trường để tránh sai khác phiên bản thư viện.

---

# PHẦN I. CHUẨN BỊ DỮ LIỆU

## 4. Chuẩn bị bộ dữ liệu LFW

### 4.1. Nguồn dữ liệu

Dự án sử dụng bộ dữ liệu công khai Labeled Faces in the Wild (LFW).

Bộ dữ liệu gốc gồm:

- 13.233 ảnh khuôn mặt.
- 5.749 danh tính.

Thư mục dữ liệu:

```text
data/
├── raw/
│   └── lfw/
│       └── lfw_home/
│           └── lfw_funneled/
│
├── processed/
│   ├── lfw_face_audit.csv
│   └── lfw_manifest.csv
│
└── attack_candidates/
```

Nếu xây dựng lại từ đầu, cần đặt dữ liệu LFW vào đúng cấu trúc thư mục mà chương trình đang sử dụng.

### 4.2. Lựa chọn danh tính

Từ dữ liệu LFW, lựa chọn 158 danh tính đáp ứng điều kiện có ít nhất 10 ảnh.

Với mỗi danh tính, lựa chọn 10 ảnh và phân chia thành:

- Enrollment: ảnh đăng ký.
- Probe: ảnh truy vấn.

Mục đích:

- Enrollment được sử dụng để xây dựng mẫu tham chiếu.
- Probe được sử dụng để đánh giá khả năng xác thực và thực hiện các thử nghiệm tấn công.

### 4.3. Kiểm tra chất lượng ảnh

Trước khi trích xuất embedding, thực hiện kiểm tra ảnh:

- Ảnh có đọc được hay không.
- Có phát hiện được khuôn mặt hay không.
- Có bao nhiêu khuôn mặt trong ảnh.
- Có đáp ứng yêu cầu lựa chọn danh tính hay không.

Các thông tin kiểm tra được lưu trong:

```text
data/processed/lfw_face_audit.csv
data/processed/lfw_manifest.csv
```

Các ảnh không phù hợp được loại khỏi tập dữ liệu thực nghiệm.

---

## 5. Trích xuất Face Embedding

### 5.1. Chương trình thực hiện

```text
src/extract_embeddings.py
```

Chương trình sử dụng:

- InsightFace.
- Mô hình `buffalo_l`.
- CPUExecutionProvider.
- Face Detection và Face Recognition.

Đối với ảnh có nhiều khuôn mặt, chương trình lựa chọn khuôn mặt gần tâm ảnh nhất.

Mỗi khuôn mặt được chuyển thành vector đặc trưng 512 chiều.

### 5.2. Thực hiện trích xuất

```bash
python src/extract_embeddings.py
```

Kết quả được lưu trong:

```text
embeddings/
├── embeddings.npy
├── normalized_embeddings.npy
├── labels.npy
├── splits.npy
├── image_paths.npy
├── metadata.csv
└── failed_images.csv
```

Ý nghĩa:

| File | Nội dung |
|---|---|
| embeddings.npy | Vector đặc trưng ban đầu |
| normalized_embeddings.npy | Vector đã chuẩn hóa L2 |
| labels.npy | Nhãn danh tính |
| splits.npy | Nhãn Enrollment hoặc Probe |
| image_paths.npy | Đường dẫn ảnh tương ứng |
| metadata.csv | Thông tin chi tiết quá trình trích xuất |
| failed_images.csv | Danh sách ảnh trích xuất thất bại |

### 5.3. Kiểm tra tính nhất quán

```bash
python src/check_identity_consistency.py
```

Chương trình kiểm tra sự nhất quán giữa embedding, nhãn danh tính và metadata.

Kết quả:

```text
results/tables/identity_consistency_audit.csv
```

### 5.4. Bộ dữ liệu curated

Bộ dữ liệu chính được sử dụng trong các kịch bản thực nghiệm nằm tại:

```text
embeddings/curated/
```

Bao gồm:

```text
normalized_embeddings.npy
embeddings.npy
labels.npy
splits.npy
image_paths.npy
metadata.csv
```

Thông số bộ dữ liệu hiện tại:

| Thuộc tính | Giá trị |
|---|---:|
| Số danh tính | 158 |
| Số ảnh Enrollment | 785 |
| Số ảnh Probe | 786 |
| Tổng số ảnh | 1.571 |
| Số chiều embedding | 512 |

Bộ dữ liệu curated là đầu vào chính của các chương trình thực nghiệm.

Lưu ý: `extract_embeddings.py` ghi kết quả vào `embeddings/`, không tự động tạo lại bộ `embeddings/curated/`. Khi tái tạo toàn bộ dữ liệu, cần thực hiện lại bước chọn lọc curated theo đúng danh sách ảnh đã được kiểm duyệt. Không ghi đè bộ curated đang sử dụng nếu chưa kiểm tra.

---

# PHẦN II. TRIỂN KHAI CÁC PHƯƠNG PHÁP

## 6. Baseline

File:

```text
src/run_baseline.py
```

Baseline sử dụng trực tiếp Face Embedding 512 chiều đã chuẩn hóa L2.

Quy trình:

1. Đọc embedding và nhãn danh tính.
2. Tách Enrollment và Probe.
3. Tính vector trung bình của các ảnh Enrollment theo từng danh tính.
4. Chuẩn hóa vector mẫu tham chiếu.
5. Tính Cosine Similarity giữa Probe và toàn bộ mẫu tham chiếu.
6. Tạo các cặp Genuine và Impostor.
7. Tính ROC, AUC và EER.

Chạy:

```bash
python src/run_baseline.py
```

Kết quả:

```text
results/tables/
├── baseline_scores.npz
└── baseline_summary.csv

results/figures/
└── baseline_roc.png
```

Baseline được sử dụng làm phương pháp đối chứng cho Random Projection và BioHashing.

## 7. Random Projection

File:

```text
src/run_random_projection.py
```

Random Projection sử dụng ma trận chiếu Gaussian để giảm số chiều embedding.

Các kích thước đầu ra được khảo sát:

- 64 chiều.
- 128 chiều.
- 256 chiều.

Các seed sử dụng:

```text
42, 43, 44, 45, 46
```

Quy trình:

1. Đọc embedding đã chuẩn hóa.
2. Khởi tạo ma trận chiếu Gaussian.
3. Chiếu embedding 512 chiều xuống không gian mới.
4. Chuẩn hóa vector sau biến đổi.
5. Xây dựng mẫu tham chiếu từ Enrollment.
6. Đối sánh với Probe bằng Cosine Similarity.
7. Tính AUC và EER.
8. Tổng hợp kết quả qua năm seed.

Chạy:

```bash
python src/run_random_projection.py
```

Kết quả:

```text
results/tables/
├── rp_results.csv
└── rp_summary.csv

results/figures/
└── rp_eer_comparison.png
```

## 8. BioHashing

File:

```text
src/run_biohashing.py
```

BioHashing biến đổi embedding thành chuỗi bit nhị phân.

Các kích thước đầu ra được khảo sát:

- 64 bit.
- 128 bit.
- 256 bit.

Các seed sử dụng:

```text
42, 43, 44, 45, 46
```

Quy trình:

1. Đọc embedding đã chuẩn hóa.
2. Sinh ma trận biến đổi.
3. Thực hiện phép chiếu.
4. Lượng tử hóa kết quả thành chuỗi bit.
5. Xây dựng mẫu tham chiếu.
6. Đối sánh bằng Hamming Distance.
7. Tính AUC và EER.
8. Tổng hợp kết quả qua năm seed.

Chạy:

```bash
python src/run_biohashing.py
```

Kết quả:

```text
results/tables/
├── biohash_results.csv
└── biohash_summary.csv

results/figures/
└── biohash_eer_comparison.png
```

---

# PHẦN III. CÁC KỊCH BẢN THỰC NGHIỆM

# 9. Kịch bản 1 – Đánh giá hiệu năng xác thực khuôn mặt

### 9.1. Mục tiêu

Đánh giá ảnh hưởng của các phép biến đổi không khả nghịch đến hiệu năng xác thực khuôn mặt.

Ba phương pháp được so sánh:

- Baseline.
- Random Projection.
- BioHashing.

Các chỉ số:

- FMR: False Match Rate.
- FNMR: False Non-Match Rate.
- EER: Equal Error Rate.
- ROC.
- AUC.

### 9.2. Thực hiện

Bước 1 – Chạy Baseline:

```bash
python src/run_baseline.py
```

Bước 2 – Chạy Random Projection:

```bash
python src/run_random_projection.py
```

Bước 3 – Chạy BioHashing:

```bash
python src/run_biohashing.py
```

Bước 4 – Đánh giá hiệu năng tại kích thước 128:

```bash
python src/evaluate_verification_metrics_128.py
```

Chương trình sử dụng bộ dữ liệu curated, thực hiện đánh giá theo giao thức Hold-out và lưu kết quả:

```text
results/tables/
├── verification_metrics_128_holdout.csv
└── verification_metrics_128_holdout_summary.csv
```

### 9.3. Đánh giá cơ chế sử dụng khóa

Chương trình:

```text
src/extra/ext4_verification_ci.py
```

Mục tiêu:

So sánh hai cơ chế:

- Shared key: sử dụng chung khóa biến đổi.
- Per-identity key: sử dụng khóa riêng cho từng danh tính.

Cấu hình:

- Kích thước đầu ra: 128.
- Chia danh tính thành hai nhóm 79 và 79.
- FMR mục tiêu: 0,1%.
- Lặp lại với năm seed.
- Bootstrap 1.000 lần để ước lượng khoảng tin cậy.

Chạy:

```bash
python src/extra/ext4_verification_ci.py \
  --seeds 42 43 44 45 46 \
  --n-boot 1000 \
  --enroll-value enrollment
```

Kết quả:

```text
results/tables/
├── ext4_verification_ci.csv
└── ext4_verification_ci_summary.csv
```

### 9.4. Vẽ biểu đồ phục vụ luận văn

```bash
python src/plot_verification_results.py
```

Các biểu đồ được lưu trong:

```text
results/figures/thesis/
```

Bao gồm:

- verification_score_distribution.png
- verification_fmr_fnmr.png
- verification_roc.png
- verification_eer_dimension.png
- verification_key_modes.png

---

# 10. Kịch bản 2 – Đánh giá rủi ro khi mẫu sinh trắc học bị rò rỉ

### 10.1. Mục tiêu

Đánh giá khả năng nhận diện danh tính và khôi phục gần đúng embedding ban đầu khi mẫu sinh trắc học bị rò rỉ.

Hai điều kiện được xem xét:

- TM-1: Rò rỉ đồng thời mẫu sinh trắc học và khóa biến đổi.
- TM-2: Rò rỉ mẫu sinh trắc học nhưng không biết khóa biến đổi.

Hai nội dung đánh giá:

1. Khả năng nhận diện danh tính.
2. Khả năng khôi phục đặc trưng.

### 10.2. Đánh giá rò rỉ Baseline

Chương trình:

```text
src/attack_baseline_leak.py
```

Chạy:

```bash
python src/attack_baseline_leak.py
```

Chương trình mô phỏng trường hợp embedding gốc bị lộ và đối sánh với tập ứng viên danh tính.

Kết quả:

```text
results/tables/
├── baseline_leakage_attack.csv
└── baseline_leakage_summary.csv

results/figures/
└── baseline_leakage_cmc.png
```

### 10.3. Đánh giá mẫu bị lộ nhưng không biết khóa

Chương trình:

```text
src/extra/ext3_template_only_wrongkey.py
```

Mục tiêu:

Đánh giá khả năng nhận diện khi đối phương có mẫu sinh trắc học nhưng không có khóa biến đổi tương ứng.

Cấu hình thực nghiệm:

- 158 danh tính.
- 20 khóa ngẫu nhiên cho mỗi danh tính.
- Năm seed: 42, 43, 44, 45, 46.

Chạy:

```bash
python src/extra/ext3_template_only_wrongkey.py \
  --seeds 42 43 44 45 46 \
  --wrong-keys 20 \
  --enroll-value enrollment
```

Kết quả:

```text
results/tables/
├── ext3_template_only_wrongkey.csv
└── ext3_template_only_wrongkey_summary.csv
```

### 10.4. Vẽ biểu đồ

```bash
python src/plot_leakage_results.py
```

Biểu đồ:

```text
results/figures/thesis/
├── leakage_identification.png
└── leakage_reconstruction.png
```

Lưu ý: `plot_leakage_results.py` sử dụng thêm dữ liệu `lfw_reconstruction_158.csv`. Đây là dữ liệu kết quả khôi phục đã được tạo trong quá trình thực nghiệm trước đó.

---

# 11. Kịch bản 3 – Đánh giá khả năng thu hồi, cấp lại và chống liên kết mẫu

### 11.1. Mục tiêu

Đánh giá khả năng thay thế mẫu sinh trắc học sau khi xảy ra sự cố rò rỉ.

Đồng thời khảo sát:

- Khả năng chống liên kết giữa các phiên bản mẫu.
- Khả năng khai thác khi nhiều phiên bản mẫu cùng bị rò rỉ.
- Khả năng sử dụng thông tin từ phiên bản cũ để tấn công phiên bản mới.

### 11.2. Đánh giá khả năng chống liên kết giữa hai phiên bản

Dữ liệu:

```text
results/tables/
├── lfw_unlinkability_158.csv
└── lfw_unlinkability_stability_5seeds.csv
```

Hai điều kiện được đánh giá:

- Chỉ rò rỉ mẫu.
- Rò rỉ đồng thời mẫu và khóa.

Các chỉ số:

- AUC.
- Rank-1.

Lưu ý: Hai file trên là kết quả thực nghiệm đã có trong dự án. Không có chương trình tạo lại chúng trong danh sách script hiện tại đã kiểm tra, vì vậy cần giữ lại khi tái tạo biểu đồ.

### 11.3. Đánh giá tấn công chéo giữa các phiên bản

Chương trình:

```text
src/extra/ext1_cross_version_attack.py
```

Mục tiêu:

Giả định mẫu và khóa phiên bản v1 bị rò rỉ. Sử dụng thông tin từ phiên bản v1 để thực hiện truy vấn đối với phiên bản v2.

Hai trường hợp:

- same_images: sử dụng lại tập ảnh đăng ký ban đầu.
- new_images: sử dụng tập ảnh mới của cùng danh tính.

Chạy:

```bash
python src/extra/ext1_cross_version_attack.py \
  --seeds 42 43 44 45 46 \
  --enroll-value enrollment
```

Kết quả:

```text
results/tables/
├── ext1_cross_version_attack.csv
└── ext1_cross_version_attack_summary.csv

results/figures/
└── ext1_cross_version_attack.png
```

### 11.4. Đánh giá tấn công khi nhiều phiên bản cùng bị rò rỉ

Chương trình:

```text
src/extra/ext2_multiversion_arm.py
```

Mục tiêu:

Đánh giá khả năng kết hợp thông tin từ nhiều phiên bản mẫu đã bị rò rỉ để cải thiện khả năng khôi phục đặc trưng.

Cấu hình:

- Năm seed: 42, 43, 44, 45, 46.
- Số phiên bản tối đa: 5.
- Ridge regularization: 0,1.
- Kích thước đầu ra: 128.

Chạy:

```bash
python src/extra/ext2_multiversion_arm.py \
  --seeds 42 43 44 45 46 \
  --max-versions 5 \
  --ridge 0.1 \
  --enroll-value enrollment
```

Kết quả:

```text
results/tables/
├── ext2_multiversion_arm.csv
└── ext2_multiversion_arm_summary.csv

results/figures/
└── ext2_multiversion_arm.png
```

### 11.5. Vẽ biểu đồ kịch bản 3

```bash
python src/plot_renewal_results.py
```

Biểu đồ:

```text
results/figures/thesis/
├── renewal_unlinkability.png
├── renewal_cross_version.png
└── renewal_multiversion.png
```

---

# 12. Kịch bản 4 – Xây dựng và kiểm thử ứng dụng xác thực khuôn mặt

### 12.1. Mục tiêu

Xây dựng ứng dụng minh chứng khả năng triển khai Random Projection và BioHashing trong hệ thống xác thực khuôn mặt.

Ứng dụng sử dụng:

- Python.
- Streamlit.
- InsightFace.
- NumPy.

Ba phương pháp được tích hợp:

- Baseline.
- Random Projection.
- BioHashing.

Kích thước đầu ra của RP và BioHashing: 128.

### 12.2. Các thành phần chính

| File | Chức năng |
|---|---|
| app.py | Giao diện chính |
| face_engine.py | Phát hiện và trích xuất đặc trưng khuôn mặt |
| biometric_core.py | Xử lý đăng ký, xác thực và quản lý mẫu |
| attack_demo.py | Minh họa rủi ro khi mẫu bị rò rỉ |
| reconstruction_demo.py | Minh họa khôi phục đặc trưng |
| renewal_ui.py | Giao diện thu hồi và cấp lại mẫu |

### 12.3. Khởi chạy ứng dụng

Kích hoạt môi trường:

```bash
cd ~/face_privacy_thesis
source .venv/bin/activate
```

Chạy:

```bash
streamlit run app/app.py
```

Mở địa chỉ localhost do Streamlit hiển thị trong Terminal.

### 12.4. Quy trình kiểm thử

Thực hiện lần lượt:

**Kiểm thử 1 – Đăng ký**

- Đăng ký tài khoản mới.
- Thu nhận ảnh khuôn mặt.
- Trích xuất embedding.
- Tạo mẫu Baseline, RP và BioHashing.
- Kiểm tra dữ liệu được lưu vào storage và khóa được lưu riêng trong config/keys.

**Kiểm thử 2 – Xác thực**

- Sử dụng ảnh khuôn mặt của người đã đăng ký.
- Thực hiện xác thực bằng từng phương pháp.
- Kiểm tra điểm tương đồng, ngưỡng và kết quả chấp nhận hoặc từ chối.

**Kiểm thử 3 – Quản lý mẫu**

- Kiểm tra thông tin tài khoản.
- Kiểm tra phiên bản mẫu.
- Kiểm tra đường dẫn lưu trữ và khóa tương ứng.

**Kiểm thử 4 – Thu hồi và cấp lại**

- Thực hiện thu hồi mẫu phiên bản cũ.
- Tạo khóa biến đổi mới.
- Thu nhận lại ảnh khuôn mặt.
- Sinh mẫu phiên bản mới.
- Xác thực bằng mẫu mới.
- Kiểm tra trạng thái phiên bản cũ và mới.

**Kiểm thử 5 – Minh họa tấn công**

- Thực hiện minh họa khi mẫu bị rò rỉ.
- Kiểm tra trường hợp có khóa và không có khóa.
- Quan sát khả năng nhận diện và khôi phục đặc trưng.

Dữ liệu ứng dụng được lưu tại:

```text
storage/
├── accounts/
├── baseline/
├── random_projection/
└── biohashing/

config/
└── keys/
    ├── random_projection/
    └── biohashing/
```

Lưu ý: Không sử dụng dữ liệu tài khoản thật hoặc khóa bí mật thật trong quá trình trình diễn công khai.

---

# PHẦN IV. TỔNG HỢP VÀ TÁI TẠO KẾT QUẢ

## 13. Vẽ lại toàn bộ biểu đồ phục vụ luận văn

Sau khi các file kết quả đầu vào đã tồn tại, chạy:

```bash
python src/plot_verification_results.py

python src/plot_leakage_results.py

python src/plot_renewal_results.py
```

Các biểu đồ được lưu tại:

```text
results/figures/thesis/
```

Không chạy các script vẽ biểu đồ trước khi đã có đầy đủ CSV đầu vào tương ứng.

Các script vẽ biểu đồ có bước kiểm tra tính nhất quán giữa dữ liệu CSV và các kết quả đã lưu.

## 14. Tổng hợp các file kết quả

### 14.1. Kết quả kịch bản 1

```text
results/tables/
├── baseline_summary.csv
├── rp_results.csv
├── rp_summary.csv
├── biohash_results.csv
├── biohash_summary.csv
├── verification_metrics_128_holdout.csv
├── verification_metrics_128_holdout_summary.csv
├── ext4_verification_ci.csv
└── ext4_verification_ci_summary.csv
```

### 14.2. Kết quả kịch bản 2

```text
results/tables/
├── baseline_leakage_attack.csv
├── baseline_leakage_summary.csv
├── ext3_template_only_wrongkey.csv
├── ext3_template_only_wrongkey_summary.csv
└── lfw_reconstruction_158.csv
```

### 14.3. Kết quả kịch bản 3

```text
results/tables/
├── lfw_unlinkability_158.csv
├── lfw_unlinkability_stability_5seeds.csv
├── ext1_cross_version_attack.csv
├── ext1_cross_version_attack_summary.csv
├── ext2_multiversion_arm.csv
└── ext2_multiversion_arm_summary.csv
```

### 14.4. Kết quả kịch bản 4

Kịch bản 4 chủ yếu được kiểm thử trực tiếp trên ứng dụng Streamlit. Dữ liệu tài khoản, template và khóa được lưu trong `storage/` và `config/keys/`.

---

## 15. Thứ tự chạy toàn bộ thực nghiệm

Đây là thứ tự khuyến nghị khi cần tái tạo các kết quả từ dữ liệu đầu vào:

| Thứ tự | Nội dung | Chương trình |
|---:|---|---|
| 1 | Chuẩn bị và kiểm tra dữ liệu ảnh | `data/processed/` |
| 2 | Trích xuất embedding | `extract_embeddings.py` |
| 3 | Kiểm tra tính nhất quán | `check_identity_consistency.py` |
| 4 | Chạy Baseline | `run_baseline.py` |
| 5 | Chạy Random Projection | `run_random_projection.py` |
| 6 | Chạy BioHashing | `run_biohashing.py` |
| 7 | Đánh giá Hold-out 128 chiều | `evaluate_verification_metrics_128.py` |
| 8 | Đánh giá cơ chế khóa | `ext4_verification_ci.py` |
| 9 | Đánh giá rò rỉ Baseline | `attack_baseline_leak.py` |
| 10 | Đánh giá sai khóa | `ext3_template_only_wrongkey.py` |
| 11 | Đánh giá tấn công chéo phiên bản | `ext1_cross_version_attack.py` |
| 12 | Đánh giá rò rỉ nhiều phiên bản | `ext2_multiversion_arm.py` |
| 13 | Vẽ biểu đồ luận văn | Ba script `plot_*_results.py` |
| 14 | Kiểm thử ứng dụng | `streamlit run app/app.py` |

Lưu ý: Một số dữ liệu đầu vào của các script mở rộng và biểu đồ đã được tạo trong những lần thực nghiệm trước. Nếu xây dựng lại dự án từ đầu, cần kiểm tra các file CSV đầu vào đã tồn tại trước khi chạy lại từng chương trình. Không phải mọi kết quả lịch sử đều được sinh tự động bởi một script còn nằm trong repo hiện tại.

---

## 16. Các lưu ý quan trọng

1. Luôn chạy chương trình từ thư mục gốc `face_privacy_thesis`.
2. Luôn kích hoạt môi trường `.venv` trước khi thực nghiệm.
3. Không thay đổi cấu trúc thư mục vì các chương trình đang sử dụng đường dẫn tương đối.
4. Không ghi đè dữ liệu curated nếu chưa sao lưu.
5. Giữ nguyên các file CSV, NPZ và PNG đã được sử dụng trong luận văn.
6. Giữ nguyên `src/extra/common.py` vì đây là module dùng chung cho các thực nghiệm mở rộng.
7. Giữ nguyên các seed khi muốn tái tạo kết quả có thể so sánh.
8. Phân biệt kết quả thực nghiệm gốc với các biểu đồ đã được định dạng để đưa vào luận văn.
9. Không xem tính không khả nghịch về mặt toán học là bằng chứng rằng mẫu sinh trắc học hoàn toàn an toàn.
10. Khi thay đổi dữ liệu hoặc cấu hình, cần chạy lại các bước đánh giá liên quan và cập nhật kết quả tương ứng.

---

## 17. Sao lưu dự án

Trước khi thay đổi cấu trúc, dữ liệu hoặc thuật toán, nên tạo bản sao lưu.

Ví dụ trên macOS:

```bash
cd ~/face_privacy_thesis

ditto . ../face_privacy_thesis_backup
```

Không xóa các kết quả cũ nếu chưa xác định được chúng không còn cần thiết.

---

## 18. Kết luận

Dự án triển khai một quy trình thực nghiệm gồm các bước chính:

**Chuẩn bị dữ liệu LFW → Kiểm tra chất lượng ảnh → Trích xuất Face Embedding → Áp dụng Baseline, Random Projection và BioHashing → Đánh giá hiệu năng xác thực → Mô phỏng tấn công rò rỉ → Đánh giá thu hồi và cấp lại mẫu → Xây dựng ứng dụng xác thực khuôn mặt.**

Bốn kịch bản thực nghiệm được sử dụng để đánh giá giải pháp trên các phương diện:

- Hiệu năng xác thực.
- Mức độ lộ lọt thông tin sinh trắc học.
- Khả năng thu hồi, cấp lại và chống liên kết mẫu.
- Khả năng triển khai trong ứng dụng thực tế.

Thư mục `results/` lưu trữ các bảng số liệu và biểu đồ phục vụ phân tích, đánh giá và trình bày trong đồ án tốt nghiệp.
