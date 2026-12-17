from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path("embeddings/curated")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

X = np.load(ROOT / "normalized_embeddings.npy")
labels = np.load(ROOT / "labels.npy")
splits = np.load(ROOT / "splits.npy")

assert X.shape[1] == 512
assert len(X) == len(labels) == len(splits)
assert np.isfinite(X).all()

# 1. Chia enrollment và probe
enroll_mask = splits == "enrollment"
probe_mask = splits == "probe"

X_enroll = X[enroll_mask]
y_enroll = labels[enroll_mask]

X_probe = X[probe_mask]
y_probe = labels[probe_mask]

# 2. Tạo một mẫu tham chiếu cho mỗi danh tính
identities = np.unique(y_enroll)
templates = []

for identity in identities:
    vectors = X_enroll[y_enroll == identity]
    mean_vector = vectors.mean(axis=0)
    norm = np.linalg.norm(mean_vector)

    if norm <= 0:
        raise ValueError(f"Invalid template: {identity}")

    templates.append(mean_vector / norm)

templates = np.stack(templates)

# 3. So sánh mỗi probe với 158 mẫu tham chiếu
# Vì embedding đã chuẩn hóa L2:
# cosine similarity = tích vô hướng
scores = X_probe @ templates.T

# Mỗi probe có một so sánh đúng danh tính
# và các so sánh với danh tính khác
genuine_mask = y_probe[:, None] == identities[None, :]

y_true = genuine_mask.ravel().astype(int)
y_scores = scores.ravel()

genuine_scores = y_scores[y_true == 1]
impostor_scores = y_scores[y_true == 0]

# 4. Tính các chỉ số đánh giá
fpr, tpr, thresholds = roc_curve(
    y_true, y_scores, drop_intermediate=False
)

fnmr = 1 - tpr
auc = roc_auc_score(y_true, y_scores)

# Tìm điểm gần FMR = FNMR nhất
eer_index = np.argmin(np.abs(fpr - fnmr))
eer = (fpr[eer_index] + fnmr[eer_index]) / 2
eer_threshold = thresholds[eer_index]

# 5. Lưu điểm số và dữ liệu ROC
np.savez_compressed(
    TABLES / "baseline_scores.npz",
    scores=scores,
    identities=identities,
    probe_labels=y_probe,
    genuine_mask=genuine_mask,
    fpr=fpr,
    tpr=tpr,
    thresholds=thresholds
)

with (TABLES / "baseline_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerows([
        ["identities", len(identities)],
        ["enrollment_images", len(X_enroll)],
        ["probe_images", len(X_probe)],
        ["genuine_comparisons", len(genuine_scores)],
        ["impostor_comparisons", len(impostor_scores)],
        ["auc", float(auc)],
        ["eer_approx", float(eer)],
        ["eer_threshold_approx", float(eer_threshold)],
        ["fmr_at_eer_threshold", float(fpr[eer_index])],
        ["fnmr_at_eer_threshold", float(fnmr[eer_index])]
    ])

# 6. Vẽ đường ROC
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"Baseline (AUC={auc:.4f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Match Rate (FMR)")
plt.ylabel("True Match Rate (1 - FNMR)")
plt.title("Baseline Face Verification - ROC")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES / "baseline_roc.png", dpi=200)
plt.close()

print("\n=== BASELINE RESULTS ===")
print("Identities:", len(identities))
print("Enrollment:", len(X_enroll))
print("Probe:", len(X_probe))
print("Genuine comparisons:", len(genuine_scores))
print("Impostor comparisons:", len(impostor_scores))
print("AUC:", round(float(auc), 6))
print("Approximate EER:", round(float(eer), 6))
print("Threshold near EER:", round(float(eer_threshold), 6))
print("FMR at threshold:", round(float(fpr[eer_index]), 6))
print("FNMR at threshold:", round(float(fnmr[eer_index]), 6))
print("\nSaved results to:", TABLES)
print("ROC figure:", FIGURES / "baseline_roc.png")
