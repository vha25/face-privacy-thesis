from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("embeddings/curated")
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

X = np.load(ROOT / "normalized_embeddings.npy")
labels = np.load(ROOT / "labels.npy")
splits = np.load(ROOT / "splits.npy")
paths = np.load(ROOT / "image_paths.npy")

assert X.shape[1] == 512
assert len(X) == len(labels) == len(splits) == len(paths)
assert np.isfinite(X).all()

enroll = splits == "enrollment"
probe = splits == "probe"

identities = np.unique(labels[enroll])

# ==================================================
# 1. MÔ PHỎNG CƠ SỞ DỮ LIỆU BỊ ĐÁNH CẮP
# ==================================================

# Mỗi tài khoản chỉ lưu mẫu tham chiếu trung bình.
# Kẻ tấn công có mẫu nhưng không có nhãn danh tính.
templates = []

for identity in identities:
    vectors = X[enroll & (labels == identity)]
    mean = vectors.mean(axis=0)
    mean = mean / np.linalg.norm(mean)
    templates.append(mean)

stolen_templates = np.stack(templates)

# Mã tài khoản giả danh, không tiết lộ tên người.
account_ids = np.array([
    f"account_{i+1:03d}"
    for i in range(len(identities))
])

# ==================================================
# 2. KẺ TẤN CÔNG ĐỐI SÁNH ẢNH MỤC TIÊU
# ==================================================

query_embeddings = X[probe]
query_labels = labels[probe]
query_paths = paths[probe]

# Attacker chỉ cần embedding truy vấn và template bị lộ
scores = query_embeddings @ stolen_templates.T

# Xếp hạng tài khoản theo cosine similarity
ranked_indices = np.argsort(-scores, axis=1)

top1_indices = ranked_indices[:, 0]
top1_scores = scores[
    np.arange(len(query_embeddings)), top1_indices
]
top2_scores = scores[
    np.arange(len(query_embeddings)), ranked_indices[:, 1]
]

# ==================================================
# 3. EVALUATOR ĐÁNH GIÁ TẤN CÔNG
# ==================================================

# Nhãn thật chỉ được sử dụng tại bước đánh giá,
# không dùng trong thuật toán tìm tài khoản.
true_indices = np.searchsorted(identities, query_labels)

assert np.all(identities[true_indices] == query_labels)

correct = top1_indices == true_indices

true_ranks = (
    np.argmax(
        ranked_indices == true_indices[:, None],
        axis=1
    ) + 1
)

rank1 = float(np.mean(true_ranks <= 1))
rank5 = float(np.mean(true_ranks <= 5))

# ==================================================
# 4. LƯU KẾT QUẢ CHI TIẾT
# ==================================================

output = TABLES / "baseline_leakage_attack.csv"

with output.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "query_path",
        "true_identity_for_evaluation",
        "predicted_account",
        "true_account_for_evaluation",
        "top1_similarity",
        "top2_similarity",
        "score_margin",
        "true_rank",
        "correct"
    ])

    for i in range(len(query_embeddings)):
        writer.writerow([
            str(query_paths[i]),
            str(query_labels[i]),
            str(account_ids[top1_indices[i]]),
            str(account_ids[true_indices[i]]),
            float(top1_scores[i]),
            float(top2_scores[i]),
            float(top1_scores[i] - top2_scores[i]),
            int(true_ranks[i]),
            bool(correct[i])
        ])

with (
    TABLES / "baseline_leakage_summary.csv"
).open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])
    writer.writerows([
        ["stolen_templates", len(stolen_templates)],
        ["query_images", len(query_embeddings)],
        ["correct_rank1", int(correct.sum())],
        ["incorrect_rank1", int((~correct).sum())],
        ["rank1_accuracy", rank1],
        ["rank5_accuracy", rank5]
    ])

# ==================================================
# 5. VẼ BIỂU ĐỒ CMC
# ==================================================

ranks = np.arange(1, 11)
cmc = [
    float(np.mean(true_ranks <= r))
    for r in ranks
]

plt.figure(figsize=(7, 5))
plt.plot(ranks, np.array(cmc) * 100, marker="o")
plt.xlabel("Rank")
plt.ylabel("Identification rate (%)")
plt.title("Baseline Template Leakage - CMC")
plt.xticks(ranks)
plt.ylim(0, 101)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    FIGURES / "baseline_leakage_cmc.png",
    dpi=200
)
plt.close()

# ==================================================
# 6. TỔNG KẾT
# ==================================================

print("\n=== BASELINE LEAKAGE ATTACK ===")
print("Stolen templates:", len(stolen_templates))
print("Query images:", len(query_embeddings))
print("Correct Rank-1:", int(correct.sum()))
print("Incorrect Rank-1:", int((~correct).sum()))
print("Rank-1 accuracy:", f"{rank1:.6f}")
print("Rank-5 accuracy:", f"{rank5:.6f}")

print("\n=== INCORRECT MATCHES (FIRST 10) ===")
errors = np.where(~correct)[0]

for i in errors[:10]:
    print(
        "Query:", query_labels[i],
        "| Matched account:", account_ids[top1_indices[i]],
        "| Matched identity (evaluation only):",
        identities[top1_indices[i]],
        "| Score:", round(float(top1_scores[i]), 6)
    )

print("\nSaved:", output)
print("Saved:", TABLES / "baseline_leakage_summary.csv")
print("Saved:", FIGURES / "baseline_leakage_cmc.png")
