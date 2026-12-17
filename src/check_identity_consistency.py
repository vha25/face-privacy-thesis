import csv
from pathlib import Path
from collections import Counter
import numpy as np

root = Path("embeddings")
output = Path("results/tables/identity_consistency_audit.csv")

X = np.load(root / "normalized_embeddings.npy")
labels = np.load(root / "labels.npy")

with (root / "metadata.csv").open(
    newline="", encoding="utf-8"
) as f:
    metadata = list(csv.DictReader(f))

assert len(X) == len(labels) == len(metadata)
assert np.isfinite(X).all()

# Tính cosine similarity giữa tất cả embedding
similarity = X @ X.T

# Không so sánh một ảnh với chính nó
np.fill_diagonal(similarity, -np.inf)

same = labels[:, None] == labels[None, :]

# Điểm tương đồng lớn nhất với người cùng danh tính
same_scores = np.where(same, similarity, -np.inf)
best_same = same_scores.max(axis=1)

# Điểm tương đồng lớn nhất với người khác danh tính
other_scores = np.where(~same, similarity, -np.inf)
best_other_idx = other_scores.argmax(axis=1)
best_other = other_scores.max(axis=1)

results = []

for i, row in enumerate(metadata):
    margin = float(best_other[i] - best_same[i])

    results.append({
        "identity": row["identity"],
        "image_path": row["image_path"],
        "split": row["split"],
        "audit_status": row["audit_status"],
        "best_same_similarity": round(float(best_same[i]), 6),
        "best_other_similarity": round(float(best_other[i]), 6),
        "nearest_other_identity": labels[best_other_idx[i]],
        "margin": round(margin, 6),
        "needs_review": margin > 0
    })

results.sort(key=lambda r: r["margin"], reverse=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

flagged = [r for r in results if r["needs_review"]]
counts = Counter(r["audit_status"] for r in flagged)

print("\n=== IDENTITY CONSISTENCY AUDIT ===")
print("Total embeddings:", len(X))
print("Unique identities:", len(set(labels)))
print("Images flagged for review:", len(flagged))
print("Flagged multiple-face images:", counts["multiple"])
print("Flagged single-face images:", counts["single"])

print("\n=== TOP 15 SUSPICIOUS IMAGES ===")
for r in flagged[:15]:
    print(
        r["identity"],
        "| other:", r["nearest_other_identity"],
        "| margin:", r["margin"],
        "|", r["audit_status"]
    )

print("\nSaved:", output)
