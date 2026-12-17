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

enroll = splits == "enrollment"
probe = splits == "probe"

identities = np.unique(labels[enroll])
probe_labels = labels[probe]

def normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Zero-norm vector")
    return vectors / norms

def evaluate(vectors):
    templates = []

    for identity in identities:
        person_vectors = vectors[enroll & (labels == identity)]
        templates.append(person_vectors.mean(axis=0))

    templates = normalize(np.stack(templates))
    scores = vectors[probe] @ templates.T

    genuine = probe_labels[:, None] == identities[None, :]
    y_true = genuine.ravel().astype(int)
    y_scores = scores.ravel()

    fpr, tpr, _ = roc_curve(
        y_true, y_scores, drop_intermediate=False
    )

    fnmr = 1 - tpr
    auc = roc_auc_score(y_true, y_scores)

    # EER nội suy từ đường ROC thực nghiệm
    difference = fpr - fnmr
    idx = np.where(difference >= 0)[0][0]

    if idx == 0:
        eer = float(fpr[0])
    else:
        a, b = idx - 1, idx
        fraction = (
            -difference[a] / (difference[b] - difference[a])
        )
        eer = float(
            fpr[a] + fraction * (fpr[b] - fpr[a])
        )

    return float(auc), eer

baseline_auc, baseline_eer = evaluate(X)

print("\n=== BASELINE REFERENCE ===")
print("AUC:", f"{baseline_auc:.12f}")
print("Interpolated EER:", f"{baseline_eer:.10f}")

dimensions = [64, 128, 256]
seeds = [42, 43, 44, 45, 46]
results = []

for dim in dimensions:
    for seed in seeds:
        rng = np.random.default_rng(seed)

        # Ma trận chiếu Gaussian 512 x dim
        R = rng.normal(
            0, 1 / np.sqrt(dim), size=(512, dim)
        ).astype(np.float32)

        # Biến đổi toàn bộ embedding
        Z = normalize(X @ R)

        auc, eer = evaluate(Z)

        results.append({
            "method": "Random Projection",
            "dimension": dim,
            "seed": seed,
            "auc": auc,
            "eer": eer
        })

        print(
            f"Dimension={dim}, Seed={seed}, "
            f"AUC={auc:.10f}, EER={eer:.10f}",
            flush=True
        )

with (TABLES / "rp_results.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

summary = []

for dim in dimensions:
    subset = [r for r in results if r["dimension"] == dim]
    aucs = np.array([r["auc"] for r in subset])
    eers = np.array([r["eer"] for r in subset])

    summary.append({
        "dimension": dim,
        "auc_mean": float(aucs.mean()),
        "auc_std": float(aucs.std(ddof=1)),
        "eer_mean": float(eers.mean()),
        "eer_std": float(eers.std(ddof=1))
    })

with (TABLES / "rp_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

plt.figure(figsize=(7, 5))
plt.errorbar(
    dimensions,
    [r["eer_mean"] * 100 for r in summary],
    yerr=[r["eer_std"] * 100 for r in summary],
    marker="o",
    capsize=5,
    label="Random Projection (5 seeds)"
)
plt.axhline(
    baseline_eer * 100,
    linestyle="--",
    color="gray",
    label="Baseline"
)
plt.xlabel("Projected dimension")
plt.ylabel("EER (%)")
plt.title("Random Projection - EER vs Dimension")
plt.xticks(dimensions)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "rp_eer_comparison.png", dpi=200)
plt.close()

print("\n=== RANDOM PROJECTION SUMMARY ===")

for r in summary:
    print(
        f"Dim {r['dimension']}: "
        f"AUC={r['auc_mean']:.10f}, "
        f"EER={r['eer_mean']:.10f}, "
        f"EER std={r['eer_std']:.10f}"
    )

print("\nSaved results/tables/rp_results.csv")
print("Saved results/tables/rp_summary.csv")
print("Saved results/figures/rp_eer_comparison.png")
