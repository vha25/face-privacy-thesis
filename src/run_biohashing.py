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

def generate_orthonormal_matrix(input_dim, output_dim, seed):
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(input_dim, output_dim)).astype(np.float32)
    Q, _ = np.linalg.qr(M)
    return Q[:, :output_dim]

def biohash(vectors, R):
    projected = vectors @ R
    binary = (projected > 0).astype(np.uint8)
    return binary

def majority_template(binary_vectors):
    # majority vote theo từng bit
    sums = binary_vectors.sum(axis=0)
    half = binary_vectors.shape[0] / 2.0
    return (sums >= half).astype(np.uint8)

def hamming_similarity(probe_bits, template_bits):
    # trả về similarity trong [0,1]
    diff = np.not_equal(probe_bits, template_bits).sum(axis=1)
    return 1.0 - diff / probe_bits.shape[1]

def evaluate(binary_data):
    templates = []

    for identity in identities:
        person_bits = binary_data[enroll & (labels == identity)]
        templates.append(majority_template(person_bits))

    templates = np.stack(templates)  # [158, n_bits]
    probe_bits = binary_data[probe]  # [786, n_bits]

    scores = np.zeros((probe_bits.shape[0], templates.shape[0]), dtype=np.float32)

    for j in range(templates.shape[0]):
        scores[:, j] = hamming_similarity(probe_bits, templates[j])

    genuine = probe_labels[:, None] == identities[None, :]
    y_true = genuine.ravel().astype(int)
    y_scores = scores.ravel()

    fpr, tpr, _ = roc_curve(y_true, y_scores, drop_intermediate=False)
    fnmr = 1 - tpr
    auc = roc_auc_score(y_true, y_scores)

    diff = fpr - fnmr
    idx = np.where(diff >= 0)[0][0]

    if idx == 0:
        eer = float(fpr[0])
    else:
        a, b = idx - 1, idx
        fraction = -diff[a] / (diff[b] - diff[a])
        eer = float(fpr[a] + fraction * (fpr[b] - fpr[a]))

    return float(auc), eer

dimensions = [64, 128, 256]
seeds = [42, 43, 44, 45, 46]
results = []

for dim in dimensions:
    for seed in seeds:
        R = generate_orthonormal_matrix(512, dim, seed)
        B = biohash(X, R)

        auc, eer = evaluate(B)

        results.append({
            "method": "BioHashing",
            "dimension": dim,
            "seed": seed,
            "auc": auc,
            "eer": eer
        })

        print(
            f"Bits={dim}, Seed={seed}, "
            f"AUC={auc:.10f}, EER={eer:.10f}",
            flush=True
        )

with (TABLES / "biohash_results.csv").open("w", newline="", encoding="utf-8") as f:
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

with (TABLES / "biohash_summary.csv").open("w", newline="", encoding="utf-8") as f:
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
    label="BioHashing (5 seeds)"
)
plt.xlabel("BioHash length (bits)")
plt.ylabel("EER (%)")
plt.title("BioHashing - EER vs Bit Length")
plt.xticks(dimensions)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES / "biohash_eer_comparison.png", dpi=200)
plt.close()

print("\n=== BIOHASHING SUMMARY ===")
for r in summary:
    print(
        f"Bits {r['dimension']}: "
        f"AUC={r['auc_mean']:.10f}, "
        f"EER={r['eer_mean']:.10f}, "
        f"EER std={r['eer_std']:.10f}"
    )

print("\nSaved results/tables/biohash_results.csv")
print("Saved results/tables/biohash_summary.csv")
print("Saved results/figures/biohash_eer_comparison.png")
