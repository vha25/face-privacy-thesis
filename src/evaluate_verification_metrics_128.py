from pathlib import Path
import csv
import numpy as np
from sklearn.metrics import roc_auc_score

DATA = Path("embeddings/curated")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

X = np.load(DATA / "normalized_embeddings.npy")
labels = np.load(DATA / "labels.npy")
splits = np.load(DATA / "splits.npy")

assert X.shape[1] == 512
assert len(X) == len(labels) == len(splits)
assert np.isfinite(X).all()

enroll = splits == "enrollment"
probe = splits == "probe"
identities = np.unique(labels[enroll])
assert len(identities) == 158


def normalize(a):
    a = np.asarray(a)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return a / norms


# Chia Probe: 2 ảnh/người để hiệu chỉnh,
# các ảnh còn lại để đánh giá.
rng = np.random.default_rng(20261111)
cal_idx, test_idx = [], []

for identity in identities:
    indices = np.flatnonzero(
        probe & (labels == identity)
    )
    assert len(indices) >= 4

    indices = rng.permutation(indices)
    cal_idx.extend(indices[:2])
    test_idx.extend(indices[2:])

cal_idx = np.array(cal_idx)
test_idx = np.array(test_idx)

assert len(cal_idx) == 316
assert len(test_idx) == 470


def score_matrices(data, binary=False):
    templates = []

    for identity in identities:
        person = data[enroll & (labels == identity)]

        if binary:
            sums = person.sum(axis=0)
            template = (
                sums >= person.shape[0] / 2.0
            ).astype(np.uint8)
        else:
            template = person.mean(axis=0)

        templates.append(template)

    templates = np.stack(templates)

    if not binary:
        templates = normalize(templates)

    def calculate(indices):
        samples = data[indices]

        if binary:
            return np.mean(
                samples[:, None, :] ==
                templates[None, :, :],
                axis=2
            )

        return samples @ templates.T

    return calculate(cal_idx), calculate(test_idx)


def evaluate(method, seed, data, binary=False):
    cal_scores, test_scores = score_matrices(
        data, binary=binary
    )

    cal_same = (
        labels[cal_idx, None] == identities[None, :]
    )
    test_same = (
        labels[test_idx, None] == identities[None, :]
    )

    # Ngưỡng mục tiêu FMR 0,1% trên tập hiệu chỉnh
    threshold = float(np.quantile(
        cal_scores[~cal_same],
        0.999,
        method="higher"
    ))

    # Giữ quy tắc chấp nhận khi score > threshold
    accepted = test_scores > threshold

    tp = int(np.sum(accepted & test_same))
    fp = int(np.sum(accepted & ~test_same))
    tn = int(np.sum(~accepted & ~test_same))
    fn = int(np.sum(~accepted & test_same))

    accuracy = (tp + tn) / (tp + fp + tn + fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    fmr = fp / (fp + tn)
    fnmr = fn / (fn + tp)

    auc = roc_auc_score(
        test_same.ravel().astype(int),
        test_scores.ravel()
    )

    return {
        "method": method,
        "seed": seed,
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fmr": fmr,
        "fnmr": fnmr,
        "auc": float(auc),
    }


results = []

# Baseline
results.append(evaluate("Baseline", "-", X))

# Random Projection và BioHashing: 128 chiều/bit
for seed in [42, 43, 44, 45, 46]:
    rng_rp = np.random.default_rng(seed)

    R = rng_rp.normal(
        0, 1 / np.sqrt(128),
        size=(512, 128)
    ).astype(np.float32)

    Z = normalize(X @ R)

    results.append(
        evaluate("RP-128", seed, Z)
    )

    rng_bio = np.random.default_rng(seed)

    M = rng_bio.normal(
        size=(512, 128)
    ).astype(np.float32)

    Q, _ = np.linalg.qr(M)
    Q = Q[:, :128]

    B = (X @ Q > 0).astype(np.uint8)

    results.append(
        evaluate("BioHash-128", seed, B, binary=True)
    )


# Lưu kết quả từng seed
detail_file = OUT / "verification_metrics_128_holdout.csv"

with detail_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)


# Tổng hợp trung bình và độ lệch chuẩn
metrics = [
    "accuracy", "precision", "recall",
    "f1", "fmr", "fnmr", "auc"
]

summary = []

for method in ["Baseline", "RP-128", "BioHash-128"]:
    subset = [r for r in results if r["method"] == method]
    record = {"method": method, "runs": len(subset)}

    for metric in metrics:
        values = np.array([
            r[metric] for r in subset
        ], dtype=float)

        record[f"{metric}_mean"] = float(values.mean())
        record[f"{metric}_std"] = (
            float(values.std(ddof=1))
            if len(values) > 1 else ""
        )

    summary.append(record)


summary_file = (
    OUT / "verification_metrics_128_holdout_summary.csv"
)

with summary_file.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(summary[0])
    )
    writer.writeheader()
    writer.writerows(summary)


print("\n=== VERIFICATION METRICS: HOLDOUT ===")
print("Identities:", len(identities))
print("Calibration probes:", len(cal_idx))
print("Evaluation probes:", len(test_idx))
print("Evaluation genuine pairs:", len(test_idx))
print(
    "Evaluation impostor pairs:",
    len(test_idx) * (len(identities) - 1)
)

for r in summary:
    print(f"\n{r['method']} ({r['runs']} run)")
    for metric in metrics:
        mean = r[f"{metric}_mean"]
        std = r[f"{metric}_std"]

        if std == "":
            print(f"  {metric}: {mean:.6f}")
        else:
            print(f"  {metric}: {mean:.6f} ± {std:.6f}")

print("\nSaved:", detail_file)
print("Saved:", summary_file)
print("\nEVALUATION COMPLETED")
