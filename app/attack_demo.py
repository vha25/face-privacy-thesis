"""Offline identification demo using leaked user01 v1 data."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

METHODS = ("baseline", "random_projection", "biohashing")


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x)


def unit_rows(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def run_identification(method):
    if method not in METHODS:
        raise ValueError(f"Phương pháp không hợp lệ: {method}")

    # Dữ liệu đối tượng bị đánh cắp trước khi cấp lại v2.
    template = np.load(
        ROOT / "attack_data/leak_v1" / method / "user01_v1.npy",
        allow_pickle=False,
    )

    key = None
    if method != "baseline":
        key = np.load(
            ROOT / "attack_data/leak_key_v1"
            / method / "key_user01_v1.npy",
            allow_pickle=False,
        )

    # Tập 159 danh tính ứng viên.
    base = ROOT / "embeddings/curated"

    X = np.load(base / "normalized_embeddings.npy", allow_pickle=False)
    labels = np.load(base / "labels.npy", allow_pickle=False)

    with np.load(
        ROOT / "attack_data/candidate_embeddings/user01.npz",
        allow_pickle=False,
    ) as data:
        user_X = data["embeddings"]

    candidates = {
        str(identity): X[labels == identity][:3]
        for identity in np.unique(labels)
    }
    candidates["user01"] = user_X

    assert len(candidates) == 159

    scores = []

    for name, samples in candidates.items():
        if method == "baseline":
            reference = unit(samples.mean(axis=0))
            score = float(reference @ template)

        elif method == "random_projection":
            projected = unit_rows(samples @ key)
            reference = unit(projected.mean(axis=0))
            score = float(reference @ template)

        else:
            bits = (samples @ key > 0).astype(np.uint8)
            reference = (
                bits.sum(axis=0) * 2 >= len(bits)
            ).astype(np.uint8)

            score = float(np.mean(reference == template))

        scores.append((name, score))

    scores.sort(key=lambda item: item[1], reverse=True)

    rank = next(
        i for i, (name, _) in enumerate(scores, 1)
        if name == "user01"
    )

    return {
        "method": method,
        "target": "user01",
        "version": 1,
        "candidates": len(scores),
        "rank": rank,
        "target_score": dict(scores)["user01"],
        "top5": scores[:5],
    }


if __name__ == "__main__":
    for method in METHODS:
        result = run_identification(method)

        print(f"\n=== {method.upper()} ===")
        print("Leaked version: v1")
        print("Candidates:", result["candidates"])
        print("Target rank:", result["rank"])
        print("Target similarity:", round(result["target_score"], 6))

        print("Top 5:")
        for i, (name, score) in enumerate(result["top5"], 1):
            print(f"{i}. {name}: {score:.6f}")
