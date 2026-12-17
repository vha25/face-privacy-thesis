
"""Reconstruction attack using previously leaked v1 template + key."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x)


def run_attack(method):
    if method not in ("random_projection", "biohashing"):
        raise ValueError("Unsupported method")

    template = np.load(
        ROOT / "attack_data/leak_v1" / method / "user01_v1.npy",
        allow_pickle=False
    )

    key = np.load(
        ROOT / "attack_data/leak_key_v1"
        / method / "key_user01_v1.npy",
        allow_pickle=False
    )

    if method == "random_projection":
        recovered = unit(
            np.linalg.pinv(key.T) @ template
        )
    else:
        signs = 2 * template.astype(np.float64) - 1
        recovered = unit(key @ signs)

    base = ROOT / "embeddings/curated"
    X = np.load(base / "normalized_embeddings.npy", allow_pickle=False)
    labels = np.load(base / "labels.npy", allow_pickle=False)

    with np.load(
        ROOT / "attack_data/candidate_embeddings/user01.npz",
        allow_pickle=False
    ) as f:
        user_X = f["embeddings"]

    candidates = {
        str(identity): X[labels == identity][:3]
        for identity in np.unique(labels)
    }
    candidates["user01"] = user_X

    scores = []

    for name, samples in candidates.items():
        reference = unit(samples.mean(axis=0))
        scores.append((name, float(recovered @ reference)))

    scores.sort(key=lambda x: x[1], reverse=True)

    rank = next(
        i for i, (name, _) in enumerate(scores, 1)
        if name == "user01"
    )

    print(f"\\n=== {method.upper()} RECONSTRUCTION ===")
    print("Leaked version: v1")
    print("Recovered embedding:", recovered.shape)
    print("Candidates:", len(scores))
    print("Target rank:", rank)

    print("Top 5:")
    for i, (name, score) in enumerate(scores[:5], 1):
        print(f"{i}. {name}: {score:.6f}")


if __name__ == "__main__":
    run_attack("random_projection")
    run_attack("biohashing")
