"""Biometric template operations for a *local research demo*.

This module has no webcam/Streamlit dependency. It stores template files
separately from the transform matrices to support controlled leakage studies.
It does NOT implement secure production authentication or secure key storage.
"""
from __future__ import annotations

import json
import re
import secrets
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIM = 512
RP_DIM = 128
BIO_BITS = 128
METHODS = ("baseline", "random_projection", "biohashing")
USER_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{3,32}$")


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    length = float(np.linalg.norm(x))
    if not np.isfinite(x).all() or not np.isfinite(length) or length < 1e-12:
        raise ValueError("Embedding không hợp lệ (NaN, Inf hoặc vector 0).")
    return x / length


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or (norms < 1e-12).any():
        raise ValueError("Có embedding không hợp lệ.")
    return x / norms


def check_username(username: str) -> str:
    if not USER_PATTERN.fullmatch(username):
        raise ValueError("Tên tài khoản phải dài 3–32 ký tự và chỉ gồm chữ, số, _ hoặc -.")
    return username


def paths(root: Path = ROOT) -> dict[str, Path]:
    root = Path(root)
    return {
        "accounts": root / "storage" / "accounts",
        "baseline": root / "storage" / "baseline",
        "random_projection": root / "storage" / "random_projection",
        "biohashing": root / "storage" / "biohashing",
        "rp_key": root / "config" / "keys" / "random_projection",
        "bio_key": root / "config" / "keys" / "biohashing",
    }


def account_path(username: str, root: Path = ROOT) -> Path:
    check_username(username)
    return paths(root)["accounts"] / f"{username}.json"


def list_accounts(root: Path = ROOT) -> list[str]:
    base = paths(root)["accounts"]
    if not base.exists():
        return []
    return sorted(p.stem for p in base.glob("*.json") if USER_PATTERN.fullmatch(p.stem))


def read_account(username: str, root: Path = ROOT) -> dict:
    path = account_path(username, root)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tài khoản {username}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_private_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:  # never overwrite a previous enrollment
        np.save(f, array, allow_pickle=False)
    path.chmod(0o600)


def _save_private_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    path.chmod(0o600)


def create_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Independent random transforms; stored matrices are research 'keys'."""
    rp_rng = np.random.default_rng(secrets.randbits(128))
    bio_rng = np.random.default_rng(secrets.randbits(128))
    rp = rp_rng.normal(0, 1 / np.sqrt(RP_DIM), (INPUT_DIM, RP_DIM)).astype(np.float32)
    m = bio_rng.standard_normal((INPUT_DIM, BIO_BITS))
    q, _ = np.linalg.qr(m, mode="reduced")
    return rp, q.astype(np.float32)


def templates_from_samples(samples: np.ndarray, rp: np.ndarray, q: np.ndarray) -> dict:
    e = unit_rows(np.asarray(samples, dtype=np.float32))
    if e.ndim != 2 or e.shape[1] != INPUT_DIM or len(e) < 3:
        raise ValueError("Cần ít nhất 3 embedding 512 chiều.")
    if rp.shape != (INPUT_DIM, RP_DIM) or q.shape != (INPUT_DIM, BIO_BITS):
        raise ValueError("Ma trận biến đổi sai kích thước.")
    baseline = unit(e.mean(axis=0))
    rp_enroll = unit_rows(e @ rp)
    rp_template = unit(rp_enroll.mean(axis=0))
    bio_bits = (e @ q > 0).astype(np.uint8)
    bio_template = (bio_bits.sum(axis=0) * 2 >= len(e)).astype(np.uint8)
    return {
        "baseline": baseline,
        "random_projection": rp_template,
        "biohashing": bio_template,
    }


def enroll(username: str, samples: list[np.ndarray], root: Path = ROOT) -> dict:
    username = check_username(username)
    root = Path(root)
    if account_path(username, root).exists():
        raise FileExistsError(f"Tài khoản {username} đã tồn tại; không ghi đè mẫu cũ.")
    if len(samples) != 5:
        raise ValueError("Trong demo này, mỗi tài khoản đăng ký bằng đúng 5 ảnh.")
    e = unit_rows(np.stack(samples))
    if e.shape != (5, INPUT_DIM):
        raise ValueError("Dữ liệu đăng ký phải là 5 embedding, mỗi embedding 512 chiều.")

    rp, q = create_matrices()
    templates = templates_from_samples(e, rp, q)
    base = paths(root)
    version = 1
    records = {}
    # Write templates before account metadata; metadata acts as the commit marker.
    for method, value in templates.items():
        relpath = f"storage/{method}/{username}_v{version}.npy"
        _save_private_npy(root / relpath, value)
        records[method] = {"template": relpath, "version": version}
    rp_rel = f"config/keys/random_projection/{username}_v{version}.npy"
    bio_rel = f"config/keys/biohashing/{username}_v{version}.npy"
    _save_private_npy(root / rp_rel, rp)
    _save_private_npy(root / bio_rel, q)
    records["random_projection"]["key"] = rp_rel
    records["biohashing"]["key"] = bio_rel

    info = {
        "user": username,
        "version": version,
        "active": True,
        "enroll_photos": len(e),
        "methods": records,
        "thresholds": {},
        "calibration": None,
    }
    _save_private_json(account_path(username, root), info)
    return info



def renew_template(
    username: str,
    samples: list[np.ndarray],
    root: Path = ROOT,
) -> dict:
    """Issue a new version; preserve and revoke the old version."""
    import copy
    import os
    import tempfile

    username = check_username(username)
    root = Path(root)
    info = read_account(username, root)

    if not info.get("active", False):
        raise ValueError("Tài khoản đang bị vô hiệu hóa.")

    if len(samples) != 5:
        raise ValueError("Cần đúng 5 ảnh để cấp lại template.")

    e = unit_rows(np.stack(samples))
    if e.shape != (5, INPUT_DIM):
        raise ValueError("Embedding đăng ký không hợp lệ.")

    old_version = int(info["version"])
    new_version = old_version + 1

    rp, q = create_matrices()
    templates = templates_from_samples(e, rp, q)

    records = {}
    files = []

    for method, value in templates.items():
        rel = f"storage/{method}/{username}_v{new_version}.npy"
        records[method] = {
            "template": rel,
            "version": new_version,
        }
        files.append((root / rel, value))

    rp_rel = (
        f"config/keys/random_projection/"
        f"{username}_v{new_version}.npy"
    )
    bio_rel = (
        f"config/keys/biohashing/"
        f"{username}_v{new_version}.npy"
    )

    records["random_projection"]["key"] = rp_rel
    records["biohashing"]["key"] = bio_rel

    files.extend([
        (root / rp_rel, rp),
        (root / bio_rel, q),
    ])

    if any(path.exists() for path, _ in files):
        raise FileExistsError("File phiên bản mới đã tồn tại.")

    # Calibrate with the new keys before activating v2.
    curated = root / "embeddings" / "curated"
    X = np.load(curated / "normalized_embeddings.npy",
                allow_pickle=False)
    labels = np.load(curated / "labels.npy",
                     allow_pickle=False)
    splits = np.load(curated / "splits.npy",
                     allow_pickle=False)

    target_fmr = float(
        (info.get("calibration") or {}).get("target_fmr", 0.001)
    )

    thresholds = {}
    stats = {}

    for method, matrix in (
        ("baseline", None),
        ("random_projection", rp),
        ("biohashing", q),
    ):
        genuine, impostor = _scores_lfw(
            X, labels, splits, method, matrix
        )
        cutoff = float(np.quantile(
            impostor, 1 - target_fmr, method="higher"
        ))
        thresholds[method] = cutoff
        stats[method] = {
            "empirical_fmr": float(np.mean(impostor > cutoff)),
            "empirical_fnmr": float(np.mean(genuine <= cutoff)),
            "genuine_pairs": len(genuine),
            "impostor_pairs": len(impostor),
        }

    updated = copy.deepcopy(info)

    updated.setdefault("history", []).append({
        "version": old_version,
        "status": "revoked",
        "reason": "template_renewal",
        "methods": copy.deepcopy(info["methods"]),
        "thresholds": copy.deepcopy(info.get("thresholds", {})),
        "calibration": copy.deepcopy(info.get("calibration")),
    })

    updated["version"] = new_version
    updated["methods"] = records
    updated["enroll_photos"] = len(e)
    updated["thresholds"] = thresholds
    updated["calibration"] = {
        "dataset": "LFW curated (demo only)",
        "target_fmr": target_fmr,
        "method_stats": stats,
    }

    created = []
    temporary = None

    try:
        for file_path, array in files:
            _save_private_npy(file_path, array)
            created.append(file_path)

        account_file = account_path(username, root)

        fd, temporary = tempfile.mkstemp(
            prefix=".account_",
            suffix=".json",
            dir=account_file.parent,
        )

        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)

        os.chmod(temporary, 0o600)
        os.replace(temporary, account_file)
        temporary = None

    except Exception:
        for file_path in created:
            file_path.unlink(missing_ok=True)
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
        raise

    return updated


def _read_data_file(root: Path, relpath: str) -> np.ndarray:
    # Paths come from application-owned metadata (not directly from HTTP input).
    file_path = (Path(root) / relpath).resolve()
    if not file_path.is_relative_to(Path(root).resolve()):
        raise ValueError("Đường dẫn không hợp lệ.")
    return np.load(file_path, allow_pickle=False)


def verify(username: str, probe: np.ndarray, root: Path = ROOT) -> dict:
    info = read_account(username, root)
    if not info["active"]:
        raise ValueError("Tài khoản đã bị vô hiệu hóa.")
    x = unit(probe)
    if x.shape != (INPUT_DIM,):
        raise ValueError("Probe phải là embedding 512 chiều.")
    rp = _read_data_file(root, info["methods"]["random_projection"]["key"])
    q = _read_data_file(root, info["methods"]["biohashing"]["key"])
    t = {m: _read_data_file(root, info["methods"][m]["template"]) for m in METHODS}
    scores = {
        "baseline": float(x @ t["baseline"]),
        "random_projection": float(unit(x @ rp) @ t["random_projection"]),
        "biohashing": float(np.mean((x @ q > 0).astype(np.uint8) == t["biohashing"])),
    }
    output = {}
    for m in METHODS:
        threshold = info.get("thresholds", {}).get(m)
        output[m] = {
            "score": scores[m],
            "threshold": threshold,
            "accepted": None if threshold is None else scores[m] > threshold,
        }
    return output


def _scores_lfw(X: np.ndarray, labels: np.ndarray, splits: np.ndarray,
                method: str, matrix: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    enroll_mask, probe_mask = splits == "enrollment", splits == "probe"
    identities = np.unique(labels[enroll_mask])
    if not enroll_mask.any() or not probe_mask.any():
        raise ValueError("Không tìm thấy enrollment/probe trong dữ liệu LFW.")
    if not np.isin(labels[probe_mask], identities).all():
        raise ValueError("Có danh tính probe không có trong enrollment.")
    X = unit_rows(X)
    if method == "baseline":
        transformed = X
    elif method == "random_projection":
        transformed = unit_rows(X @ matrix)
    elif method == "biohashing":
        transformed = (X @ matrix > 0).astype(np.uint8)
    else:
        raise ValueError(method)

    references = []
    for identity in identities:
        m = enroll_mask & (labels == identity)
        e = transformed[m]
        if method == "biohashing":
            references.append((e.sum(axis=0) * 2 >= len(e)).astype(np.uint8))
        else:
            references.append(unit(e.mean(axis=0)))
    references = np.stack(references)
    query = transformed[probe_mask]
    if method == "biohashing":
        # 786 x 158 x 128 bool (~16 MB); no float image reconstructions.
        scores = (query[:, None, :] == references[None, :, :]).mean(axis=2)
    else:
        scores = query @ references.T
    truth = np.searchsorted(identities, labels[probe_mask])
    genuine = scores[np.arange(len(query)), truth]
    is_impostor = np.ones(scores.shape, dtype=bool)
    is_impostor[np.arange(len(query)), truth] = False
    impostor = scores[is_impostor]
    return genuine, impostor


def calibrate(username: str, root: Path = ROOT, target_fmr: float = 0.001) -> dict:
    """LFW-based DEMO thresholds, NOT independent validation on webcam data."""
    root = Path(root)
    curated = root / "embeddings" / "curated"
    X = np.load(curated / "normalized_embeddings.npy", allow_pickle=False)
    labels = np.load(curated / "labels.npy", allow_pickle=False)
    splits = np.load(curated / "splits.npy", allow_pickle=False)
    if X.ndim != 2 or X.shape[1] != INPUT_DIM:
        raise ValueError("Dữ liệu LFW không có kích thước embedding 512 chiều.")
    info = read_account(username, root)
    rp = _read_data_file(root, info["methods"]["random_projection"]["key"])
    q = _read_data_file(root, info["methods"]["biohashing"]["key"])

    thresholds = {}
    stats = {}
    for method, matrix in (("baseline", None), ("random_projection", rp), ("biohashing", q)):
        genuine, impostor = _scores_lfw(X, labels, splits, method, matrix)
        # Strict > threshold avoids ties, especially with discrete Hamming scores.
        cutoff = float(np.quantile(impostor, 1 - target_fmr, method="higher"))
        thresholds[method] = cutoff
        stats[method] = {
            "empirical_fmr": float(np.mean(impostor > cutoff)),
            "empirical_fnmr": float(np.mean(genuine <= cutoff)),
            "genuine_pairs": len(genuine),
            "impostor_pairs": len(impostor),
        }
    info["thresholds"] = thresholds
    info["calibration"] = {
        "dataset": "LFW curated (demo only; not an independent webcam test)",
        "target_fmr": target_fmr,
        "method_stats": stats,
    }
    file_path = account_path(username, root)
    file_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    file_path.chmod(0o600)
    return info
