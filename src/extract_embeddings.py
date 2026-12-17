import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

INPUT = Path("data/processed/lfw_face_audit.csv")
OUTPUT = Path("embeddings")
OUTPUT.mkdir(parents=True, exist_ok=True)

with INPUT.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

candidates = [
    r for r in rows
    if r["status"] in ("single", "multiple")
]

print(f"Images to process: {len(candidates)}", flush=True)

app = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection", "recognition"],
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=-1, det_size=(640, 640))

raw_vectors = []
normalized_vectors = []
metadata = []
failures = []

for index, row in enumerate(candidates, 1):
    path = row["image_path"]

    try:
        img = cv2.imread(path)

        if img is None:
            raise ValueError("Cannot read image")

        faces = app.get(img)

        if not faces:
            raise ValueError("No face detected")

        h, w = img.shape[:2]

        # Chọn khuôn mặt gần tâm ảnh nhất
        face = min(
            faces,
            key=lambda f: (
                ((f.bbox[0] + f.bbox[2]) / 2 - w / 2) ** 2
                + ((f.bbox[1] + f.bbox[3]) / 2 - h / 2) ** 2
            )
        )

        embedding = np.asarray(
            face.embedding, dtype=np.float32
        )

        if embedding.shape != (512,):
            raise ValueError(
                f"Invalid embedding shape: {embedding.shape}"
            )

        norm = float(np.linalg.norm(embedding))

        if not np.isfinite(embedding).all() or norm <= 0:
            raise ValueError("Invalid embedding values")

        normalized = embedding / norm

        raw_vectors.append(embedding)
        normalized_vectors.append(normalized)

        metadata.append({
            "identity": row["identity"],
            "image_path": path,
            "split": row["split"],
            "audit_status": row["status"],
            "detected_faces": len(faces),
            "detection_score": float(face.det_score),
            "embedding_norm": norm,
            "selected_bbox": ",".join(
                str(round(float(v), 2)) for v in face.bbox
            )
        })

    except Exception as e:
        failures.append({
            "identity": row["identity"],
            "image_path": path,
            "reason": str(e)
        })

    if index % 50 == 0 or index == len(candidates):
        print(
            f"Processed {index}/{len(candidates)} | "
            f"Success: {len(metadata)} | "
            f"Failed: {len(failures)}",
            flush=True
        )

if not raw_vectors:
    raise RuntimeError("No embeddings were extracted")

np.save(
    OUTPUT / "embeddings.npy",
    np.stack(raw_vectors)
)

np.save(
    OUTPUT / "normalized_embeddings.npy",
    np.stack(normalized_vectors)
)

np.save(
    OUTPUT / "labels.npy",
    np.array([r["identity"] for r in metadata])
)

np.save(
    OUTPUT / "splits.npy",
    np.array([r["split"] for r in metadata])
)

np.save(
    OUTPUT / "image_paths.npy",
    np.array([r["image_path"] for r in metadata])
)

with (OUTPUT / "metadata.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(metadata[0].keys())
    )
    writer.writeheader()
    writer.writerows(metadata)

with (OUTPUT / "failed_images.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["identity", "image_path", "reason"]
    )
    writer.writeheader()
    writer.writerows(failures)

counts = Counter(r["split"] for r in metadata)

print("\n=== EXTRACTION SUMMARY ===")
print("Success:", len(metadata))
print("Failed:", len(failures))
print("Enrollment:", counts["enrollment"])
print("Probe:", counts["probe"])
print("Embedding shape:", np.stack(raw_vectors).shape)
print("Saved to:", OUTPUT)
