"""Webcam JPEG -> normalized 512-dimensional InsightFace embedding."""
import cv2
import numpy as np
from biometric_core import unit


def create_face_model():
    from insightface.app import FaceAnalysis

    model = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    model.prepare(ctx_id=-1, det_size=(640, 640))
    return model


def extract_embedding(jpeg_bytes: bytes, model) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Không đọc được ảnh từ webcam.")
    faces = model.get(img)
    if len(faces) == 0:
        raise ValueError("Không tìm thấy khuôn mặt. Hãy chụp lại ở nơi đủ sáng.")
    if len(faces) > 1:
        raise ValueError("Ảnh có nhiều khuôn mặt. Hãy chụp một mình.")
    x = unit(np.asarray(faces[0].embedding, dtype=np.float32))
    if x.shape != (512,):
        raise ValueError(f"InsightFace trả về embedding sai kích thước: {x.shape}")
    return x
