"""Local-only 3-method face authentication app for a graduation thesis."""
from __future__ import annotations

import hashlib
import numpy as np
import streamlit as st

from biometric_core import (
    ROOT, METHODS, USER_PATTERN, account_path, calibrate, enroll, list_accounts,
    read_account, verify,
)
from face_engine import create_face_model, extract_embedding
from renewal_ui import render_renewal


st.set_page_config(
    page_title="Face Authentication",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1000px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1 {
        font-size: 2rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.04em;
    }

    h2, h3 {
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #e5e7eb;
    }

    [data-testid="stButton"] button {
        border-radius: 6px;
        min-height: 40px;
        box-shadow: none;
    }

    [data-testid="stTextInput"] input {
        border-radius: 6px;
    }

    [data-testid="stCameraInput"] {
        max-width: 680px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Face Authentication")
st.caption("Hệ thống xác thực khuôn mặt và bảo vệ mẫu sinh trắc học")
st.divider()


@st.cache_resource(show_spinner="Đang tải InsightFace buffalo_l trên CPU...")
def face_model():
    return create_face_model()


if "enroll_samples" not in st.session_state:
    st.session_state.enroll_samples = []
if "enroll_hashes" not in st.session_state:
    st.session_state.enroll_hashes = set()
if "enroll_camera_counter" not in st.session_state:
    st.session_state.enroll_camera_counter = 0
if "current_enroll_username" not in st.session_state:
    st.session_state.current_enroll_username = None

with st.sidebar:
    st.subheader("Thông tin hệ thống")
    st.write("Mô hình: InsightFace `buffalo_l` (CPU)")
    st.write("Embedding: 512 chiều")
    st.write("Random Projection: 128 chiều")
    st.write("BioHashing: 128 bit")
    st.caption("Ảnh webcam không lưu xuống ổ đĩa; chỉ lưu mẫu sinh trắc học. Khóa lưu riêng để mô phỏng kịch bản rò rỉ.")

mode = st.radio("Điều hướng", ["Đăng ký", "Xác thực", "Cấp lại template", "Kiểm tra lưu trữ"], horizontal=True)

if mode == "Đăng ký":
    st.subheader("Đăng ký khuôn mặt")
    username = st.text_input("Tên tài khoản (3–32 ký tự: chữ, số, _ hoặc -)", value="user01").strip()
    if username != st.session_state.current_enroll_username:
        st.session_state.current_enroll_username = username
        st.session_state.enroll_samples = []
        st.session_state.enroll_hashes = set()
        st.session_state.enroll_camera_counter += 1

    st.write(f"Số ảnh đã thêm: **{len(st.session_state.enroll_samples)}/5**")
    st.progress(len(st.session_state.enroll_samples) / 5)
    valid_username = bool(USER_PATTERN.fullmatch(username))
    already_exists = valid_username and account_path(username).is_file()
    if not valid_username:
        st.error("Tên tài khoản phải dài 3–32 ký tự, chỉ gồm chữ, số, _ hoặc -.")
    elif already_exists:
        st.info("Tài khoản này đã được đăng ký. Hãy vào mục Xác thực.")
    else:
        st.caption("Chụp lần lượt 5 ảnh; thay đổi nhẹ góc nhìn. Mỗi lần chụp hãy bấm **Thêm ảnh**.")
        photo = st.camera_input("Chụp ảnh đăng ký", key=f"enroll_camera_{st.session_state.enroll_camera_counter}")
        c1, c2 = st.columns(2)
        with c1:
            add = st.button("Thêm ảnh", disabled=len(st.session_state.enroll_samples) >= 5 or photo is None, use_container_width=True)
        with c2:
            reset = st.button("Làm lại", use_container_width=True)
        if reset:
            st.session_state.enroll_samples = []
            st.session_state.enroll_hashes = set()
            st.session_state.enroll_camera_counter += 1
            st.rerun()
        if add:
            raw = photo.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in st.session_state.enroll_hashes:
                st.warning("Đã thêm ảnh này. Hãy chụp ảnh mới.")
            else:
                try:
                    with st.spinner("Đang trích xuất embedding..."):
                        embedding = extract_embedding(raw, face_model())
                    st.session_state.enroll_samples.append(embedding)
                    st.session_state.enroll_hashes.add(digest)
                    st.session_state.enroll_camera_counter += 1
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

        if len(st.session_state.enroll_samples) == 5:
            if st.button("Hoàn tất đăng ký", type="primary", use_container_width=True):
                try:
                    with st.spinner("Đang tạo 3 mẫu và lưu các thư mục độc lập..."):
                        info = enroll(username, st.session_state.enroll_samples)
                    st.success(f"Đã lưu mẫu của {info['user']} phiên bản v{info['version']}.")
                    st.session_state.enroll_samples = []
                    st.session_state.enroll_hashes = set()
                    try:
                        with st.spinner("Đang hiệu chỉnh ngưỡng demo từ LFW có sẵn..."):
                            info = calibrate(username)
                        st.success("Đã hiệu chỉnh ngưỡng demo cho 3 phương pháp từ dữ liệu LFW.")
                    except Exception as e:
                        st.warning(
                            "Đã đăng ký thành công nhưng chưa hiệu chỉnh được ngưỡng từ LFW. "
                            f"Chi tiết: {e}"
                        )
                except Exception as e:
                    st.error(f"Không lưu được mẫu: {e}")

elif mode == "Xác thực":
    st.subheader("Xác thực khuôn mặt")
    accounts = list_accounts()
    if not accounts:
        st.info("Chưa có tài khoản. Hãy đăng ký trước.")
    else:
        username = st.selectbox("Tài khoản muốn xác thực", accounts)
        current_version = read_account(username)["version"]
        st.caption(f"Phiên bản đang xác thực: v{current_version}")
        st.caption("Một lần chụp mới được dùng để kiểm tra riêng cả 3 mẫu tham chiếu.")
        photo = st.camera_input("Chụp ảnh mới để xác thực", key="verify_camera")
        if st.button("Xác thực", type="primary", disabled=photo is None):
            try:
                with st.spinner("Đang phát hiện khuôn mặt và so sánh..."):
                    x = extract_embedding(photo.getvalue(), face_model())
                    results = verify(username, x)
                digest = hashlib.sha256(photo.getvalue()).hexdigest()
                st.session_state["last_verification"] = (username, digest, results, read_account(username)["version"])
            except Exception as e:
                st.error(str(e))
        last = st.session_state.get("last_verification")
        current_digest = None if photo is None else hashlib.sha256(photo.getvalue()).hexdigest()
        if (last is not None and len(last) == 4 and last[0] == username and last[1] == current_digest and last[3] == current_version):
            labels = {
                "baseline": "Baseline — cosine",
                "random_projection": "Random Projection — cosine",
                "biohashing": "BioHashing — Hamming",
            }
            for method in METHODS:
                r = last[2][method]
                if r["accepted"] is True:
                    verdict = "✅ CHẤP NHẬN"
                elif r["accepted"] is False:
                    verdict = "❌ TỪ CHỐI"
                else:
                    verdict = "⚠️ CHƯA CÓ NGƯỠNG"
                c1, c2 = st.columns([2, 1])
                c1.metric(labels[method], f"{r['score']:.4f}")
                c2.write(verdict)
                c2.caption("Ngưỡng: " + ("—" if r["threshold"] is None else f"{r['threshold']:.4f}"))
            st.info(
                "Ngưỡng được hiệu chỉnh trên LFW để minh họa (FMR mục tiêu 0,1%), "
                "không phải hiệu chỉnh độc lập trên ảnh webcam. Kết quả không dùng "
                "để bảo vệ tài khoản thật."
            )

elif mode == "Cấp lại template":
    render_renewal(face_model)

else:
    st.subheader("4. Các tệp mẫu đã tạo")
    accounts = list_accounts()
    if not accounts:
        st.info("Chưa có tài khoản.")
    else:
        for name in accounts:
            info = read_account(name)
            with st.expander(f"{name} — phiên bản {info['version']}", expanded=True):
                for method in METHODS:
                    rel = info["methods"][method]["template"]
                    arr = np.load(ROOT / rel, allow_pickle=False)
                    st.code(f"{rel}    shape={arr.shape}    dtype={arr.dtype}")
                st.caption("Khóa được tách khỏi storage/, trong config/keys/. Không hiển thị giá trị khóa.")
                if info.get("calibration") is not None:
                    st.caption("Đã hiệu chỉnh ngưỡng demo từ LFW.")
    st.code(str(ROOT / "storage"), language=None)

st.divider()
