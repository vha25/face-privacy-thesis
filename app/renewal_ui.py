"""Streamlit UI for the local template-renewal experiment."""

import hashlib

import streamlit as st

from biometric_core import list_accounts, read_account, renew_template
from face_engine import extract_embedding


def render_renewal(face_model):
    st.subheader("3. Mô phỏng rò rỉ và cấp lại template")

    st.caption(
        "Thực nghiệm Renewability / Revocability. "
        "Phiên bản cũ được giữ làm đối chứng."
    )

    accounts = list_accounts()
    if not accounts:
        st.info("Chưa có tài khoản để cấp lại.")
        return

    username = st.selectbox(
        "Tài khoản cần cấp lại",
        accounts,
        key="renew_username",
    )

    info = read_account(username)
    version = int(info["version"])
    target = (username, version)

    if st.session_state.get("renew_target") != target:
        st.session_state["renew_target"] = target
        st.session_state["renew_samples"] = []
        st.session_state["renew_hashes"] = set()
        st.session_state["renew_incident"] = None
        st.session_state["renew_camera_counter"] = (
            st.session_state.get("renew_camera_counter", 0) + 1
        )

    st.info(f"Tài khoản: {username} | Phiên bản hiện hành: v{version}")

    for old in info.get("history", []):
        st.write(
            f"Phiên bản v{old['version']}: "
            f"{'Đã thu hồi' if old['status'] == 'revoked' else old['status']}"
        )

    success = st.session_state.get("renew_success")
    if success == (username, version):
        st.success(
            f"Đã cấp lại v{version}. "
            "Các phiên bản cũ không còn được verify() sử dụng."
        )

    if st.button(
        f"⚠️ Mô phỏng rò rỉ phiên bản v{version}",
        use_container_width=True,
    ):
        st.session_state["renew_incident"] = target
        st.rerun()

    if st.session_state.get("renew_incident") != target:
        st.caption(
            "Chọn mô phỏng rò rỉ để bắt đầu quy trình cấp lại. "
            "Thao tác này không thay đổi dữ liệu."
        )
        return

    st.warning(
        f"Giả định template v{version} đã bị lộ. "
        "Hãy thu nhận 5 ảnh mới để tạo phiên bản thay thế."
    )

    samples = st.session_state["renew_samples"]
    st.write(f"Số ảnh đã thu nhận: {len(samples)}/5")
    st.progress(len(samples) / 5)

    photo = st.camera_input(
        "Chụp ảnh cấp lại template",
        key=f"renew_camera_{st.session_state['renew_camera_counter']}",
    )

    c1, c2 = st.columns(2)

    with c1:
        add = st.button(
            "➕ Thêm ảnh",
            disabled=photo is None or len(samples) >= 5,
            use_container_width=True,
            key="renew_add",
        )

    with c2:
        reset = st.button(
            "Xóa ảnh đang chuẩn bị",
            use_container_width=True,
            key="renew_reset",
        )

    if reset:
        st.session_state["renew_samples"] = []
        st.session_state["renew_hashes"] = set()
        st.session_state["renew_camera_counter"] += 1
        st.rerun()

    if add:
        raw = photo.getvalue()
        digest = hashlib.sha256(raw).hexdigest()

        if digest in st.session_state["renew_hashes"]:
            st.warning("Ảnh này đã được thêm. Hãy chụp ảnh khác.")
        else:
            try:
                with st.spinner("Đang trích xuất embedding..."):
                    embedding = extract_embedding(raw, face_model())

                st.session_state["renew_samples"].append(embedding)
                st.session_state["renew_hashes"].add(digest)
                st.session_state["renew_camera_counter"] += 1
                st.rerun()

            except Exception as exc:
                st.error(f"Không xử lý được ảnh: {exc}")

    if len(samples) == 5:
        st.caption(
            f"Chuẩn bị cấp v{version + 1}: "
            "tạo khóa RP/BioHashing mới và hiệu chỉnh ngưỡng."
        )

        if st.button(
            f"🔄 Cấp lại template v{version + 1}",
            type="primary",
            use_container_width=True,
            key="renew_submit",
        ):
            try:
                with st.spinner("Đang tạo và kích hoạt phiên bản mới..."):
                    updated = renew_template(username, samples)

                st.session_state["renew_success"] = (
                    username, updated["version"]
                )
                st.session_state.pop("last_verification", None)
                st.rerun()

            except Exception as exc:
                st.error(f"Cấp lại thất bại: {exc}")
