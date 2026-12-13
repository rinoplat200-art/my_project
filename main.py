import io
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import svd

JPEG_QUALITY = 90

st.set_page_config(
    page_title="SVD Image Compression",
    layout="wide"
)

st.title("Nén ảnh bằng SVD")


# 1. UPLOAD ẢNH
uploaded_file = st.file_uploader(
    "Thêm file",
    type=["jpg", "jpeg", "png"]
)


# 2. SAU KHI UPLOAD → CHỌN MODE
if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()
    img = Image.open(io.BytesIO(file_bytes))

    st.write(f"Mode ảnh gốc: {img.mode}")

    # Nếu ảnh gốc là Gray
    if img.mode == "L":
        mode = "Gray"
    else:
        mode = st.radio(
            "Chế độ xử lý",
            ["RGB", "Gray", "YCbCr"],
            horizontal=True
        )

    U, S, VT, original = svd.prepare(file_bytes, mode)
    m, n = U.shape[1], VT.shape[2]

    # 3. GIỚI HẠN K
    max_k = min(m, n)
    st.write(f"Kích thước ảnh: {m} × {n} — số giá trị suy biến mỗi kênh: {max_k}")

    if mode == "Gray":
        k_gray = st.slider("k - Gray", 1, max_k, min(100, max_k))
        k_user = np.array([k_gray])

    elif mode == "RGB":
        kR = st.slider("kR - Red", 1, max_k, min(100, max_k))
        kG = st.slider("kG - Green", 1, max_k, min(100, max_k))
        kB = st.slider("kB - Blue", 1, max_k, min(100, max_k))
        k_user = np.array([kR, kG, kB])

    elif mode == "YCbCr":
        kY = st.slider("kY - Độ sáng", 1, max_k, min(150, max_k))
        kCb = st.slider("kCb - Màu Cb", 1, max_k, min(50, max_k))
        kCr = st.slider("kCr - Màu Cr", 1, max_k, min(50, max_k))
        k_user = np.array([kY, kCb, kCr])


    C = len(k_user)
    raw_size = C * m * n          
    st.caption(
        f"Ảnh gốc: {C * m * n:,} phần tử — dung lượng {raw_size / 1024:.1f} KB"
    )

    compress_btn = st.button(
        "Nén ảnh",
        type="primary"
    )
    if compress_btn:
        with st.spinner("Đang tìm các mức nén..."):
            list_k = svd.matrix_channel_k(U, S, VT, original, mode, k_user, gap_ssim=0.05, n=9)

        
        st.subheader("Ảnh gốc")
        col_goc, _ = st.columns([1, 2])          # ảnh gốc chiếm 1/3 chiều ngang
        with col_goc:
            st.image(original, width="stretch",
                     caption=f"Ảnh gốc — {raw_size / 1024:.1f} KB ({C * m * n:,} phần tử)")

        st.subheader(f"Ảnh sau khi nén ({len(list_k)} mức)")
        cols = st.columns(3)
        for i, k_values in enumerate(list_k):
            img_k = svd.image_display(U, S, VT, k_values, mode)
            score = svd.ssim_img(U, S, VT, original, k_values, mode)

            # Số phần tử cần lưu: mỗi kênh lưu U_k (m·k), σ (k), V_kᵀ (k·n)
            so_phan_tu = int(np.sum(k_values) * (m + n + 1))

            # Dung lượng thật: gói U_k, σ, V_kᵀ (float32) thành tệp .npz rồi đo số byte
            npz = svd.svd_bytes(U, S, VT, k_values)
            dung_luong = len(npz)
            ti_le = dung_luong / raw_size * 100        # % so với ảnh gốc chưa nén

            nhan = " ⭐" if np.array_equal(k_values, k_user) else ""
            canh_bao = " ⚠ lớn hơn ảnh gốc" if dung_luong > raw_size else ""
            with cols[i % 3]:
                st.image(img_k, width="stretch",
                         caption=f"Ảnh {i + 1}{nhan} — k = {k_values.tolist()} — giống {score * 100:.1f}%")
                st.caption(
                    f"Phần tử lưu: {so_phan_tu:,} ({so_phan_tu / (C * m * n) * 100:.1f}% ảnh gốc)\n"
                    f"Dung lượng: {dung_luong / 1024:.1f} KB ({ti_le:.1f}% ảnh gốc){canh_bao}"
                )
                # Nút tải dữ liệu nén (U_k, σ, V_kᵀ). on_click="ignore": bấm tải không làm trang chạy lại
                ten = f"anh{i + 1}_k{'-'.join(str(int(x)) for x in k_values)}"
                st.download_button("⬇ Tải dữ liệu SVD (.npz)", npz,
                                   file_name=f"{ten}.npz", mime="application/octet-stream",
                                   key=f"npz{i}", on_click="ignore")
    