"""
Chạy 2 thực nghiệm cho Chương 3 của báo cáo.

    Thực nghiệm 1: ảnh hưởng của k đến chất lượng và dung lượng (24 ảnh Kodak + cameraman)
    Thực nghiệm 2: so sánh RGB và YCbCr khi cùng tổng số giá trị suy biến (24 ảnh Kodak)

Dùng chung các hàm của demo (svd.py trong cùng thư mục). Kết quả số được lưu vào thư mục ket_qua/,
hình được lưu vào thư mục ảnh Chương 3 của báo cáo.

Cách chạy:   python thuc_nghiem.py
"""
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
THU_MUC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THU_MUC)
import svd  # noqa: E402  (svd.py của demo, cùng thư mục)

ANH = os.path.join(THU_MUC, "..", "image")
KET_QUA = os.path.join(THU_MUC, "ket_qua")
HINH = r"D:/do_an_1/dn/Đồ Án 1/Đồ Án 1/Chapter_3/Images_c3"
os.makedirs(KET_QUA, exist_ok=True)
os.makedirs(HINH, exist_ok=True)

K_LIST = [1, 5, 10, 20, 50, 100, 200, 300]
MODES = ["Gray", "RGB", "YCbCr"]
BUDGETS = [30, 60, 120, 240]          # tổng số giá trị suy biến của 3 kênh (Thực nghiệm 2)


def to_display(img, mode):
    """Đưa ảnh về dạng hiển thị: YCbCr -> RGB (giống hàm inverse của demo), các chế độ khác giữ nguyên."""
    if mode == "YCbCr":
        return np.array(Image.fromarray(img, "YCbCr").convert("RGB"))
    return img


# ----------------------------------------------------------------------------
# Hàm dùng chung
# ----------------------------------------------------------------------------
def doc_anh(duong_dan, mode):
    """Trả về (U, S, VT, ảnh gốc dạng hiển thị). Ảnh gốc = ảnh đã chuyển chế độ, chưa nén."""
    img = Image.open(duong_dan)
    if mode == "Gray":
        A = np.array(img.convert("L"))
        channel = np.array([A])
    else:
        A = np.array(img.convert(mode))
        channel = np.transpose(A, (2, 0, 1))
    U, S, VT = svd.decompose(channel)
    return U, S, VT, to_display(A, mode)


def chi_so(U, S, VT, original, k_vec, mode):
    """Tính các chỉ số cho một bộ k."""
    k_vec = np.asarray(k_vec)
    C, m, n = U.shape[0], U.shape[1], VT.shape[2]
    img = to_display(svd.reconstruct_rgb(U, S, VT, k_vec), mode)

    s2 = S ** 2
    E = [s2[c, :k_vec[c]].sum() / s2[c].sum() for c in range(C)]
    err = [np.sqrt(max(0.0, 1 - e)) for e in E]

    ch_axis = -1 if original.ndim == 3 else None
    from skimage.metrics import structural_similarity as ssim
    s = float(ssim(original, img, data_range=255, channel_axis=ch_axis))

    phan_tu = float(np.sum(k_vec) * (m + n + 1) / (C * m * n))
    return {
        "E_tb": float(np.mean(E)), "Error_tb": float(np.mean(err)),
        "SSIM": s,
        "phan_tu_pct": 100 * phan_tu, "byte_pct": 400 * phan_tu,   # float32: 4 byte mỗi số
    }


def danh_sach_anh():
    ds = [(f"kodim{i:02d}", os.path.join(ANH, "kodak", f"kodim{i:02d}.png"), MODES) for i in range(1, 25)]
    ds.append(("cameraman", os.path.join(ANH, "cameraman", "cameraman.png"), ["Gray"]))
    return ds


# ----------------------------------------------------------------------------
# Thực nghiệm 1
# ----------------------------------------------------------------------------
def tn1_mot_anh(muc):
    ten, duong_dan, modes = muc
    dong = []
    sigma = {}
    for mode in modes:
        U, S, VT, original = doc_anh(duong_dan, mode)
        if ten in ("cameraman", "kodim23"):
            sigma[mode] = S.copy()
        for k in K_LIST:
            if k > S.shape[1]:
                continue
            r = chi_so(U, S, VT, original, [k] * S.shape[0], mode)
            r.update({"anh": ten, "mode": mode, "k": k})
            dong.append(r)
    return dong, ten, sigma


# ----------------------------------------------------------------------------
# Thực nghiệm 2
# ----------------------------------------------------------------------------
def tn2_mot_anh(muc):
    ten, duong_dan, _ = muc
    dong = []
    cau_hinh = {
        "RGB (1:1:1)": ("RGB", lambda b: [b // 3] * 3),
        "YCbCr (1:1:1)": ("YCbCr", lambda b: [b // 3] * 3),
        "YCbCr (2:1:1)": ("YCbCr", lambda b: [b // 2, b // 4, b // 4]),
        "YCbCr (4:1:1)": ("YCbCr", lambda b: [2 * b // 3, b // 6, b // 6]),
    }
    du_lieu = {mode: doc_anh(duong_dan, mode) for mode in ("RGB", "YCbCr")}
    for nhan, (mode, chia) in cau_hinh.items():
        U, S, VT, original = du_lieu[mode]
        for b in BUDGETS:
            k_vec = chia(b)
            r = chi_so(U, S, VT, original, k_vec, mode)
            r.update({"anh": ten, "cau_hinh": nhan, "tong_k": b, "k": str(k_vec)})
            dong.append(r)
    return dong


# ----------------------------------------------------------------------------
# Hình
# ----------------------------------------------------------------------------
def ve_hinh(df1, df2, sigma):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})

    # Hình 1: suy giảm giá trị suy biến và năng lượng tích lũy (biểu đồ đường, trục thường)
    cam_s = sigma["cameraman"]["Gray"][0]
    kod_s = sigma["kodim23"]["RGB"][0]                     # kênh R của kodim23
    i = np.arange(1, 51)                                   # chỉ vẽ 50 giá trị đầu cho dễ nhìn
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for nhan, s_, mau in [("cameraman", cam_s, "black"), ("kodim23 (kênh R)", kod_s, "tab:red")]:
        ax[0].plot(i, 100 * s_[:50] / s_[0], "o-", color=mau, ms=3, lw=1.2, label=nhan)
        ax[1].plot(i, 100 * np.cumsum(s_[:50] ** 2) / np.sum(s_ ** 2), "o-", color=mau, ms=3, lw=1.2, label=nhan)
    ax[0].set_xlabel("Thứ tự giá trị suy biến i"); ax[0].set_ylabel("σᵢ so với σ₁ (%)")
    ax[0].set_title("(a) Độ lớn của 50 giá trị suy biến đầu"); ax[0].set_ylim(0, 100)
    ax[1].set_xlabel("Số giá trị suy biến giữ lại k"); ax[1].set_ylabel("Năng lượng giữ lại E(k) (%)")
    ax[1].set_title("(b) Tỷ lệ năng lượng giữ lại"); ax[1].set_ylim(85, 100)
    for a_ in ax:
        a_.grid(alpha=.3); a_.legend(fontsize=9); a_.set_xlim(0, 51)
    fig.tight_layout(); fig.savefig(os.path.join(HINH, "tn1_sigma.png"), dpi=200); plt.close(fig)

    # Hình 2: (a) SSIM theo k — biểu đồ đường; (b) dung lượng theo k — biểu đồ cột
    kod = df1[df1.anh.str.startswith("kodim")]
    ssim_kodak = kod[kod["mode"] == "RGB"].groupby("k")["SSIM"].mean()
    ssim_cam = df1[df1.anh == "cameraman"].set_index("k")["SSIM"]
    vi_tri = np.arange(len(K_LIST))                        # các giá trị k đặt cách đều trên trục ngang
    nhan_k = [str(k) for k in K_LIST]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(vi_tri, ssim_kodak[K_LIST].values, "o-", color="tab:red", lw=1.5, label="Kodak (trung bình 24 ảnh, RGB)")
    ax[0].plot(vi_tri, ssim_cam[K_LIST].values, "s--", color="black", lw=1.5, label="cameraman")
    for x, y in zip(vi_tri, ssim_kodak[K_LIST].values):
        ax[0].annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="tab:red")
    ax[0].set_xticks(vi_tri); ax[0].set_xticklabels(nhan_k)
    ax[0].set_xlabel("Số giá trị suy biến giữ lại k"); ax[0].set_ylabel("SSIM (mức độ tương đồng)")
    ax[0].set_title("(a) Chất lượng ảnh theo k"); ax[0].set_ylim(0.4, 1.02); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)

    m, n = 512, 768                                        # kích thước ảnh Kodak
    byte = np.array([400 * k * (m + n + 1) / (m * n) for k in K_LIST])
    mau_cot = ["tab:green" if b_ <= 100 else "tab:red" for b_ in byte]
    cot = ax[1].bar(vi_tri, byte, color=mau_cot, width=0.6)
    for c, b_ in zip(cot, byte):
        ax[1].text(c.get_x() + c.get_width() / 2, b_ + 6, f"{b_:.0f}%", ha="center", fontsize=8)
    ax[1].axhline(100, color="black", lw=1.2, ls="--")
    ax[1].text(-0.4, 108, "bằng ảnh gốc (100%)", fontsize=8)
    ax[1].set_xticks(vi_tri); ax[1].set_xticklabels(nhan_k)
    ax[1].set_xlabel("Số giá trị suy biến giữ lại k"); ax[1].set_ylabel("Dung lượng so với ảnh gốc (%)")
    ax[1].set_title("(b) Dung lượng dữ liệu SVD theo k (ảnh Kodak)"); ax[1].set_ylim(0, 430); ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(HINH, "tn1_ssim_dungluong.png"), dpi=200); plt.close(fig)

    # Hình 3: so sánh trực quan
    for ten, duong_dan, mode in [("cameraman", os.path.join(ANH, "cameraman", "cameraman.png"), "Gray"),
                                 ("kodim23", os.path.join(ANH, "kodak", "kodim23.png"), "RGB")]:
        U, S, VT, original = doc_anh(duong_dan, mode)
        cac_k = [5, 20, 50, 100]
        fig, ax = plt.subplots(1, 5, figsize=(12, 2.9 if mode == "Gray" else 2.2))
        ax[0].imshow(original, cmap="gray" if mode == "Gray" else None, vmin=0, vmax=255); ax[0].set_title("Ảnh gốc")
        for a, k in zip(ax[1:], cac_k):
            kv = [k] * S.shape[0]
            img = to_display(svd.reconstruct_rgb(U, S, VT, kv), mode)
            r = chi_so(U, S, VT, original, kv, mode)
            a.imshow(img, cmap="gray" if mode == "Gray" else None, vmin=0, vmax=255)
            a.set_title(f"k = {k}\nSSIM {r['SSIM']:.3f} · {r['byte_pct']:.0f}% byte", fontsize=9)
        for a in ax:
            a.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(HINH, f"tn1_truc_quan_{ten}.png"), dpi=200); plt.close(fig)

    ve_hinh_tn2(df2, plt)


def ve_hinh_tn2(df2, plt):
    """Hai hình của Thực nghiệm 2: biểu đồ cột (số liệu trung bình 24 ảnh) và so sánh trực tiếp trên kodim23."""
    # Hình 4: SSIM của ba cách chia k khi cùng tổng k — biểu đồ cột
    ba_cach = [("RGB (1:1:1)", "RGB (chia đều)", "tab:red"),
               ("YCbCr (1:1:1)", "YCbCr (chia đều)", "#84b9f3"),
               ("YCbCr (4:1:1)", "YCbCr (4:1:1)", "#1757ac")]
    byte = df2[df2.cau_hinh == "RGB (1:1:1)"].groupby("tong_k")["byte_pct"].mean()
    vi_tri = np.arange(len(BUDGETS))
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for j, (cau_hinh, nhan, mau) in enumerate(ba_cach):
        tb = df2[df2.cau_hinh == cau_hinh].groupby("tong_k")["SSIM"].mean()[BUDGETS].values
        cot = ax.bar(vi_tri + (j - 1) * 0.27, tb, width=0.25, color=mau, label=nhan)
        ax.bar_label(cot, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(vi_tri); ax.set_xticklabels([f"{b}\n({byte[b]:.0f}% ảnh gốc)" for b in BUDGETS])
    ax.set_xlabel("Tổng k của ba kênh (dung lượng dữ liệu SVD)"); ax.set_ylabel("SSIM trung bình (24 ảnh Kodak)")
    ax.set_ylim(0, 1); ax.grid(alpha=.3, axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(HINH, "tn2_rgb_ycbcr.png"), dpi=200); plt.close(fig)

    # Hình 5: nhìn trực tiếp kodim23 nén theo ba cách với cùng tổng k = 60; hàng dưới phóng to vùng khung vàng
    tong, (x, y, w, h) = 60, (100, 170, 210, 140)
    duong_dan = os.path.join(ANH, "kodak", "kodim23.png")
    cac_anh = [("Ảnh gốc", np.array(Image.open(duong_dan).convert("RGB")))]
    for nhan, mode, kv in [("RGB (chia đều)", "RGB", [tong // 3] * 3),
                           ("YCbCr (chia đều)", "YCbCr", [tong // 3] * 3),
                           ("YCbCr (4:1:1)", "YCbCr", [2 * tong // 3, tong // 6, tong // 6])]:
        U, S, VT, original = doc_anh(duong_dan, mode)
        r = chi_so(U, S, VT, original, kv, mode)
        img = to_display(svd.reconstruct_rgb(U, S, VT, kv), mode)
        cac_anh.append((f"{nhan}\nk = ({kv[0]}, {kv[1]}, {kv[2]}) · SSIM {r['SSIM']:.3f}", img))
    fig, ax = plt.subplots(2, 4, figsize=(9, 3.6))
    for j, (tieu_de, img) in enumerate(cac_anh):
        ax[0, j].imshow(img); ax[0, j].set_title(tieu_de, fontsize=8.5)
        ax[0, j].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="yellow", lw=1.3))
        ax[1, j].imshow(img[y:y + h, x:x + w], interpolation="nearest")
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(HINH, "tn2_truc_quan_kodim23.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ds = danh_sach_anh()
    t = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        kq1 = list(ex.map(tn1_mot_anh, ds))
        kq2 = list(ex.map(tn2_mot_anh, ds[:24]))
    df1 = pd.DataFrame([d for dong, _, _ in kq1 for d in dong])
    sigma = {ten: s for _, ten, s in kq1 if s}
    df2 = pd.DataFrame([d for dong in kq2 for d in dong])
    df1.to_csv(os.path.join(KET_QUA, "tn1.csv"), index=False)
    df2.to_csv(os.path.join(KET_QUA, "tn2.csv"), index=False)
    print(f"TN1 + TN2 xong sau {time.time() - t:.0f} giây", flush=True)

    ve_hinh(df1, df2, sigma)
    print("Đã vẽ hình", flush=True)

