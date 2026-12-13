import numpy as np
from PIL import Image

duong_dan = r"D:\do_an_1\dn\Đồ Án 1\tai_tao_anh\vidu_RGB_k50-50-50.npz"

z = np.load(duong_dan)
kenh = []
for i in range(len(z.files) // 3):           
    A_k = (z[f"U{i}"] * z[f"S{i}"]) @ z[f"VT{i}"]
    kenh.append(np.clip(np.rint(A_k), 0, 255).astype(np.uint8))

anh = np.stack(kenh, axis=2) if len(kenh) == 3 else kenh[0]
Image.fromarray(anh).show()