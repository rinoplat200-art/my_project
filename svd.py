import io
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from skimage.metrics import structural_similarity as ssim



def svd_bytes(U, S, VT, set_k):
    data = {}
    for i in range(len(set_k)):
        k = int(set_k[i])
        data[f"U{i}"]  = U[i, :, :k].astype(np.float32)    
        data[f"S{i}"]  = S[i, :k].astype(np.float32)        
        data[f"VT{i}"] = VT[i, :k, :].astype(np.float32)    
    buf = io.BytesIO()           
    np.savez(buf, **data)         
    return buf.getvalue()         


#xữ lý ảnh thành ma trận
def decompose(channel):
    U, S, VT = np.linalg.svd(channel, full_matrices=False)
    return U, S, VT
def prepare(file_bytes, mode):
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img)

    if mode == "Gray":
        A = np.array(img.convert("L"))
        channel = np.array([A])
        original = A
    else:
        A = np.array(img.convert(mode))
        channel = np.transpose(A,(2, 0, 1))
        original = np.array(img.convert("RGB"))
    U, S, VT = decompose(channel)
    return U, S, VT, original #matrix_img, RGB


#tạo ảnh từ K
def reconstruct_rgb(U, S, VT, set_k):
    list_img_K = []
    for i in range(len(set_k)):
        k = int(set_k[i])
        img_k = (U[i, :, :k] * S[i, :k]) @ VT[i, :k, :]
        img_k = np.clip(np.rint(img_k), 0, 255).astype(np.uint8)
        list_img_K.append(img_k)
    if len(list_img_K) == 1:
        return list_img_K[0]
    return np.stack(list_img_K, axis = 2)

def image_display(U, S, VT, set_k, mode):
    if mode == "YCbCr":
        return inverse(U, S, VT, set_k)        
    return reconstruct_rgb(U, S, VT, set_k)    



#hàm nghịch đão YCb
def inverse(U, S, VT, set_k):
    return np.array(Image.fromarray(reconstruct_rgb(U, S, VT, set_k), "YCbCr").convert("RGB"))
    
def ssim_img(U, S, VT, original, set_k, mode):
    img = reconstruct_rgb(U, S, VT, set_k) 
    if mode == "YCbCr":
        img = inverse(U, S, VT, set_k)
        return ssim(original, img, data_range=255, channel_axis=-1)
    if img.ndim == 3:
        return ssim(original, img, data_range=255, channel_axis=-1)
    return ssim(original, img, data_range=255)

    

def matrix_channel_k(U, S, VT, original, mode, k_user, gap_ssim = 0.05, n= 9):
    k_user = np.asarray(k_user)          
    base_ssim = ssim_img(U, S, VT, original, k_user, mode)
    result = [k_user]

    for direction in (1, -1):  
        start_step = 0
        last_ssim = base_ssim
        while len(result) < n:
            step = find_next_step(U, S, VT, original, mode, k_user, direction, start_step, last_ssim, gap_ssim)
            if step is None:
                break
            k_new = k_user + direction * step
            result.append(k_new)
            start_step = step                                   
            last_ssim = ssim_img(U, S, VT, original, k_new, mode)
    result = np.array(result)
    return result[np.argsort(result.sum(axis=1))]
    

def find_next_step(U, S, VT, original, mode, k_user, direction, start_step, last_ssim, gap_ssim):
    k_max = S.shape[1]
    if direction == 1:
        max_step = k_max - np.max(k_user)
    else:
        max_step = np.min(k_user) - 1 

    def du_chenh(step):
        k_test = k_user + direction * step
        return abs(ssim_img(U, S, VT, original, k_test, mode) - last_ssim) >= gap_ssim

    low = start_step            
    jump = 1
    while True:
        high = min(start_step + jump, max_step) 
        if high <= low:                           
            return None
        if du_chenh(high):                        
            break
        if high == max_step:                       
            return None
        low = high
        jump *= 2
    while high - low > 1:
            mid = (low + high) // 2
            if du_chenh(mid):
                high = mid           
            else:
                low = mid           
    return high
    









    







    


