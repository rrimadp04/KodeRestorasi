import cv2
import numpy as np

def mse(a,b):
    return np.mean((a-b)**2)

def median_filter(img,k):
    pad = k//2
    padded = np.pad(img,pad,mode='edge')
    h,w = img.shape
    out = np.zeros_like(img)
    for i in range(h):
        for j in range(w):
            out[i,j] = np.median(padded[i:i+k,j:j+k])
    return out

original = cv2.imread("output/Pemandangan.jpg_Gray_asli.png",0)
noisy = cv2.imread("output/sp_gray_lvl2.png",0)

filtered = median_filter(noisy,3)
cv2.imwrite("output/sp_gray_median.png", filtered)

print("MSE Median =", mse(original, filtered))
