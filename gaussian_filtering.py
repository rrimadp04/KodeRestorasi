import cv2
import numpy as np

def filter_gray(img, k, mode):
    pad = k//2
    padded = np.pad(img, pad, mode='edge')
    h, w = img.shape
    out = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+k, j:j+k].flatten()
            if mode == "mean":
                out[i,j] = np.mean(window)
            elif mode == "median":
                out[i,j] = np.median(window)
            elif mode == "min":
                out[i,j] = np.min(window)
            elif mode == "max":
                out[i,j] = np.max(window)
    return out

img = cv2.imread("output/gauss_color_lvl2.png", cv2.IMREAD_GRAYSCALE)

cv2.imwrite("output/gauss_median.png", filter_gray(img,3,"median"))
cv2.imwrite("output/gauss_mean.png", filter_gray(img,3,"mean"))
