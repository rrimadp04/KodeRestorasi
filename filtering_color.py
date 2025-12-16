import cv2
import numpy as np

def pad_image(img, pad):
    return np.pad(img, ((pad,pad),(pad,pad),(0,0)), mode='edge')

def apply_filter(img, k, mode):
    pad = k // 2
    padded = pad_image(img, pad)
    h, w, c = img.shape
    output = np.zeros_like(img)

    for ch in range(c):
        for i in range(h):
            for j in range(w):
                window = padded[i:i+k, j:j+k, ch].flatten()
                if mode == "min":
                    output[i,j,ch] = np.min(window)
                elif mode == "max":
                    output[i,j,ch] = np.max(window)
                elif mode == "median":
                    output[i,j,ch] = np.median(window)
                elif mode == "mean":
                    output[i,j,ch] = np.mean(window)
    return output

img = cv2.imread("output/sp_color_lvl2.png")

cv2.imwrite("output/color_min.png", apply_filter(img,3,"min"))
cv2.imwrite("output/color_max.png", apply_filter(img,3,"max"))
cv2.imwrite("output/color_median.png", apply_filter(img,3,"median"))
cv2.imwrite("output/color_mean.png", apply_filter(img,3,"mean"))
