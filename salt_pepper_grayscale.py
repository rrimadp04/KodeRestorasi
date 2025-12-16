import cv2
import numpy as np

def sp_gray(img, prob):
    noisy = img.copy()
    h, w = img.shape
    num = int(prob*h*w)

    for _ in range(num//2):
        noisy[np.random.randint(h), np.random.randint(w)] = 255
    for _ in range(num//2):
        noisy[np.random.randint(h), np.random.randint(w)] = 0
    return noisy

img = cv2.imread("output/Pemandangan.jpg_Gray.png", cv2.IMREAD_GRAYSCALE)

cv2.imwrite("output/sp_gray_lvl1.png", sp_gray(img,0.01))
cv2.imwrite("output/sp_gray_lvl2.png", sp_gray(img,0.05))
