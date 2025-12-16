import cv2
import numpy as np

def salt_pepper_noise_color(image, prob):
    noisy = image.copy()
    h, w, c = image.shape
    num_noise = int(prob * h * w)

    for _ in range(num_noise // 2):
        i = np.random.randint(0, h)
        j = np.random.randint(0, w)
        noisy[i, j] = [255, 255, 255]

    for _ in range(num_noise // 2):
        i = np.random.randint(0, h)
        j = np.random.randint(0, w)
        noisy[i, j] = [0, 0, 0]

    return noisy

img = cv2.imread("data/Pemandangan.jpg")
noisy1 = salt_pepper_noise_color(img, 0.01)
noisy2 = salt_pepper_noise_color(noisy1, 0.05)

cv2.imwrite("output/sp_color_lvl1.png", noisy1)
cv2.imwrite("output/sp_color_lvl2.png", noisy2)
