import cv2
import numpy as np

img_color = cv2.imread("data/Pemandangan.jpg").astype(np.float32) / 255
img_gray = cv2.cvtColor(cv2.imread("data/Pemandangan.jpg"), cv2.COLOR_BGR2GRAY)
img_gray = img_gray.astype(np.float32) / 255

mean = 0
var1, var2 = 0.01, 0.05

noise1 = np.random.normal(mean, np.sqrt(var1), img_color.shape)
noise2 = np.random.normal(mean, np.sqrt(var2), img_color.shape)

cv2.imwrite("output/gauss_color_lvl1.png", np.clip(img_color+noise1,0,1)*255)
cv2.imwrite("output/gauss_color_lvl2.png", np.clip(img_color+noise2,0,1)*255)
