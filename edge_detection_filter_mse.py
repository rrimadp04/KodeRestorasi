print("=== PROGRAM MULAI ===")

import cv2
import numpy as np
import os

# =========================
# FILTERING
# =========================

def median_filter(image, ksize=3):
    return cv2.medianBlur(image, ksize)

def mean_filter(image, ksize=3):
    kernel = np.ones((ksize, ksize), np.float32) / (ksize * ksize)
    return cv2.filter2D(image, -1, kernel)

# =========================
# EDGE DETECTION
# =========================

def roberts_edge(image):
    rx = np.array([[1, 0], [0, -1]], np.float32)
    ry = np.array([[0, 1], [-1, 0]], np.float32)
    gx = cv2.filter2D(image.astype(np.float32), -1, rx)
    gy = cv2.filter2D(image.astype(np.float32), -1, ry)
    return np.clip(np.sqrt(gx**2 + gy**2), 0, 255).astype(np.uint8)

def prewitt_edge(image):
    px = np.array([[-1,0,1],[-1,0,1],[-1,0,1]], np.float32)
    py = np.array([[-1,-1,-1],[0,0,0],[1,1,1]], np.float32)
    gx = cv2.filter2D(image.astype(np.float32), -1, px)
    gy = cv2.filter2D(image.astype(np.float32), -1, py)
    return np.clip(np.sqrt(gx**2 + gy**2), 0, 255).astype(np.uint8)

def sobel_edge(image):
    sx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], np.float32)
    sy = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], np.float32)
    gx = cv2.filter2D(image.astype(np.float32), -1, sx)
    gy = cv2.filter2D(image.astype(np.float32), -1, sy)
    return np.clip(np.sqrt(gx**2 + gy**2), 0, 255).astype(np.uint8)

def frei_chen_edge(image):
    s2 = np.sqrt(2)
    fx = np.array([[1,0,-1],[s2,0,-s2],[1,0,-1]], np.float32) / (2+s2)
    fy = np.array([[1,s2,1],[0,0,0],[-1,-s2,-1]], np.float32) / (2+s2)
    gx = cv2.filter2D(image.astype(np.float32), -1, fx)
    gy = cv2.filter2D(image.astype(np.float32), -1, fy)
    return np.clip(np.sqrt(gx**2 + gy**2), 0, 255).astype(np.uint8)

def apply_all_edges(image):
    return {
        "Roberts": roberts_edge(image),
        "Prewitt": prewitt_edge(image),
        "Sobel": sobel_edge(image),
        "Frei-Chen": frei_chen_edge(image)
    }

# =========================
# MSE
# =========================

def compute_mse(a, b):
    return np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)

# =========================
# MAIN
# =========================

base_dir = os.path.join(os.path.dirname(__file__), "Gambar-Asli")

gray = cv2.imread(os.path.join(base_dir, "grayscale.png"), 0)
sp = cv2.imread(os.path.join(base_dir, "salt&pepper.png"), 0)
gauss = cv2.imread(os.path.join(base_dir, "gaussian.png"), 0)

if gray is None or sp is None or gauss is None:
    raise FileNotFoundError("Pastikan semua gambar ada di folder Gambar-Asli")

# FILTERING
sp_filtered = median_filter(sp)
gauss_filtered = mean_filter(gauss)

cv2.imwrite("saltpepper_median.jpg", sp_filtered)
cv2.imwrite("gaussian_mean.jpg", gauss_filtered)

# EDGE DETECTION
edge_gray = apply_all_edges(gray)
edge_sp = apply_all_edges(sp)
edge_sp_filt = apply_all_edges(sp_filtered)

edge_gauss = apply_all_edges(gauss)
edge_gauss_filt = apply_all_edges(gauss_filtered)

operators = ["Roberts", "Prewitt", "Sobel", "Frei-Chen"]

# =========================
# TABEL MSE SALT & PEPPER
# =========================

print("\nTABEL MSE EDGE - SALT & PEPPER")
print("-" * 75)
print("{:<12} {:>28} {:>28}".format(
    "Operator", "Noise", "Restorasi Filter Median"
))
print("-" * 75)

for op in operators:
    mse_noise = compute_mse(edge_gray[op], edge_sp[op])
    mse_filt = compute_mse(edge_gray[op], edge_sp_filt[op])
    print("{:<12} {:>28.2f} {:>28.2f}".format(op, mse_noise, mse_filt))

print("-" * 75)

# =========================
# TABEL MSE GAUSSIAN
# =========================

print("\nTABEL MSE EDGE - GAUSSIAN")
print("-" * 75)
print("{:<12} {:>28} {:>28}".format(
    "Operator", "Noise", "Restorasi Filter Mean"
))
print("-" * 75)

for op in operators:
    mse_noise = compute_mse(edge_gray[op], edge_gauss[op])
    mse_filt = compute_mse(edge_gray[op], edge_gauss_filt[op])
    print("{:<12} {:>28.2f} {:>28.2f}".format(op, mse_noise, mse_filt))

print("-" * 75)

print("\n✓ PROGRAM SELESAI")