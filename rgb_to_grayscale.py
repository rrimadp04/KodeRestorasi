import cv2

files = ["Objek.jpg", "Pemandangan.jpg"]

for f in files:
    img = cv2.imread(f"data/{f}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f"output/{f}_Gray.png", gray)
    cv2.imwrite(f"output/{f}_Gray_asli.png", gray)
