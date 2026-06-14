import numpy as np
from PIL import Image
from detector import FireDetector
import utils

# 1. Create a dummy test image (Black background with a Red/Orange square)
print("Creating test image...")
img_array = np.zeros((400, 400, 3), dtype=np.uint8)
# Draw a fire rectangle (Orange-ish) - Box 1
img_array[100:200, 100:200] = [255, 100, 0] 
# Draw another fire rectangle nearby - Box 2 (Should be merged)
img_array[210:250, 110:150] = [255, 30, 0]

# Draw Smoke (Gray)
img_array[50:90, 300:350] = [200, 200, 200]

image = Image.fromarray(img_array)

image.save("test_fire_image.png")
print("Test image saved.")

# 2. Test Detector
print("Testing Detector...")
detector = FireDetector()
annotated_img, detections, fire_pixels = detector.detect(image)

print(f"Detections found: {len(detections)}")
for d in detections:
    print(f" - {d}")

print(f"Fire Pixels: {fire_pixels}")

# 3. Test Area Calculation
print("Testing Area Calc...")
gsd = utils.calculate_ground_sample_distance(100, 80, 400)
area = utils.calculate_fire_area(fire_pixels, gsd)
print(f"GSD: {gsd:.4f} m/px")
print(f"Estimated Area: {area:.2f} m²")

if len(detections) > 0 and fire_pixels > 0:
    print("SUCCESS: Detection logic works!")
else:
    print("FAILURE: No fire detected in test image.")
