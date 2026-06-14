# Hybrid Architecture for Wildfire and Smoke Detection: YOLOv8 and HSV-based Heuristics

## 1. Introduction
The Territory Project employs a dual-engine computer vision architecture for the robust detection of active fires and smoke plumes. By integrating state-of-the-art Deep Learning (YOLOv8) with a deterministic, physics-inspired heuristic fallback system, the pipeline guarantees high-confidence detection under nominal conditions while ensuring absolute fault tolerance in resource-constrained or offline scenarios.

This document details the datasets, training methodologies, model variants, and the exact code implementations that power this hybrid detection engine.

---

## 2. Deep Learning Engine: YOLOv8

The primary detection engine utilizes fine-tuned variants of the YOLOv8 (You Only Look Once, version 8) object detection architecture.

### 2.1 Base Models vs. Fine-Tuned Fire Models
The project directory maintains two distinct model sets:
* **`wildfire-detection/general-models/`**: Contains the foundational, COCO-pretrained weights provided by Ultralytics (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`). These serve as the initialization checkpoints prior to transfer learning.
* **`wildfire-detection/fire-models/`**: Contains the proprietary, fine-tuned weights (`fire_n.pt`, `fire_s.pt`, `fire_m.pt`, `fire_l.pt`). These models have successfully learned the morphological and structural features of fire and smoke.

**Scalability and Performance:**
The architecture scales across four sizes to accommodate various deployment hardware (from edge drone hardware to cloud servers):
1. **Nano (n)**: ~6.2 MB. Achieves an impressive `mAP50 of 0.79`. Ideal for real-time edge inference.
2. **Small (s)**: ~22.5 MB. A balanced approach for standard GPU hardware.
3. **Medium (m)**: ~52 MB. High precision for complex backgrounds.
4. **Large (l)**: ~87.6 MB. The most complex model. 

*Observation:* Despite the Large model containing approximately 21 times the parameters of the Nano model, it only yielded a marginal `mAP50` improvement of `+0.03`. Thus, the Nano/Small variants are predominantly favored for production to optimize the latency-to-accuracy ratio.

### 2.2 Dataset and Training Methodology
The models were trained exclusively on the **D-Fire Dataset**, a specialized dataset heavily curated for aerial and terrestrial wildfire imagery. 

* **Composition**: 
  * Total Images: 21,517
  * Train Split: 15,499 images (after reserving 10% for validation)
  * Validation Split: 1,722 images
  * Test Split: 4,306 images
* **Classes**: `0: smoke`, `1: fire`

**Training Hyperparameters:**
The YOLOv8 models were subjected to rigorous training with the following strategic hyperparameters aimed at preventing overfitting:
* **Epochs**: 200 (with an early-stopping patience of 20 epochs based on precision metrics).
* **Optimizer**: Adam
* **Learning Rate**: Cosine annealing (`cos_lr=True`), starting at `lr0=0.0001` and decaying to `lrf=0.00001`.
* **Resolution**: `imgsz=640`
* **Batch Size**: 64 (requiring substantial VRAM, executed via multi-processing `workers=8`).

*Results:* The network converged efficiently, with early stopping typically triggering around epoch 130.

### 2.3 YOLO Inference Implementation
In `detector.py`, the `detect()` method dynamically processes bounding box coordinate data, calculates confidence thresholds, and visually differentiates between fire (Red boxes) and smoke (Gray boxes).

```python
results = self.model(image_np, conf=conf_threshold)
result = results[0]

for box in result.boxes:
    coords = box.xyxy[0].tolist()
    x1, y1, x2, y2 = map(int, coords)
    label = result.names[int(box.cls[0])]
    
    # Visual Differentiation
    color = (200, 200, 200) if 'smoke' in label.lower() else (255, 0, 0)
    
    # Area Estimation for severity metrics
    fire_pixels += ((x2 - x1) * (y2 - y1))
```

---

## 3. Heuristic Engine: HSV Color Space Analysis

To ensure 100% operational uptime—even if model weights fail to load, dependencies are missing, or the user forces computational efficiency—the system employs an Advanced Heuristic Fallback Engine.

This engine abandons spatial convolutions in favor of strict HSV (Hue, Saturation, Value) color thresholding and morphological topology extraction.

### 3.1 Spectral Masking (Fire and Smoke)
Fire and smoke exhibit highly specific signatures in the HSV color space. The code establishes multi-range spectral masks to isolate these elements from complex terrestrial backgrounds.

**Fire Masking:**
Fire spans the red, orange, and yellow spectrums. Because Red wraps around the 180-degree Hue boundary in OpenCV, the engine utilizes a tripartite mask:
1. `[0, 120, 180]` to `[10, 255, 255]` (Lower Red/Orange)
2. `[170, 120, 180]` to `[180, 255, 255]` (Upper Red)
3. `[11, 150, 200]` to `[30, 255, 255]` (Yellow/Orange)

**Smoke Masking:**
Smoke is notoriously difficult due to cloud and road similarities. The engine enforces a strict low-saturation, medium-brightness threshold:
* `[0, 0, 150]` to `[180, 60, 255]`

```python
# Fire mask composition
fire_mask = cv2.bitwise_or(mask1, mask2)
fire_mask = cv2.bitwise_or(fire_mask, mask3)

# Smoke mask
smoke_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)
```

### 3.2 Morphological Refinement
To eliminate noise (e.g., a single red leaf or a white car), the masks undergo mathematical morphology using a 5x5 kernel. EROSION (`cv2.erode`) strips away isolated noise pixels, while DILATION (`cv2.dilate`) reconstructs and expands the dense, surviving core of the fire/smoke.

### 3.3 Contour Extraction and Spatial Merging
After isolating the binary masks, the system calculates external contours. To prevent micro-detections, it enforces strict area thresholds (Area > 50 for Fire, Area > 200 for Smoke).

A defining feature of this heuristic engine is its **Greedy Merging Algorithm** (`merge_boxes`). Wildfires are rarely a single uniform block; they are fragmented. The algorithm groups nearby isolated bounding boxes into unified macro-zones if their euclidean distance falls below `75 pixels`. 

```python
# Distance calculation between bounding box centers/edges
dx = max(0, max(cx1, ox1) - min(cx2, ox2))
dy = max(0, max(cy1, oy1) - min(cy2, oy2))
dist = np.sqrt(dx*dx + dy*dy)

if dist < distance_threshold:
    # Merge boxes by taking the global min/max boundaries
    cx1, cy1 = min(cx1, ox1), min(cy1, oy1)
    cx2, cy2 = max(cx2, ox2), max(cy2, oy2)
    
    # Priority Overriding: Fire dictates the classification over Smoke
    if current['label'] == 'Fire' or other['label'] == 'Fire':
        current['label'] = 'Fire'
        current['color'] = (255, 0, 0) 
```
*Design Note:* The merge logic implements **Label Priority**. If a smoke bounding box overlaps or merges with a fire bounding box, the entire resulting macro-box is escalated to a "Fire" classification, reflecting the highest operational threat level.

---

## 4. Conclusion
The architecture in `detector.py` provides a highly resilient detection pipeline. The YOLOv8 models, trained on the extensive D-Fire dataset, provide exceptional predictive precision and recall. Conversely, the HSV Heuristic fallback ensures that regardless of hardware limitations or software exceptions, the drone can continue to identify and aggregate critical thermal and smoke signatures based on fundamental optical physics.
