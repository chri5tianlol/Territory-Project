import cv2
import numpy as np
from PIL import Image

class FireDetector:
    def __init__(self, model_path=None):
        self.model = None
        if model_path:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_path)
            except Exception as e:
                print(f"Could not load YOLO model: {e}")
                print("Falling back to heuristic detection.")

    def detect(self, image_pil, conf_threshold=0.25, force_heuristic=False):
        """
        Detects fire in an image.
        Returns:
            annotated_image: PIL Image with bounding boxes
            detections: List of dicts {'box': [x1, y1, x2, y2], 'class': 'fire', 'conf': float}
            fire_mask_pixels: Count of pixels considered 'fire' (for area calc)
            mode: String indicating logic used ("YOLO AI" or "Heuristic Color")
        """
        image_np = np.array(image_pil)
        
        if self.model and not force_heuristic:
            results = self.model(image_np, conf=conf_threshold)
            result = results[0]  # First image
            
            detections = []
            fire_pixels = 0 # YOLO doesn't give pixel count easily, we'll estimate or use box area
            
            # Manual Plotting to ensure correct colors (RGB) and visibility
            annotated_img = image_np.copy()
            
            for box in result.boxes:
                # box.xyxy is [x1, y1, x2, y2]
                coords = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, coords)
                
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = result.names[cls_id]
                
                detections.append({
                    'box': coords,
                    'class': label,
                    'conf': conf
                })
                
                # Estimate area
                w = x2 - x1
                h = y2 - y1
                fire_pixels += (w * h)
                
                # Draw Box (Red for Fire, Gray for Smoke)
                # Image is RGB. cv2 writes (C1, C2, C3). 
                # Fire = (255, 0, 0) [Red], Smoke = (200, 200, 200) [Gray]
                if 'smoke' in label.lower():
                    color = (200, 200, 200)
                else:
                    color = (255, 0, 0)
                
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
                
                # Draw Label
                label_text = f"{label} {conf:.2f}"
                t_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                cv2.rectangle(annotated_img, (x1, y1 - t_size[1] - 5), (x1 + t_size[0], y1), color, -1) # Text background
                cv2.putText(annotated_img, label_text, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2) # Black text

            return Image.fromarray(annotated_img), detections, fire_pixels, "YOLO AI"

        # Fallback
        img, dets, pix = self.heuristic_detect(image_np)
        return img, dets, pix, "Heuristic Color"

    def heuristic_detect(self, image_np):
        """
        Advanced Heuristic Detection:
        1. Detects Fire (Red/Orange/Yellow)
        2. Detects Smoke (White/Gray with low saturation)
        3. Merges nearby bounding boxes to form cohesive 'zones'
        """
        # Convert to HSV
        hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
        
        # --- 1. FIRE MASKS ---
        # Range 1: Red/Orange (Lower red)
        lower_red1 = np.array([0, 120, 180])
        upper_red1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        
        # Range 2: Red/Orange (Upper red - wrapping around 180)
        lower_red2 = np.array([170, 120, 180])
        upper_red2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        
        # Range 3: Yellow/Orange
        lower_orange = np.array([11, 150, 200])
        upper_orange = np.array([30, 255, 255])
        mask3 = cv2.inRange(hsv, lower_orange, upper_orange)
        
        fire_mask = cv2.bitwise_or(mask1, mask2)
        fire_mask = cv2.bitwise_or(fire_mask, mask3)
        
        # --- 2. SMOKE MASKS ---
        # Smoke is usually low saturation, medium-high value (gray/white)
        # We need to be careful not to pick up background like roads/clouds too easily.
        # This is a strict smoke filter.
        lower_smoke = np.array([0, 0, 150])       # Low saturation, some brightness
        upper_smoke = np.array([180, 60, 255])    # Greyscale colors
        
        smoke_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)
        
        # Refine masks
        kernel = np.ones((5,5), np.uint8)
        
        # Fire refinement
        fire_mask = cv2.erode(fire_mask, kernel, iterations=1)
        fire_mask = cv2.dilate(fire_mask, kernel, iterations=2)
        
        # Smoke refinement
        smoke_mask = cv2.erode(smoke_mask, kernel, iterations=1)
        smoke_mask = cv2.dilate(smoke_mask, kernel, iterations=2)
        
        # Combine pixel counts for area (Smoke implies fire area potentially)
        # We'll treat smoke as part of the "Danger Area" for calculation
        combined_mask = cv2.bitwise_or(fire_mask, smoke_mask)
        total_danger_pixels = cv2.countNonZero(combined_mask)
        
        # Finds contours
        # Fire
        contours_fire, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Smoke
        contours_smoke, _ = cv2.findContours(smoke_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        raw_boxes = []
        
        # Collect all valid boxes
        for cnt in contours_fire:
            if cv2.contourArea(cnt) > 50:
                x, y, w, h = cv2.boundingRect(cnt)
                raw_boxes.append({'box': [x, y, x + w, y + h], 'label': 'Fire', 'color': (0, 0, 255)}) # BGR Red

        for cnt in contours_smoke:
            if cv2.contourArea(cnt) > 200: # Smoke usually larger
                x, y, w, h = cv2.boundingRect(cnt)
                raw_boxes.append({'box': [x, y, x + w, y + h], 'label': 'Smoke', 'color': (128, 128, 128)}) # Gray

        # --- 3. MERGE BOXES ---
        merged_boxes = self.merge_boxes(raw_boxes, distance_threshold=75)
        
        annotated_img = image_np.copy()
        
        final_detections = []
        for det in merged_boxes:
            x1, y1, x2, y2 = det['box']
            label = det['label']
            color = det['color']
            
            # Draw
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(annotated_img, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            final_detections.append({
                'box': [x1, y1, x2, y2],
                'class': label.lower(),
                'conf': 1.0
            })
                           
        return Image.fromarray(annotated_img), final_detections, total_danger_pixels

    def merge_boxes(self, boxes, distance_threshold=50):
        """
        Simple greedy merging of nearby rectangles.
        """
        if not boxes:
            return []

        # Convert to center format [cx, cy, w, h] for easier distance calc, but keep simple for now
        # We will iterate and merge overlapping or close boxes
        
        # Sort by position to potentially speed up (optional, skipping for simplicity)
        
        merged = []
        while boxes:
            current = boxes.pop(0)
            cx1, cy1, cx2, cy2 = current['box']
            
            changed = True
            while changed:
                changed = False
                # Check against all others
                rest_idx = 0
                while rest_idx < len(boxes):
                    other = boxes[rest_idx]
                    ox1, oy1, ox2, oy2 = other['box']
                    
                    # Calculate distance between rectangles
                    # 0 if overlapping
                    dx = max(0, max(cx1, ox1) - min(cx2, ox2))
                    dy = max(0, max(cy1, oy1) - min(cy2, oy2))
                    dist = np.sqrt(dx*dx + dy*dy)
                    
                    if dist < distance_threshold:
                        # Merge them
                        cx1 = min(cx1, ox1)
                        cy1 = min(cy1, oy1)
                        cx2 = max(cx2, ox2)
                        cy2 = max(cy2, oy2)
                        
                        # Label priority: Fire > Smoke
                        if current['label'] == 'Fire' or other['label'] == 'Fire':
                            current['label'] = 'Fire'
                            current['color'] = (255, 0, 0) # Make it Red (RGB) - wait, OpenCV is BGR usually, but we are using RGB for st.image
                            # Correction: PIL/Streamlit logic here uses RGB usually if we pass Image, but existing code used cv2 BGR conventions for drawing
                            # Let's align on standard RGB for display or BGR for cv2
                            # The previous code returned Image.fromarray(annotated_img)
                            # If input is image_np (from PIL -> np.array), it is RGB.
                            # So cv2.rectangle needs RGB color tuple.
                            current['color'] = (255, 0, 0) # RED
                        
                        current['box'] = [cx1, cy1, cx2, cy2]
                        # Remove the merged box
                        boxes.pop(rest_idx)
                        changed = True
                    else:
                        rest_idx += 1
            
            merged.append(current)
            
        return merged
