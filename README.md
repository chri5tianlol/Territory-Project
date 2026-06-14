# Aerial Hybrid Wildfire Detection Using YOLOv8 and Heuristic Image Processing
*Part of the TERRITORY Project by Interreg IPA South Adriatic Programme.*

Territory is an advanced, real-time drone dashboard and computer vision system for detecting active wildfires and smoke plumes. It employs a **dual-engine architecture** combining state-of-the-art Deep Learning (YOLOv8) with a deterministic, physics-inspired heuristic fallback system (HSV analysis) to ensure maximum reliability in critical situations.

## Features
- **Cinematic Streamlit Dashboard**: A dark-themed, highly responsive UI with radar sweeps, live metrics, and interactive maps.
- **Dual-Engine Detection**:
  - *Primary*: Fine-tuned YOLOv8 models (`yolov8n` / `yolov8s`) trained on the D-Fire Dataset.
  - *Fallback*: Strict HSV (Hue, Saturation, Value) color thresholding and morphological topology extraction via OpenCV.
- **Geospatial Intelligence**: Calculates Ground Sample Distance (GSD), active fire footprint area, and maps detections using drone EXIF GPS metadata.
- **Drone Simulation**: Includes tools to simulate drone feeds for testing detection logic.

## Project Structure
- `app.py`: The main Streamlit dashboard and user interface.
- `detector.py`: Core detection engine containing the `FireDetector` class (YOLO inference + HSV Heuristics).
- `utils.py`: Geospatial and logic utilities (GSD, EXIF extraction, Folium mapping, etc.).
- `simulate_drone_image.py`: Script to generate or simulate drone test images.
- `TRAINING.md`: Detailed guide on dataset preparation and retraining the YOLO models.
- `YOLO_HEURISTICS.md`: In-depth documentation covering the algorithmic choices for the dual-engine architecture.
- `fire_records.json`: Local persistence for active fire coordinates.

## Installation & Setup

1. **Clone the repository** (or download the source code):
   ```bash
   git clone <repository-url>
   cd "Territory Project"
   ```

2. **Set up a Virtual Environment** (Recommended):
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   Ensure you have Python 3.8+ installed.
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If you plan to train models, ensure you have PyTorch installed with CUDA support.*

4. **Model Weights**:
   The system automatically looks for `best.pt` (the fine-tuned YOLOv8 weights) in the root directory. If missing, it will attempt to fallback to standard weights or the HSV engine.

## Usage

**To launch the Territory Command Dashboard:**
```bash
streamlit run app.py
```
This will open the web interface in your default browser (usually at `http://localhost:8501`). From the dashboard, you can upload drone imagery and monitor real-time detections and telemetry.

## Documentation
- For details on how the detection engine works (YOLOv8 and HSV masks), see [YOLO_HEURISTICS.md](./YOLO_HEURISTICS.md).
- For instructions on fine-tuning your own models with the D-Fire dataset, see [TRAINING.md](./TRAINING.md).

## Publication & Data
All code, datasets, and fine-tuned YOLO models associated with this project have been officially published and are freely available on Zenodo:
- **Zenodo Repository**: [https://zenodo.org/records/20689047](https://zenodo.org/records/20689047)

## Acknowledgments
This project builds upon and utilizes the following open-source resources:
- **D-Fire Dataset**: The images used for training and testing are sourced from the [D-Fire Dataset](https://github.com/gaia-solutions-on-demand/DFireDataset) by gaia-solutions-on-demand.
- **Pre-trained Models**: Foundational YOLOv8 fire detection research, methodology, and pre-trained model checkpoints were adapted from [AlimTleuliyev/wildfire-detection](https://github.com/AlimTleuliyev/wildfire-detection).

## License
MIT License
