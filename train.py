from ultralytics import YOLO

def main():
    # Load the pre-trained Small model (good balance of speed and accuracy)
    print("Loading YOLOv8s model...")
    model = YOLO('yolov8s.pt') 

    # Train the model
    print("Starting training...")
    results = model.train(
        data='data.yaml',      # Path to the data configuration file
        epochs=100,            # Number of training epochs
        time=2.5,              # MAX training time in hours (will stop safely after 2.5 hours)
        imgsz=640,             # Image size
        batch=8,               # Lowered to 8 to comfortably fit in RTX 3060 6GB VRAM
        device=0,              # Force GPU usage
        name='fire_detection'  # Name of the experiment folder
    )
    
    print("Training complete! Best weights are saved in runs/detect/fire_detection/weights/best.pt")
    
    # Optional: validate the model on test set after training
    metrics = model.val()
    print(f"Mean Average Precision (mAP50-95): {metrics.box.map}")

if __name__ == '__main__':
    # Required for Windows multiprocessing with PyTorch/Ultralytics
    from multiprocessing import freeze_support
    freeze_support()
    main()
