from ultralytics import YOLO

def main():
    model = YOLO('best.pt')
    metrics = model.val(data='data.yaml', verbose=True)
    
    print("\n\n--- METRICS SUMMARY ---")
    print(f"Overall mAP50: {metrics.box.map50}")
    print(f"Overall mAP50-95: {metrics.box.map}")
    
    # Class wise metrics
    names = model.names
    
    for i, c in enumerate(metrics.box.classes):
        class_name = names[c]
        p = metrics.box.p[i]
        r = metrics.box.r[i]
        map50 = metrics.box.map50[i]
        map50_95 = metrics.box.map[i]
        
        print(f"Class: {class_name}")
        print(f"  Precision: {p}")
        print(f"  Recall: {r}")
        print(f"  mAP50: {map50}")
        print(f"  mAP50-95: {map50_95}")

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
