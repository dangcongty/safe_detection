from ultralytics import YOLO

# model = YOLO("runs/detect/runs/train18/weights/best.pt")
model = YOLO("yolo26l.pt")
results = model.train(data="/mnt/workspace/safe_detection/data/yolo/data.yaml", 
                      epochs=500, 
                      batch = 16,
                      imgsz = 1280,
                      device = [0, 1],
                      workers = 16,
                      classes = [0, 1, 3],
                      project = 'runs',)
