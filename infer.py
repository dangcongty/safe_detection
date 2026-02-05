from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.utils.cv import read_image

model_path = "runs/detect/runs/train18/weights/best.pt"

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=model_path,
    confidence_threshold=0.25,
    device="cuda:0",  # or 'cuda:0'
    
)

result = get_sliced_prediction(
    "data/03022026/stream_1/03_02_2026_09_23_47_b7f47e0f.jpg",
    detection_model,
    slice_height=640,
    slice_width=640,
    overlap_height_ratio=0.5,
    overlap_width_ratio=0.5,
    verbose = 2
)
result.export_visuals(export_dir="results/",
                      text_size = 0,
                      rect_th = 1)
