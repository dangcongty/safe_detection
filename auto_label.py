import io

import numpy as np
import requests
from fastapi import FastAPI, File, Request, UploadFile
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

app = FastAPI()

# Load model 1 lần khi start server
model_path = "runs/detect/runs/train19/weights/best.pt"

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=model_path,
    confidence_threshold=0.3,
    device="cuda:0"  # hoặc cpu
)
LABEL_STUDIO_URL = "http://localhost:8080"
PROJECT_ID = 1
PERSONAL_ACCESS_TOKEN = "c3277b4ad049f4515d1ebe3c6be76177fddeae3e"

headers = {
    "Authorization": f"Token {PERSONAL_ACCESS_TOKEN}"
}

def sahi_to_labelstudio(result, width, height):
    predictions = []

    for obj in result.object_prediction_list:
        bbox = obj.bbox.to_xywh()  # x, y, w, h
        label = obj.category.name

        x = bbox[0] / width * 100
        y = bbox[1] / height * 100
        w = bbox[2] / width * 100
        h = bbox[3] / height * 100

        predictions.append({
            "from_name": "label",
            "to_name": "image",
            "type": "rectanglelabels",
            "value": {
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "rectanglelabels": [label]
            },
            "score": float(obj.score.value) 
        })

    return predictions

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/setup")
def setup():
    return {"status": "setup done"}


@app.post("/predict")
async def predict(request: Request):
    body = await request.json()

    task = body["tasks"][0]
    image_url = task["data"]["image"]

    # Tải ảnh từ URL label studio
    full_image_url = f"{LABEL_STUDIO_URL}{image_url}"
    response = requests.get(full_image_url, headers=headers, stream=True)
    image = Image.open(io.BytesIO(response.content)).convert("RGB")
    np_image = np.array(image)

    result = get_sliced_prediction(
        np_image,
        detection_model,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.5,
        overlap_width_ratio=0.5,
    )

    h, w, _ = np_image.shape
    preds = sahi_to_labelstudio(result, w, h)

    print(len(preds))
    return {
        "results": [{  # Đổi thành "results" (có 's')
            "result": preds,
            "score": 0.9,
            "model_version": "sahi-yolo-v1"
        }]
    }