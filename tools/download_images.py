import json
import os
from urllib.parse import urlparse

import requests


def download(ver):
    LABEL_STUDIO_URL = "http://localhost:8080"
    PROJECT_ID = 1
    PERSONAL_ACCESS_TOKEN = "c3277b4ad049f4515d1ebe3c6be76177fddeae3e"

    SAVE_DIR = f"data/yolo/{ver}/images"
    os.makedirs(SAVE_DIR, exist_ok=True)

    headers = {
    "Authorization": f"Token {PERSONAL_ACCESS_TOKEN}"
}

# 1️⃣ Lấy danh sách task trong projectdata/yolo/images data/yolo/labels data/yolo/sliding
    tasks_url = f"{LABEL_STUDIO_URL}/api/projects/{PROJECT_ID}/tasks"
    response = requests.get(tasks_url, headers=headers)
    response.raise_for_status()

    tasks = response.json()

    print(f"Found {len(tasks)} tasks")

    with open(f'data/yolo/V4/project-1-at-2026-02-03-17-28-1e9e58ce.json', 'r') as f:
        data = json.load(f)


# 2️⃣ Duyệt từng task để tải ảnh
    for dta in data:
        image_path = dta['data']['image']
        filename = os.path.basename(urlparse(image_path).path)
        save_path = os.path.join(SAVE_DIR, filename)

    # 3️⃣ URL tải ảnh (media API)
        image_url = f"{LABEL_STUDIO_URL}{image_path}"

        r = requests.get(image_url, headers=headers, stream=True)
        r.raise_for_status()

        with open(save_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

        print(f"Downloaded: {save_path}")

# download()
