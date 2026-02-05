import os
from pathlib import Path

import cv2
import numpy as np


def yolo_to_xyxy(label, img_w, img_h):
    cls, cx, cy, w, h = label
    cx, cy = cx * img_w, cy * img_h
    w, h = w * img_w, h * img_h
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return int(cls), x1, y1, x2, y2


def sliding_window_yolo(
    img_dir,
    label_dir,
    out_img_dir,
    out_label_dir,
    window_size=640,
    stride=480,
    iou_threshold=0.3
):
    Path(out_img_dir).mkdir(parents=True, exist_ok=True)
    Path(out_label_dir).mkdir(parents=True, exist_ok=True)

    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    for img_name in img_files:
        img_path = os.path.join(img_dir, img_name)
        label_path = os.path.join(label_dir, img_name.rsplit('.', 1)[0] + '.txt')

        if not os.path.exists(label_path):
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        labels = np.loadtxt(label_path).reshape(-1, 5)

        for y in range(0, max(h - window_size, 0) + 1, stride):
            for x in range(0, max(w - window_size, 0) + 1, stride):

                crop = img[y:y + window_size, x:x + window_size]
                new_labels = []

                for label in labels:
                    cls, bx1, by1, bx2, by2 = yolo_to_xyxy(label, w, h)

                    # intersection
                    ix1 = max(bx1, x)
                    iy1 = max(by1, y)
                    ix2 = min(bx2, x + window_size)
                    iy2 = min(by2, y + window_size)

                    iw = max(0, ix2 - ix1)
                    ih = max(0, iy2 - iy1)
                    inter = iw * ih
                    box_area = (bx2 - bx1) * (by2 - by1)

                    if box_area == 0 or inter / box_area < iou_threshold:
                        continue

                    # normalize lại theo window
                    nx1 = (ix1 - x) / window_size
                    ny1 = (iy1 - y) / window_size
                    nx2 = (ix2 - x) / window_size
                    ny2 = (iy2 - y) / window_size

                    ncx = (nx1 + nx2) / 2
                    ncy = (ny1 + ny2) / 2
                    nw = nx2 - nx1
                    nh = ny2 - ny1

                    if nw <= 0 or nh <= 0:
                        continue

                    new_labels.append(
                        f"{cls} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}"
                    )

                if len(new_labels) > 0 or (np.random.rand() > 0.95):
                    save_name = f"{img_name.rsplit('.',1)[0]}_{x}_{y}"
                    cv2.imwrite(os.path.join(out_img_dir, save_name + ".jpg"), crop)
                    with open(os.path.join(out_label_dir, save_name + ".txt"), "w") as f:
                        f.write("\n".join(new_labels))

if __name__ == '__main__':
    # Thực thi
    ver = 'V3'
    img_raw = f"data/yolo/{ver}/images"
    label_raw = f"data/yolo/{ver}/labels"
    img_out = f"./data/yolo/{ver}/sliding/images"
    label_out = f"./data/yolo/{ver}/sliding/labels"

    sliding_window_yolo(img_raw, label_raw, img_out, label_out, window_size=640, stride=320)
    print("Hoàn thành việc cắt ảnh!")