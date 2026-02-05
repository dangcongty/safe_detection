import os
from glob import glob

import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.utils.cv import read_image
from tqdm import tqdm


class Streamer:
    def __init__(self):
        
        self.model_path = "runs/detect/runs/train22/weights/best.pt"
        self.detection_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=self.model_path,
            confidence_threshold=0.2,
            device="cuda:0",
        )

        self.colors = {
            0: [255, 0, 0],
            1: [0, 0, 255],
            3: [0, 255, 0]
        }
    def _predict_file(self, file):
        result = get_sliced_prediction(
            file,
            self.detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.5,
            overlap_width_ratio=0.5,
            verbose = 0
        )
        return result
    
    @staticmethod
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0

        areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
        areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
        return inter / float(areaA + areaB - inter)
    
    def _write_video(self, frames, output = "output.mp4"):
        # ===== SAVE VIDEO =====
        if len(frames) > 0:
            h, w, _ = frames[0].shape
            fps = 15
            out_path = os.path.join('./results', output)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            for frame in frames:
                video_writer.write(frame)

            video_writer.release()
            print("Saved video:", out_path)

    def _stream_folder(self, folder):
        img_paths = glob(f"{folder}/*.jpg")
        img_paths = sorted(img_paths, key=os.path.getctime)[:500]
        vis = []

        for path in tqdm(img_paths):
            stats = {
                "person with helmet": 0,
                "person without helmet": 0,
            }
            persons = []
            helmets = []
            nohelmets = []
            result = self._predict_file(path)
            img = cv2.cvtColor(np.array(result.image), cv2.COLOR_RGB2BGR)
            for res in result.object_prediction_list:
                x1, y1, x2, y2 = np.array(res.bbox.box).astype(int)
                c_id = res.category.id
                
                label = res.category.name
                if label == "person":
                    persons.append([x1, y1, x2, y2])
                elif label == "helmet":
                    helmets.append([x1, y1, x2, y2])
                elif label == "no-helmet":
                    nohelmets.append([x1, y1, x2, y2])

            for p in persons:
                x1, y1, x2, y2 = p

                # vùng đầu = 1/3 trên
                head_box = [x1, y1, x2, y1 + (y2 - y1)//3]

                has_helmet = False
                has_nohelmet = False

                for hb in helmets:
                    if self.iou(head_box, hb) > 0.05:
                        has_helmet = True

                for nhb in nohelmets:
                    if self.iou(head_box, nhb) > 0.05:
                        has_nohelmet = True

                if has_helmet:
                    stats["person with helmet"] += 1
                    color = (0,255,0)
                    label_text = "person with helmet"
                elif has_nohelmet:
                    stats["person without helmet"] += 1
                    color = (0,0,255)
                    label_text = "person without helmet"
                else:
                    color = (0,255,255)
                    label_text = "unknown"

                # vẽ bbox person
                cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
                cv2.putText(img, label_text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
            y_offset = 25
            for k, v in stats.items():
                cv2.putText(img, f"{k}: {v}",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA)
                y_offset += 30

            vis.append(img)

        self._write_video(vis, output='stream0.mp4')

if __name__ == '__main__':
    streamer = Streamer()
    streamer._stream_folder('data/03022026_realtime/stream_0')