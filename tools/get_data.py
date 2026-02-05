import multiprocessing as mp
import os
from datetime import datetime
from uuid import uuid4

import cv2

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"


def rtsp_process(rtsp_url, stream_id, skip_frame=1, out_root="output"):
    # thư mục cho từng RTSP
    stream_dir = os.path.join(out_root, f"stream_{stream_id}")
    os.makedirs(stream_dir, exist_ok=True)

    print(f"[PID {os.getpid()}] Stream {stream_id} start")

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print(f"[Stream {stream_id}] Không mở được RTSP")
        return

    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[Stream {stream_id}] Mất kết nối")
            break

        frame_idx += 1

        if frame_idx % skip_frame != 0:
            continue

        # timestamp theo format dd_mm_yyyy_hh_mm_ss
        ts = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
        img_path = os.path.join(stream_dir, f"{ts}_{str(uuid4()).split('-')[0]}.jpg")

        cv2.imwrite(img_path, frame)
        saved += 1

        if saved % 50 == 0:
            print(f"[Stream {stream_id}] Saved {saved} images")

    cap.release()
    print(f"[Stream {stream_id}] Stop, total images: {saved}")


def start_k_processes(rtsp_urls, skip_frame=1, out_root="output"):
    processes = []

    for i, url in enumerate(rtsp_urls):
        p = mp.Process(
            target=rtsp_process,
            args=(url, i, skip_frame, out_root),
            daemon=False
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


if __name__ == "__main__":
    rtsp_list = [
        "rtsp://test:ANDC2026*@117.4.99.151:551/Streaming/Channels/101",
        "rtsp://test:ANDC2026*@27.72.245.96:552/Streaming/Channels/101",
        "rtsp://test:ANDC2026*@117.6.4.150:552/Streaming/Channels/101",
        "rtsp://test:ANDC2026*@27.72.253.203:553/Streaming/Channels/101",
        "rtsp://test:ANDC2026*@27.72.253.234:552/Streaming/Channels/101",
        "rtsp://test:ANDC2026*@27.72.240.38:5552/Streaming/Channels/101",
    ]

    mp.set_start_method("spawn", force=True)  # rất quan trọng trên Linux/Windows
    skip_sec = 0.1
    # skip_sec = 20
    fps = 25
    skip_frame = int(fps * skip_sec)
    start_k_processes(rtsp_list, skip_frame, out_root='data/04022026')