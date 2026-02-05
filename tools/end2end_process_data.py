from download_images import download
from sliding_wd import sliding_window_yolo
from split_train_test import split_yolo_data

ver = 'V5'
input_images = f"./data/yolo/{ver}/images"
input_labels = f"./data/yolo/{ver}/labels"
output_data = f"data/yolo/{ver}/training"


download(ver)
split_yolo_data(input_images, input_labels, output_data, train_ratio=0.8)


for dtaset in ['train', 'val']:

    img_raw = f"data/yolo/{ver}/training/images/{dtaset}"
    label_raw = f"data/yolo/{ver}/training/labels/{dtaset}"
    img_out = f"./data/yolo/{ver}/sliding/{dtaset}/images"
    label_out = f"./data/yolo/{ver}/sliding/{dtaset}/labels"

    sliding_window_yolo(img_raw, label_raw, img_out, label_out, window_size=480, stride=100)
    print("Hoàn thành việc cắt ảnh!")