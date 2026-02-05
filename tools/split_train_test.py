import os
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split


def split_yolo_data(input_img_dir, input_label_dir, output_base_dir, train_ratio=0.8):
    # Tạo cấu trúc thư mục YOLO
    for split in ['train', 'val']:
        Path(f"{output_base_dir}/images/{split}").mkdir(parents=True, exist_ok=True)
        Path(f"{output_base_dir}/labels/{split}").mkdir(parents=True, exist_ok=True)

    # Lấy danh sách tất cả các file ảnh
    all_images = [f for f in os.listdir(input_img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Chia danh sách file thành 2 tập train và val
    train_files, val_files = train_test_split(all_images, test_size=(1 - train_ratio), random_state=42)

    def move_files(files, split_name):
        for filename in files:
            # Đường dẫn gốc
            img_src = os.path.join(input_img_dir, filename)
            label_filename = filename.rsplit('.', 1)[0] + ".txt"
            label_src = os.path.join(input_label_dir, label_filename)

            # Đường dẫn đích
            img_dst = os.path.join(output_base_dir, 'images', split_name, filename)
            label_dst = os.path.join(output_base_dir, 'labels', split_name, label_filename)

            # Copy file (dùng copy2 để giữ nguyên metadata)
            shutil.copy2(img_src, img_dst)
            if os.path.exists(label_src):
                shutil.copy2(label_src, label_dst)

    # Thực hiện copy
    print(f"Đang xử lý tập Train ({len(train_files)} ảnh)...")
    move_files(train_files, 'train')
    
    print(f"Đang xử lý tập Val ({len(val_files)} ảnh)...")
    move_files(val_files, 'val')

    print("--- Hoàn thành! ---")
    print(f"Dữ liệu đã được lưu tại: {output_base_dir}")

if __name__ == '__main__':
    # Cấu hình đường dẫn
    ver = 'V3'
    input_images = f"./data/yolo/{ver}/sliding/images"
    input_labels = f"./data/yolo/{ver}/sliding/labels"
    output_data = f"data/yolo/{ver}/sliding/training"

    split_yolo_data(input_images, input_labels, output_data, train_ratio=0.8)