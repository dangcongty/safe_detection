import pandas as pd
from torch.utils.tensorboard import SummaryWriter

# Đọc dữ liệu CSV
data = pd.read_csv("runs/detect/runs/train18/results.csv")

# Khởi tạo writer
writer = SummaryWriter(log_dir="runs/detect/runs/train18")

for i, row in data.iterrows():
    epoch = int(row["epoch"])

    # ===== Train Loss =====
    writer.add_scalar("Loss/train_box", row["train/box_loss"], epoch)
    writer.add_scalar("Loss/train_cls", row["train/cls_loss"], epoch)
    writer.add_scalar("Loss/train_dfl", row["train/dfl_loss"], epoch)

    # ===== Validation Loss =====
    writer.add_scalar("Loss/val_box", row["val/box_loss"], epoch)
    writer.add_scalar("Loss/val_cls", row["val/cls_loss"], epoch)
    writer.add_scalar("Loss/val_dfl", row["val/dfl_loss"], epoch)

    # ===== Metrics =====
    writer.add_scalar("Metrics/Precision", row["metrics/precision(B)"], epoch)
    writer.add_scalar("Metrics/Recall", row["metrics/recall(B)"], epoch)
    writer.add_scalar("Metrics/mAP50", row["metrics/mAP50(B)"], epoch)
    writer.add_scalar("Metrics/mAP50-95", row["metrics/mAP50-95(B)"], epoch)

    # ===== Learning Rate =====
    writer.add_scalar("LR/pg0", row["lr/pg0"], epoch)
    writer.add_scalar("LR/pg1", row["lr/pg1"], epoch)

writer.close()
print("Done logging to TensorBoard!")
