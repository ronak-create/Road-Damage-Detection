from ultralytics import YOLO
import torch

def main():
    # =======================
    # Paths and Settings
    # =======================
    DATA_YAML = "data.yaml"  # path to your data.yaml
    EPOCHS = 50
    IMG_SIZE = 640

    # =======================
    # Detect Device
    # =======================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Training on device: {DEVICE}")

    # =======================
    # Initialize Model
    # =======================
    model = YOLO("yolov8n.pt")  # YOLOv8 nano for fast training

    # =======================
    # Train Model
    # =======================
    model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        device=DEVICE
    )

    print("[INFO] Training completed!")


if __name__ == "__main__":
    main()
