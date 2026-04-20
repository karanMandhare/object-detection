"""
train.py — Fine-tuning a YOLO model on a custom dataset
========================================================

This script loads a pre-trained YOLO model and fine-tunes it on the custom
sports dataset defined in `sports_data.yaml`.

Usage:
  python train.py

The trained model weights will be saved in the `runs/detect/train/` directory.
"""

from ultralytics import YOLO

def main():
    # 1. Load a pre-trained model (e.g., yolov11m.pt)
    #    The model is downloaded automatically on the first run.
    model = YOLO("yolo11m.pt")

    # 2. Start the training process
    #    - data: path to your .yaml file
    #    - epochs: number of times to iterate over the entire dataset
    #    - imgsz: image size to use for training
    #    - device: 0 for the first GPU, or 'cpu'
    results = model.train(
        data="sports_data.yaml",
        epochs=50,
        imgsz=960,
        device=0,  # Use 'cpu' if you don't have a CUDA-enabled GPU
    )

if __name__ == "__main__":
    main()