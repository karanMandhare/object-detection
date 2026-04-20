"""
upload_weights.py — Upload Custom Trained Weights to Roboflow
==============================================================

This script uploads the trained YOLO model weights (`best.pt`) back to 
your Roboflow workspace so it can be deployed or used via API.

Usage:
  python upload_weights.py
"""

from roboflow import Roboflow

def main():
    # ---------------------------------------------------------
    # Replace these placeholder strings with your actual details
    # ---------------------------------------------------------
    # Find this in Roboflow Settings -> Roboflow API -> Private API Key
    API_KEY        = "YOUR_PRIVATE_API_KEY"

    # Find this in the URL: app.roboflow.com/[WORKSPACE_NAME]/...
    WORKSPACE_NAME = "YOUR_WORKSPACE_NAME"

    # Find this in the URL: app.roboflow.com/.../[PROJECT_ID]
    PROJECT_ID     = "YOUR_PROJECT_ID"

    MODEL_NAME     = "my-custom-model"   # A name for your uploaded model

    print("Authenticating with Roboflow...")
    rf = Roboflow(api_key=API_KEY)
    workspace = rf.workspace(WORKSPACE_NAME)

    print("Uploading model weights...")
    workspace.deploy_model(
        model_type="yolov11",                  # Since you trained yolo11m.pt
        model_path="runs/detect/train",        # Folder containing the 'weights' directory
        project_ids=[PROJECT_ID],              # List of projects to deploy to
        model_name=MODEL_NAME,                 # Identifier for your model
        filename="weights/best.pt"             # Relative path to the weights file
    )
    print(f"Successfully deployed '{MODEL_NAME}' to Roboflow!")

if __name__ == "__main__":
    main()