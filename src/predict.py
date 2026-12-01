
import cv2
import numpy as np
import torch

from src.model import SiameseUNet


def load_model(model_path="results/best_model.pth"):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SiameseUNet().to(device)

    state_dict = torch.load(
    model_path,
    map_location=device,
    weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model, device


def predict_change(
    model,
    device,
    image_A,
    image_B,
    threshold=0.7,
    image_size=256
):
    # Convert images to RGB arrays
    image_A = np.array(image_A.convert("RGB"))
    image_B = np.array(image_B.convert("RGB"))

    # Resize images
    image_A = cv2.resize(
        image_A, (image_size, image_size)
    )
    image_B = cv2.resize(
        image_B, (image_size, image_size)
    )

    # Normalize images
    image_A = image_A.astype(np.float32) / 255.0
    image_B = image_B.astype(np.float32) / 255.0

    # Convert to PyTorch tensors
    image_A = torch.from_numpy(
        image_A.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)

    image_B = torch.from_numpy(
        image_B.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        predictions = model(image_A, image_B)
        probabilities = torch.sigmoid(predictions)

        predicted_mask = (
            probabilities > threshold
        ).float()

    mask = predicted_mask.squeeze().cpu().numpy()

    return mask
