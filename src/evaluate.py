
import torch


def validate_one_epoch(model, val_loader, criterion, device):
    # Mettre le modèle en mode évaluation
    model.eval()

    running_loss = 0.0

    # Désactiver le calcul des gradients
    with torch.no_grad():

        for image_A, image_B, masks in val_loader:

            image_A = image_A.to(device)
            image_B = image_B.to(device)
            masks = masks.to(device)

            # Prédiction
            predictions = model(image_A, image_B)

            # Calcul de la loss
            loss = criterion(predictions, masks)

            running_loss += loss.item()

    epoch_loss = running_loss / len(val_loader)

    return epoch_loss


def calculate_metrics(model, data_loader, device, threshold=0.5):
    import torch

    model.eval()

    TP = 0
    FP = 0
    FN = 0

    with torch.no_grad():
        for image_A, image_B, masks in data_loader:

            image_A = image_A.to(device)
            image_B = image_B.to(device)
            masks = masks.to(device)

            predictions = model(image_A, image_B)

            probabilities = torch.sigmoid(predictions)
            predicted_masks = (probabilities > threshold).float()

            TP += ((predicted_masks == 1) & (masks == 1)).sum().item()
            FP += ((predicted_masks == 1) & (masks == 0)).sum().item()
            FN += ((predicted_masks == 0) & (masks == 1)).sum().item()

    epsilon = 1e-7

    precision = TP / (TP + FP + epsilon)
    recall = TP / (TP + FN + epsilon)

    f1 = 2 * precision * recall / (precision + recall + epsilon)

    iou = TP / (TP + FP + FN + epsilon)

    return {
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "IoU": iou
    }
    

def compare_thresholds(model, data_loader, device, thresholds=[0.3, 0.5, 0.7, 0.9]):

    import torch

    model.eval()

    results = {}

    # Compter les pixels pour chaque seuil
    counts = {
        threshold: {"TP": 0, "FP": 0, "FN": 0}
        for threshold in thresholds
    }

    with torch.no_grad():

        for image_A, image_B, masks in data_loader:

            image_A = image_A.to(device)
            image_B = image_B.to(device)
            masks = masks.to(device)

            predictions = model(image_A, image_B)

            probabilities = torch.sigmoid(predictions)

            for threshold in thresholds:

                predicted_masks = (
                    probabilities > threshold
                ).float()

                counts[threshold]["TP"] += (
                    (predicted_masks == 1) & (masks == 1)
                ).sum().item()

                counts[threshold]["FP"] += (
                    (predicted_masks == 1) & (masks == 0)
                ).sum().item()

                counts[threshold]["FN"] += (
                    (predicted_masks == 0) & (masks == 1)
                ).sum().item()

    epsilon = 1e-7

    for threshold in thresholds:

        TP = counts[threshold]["TP"]
        FP = counts[threshold]["FP"]
        FN = counts[threshold]["FN"]

        precision = TP / (TP + FP + epsilon)
        recall = TP / (TP + FN + epsilon)

        f1 = (
            2 * precision * recall
            / (precision + recall + epsilon)
        )

        iou = TP / (TP + FP + FN + epsilon)

        results[threshold] = {
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "IoU": iou
        }

    return results
    
