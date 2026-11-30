
import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):

        predictions = torch.sigmoid(predictions)

        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (predictions * targets).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            predictions.sum() + targets.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):

    def __init__(self, pos_weight=20.79):
        super().__init__()

        weight = torch.tensor([pos_weight])

        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=weight
        )

        self.dice = DiceLoss()

    def forward(self, predictions, targets):

        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)

        return 0.5 * bce_loss + 0.5 * dice_loss
