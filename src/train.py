import torch
import torch.optim as optim

from src.model import SiameseUNet
from src.losses import BCEDiceLoss


# =====================================
# 1. Select Device
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# 2. Create Model
# =====================================

model = SiameseUNet().to(device)


# =====================================
# 3. Create Loss Function
# =====================================

criterion = BCEDiceLoss(pos_weight=20.79).to(device)


# =====================================
# 4. Create Optimizer
# =====================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# =====================================
# 5. Training Function
# =====================================

def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0

    for image_A, image_B, masks in train_loader:

        image_A = image_A.to(device)
        image_B = image_B.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        predictions = model(image_A, image_B)

        loss = criterion(predictions, masks)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    return epoch_loss

# =====================================
# 6. Display Configuration
# =====================================

if __name__ == "__main__":

    print("Device:", device)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("Optimizer:", type(optimizer).__name__)
    print("Learning Rate:", optimizer.param_groups[0]["lr"])
