
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class LEVIRDataset(Dataset):

    def __init__(self, root_dir, split="train", image_size=256):

        self.root_dir = os.path.join(root_dir, split)

        self.image_dir_A = os.path.join(self.root_dir, "A")
        self.image_dir_B = os.path.join(self.root_dir, "B")
        self.label_dir = os.path.join(self.root_dir, "label")

        self.image_size = image_size

        self.image_names = sorted(os.listdir(self.image_dir_A))

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):

        image_name = self.image_names[index]

        path_A = os.path.join(self.image_dir_A, image_name)
        path_B = os.path.join(self.image_dir_B, image_name)
        path_label = os.path.join(self.label_dir, image_name)

        image_A = cv2.imread(path_A)
        image_B = cv2.imread(path_B)
        mask = cv2.imread(path_label, cv2.IMREAD_GRAYSCALE)

        image_A = cv2.cvtColor(image_A, cv2.COLOR_BGR2RGB)
        image_B = cv2.cvtColor(image_B, cv2.COLOR_BGR2RGB)

        image_A = cv2.resize(image_A, (self.image_size, self.image_size))
        image_B = cv2.resize(image_B, (self.image_size, self.image_size))

        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST
        )

        image_A = image_A.astype(np.float32) / 255.0
        image_B = image_B.astype(np.float32) / 255.0

        mask = (mask == 255).astype(np.float32)

        image_A = torch.from_numpy(image_A.transpose(2, 0, 1))
        image_B = torch.from_numpy(image_B.transpose(2, 0, 1))
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image_A, image_B, mask
