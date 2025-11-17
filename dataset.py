import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import os

class XrayDataset(Dataset):
    def __init__(self, csv_path, img_size=512, is_train=False, xrays_folder=None, masks_folder=None):
        """
        xrays_folder, masks_folder: optional base directories to prepend to CSV paths
        """
        self.df = pd.read_csv(csv_path)
        self.img_size = img_size
        self.is_train = is_train

        # Make folders absolute relative to this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.xrays_folder = os.path.join(script_dir, xrays_folder) if xrays_folder else ""
        self.masks_folder = os.path.join(script_dir, masks_folder) if masks_folder else ""

    def load_image(self, path):
        # Use path directly
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
        img = Image.open(path).convert('L')
        img = img.resize((self.img_size, self.img_size))
        img = np.array(img, dtype=np.float32) / 255.0
        return torch.tensor(img).unsqueeze(0)

    def load_mask(self, path):
        if path == "None" or pd.isna(path):
            return torch.zeros((1, self.img_size, self.img_size))
        if not os.path.exists(path):
            raise FileNotFoundError(f"Mask not found: {path}")
        mask = Image.open(path).convert('L')
        mask = mask.resize((self.img_size, self.img_size))
        mask = np.array(mask, dtype=np.float32)
        if mask.max() > 1:
            mask = mask / 255.0
        mask = (mask > 0.5).astype(np.float32)
        return torch.tensor(mask).unsqueeze(0)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['xrays']
        mask_path = row['masks']
        print("Loading:", img_path, mask_path)

        img = self.load_image(img_path)
        mask = self.load_mask(mask_path)

        # basic augmentation
        if self.is_train:
            if np.random.rand() > 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)

        return img, mask
