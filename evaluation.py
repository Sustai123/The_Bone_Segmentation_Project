import os
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
from utils import dice_score

def evaluate(model, loader, device, save_dir="preds"):
    os.makedirs(save_dir, exist_ok=True)
    dices = []

    model.eval()
    with torch.no_grad():
        for idx, (img, mask) in enumerate(tqdm(loader, desc="Testing")):
            img = img.to(device)
            pred = model(img)
            prob = torch.sigmoid(pred)[0,0].cpu().numpy()

            pred_mask = (prob > 0.5).astype(np.uint8) * 255

            Image.fromarray(pred_mask).save(f"{save_dir}/pred_{idx}.png")

            if mask.sum() > 0:
                dices.append(dice_score(pred, mask.to(device)).item())

    if dices:
        print("\nMean Dice:", sum(dices)/len(dices))
