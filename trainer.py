import torch
from tqdm import tqdm
from utils import DiceLoss, dice_score

def train(model, loader, optimizer, device):
    model.train()
    dice_losses = DiceLoss()

    total_loss = 0
    for img, mask in tqdm(loader, desc="Training"):
        img, mask = img.to(device), mask.to(device)

        pred = model(img)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(pred, mask)
        dice = dice_losses(pred, mask)
        loss = bce + dice

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def validate(model, loader, device):
    model.eval()
    dices = []

    with torch.no_grad():
        for img, mask in tqdm(loader, desc="Validation"):
            img, mask = img.to(device), mask.to(device)
            pred = model(img)
            d = dice_score(pred, mask)
            dices.append(d.item())

    return sum(dices) / len(dices)
