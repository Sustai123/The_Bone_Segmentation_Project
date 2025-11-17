import torch
import torch.nn as nn

def dice_score(pred, mask, eps=1e-7):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    inter = (pred * mask).sum()
    union = pred.sum() + mask.sum()
    return (2*inter + eps) / (union + eps)

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, mask):
        pred = torch.sigmoid(pred)
        inter = (pred * mask).sum()
        union = pred.sum() + mask.sum()
        dice = (2*inter + 1e-7) / (union + 1e-7)
        return 1 - dice
