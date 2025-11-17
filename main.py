import torch
from torch.utils.data import DataLoader
from args import get_args
from dataset import XrayDataset
from model import UNetLext
from trainer import train, validate
from evaluation import evaluate
import os

def main():
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = UNetLext(
        input_channels=1,  # grayscale images
        output_channels=1,  # segmentation mask
        basic_width=32,
        depth=5,
        activation='relu'
    ).to(device)

    train_ds = XrayDataset(
        csv_path='C:/Users/OMISTAJA/PycharmProjects/PythonProject/Bone_Segmentation/data/CSVs/train.csv',
        img_size=args.img_size,
        is_train=True
    )
    val_ds = XrayDataset(
        csv_path='C:/Users/OMISTAJA/PycharmProjects/PythonProject/Bone_Segmentation/data/CSVs/val.csv',
        img_size=args.img_size
    )
    test_ds = XrayDataset(
        csv_path='C:/Users/OMISTAJA/PycharmProjects/PythonProject/Bone_Segmentation/data/CSVs/test.csv',
        img_size=args.img_size
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_dice = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss = train(model, train_loader, optimizer, device)
        val_dice = validate(model, val_loader, device)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Dice: {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), f"{args.save_dir}/best_model.pth")
            print("Saved new best model!")

    print("\nLoading best model for testing...")
    model.load_state_dict(torch.load(f"{args.save_dir}/best_model.pth"))

    evaluate(model, test_loader, device, save_dir=args.pred_dir)

if __name__ == "__main__":
    main()
