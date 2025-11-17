import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Knee X-ray Segmentation")

    parser.add_argument('--train_csv', type=str, default='data/CSVs/train.csv')
    parser.add_argument('--val_csv', type=str, default='data/CSVs/val.csv')
    parser.add_argument('--test_csv', type=str, default='data/CSVs/test.csv')

    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)

    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--pred_dir', type=str, default='preds')

    return parser.parse_args()
