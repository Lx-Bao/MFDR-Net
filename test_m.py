import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from checkpoints import load_model
from lib.dataset import Data
from models.MFDRNet import MFDRNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--weights', default='model/final.pth')
    parser.add_argument('--output', type=Path, default=Path('output'))
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = DataLoader(Data(args.data_root, mode='test'), batch_size=1)
    net = MFDRNet().to(device)
    load_model(net, args.weights)
    net.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with torch.inference_mode():
        for rgb, thermal, depth, _, (height, width), name in loader:
            pred = net(*(x.to(device, dtype=torch.float32)
                         for x in (rgb, depth, thermal)))[0]
            pred = F.interpolate(pred, size=(int(height.item()), int(width.item())),
                                 mode='bilinear', align_corners=True)
            pred = pred.sigmoid().cpu().numpy().squeeze()
            pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
            path = args.output / (Path(name[0]).stem + '.png')
            if not cv2.imwrite(str(path), (pred * 255).astype(np.uint8)):
                raise OSError(f'Cannot write {path}')
    print(f'End-to-end throughput (including I/O): '
          f'{len(loader) / (time.perf_counter() - start):.2f} images/s')


if __name__ == '__main__':
    main()
