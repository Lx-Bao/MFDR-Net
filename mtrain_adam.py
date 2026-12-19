import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from checkpoints import load_encoder
from lib.dataset import Data
from models.MFDRNet import MFDRNet


def structure_loss(pred, mask):
    weight = 1 + 5 * torch.abs(F.avg_pool2d(mask, 31, 1, 15) - mask)
    bce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    bce = (weight * bce).sum((2, 3)) / weight.sum((2, 3))
    pred = pred.sigmoid()
    inter = (pred * mask * weight).sum((2, 3))
    union = ((pred + mask) * weight).sum((2, 3))
    return (bce + 1 - (inter + 1) / (union - inter + 1)).mean()


def train(model, loader, optimizer, device, max_steps, save_dir,
          log_interval=30, save_interval=10000):
    if len(loader) == 0 or max_steps <= 0:
        raise ValueError('Training requires nonempty data and positive steps')
    step, epoch = 0, 0
    model.train()
    while step < max_steps:
        epoch += 1
        epoch_sum, epoch_samples = 0.0, 0
        window_sum, window_samples = 0.0, 0
        for rgb, thermal, depth, label, _, _ in loader:
            rgb, depth, thermal, label = [x.to(device, dtype=torch.float32,
                                              non_blocking=True)
                                         for x in (rgb, depth, thermal, label)]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(rgb, depth, thermal)
            loss = sum(structure_loss(output, label) for output in outputs)
            loss.backward()
            optimizer.step()
            step += 1
            count = label.shape[0]
            value = loss.item() * count
            epoch_sum += value
            epoch_samples += count
            window_sum += value
            window_samples += count
            last = step == max_steps or epoch_samples == len(loader.dataset)
            if step % log_interval == 0 or last:
                print(f'epoch={epoch} step={step}/{max_steps} '
                      f'loss={window_sum / window_samples:.6f} '
                      f'lr={optimizer.param_groups[0]["lr"]:.8f}')
                window_sum, window_samples = 0.0, 0
            if step % save_interval == 0 or step == max_steps:
                net = model.module if isinstance(model, torch.nn.DataParallel) else model
                torch.save(net.state_dict(), save_dir / f'step_{step}.pth')
            if step == max_steps:
                break
        print(f'epoch={epoch} mean_loss={epoch_sum / epoch_samples:.6f} '
              f'samples={epoch_samples}')
    net = model.module if isinstance(model, torch.nn.DataParallel) else model
    torch.save(net.state_dict(), save_dir / 'final.pth')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--pretrained', type=Path, help='ImageNet-1K encoder checkpoint')
    init.add_argument('--from-scratch', action='store_true', help='Train from scratch (default)')
    parser.add_argument('--save-dir', type=Path, default=Path('model'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--steps', type=int, default=125000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = DataLoader(Data(args.data_root), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    model = MFDRNet()
    if args.pretrained is not None:
        load_encoder(model, args.pretrained)
    else:
        print('Training from scratch')
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    args.save_dir.mkdir(parents=True, exist_ok=True)
    train(model, loader, optimizer, device, args.steps, args.save_dir)


if __name__ == '__main__':
    main()
