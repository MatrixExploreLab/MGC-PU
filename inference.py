"""Inference-only entry point for MGC-PU. Run with torchrun for 4 GPUs."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.distributed as dist

from Network_Global import Global_UNet
from reconstruction import HALO, partition_slices, align_and_merge_patches, evaluate


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True, help='MAT file or directory of MAT files')
    p.add_argument('--output', type=Path, required=True, help='Output directory')
    p.add_argument('--size', type=int, choices=HALO, required=True)
    p.add_argument('--weights', type=Path, help='Checkpoint; default weights/mgc_pu_<size>.pth')
    p.add_argument('--input-key', default='interf', help='MAT variable; use phase11 for original real data')
    p.add_argument('--gt-dir', type=Path, help='Optional directory of matching reference MAT files')
    p.add_argument('--gt-key', default='origin', help='Reference MAT variable')
    p.add_argument('--gt-in-input', action='store_true', help='Reference is in the input MAT (e.g. unw11)')
    p.add_argument('--serial', action='store_true', help='Compute all 4 partitions on one device instead of NCCL')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='Device for --serial only')
    a = p.parse_args()
    if a.gt_dir and a.gt_in_input:
        p.error('Choose either --gt-dir or --gt-in-input')
    if a.weights is None:
        a.weights = Path(__file__).resolve().parent / 'weights' / f'mgc_pu_{a.size}.pth'
    return a


def load_phase(path, key, size):
    data = sio.loadmat(path, variable_names=[key])
    if key not in data:
        raise KeyError(f'{path}: missing MAT variable {key!r}')
    raw = data[key]
    if np.iscomplexobj(raw) or raw.shape != (size, size):
        raise ValueError(f'{path}: {key!r} must be a real {size} x {size} array, got {raw.shape}')
    phase = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(phase).all():
        raise ValueError(f'{path}: {key!r} contains NaN or Inf')
    return phase


def load_checkpoint(model, path):
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}. Obtain the trained weights first.')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, dict):
        for key in ('state_dict', 'model_state_dict'):
            if key in state:
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError('Expected a PyTorch state_dict')
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def tensor_patch(phase, region, device):
    return torch.from_numpy(np.ascontiguousarray(phase[region]))[None, None].to(device)


@torch.no_grad()
def run(args):
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if args.serial:
        if world != 1:
            raise RuntimeError('--serial must be launched directly with python, not four torchrun workers')
        rank, device = 0, torch.device(args.device)
    else:
        if world != 4 or torch.cuda.device_count() < 4:
            raise RuntimeError('The paper configuration requires four visible GPUs and torchrun --nproc_per_node=4; or use --serial.')
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        dist.init_process_group('nccl')
        rank = dist.get_rank()
    try:
        model = Global_UNet()
        load_checkpoint(model, args.weights)
        model.to(device).eval()
        files = sorted(args.input.glob('*.mat')) if args.input.is_dir() else [args.input]
        if not files or any(not f.is_file() for f in files):
            raise FileNotFoundError(f'No input MAT files found at {args.input}')
        h = HALO[args.size]
        regions = partition_slices(args.size, h)
        metrics = []
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
        for path in files:
            phase = load_phase(path, args.input_key, args.size)
            if args.serial:
                outputs = model.forward_serial([tensor_patch(phase, r, device) for r in regions])
            else:
                local = model(tensor_patch(phase, regions[rank], device)).contiguous()
                outputs = [torch.empty_like(local) for _ in range(4)]
                dist.all_gather(outputs, local)
            if rank == 0:
                prediction = align_and_merge_patches([x[0, 0].cpu().numpy() for x in outputs], h, args.size)
                if not np.isfinite(prediction).all():
                    raise ValueError(f'Non-finite prediction for {path}')
                result = {'input': phase, 'output': prediction}
                if args.gt_dir or args.gt_in_input:
                    ref_path = args.gt_dir / path.name if args.gt_dir else path
                    gt = load_phase(ref_path, args.gt_key, args.size)
                    aligned, offset, rmse = evaluate(prediction, gt)
                    result.update(gt=gt, aligned_output=aligned, rmse=rmse, evaluation_offset=offset)
                    metrics.append((path.name, rmse))
                    print(f'{path.name}: RMSE = {rmse:.6f} rad', flush=True)
                else:
                    print(f'{path.name}: processed', flush=True)
                sio.savemat(args.output / f'{path.stem}_result.mat', result)
            if not args.serial:
                dist.barrier()
            del outputs
            if not args.serial:
                del local
        if rank == 0 and metrics:
            mean = float(np.mean([v for _, v in metrics]))
            with (args.output / 'rmse.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['file', 'rmse_rad'])
                writer.writerows(metrics)
                writer.writerow(['mean', mean])
            print(f'Mean RMSE: {mean:.6f} rad')
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    run(parse_args())
