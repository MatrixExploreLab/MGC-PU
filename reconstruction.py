"""Halo partitioning and the original full-model overlap-aware reconstruction."""
import numpy as np

HALO = {256: 16, 512: 16, 1024: 32, 2048: 64}


def partition_slices(size, halo):
    c = size // 2
    return [(slice(0, c+halo), slice(0, c+halo)),
            (slice(0, c+halo), slice(c-halo, size)),
            (slice(c-halo, size), slice(0, c+halo)),
            (slice(c-halo, size), slice(c-halo, size))]


def align_and_merge_patches(patches, halo, img_size):
    """Original test_for_real.py alignment and linear feather blending."""
    p = [np.asarray(x, dtype=np.float32) for x in patches]
    c, h = img_size // 2, halo
    if len(p) != 4 or any(x.shape != (c+h, c+h) for x in p):
        raise ValueError("Expected four equal Halo-extended 2D predictions")
    p0, p1, p2, p3 = p
    p1 = p1 + np.mean(p0[:c, c-h:c+h] - p1[:c, :2*h])
    p2 = p2 + np.mean(p0[c-h:c+h, :c] - p2[:2*h, :c])
    offset32 = np.mean(p2[h:h+c, c-h:c+h] - p3[h:h+c, :2*h])
    offset31 = np.mean(p1[c-h:c+h, h:h+c] - p3[:2*h, h:h+c])
    p3 = p3 + (offset32 + offset31) / 2.0
    full = np.zeros((img_size, img_size), dtype=np.float32)
    weights = np.zeros_like(full)
    up = np.linspace(0, 1, 2*h, dtype=np.float32)
    down = np.linspace(1, 0, 2*h, dtype=np.float32)
    for rank, (patch, region) in enumerate(zip((p0, p1, p2, p3), partition_slices(img_size, h))):
        y = np.ones(c+h, dtype=np.float32)
        x = np.ones(c+h, dtype=np.float32)
        row, col = divmod(rank, 2)
        if row: y[:2*h] = up
        else: y[-2*h:] = down
        if col: x[:2*h] = up
        else: x[-2*h:] = down
        w = y[:, None] * x[None, :]
        full[region] += patch * w
        weights[region] += w
    return full / (weights + 1e-8)


def evaluate(prediction, reference):
    """Reference-based alignment is only for evaluation, not inference."""
    offset = float(np.mean(reference.astype(np.float64) - prediction.astype(np.float64)))
    aligned = prediction.astype(np.float64) + offset
    rmse = float(np.sqrt(np.mean((aligned - reference)**2)))
    return aligned, offset, rmse
