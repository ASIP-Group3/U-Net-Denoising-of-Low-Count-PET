import numpy as np
import torch


def normalize_ct(inp_img):
    """Clip CT input channels to [-1000, 2200] HU and scale to [0, 1].

    Use the same fixed window as src/visualize.ipynb across all slices and
    subjects. NaN and negative infinity map to air (0); positive infinity
    maps to the upper window bound (1). Returns a new float32 array.
    """
    MIN_HU = -1000.0
    MAX_HU = 2200.0

    inp_img = np.asarray(inp_img, dtype=np.float32)
    inp_img = np.nan_to_num(inp_img, nan=MIN_HU, posinf=MAX_HU, neginf=MIN_HU)
    return (np.clip(inp_img, MIN_HU, MAX_HU) - MIN_HU) / (MAX_HU - MIN_HU)


def normalize_pet(inp_img, tgt_img):
    """Scale a PET input stack and its target using the positive input mean.

    Arrays have shape [channels, height, width]. Only PET channels belong in
    inp_img; one scale is shared across all of them and the target. Non-finite
    values become zero. Sparse or near-empty inputs use a scale of 1.0.
    Returns the scaled input, scaled target, and scale for restoring PET units.
    """
    EPS_SCALE = 1e-6
    MIN_VALID_VOXELS = 32
    FALLBACK_SCALE = 1.0

    inp_img = np.nan_to_num(inp_img, nan=0.0, posinf=0.0, neginf=0.0)
    tgt_img = np.nan_to_num(tgt_img, nan=0.0, posinf=0.0, neginf=0.0)

    valid_mask = np.isfinite(inp_img) & (inp_img > 0)

    if np.count_nonzero(valid_mask) < MIN_VALID_VOXELS:
        scale = FALLBACK_SCALE
    else:
        scale = float(inp_img[valid_mask].mean(dtype=np.float64))
        if not np.isfinite(scale) or scale < EPS_SCALE:
            scale = FALLBACK_SCALE

    return inp_img / scale, tgt_img / scale, scale


def denormalize_pet(img, scale):
    """Restore a [batch, channels, height, width] PET tensor to original units.

    Each sample uses its own scale. Float32 multiplication avoids overflowing
    float16 predictions produced during mixed-precision inference.
    """
    scale = torch.as_tensor(scale, dtype=torch.float32, device=img.device)
    return img.float() * scale.reshape(-1, 1, 1, 1)
