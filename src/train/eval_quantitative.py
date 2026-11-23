import os
import pathlib
import numpy as np
import torch
import zarr
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

from Model import UNet
from Preprocess import normalize_pet, normalize_ct, denormalize_pet, pet_roi_bounds


def load_model(ckpt_path, in_channels, device):
    """Charge l'architecture UNet et les poids sauvegardés."""
    feature_channels = [in_channels, 32, 64, 128, 256]
    model = UNet(
        Feature_Channels=feature_channels,
        With_Skip=True,
        With_Residual_Connection=True,
        Residual_Channel=1,
    ).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("Best_State", checkpoint.get("DL_Model", checkpoint))
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def evaluate_subject(
    model, group, inp_type, device, inp_slices=3,
    crop_roi=True, scale_pet=True, scale_ct=True,
):
    """Score predicted crops in original PET units, excluding unpredicted voxels.

    MAE is weighted by crop area; PSNR and SSIM are averaged over slices.
    Each slice uses its target's max-minus-min intensity range (at least 1e-5).
    Preprocessing options must match those used to train the checkpoint.
    """
    if isinstance(inp_type, str) or not inp_type:
        raise ValueError("inp_type must be a non-empty list of modality names")
    if inp_slices < 1 or inp_slices % 2 == 0:
        raise ValueError("inp_slices must be a positive odd number")

    tgt_shape = group["PET_100"].shape  # [Depth, Height, Width]
    if len(tgt_shape) != 3:
        raise ValueError("Expected volumes with shape [slices, height, width]")
    depth, height, width = tgt_shape
    for mod in inp_type:
        if group[mod].shape != tgt_shape:
            raise ValueError(f"{mod} and PET_100 must have matching shapes")

    roi_min_size = 32
    pad = inp_slices // 2

    inp_arrays = [group[mod] for mod in inp_type]
    # Match training: only the first PET modality determines the crop.
    roi_input = next((idx for idx, mod in enumerate(inp_type)
                      if mod.startswith("PET_")), None)
    if (crop_roi or scale_pet) and roi_input is None:
        raise ValueError("ROI cropping and PET scaling require a PET input modality")
    pet_volume = inp_arrays[roi_input][:] if crop_roi else None

    pet_channels = [
        idx * inp_slices + offset
        for idx, mod in enumerate(inp_type) if mod.startswith("PET_")
        for offset in range(inp_slices)
    ]
    ct_channels = [
        idx * inp_slices + offset
        for idx, mod in enumerate(inp_type) if mod == "CT"
        for offset in range(inp_slices)
    ]

    absolute_error = 0.0
    voxel_count = 0
    psnr_vals, ssim_vals = [], []
    for slice_idx in tqdm(range(pad, depth - pad), desc="Slices", unit="slice",
                          leave=False, disable=None):
        if crop_roi:
            pet_stack = pet_volume[slice_idx - pad : slice_idx + pad + 1]
            roi = pet_roi_bounds(pet_stack, min_size=roi_min_size)
            if roi is None:
                continue
            rows, cols = roi
        else:
            rows, cols = slice(0, height), slice(0, width)

        inp_img = np.concatenate(
            [arr[slice_idx - pad : slice_idx + pad + 1, rows, cols] for arr in inp_arrays],
            axis=0,
        ).astype(np.float32)
        dummy_tgt = np.zeros((1, inp_img.shape[1], inp_img.shape[2]), dtype=np.float32)

        pet_scale = 1.0
        if scale_pet:
            inp_img[pet_channels], _, pet_scale = normalize_pet(inp_img[pet_channels], dummy_tgt)
        if scale_ct and ct_channels:
            inp_img[ct_channels] = normalize_ct(inp_img[ct_channels])

        tensor_inp = torch.from_numpy(inp_img).unsqueeze(0).to(device)
        pred_tensor = model(tensor_inp)
        pred_denorm = denormalize_pet(pred_tensor, [pet_scale])[0, 0].cpu().numpy()
        target = np.asarray(group["PET_100"][slice_idx, rows, cols], dtype=np.float64)
        if pred_denorm.shape != target.shape:
            raise ValueError(f"Slice {slice_idx}: prediction and target shapes differ")
        if not (np.isfinite(pred_denorm).all() and np.isfinite(target).all()):
            raise ValueError(f"Slice {slice_idx}: non-finite prediction or target inside the evaluated crop")

        # Use the same crop for every metric; never zero-fill outside the ROI.
        absolute_error += np.abs(pred_denorm - target).sum(dtype=np.float64)
        voxel_count += target.size
        data_range = max(float(np.ptp(target)), 1e-5)
        win_size = min(7, *target.shape)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size < 3:
            raise ValueError("SSIM requires crops at least 3 x 3")
        psnr_vals.append(psnr(target, pred_denorm, data_range=data_range))
        ssim_vals.append(ssim(target, pred_denorm, data_range=data_range, win_size=win_size))

    if voxel_count == 0:
        raise ValueError("No slices remain for evaluation; check input depth and ROI cropping")

    return {
        "MAE": absolute_error / voxel_count,
        "PSNR": np.mean(psnr_vals),
        "SSIM": np.mean(ssim_vals),
    }


def main():
    data_dir = pathlib.Path(os.getenv("DATA_DIR", "data")) / "MouseData_zarr"
    ckpt_dir = pathlib.Path(os.getenv("CHECKPOINTS_DIR", "out/checkpoints"))

    # Adaptez les noms de vos checkpoints .pt
    ckpt_pet_only = ckpt_dir / "baseline.pt"
    ckpt_final = ckpt_dir / "final.pt"
    baseline_inputs = ["PET_10"]
    final_inputs = ["PET_10", "PET_25", "CT"]
    inp_slices = 3
    # Match the preprocessing used for these checkpoints.
    preprocess = dict(crop_roi=True, scale_pet=True, scale_ct=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Évaluation quantitative sur : {device}")

    model_pet_only = load_model(ckpt_pet_only, in_channels=len(baseline_inputs) * inp_slices, device=device)
    model_final = load_model(ckpt_final, in_channels=len(final_inputs) * inp_slices, device=device)

    zf = zarr.open(str(data_dir), mode="r")
    test_subjects = ["Mouse_FDG_19", "Mouse_FDG_20", "Mouse_FDG_21", "Mouse_PSMA_09"]

    results = []
    for subj in test_subjects:
        group = zf[subj]
        print(f"Évaluation de {subj}...")

        metrics_only = evaluate_subject(model_pet_only, group, baseline_inputs, device,
                                        inp_slices=inp_slices, **preprocess)
        metrics_final = evaluate_subject(model_final, group, final_inputs, device,
                                         inp_slices=inp_slices, **preprocess)

        results.append((subj, "PET-Only", metrics_only))
        results.append((subj, "Final", metrics_final))

    print("\nMetrics on predicted crops in original PET units.")
    print("MAE: voxel-weighted; PSNR/SSIM: mean over slices (target max-min range).")
    print("=" * 80)
    print(f"{'Subject':<15} | {'Model':<15} | {'MAE ↓':<10} | {'PSNR (dB) ↑':<12} | {'SSIM ↑':<10}")
    print("-" * 80)
    for subj, model_name, m in results:
        print(f"{subj:<15} | {model_name:<15} | {m['MAE']:<10.4f} | {m['PSNR']:<12.2f} | {m['SSIM']:<10.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
