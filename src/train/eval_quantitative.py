import os
import pathlib
import numpy as np
import torch
import zarr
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
def evaluate_subject(model, group, inp_type, device, inp_slices=3):
    """Inférence sur tout le volume d'un sujet et calcul des métriques."""
    tgt_shape = group["PET_100"].shape  # [Depth, Height, Width]
    depth, height, width = tgt_shape
    pred_volume = np.full(tgt_shape, np.nan, dtype=np.float32)
    tgt_volume = group["PET_100"][:]

    roi_min_size = 32
    pad = inp_slices // 2

    pet_volumes = [group[mod][:] for mod in inp_type if mod.startswith("PET_")]
    inp_arrays = [group[mod] for mod in inp_type]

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

    for slice_idx in range(pad, depth - pad):
        pet_stack = np.concatenate(
            [vol[slice_idx - pad : slice_idx + pad + 1, :, :] for vol in pet_volumes],
            axis=0,
        )
        roi = pet_roi_bounds(pet_stack, min_size=roi_min_size)
        if roi is None:
            continue
        rows, cols = roi

        inp_img = np.concatenate(
            [arr[slice_idx - pad : slice_idx + pad + 1, rows, cols] for arr in inp_arrays],
            axis=0,
        ).astype(np.float32)
        dummy_tgt = np.zeros((1, inp_img.shape[1], inp_img.shape[2]), dtype=np.float32)

        pet_scale = 1.0
        inp_img[pet_channels], _, pet_scale = normalize_pet(inp_img[pet_channels], dummy_tgt)
        if ct_channels:
            inp_img[ct_channels] = normalize_ct(inp_img[ct_channels])

        tensor_inp = torch.from_numpy(inp_img).unsqueeze(0).to(device)
        pred_tensor = model(tensor_inp)
        pred_denorm = denormalize_pet(pred_tensor, [pet_scale]).squeeze().cpu().numpy()

        pred_volume[slice_idx, rows, cols] = pred_denorm

    # Filtrer les voxels valides (dans la ROI) pour le calcul des métriques
    valid_mask = np.isfinite(pred_volume) & np.isfinite(tgt_volume)
    y_pred = pred_volume[valid_mask]
    y_true = tgt_volume[valid_mask]

    mae = np.mean(np.abs(y_pred - y_true))

    # Calcul PSNR et SSIM par coupe 2D valide pour éviter les biais de volume
    psnr_vals, ssim_vals = [], []
    for z in range(depth):
        sl_pred = pred_volume[z]
        sl_tgt = tgt_volume[z]
        if np.isnan(sl_pred).all():
            continue
        sl_pred_clean = np.nan_to_num(sl_pred, nan=0.0)
        sl_tgt_clean = np.nan_to_num(sl_tgt, nan=0.0)

        # Normalisation locale pour PSNR/SSIM sur la plage [0, max_val]
        max_val = max(sl_tgt_clean.max(), 1e-5)
        psnr_vals.append(psnr(sl_tgt_clean, sl_pred_clean, data_range=max_val))
        ssim_vals.append(ssim(sl_tgt_clean, sl_pred_clean, data_range=max_val))

    return {
        "MAE": mae,
        "PSNR": np.mean(psnr_vals),
        "SSIM": np.mean(ssim_vals),
    }


def main():
    data_dir = pathlib.Path(os.environ["DATA_DIR"]) / "MouseData_zarr"
    ckpt_dir = pathlib.Path(os.environ["CHECKPOINTS_DIR"])

    # Adaptez les noms de vos checkpoints .pt
    ckpt_pet_only = ckpt_dir / "baseline.pt"
    ckpt_ct_integrated = ckpt_dir / "final.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Évaluation quantitative sur : {device}")

    model_pet_only = load_model(ckpt_pet_only, in_channels=3, device=device)
    model_ct_int = load_model(ckpt_ct_integrated, in_channels=6, device=device)

    zf = zarr.open(str(data_dir), mode="r")
    test_subjects = ["Mouse_FDG_19", "Mouse_FDG_20", "Mouse_FDG_21"]

    results = []
    for subj in test_subjects:
        group = zf[subj]
        print(f"Évaluation de {subj}...")

        metrics_only = evaluate_subject(model_pet_only, group, inp_type=["PET_10"], device=device)
        metrics_ct = evaluate_subject(model_ct_int, group, inp_type=["PET_10", "CT"], device=device)

        results.append((subj, "PET-Only", metrics_only))
        results.append((subj, "CT-Integrated", metrics_ct))

    print("\n" + "="*60)
    print(f"{'Subject':<15} | {'Model':<15} | {'MAE ↓':<10} | {'PSNR (dB) ↑':<12} | {'SSIM ↑':<10}")
    print("-" * 60)
    for subj, model_name, m in results:
        print(f"{subj:<15} | {model_name:<15} | {m['MAE']:<10.4f} | {m['PSNR']:<12.2f} | {m['SSIM']:<10.4f}")
    print("="*60)


if __name__ == "__main__":
    main()
