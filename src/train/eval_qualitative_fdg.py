import os
import pathlib
import numpy as np
import torch
import zarr
import matplotlib

# Figures are saved to disk; avoid Tkinter GUI objects and thread-bound cleanup.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpl_toolkits.axes_grid1

from Model import UNet
from Preprocess import normalize_pet, normalize_ct, denormalize_pet, pet_roi_bounds


def load_model(ckpt_path, in_channels, device):
    """Charge l'architecture UNet exacte du projet et ses poids sauvegardés."""
    feature_channels = [in_channels, 32, 64, 128, 256]
    # Le canal résiduel correspond toujours à la coupe centrale du premier input PET (index 1 pour Inp_Slices=3)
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
def predict_full_volume(
    model,
    subject_group,
    inp_type,
    device,
    inp_slices=3,
    crop_roi=True,
    scale_pet=True,
    scale_ct=True,
):
    """Reconstruit le volume 3D complet coupe par coupe dans les unités TEP d'origine."""
    tgt_shape = subject_group["PET_100"].shape  # [Depth, Height, Width]
    depth, height, width = tgt_shape
    pred_volume = np.full(tgt_shape, np.nan, dtype=np.float32)

    roi_min_size = 2**5  # 32 (2 ** len(Feature_Channels))
    pad = inp_slices // 2

    # Match training: extra modalities must not change the ROI or slice selection.
    roi_input_type = next((mod for mod in inp_type if mod.startswith("PET_")), None)
    if crop_roi and roi_input_type is None:
        raise ValueError("ROI cropping requires a PET input modality")
    pet_volume = subject_group[roi_input_type][:] if crop_roi else None
    inp_arrays = [subject_group[mod] for mod in inp_type]

    pet_channels = [
        idx * inp_slices + offset
        for idx, mod in enumerate(inp_type)
        if mod.startswith("PET_")
        for offset in range(inp_slices)
    ]
    ct_channels = [
        idx * inp_slices + offset
        for idx, mod in enumerate(inp_type)
        if mod == "CT"
        for offset in range(inp_slices)
    ]

    for slice_idx in range(pad, depth - pad):
        if crop_roi:
            pet_stack = pet_volume[slice_idx - pad : slice_idx + pad + 1]
            roi = pet_roi_bounds(pet_stack, min_size=roi_min_size)
            if roi is None:
                continue
            rows, cols = roi
        else:
            rows, cols = slice(0, height), slice(0, width)

        inp_img = np.concatenate(
            [
                arr[slice_idx - pad : slice_idx + pad + 1, rows, cols]
                for arr in inp_arrays
            ],
            axis=0,
        ).astype(np.float32)
        dummy_tgt = np.zeros((1, inp_img.shape[1], inp_img.shape[2]), dtype=np.float32)

        pet_scale = 1.0
        if scale_pet:
            inp_img[pet_channels], _, pet_scale = normalize_pet(
                inp_img[pet_channels], dummy_tgt
            )
        if scale_ct and ct_channels:
            inp_img[ct_channels] = normalize_ct(inp_img[ct_channels])

        tensor_inp = torch.from_numpy(inp_img).unsqueeze(0).to(device)
        pred_tensor = model(tensor_inp)
        pred_denorm = denormalize_pet(pred_tensor, [pet_scale]).squeeze().cpu().numpy()

        pred_volume[slice_idx, rows, cols] = pred_denorm

    return pred_volume


def extract_slice(vol, view, idx=None):
    """Extrait une coupe 2D selon la logique de visualize.ipynb."""
    if view == "transverse":
        i = vol.shape[0] // 2 if idx is None else idx
        return vol[i, :, :], i
    elif view == "coronal":
        i = vol.shape[1] // 2 if idx is None else idx
        return vol[:, i, :], i
    elif view == "sagittal":
        i = vol.shape[2] // 2 if idx is None else idx
        return vol[:, :, i], i
    raise ValueError(f"Vue inconnue : {view}")


def display_vmax(images):
    """Use the positive finite pixels' 99.5th percentile, with a safe empty fallback."""
    values = np.concatenate([np.ma.masked_invalid(img).compressed() for img in images])
    values = values[values > 0]
    return float(np.percentile(values, 99.5)) if values.size else 1.0


def colorbar_extend(img, vmin, vmax):
    """Mark values outside the display window without changing the image data."""
    values = np.ma.masked_invalid(img).compressed()
    below, above = np.any(values < vmin), np.any(values > vmax)
    if below and above:
        return "both"
    if below:
        return "min"
    return "max" if above else "neither"


def plot_qualitative_comparison(
    subj_id,
    pet10,
    ct,
    pred_baseline,
    pred_final,
    pet100,
    view="transverse",
    slice_idx=None,
    out_dir="out/eval_plots",
):
    """Génère la figure complète : images, cartes d'erreur absolue et profil d'intensité."""
    os.makedirs(out_dir, exist_ok=True)

    s_pet10, idx = extract_slice(pet10, view, slice_idx)
    s_ct, _ = extract_slice(ct, view, idx)
    s_only, _ = extract_slice(pred_baseline, view, idx)
    s_ct_int, _ = extract_slice(pred_final, view, idx)
    s_gt, _ = extract_slice(pet100, view, idx)

    # Missing predictions are not zero-valued measurements or errors.
    s_pet10 = np.ma.masked_invalid(s_pet10)
    s_ct = np.ma.masked_invalid(s_ct)
    s_gt = np.ma.masked_invalid(s_gt)
    s_only_disp = np.ma.masked_invalid(s_only)
    s_ct_int_disp = np.ma.masked_invalid(s_ct_int)

    # Cartes d'erreur absolue |Prédiction - Ground Truth|
    err_only = np.abs(s_only_disp - s_gt)
    err_ct_int = np.abs(s_ct_int_disp - s_gt)
    diff_predictions = np.abs(s_only_disp - s_ct_int_disp)

    # Shared windows within each figure, always in original PET units.
    # GT determines PET contrast independently of either model's output.
    pet_vmax = display_vmax([s_gt])
    err_imgs = [err_only, err_ct_int, diff_predictions]
    err_vmax = display_vmax(err_imgs)

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.2, 1.0], hspace=0.32, wspace=0.25)

    # --- Ligne 1 : Modalités et Prédictions ---
    top_imgs = [s_pet10, s_only_disp, s_ct_int_disp, s_gt, s_ct]
    top_titles = [
        f"Input Low-Dose\n(PET 10%)",
        f"Baseline Model\n(PET 10% + PET 25%)",
        f"Final Model\n(PET 10% + PET 25% + CT)",
        f"Ground Truth\n(PET 100%)",
        f"Anatomical Reference\n(CT)",
    ]

    for col, (img, title) in enumerate(zip(top_imgs, top_titles)):
        ax = fig.add_subplot(gs[0, col])
        cmap, vmin, vmax = (
            ("gray", -1000, 2200)
            if col == 4
            else ("gray_r", 0, pet_vmax)
        )
        cmap = plt.get_cmap(cmap).with_extremes(bad="lightgray")
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
        divider = mpl_toolkits.axes_grid1.make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="5%", pad=0.06)
        cbar = plt.colorbar(
            im, cax=cax, orientation="horizontal",
            extend=colorbar_extend(img, vmin, vmax),
        )
        cbar.set_label("HU" if col == 4 else "PET intensity (original units)", fontsize=8)

    # --- Ligne 2 (Gauche) : Cartes d'erreur absolue ---
    err_titles = [
        "Absolute Error\n|Baseline - GT|",
        "Absolute Error\n|Final - GT|",
        "Absolute Difference\n|Baseline - Final|",
    ]
    for col, (e_img, e_title) in enumerate(zip(err_imgs, err_titles)):
        ax = fig.add_subplot(gs[1, col])
        cmap = plt.get_cmap("hot").with_extremes(bad="lightgray")
        im = ax.imshow(e_img, cmap=cmap, vmin=0, vmax=err_vmax)
        ax.set_title(e_title, fontsize=10, fontweight="bold")
        ax.axis("off")
        divider = mpl_toolkits.axes_grid1.make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="5%", pad=0.06)
        cbar = plt.colorbar(
            im, cax=cax, orientation="horizontal",
            extend=colorbar_extend(e_img, 0, err_vmax),
        )
        cbar.set_label("Absolute difference (original PET units)", fontsize=8)

    # --- Ligne 2 (Droite) : Profil d'intensité spatiale sur la ligne centrale ---
    ax_prof = fig.add_subplot(gs[1, 3:])
    mid_row = s_gt.shape[0] // 2
    x_coords = np.arange(s_gt.shape[1])

    ax_prof.plot(
        x_coords, s_gt[mid_row, :], "k-", lw=2.2, label="Ground Truth (PET 100%)"
    )
    ax_prof.plot(
        x_coords,
        s_pet10[mid_row, :],
        color="gray",
        linestyle=":",
        alpha=0.75,
        label="Input (PET 10%)",
    )
    ax_prof.plot(
        x_coords,
        s_only_disp[mid_row, :],
        color="darkorange",
        linestyle="--",
        lw=1.6,
        label="Baseline",
    )
    ax_prof.plot(
        x_coords,
        s_ct_int_disp[mid_row, :],
        color="crimson",
        lw=2.0,
        label="Final",
    )

    ax_prof.set_title(
        f"Spatial Intensity Profile (Row {mid_row})\n{subj_id} ({view}, slice {idx})",
        fontsize=10,
        fontweight="bold",
    )
    ax_prof.set_xlabel("Voxel Coordinate")
    ax_prof.set_ylabel("PET Intensity (Original Units)")
    ax_prof.legend(loc="upper right", frameon=True, fontsize=9)
    ax_prof.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        f"[18F]FDG Qualitative Evaluation: {subj_id} ({view.capitalize()} View, Slice {idx})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Windows per figure: PET = positive GT 99.5th percentile; "
        "differences = positive pooled 99.5th percentile. "
        "Triangles mark clipping; gray = unavailable.",
        ha="center", fontsize=8,
    )
    save_path = pathlib.Path(out_dir) / f"{subj_id}_{view}_slice{idx}.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Sauvegardé : {save_path}")


def main():
    data_dir = pathlib.Path(os.getenv("DATA_DIR", "data")) / "MouseData_zarr"
    ckpt_dir = pathlib.Path(os.getenv("CHECKPOINTS_DIR", "out/checkpoints"))

    ckpt_baseline = ckpt_dir / "baseline.pt"
    ckpt_final = ckpt_dir / "final.pt"
    baseline_inputs = ["PET_10", "PET_25"]
    final_inputs = ["PET_10", "PET_25", "CT"]
    inp_slices = 3
    # Match the preprocessing used for these checkpoints.
    preprocess = dict(crop_roi=True, scale_pet=True, scale_ct=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Exécution sur : {device}")

    model_baseline = load_model(ckpt_baseline, in_channels=len(baseline_inputs) * inp_slices, device=device)
    model_final = load_model(ckpt_final, in_channels=len(final_inputs) * inp_slices, device=device)

    # 3. Ouverture du dataset Zarr et évaluation sur les sujets de test [18F]FDG
    zf = zarr.open(str(data_dir), mode="r")
    test_subjects_fdg = ["Mouse_FDG_19", "Mouse_FDG_20", "Mouse_FDG_21"]

    for subj in test_subjects_fdg:
        print(f"\nTraitement de {subj}...")
        group = zf[subj]

        pred_baseline = predict_full_volume(
            model_baseline, group, inp_type=baseline_inputs, device=device,
            inp_slices=inp_slices, **preprocess,
        )
        pred_final = predict_full_volume(
            model_final, group, inp_type=final_inputs, device=device,
            inp_slices=inp_slices, **preprocess,
        )

        pet10 = group["PET_10"][:]
        ct = group["CT"][:]
        pet100 = group["PET_100"][:]

        for view in ("transverse", "coronal", "sagittal"):
            plot_qualitative_comparison(
                subj_id=subj,
                pet10=pet10,
                ct=ct,
                pred_baseline=pred_baseline,
                pred_final=pred_final,
                pet100=pet100,
                view=view,
                slice_idx=None,  # Coupe centrale par défaut (comme dans visualize.ipynb)
            )


if __name__ == "__main__":
    main()
