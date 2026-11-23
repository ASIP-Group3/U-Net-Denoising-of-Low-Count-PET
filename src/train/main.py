import pathlib
import os


def main():
    import torch.nn as nn
    import wandb
    from Train import Train_Denoiser

    NAME_RUN = os.getenv('RUN_NAME', 'unnamed')
    CUDA_NAME = "cuda"

    DEBUG_MODE = os.getenv("DEBUG") == "1"       # If DEBUG_MODE enabled: test run initiated with # of samples = batch_size + 5

    # Subject-level split prescribed in docs/announcements/2026-11-04.md.
    Subj_Train = (
        [f"Mouse_FDG_{index:02d}" for index in range(1, 16)]
        + [f"Mouse_PSMA_{index:02d}" for index in range(1, 8)]
    )
    Subj_Valid = ["Mouse_FDG_16", "Mouse_FDG_17", "Mouse_FDG_18", "Mouse_PSMA_08"]
    Subj_Test = ["Mouse_FDG_19", "Mouse_FDG_20", "Mouse_FDG_21", "Mouse_PSMA_09"]

    Inp_Slices = 3
    Inp_Type = ["PET_10", "PET_25", "CT"]  # e.g. ["PET_25", "CT"] or ["PET_10", "PET_25", "CT"]
    Tgt_Type = "PET_100"

    # Pre-processing options
    # Define the ROI from the first PET input and apply it to every modality.
    Crop_ROI = True
    Scale_PET = True
    Scale_CT = True

    Path_Zarr = pathlib.Path(os.environ['DATA_DIR']) / 'MouseData_zarr'
    Path_Ckpt = pathlib.Path(os.environ['CHECKPOINTS_DIR'])

    Feature_Channels = [len(Inp_Type) * Inp_Slices, 32, 64, 128, 256]
    With_Skip = True
    With_Residual_Connection = True

    LossFunction = nn.L1Loss()

    Num_Epochs = int(os.getenv('EPOCHS', 10))
    Batch_Size = int(os.getenv('BATCH_SIZE', 2))
    Optim_Learn_Rate = 1e-4
    Scheduler_Gamma = 1
    Resume_Ckpt = False

    Num_Workers = int(os.getenv('NUM_WORKERS', '4'))
    Prefetch_Factor = int(os.getenv('PREFETCH_FACTOR', '2'))

    Path_Wandb = pathlib.Path(os.environ['WANDB_DIR'])
    Path_Wandb.mkdir(parents=True, exist_ok=True)

    # W&B reads WANDB_API_KEY from the environment automatically.
    with wandb.init(
        project=os.environ['WANDB_PROJECT'],
        dir=str(Path_Wandb),
        name=NAME_RUN,
        config={
            'debug_mode': DEBUG_MODE,
            'train_subjects': Subj_Train,
            'validation_subjects': Subj_Valid,
            'test_subjects': Subj_Test,
            'input_slices': Inp_Slices,
            'input_type': Inp_Type,
            'target_type': Tgt_Type,
            'crop_roi': Crop_ROI,
            'scale_pet': Scale_PET,
            'scale_ct': Scale_CT,
            'feature_channels': Feature_Channels,
            'with_skip': With_Skip,
            'with_residual_connection': With_Residual_Connection,
            'loss_function': type(LossFunction).__name__,
            'batch_size': Batch_Size,
            'learning_rate': Optim_Learn_Rate,
            'scheduler_gamma': Scheduler_Gamma,
        },
    ) as Run:
        Train_Denoiser(
            DEBUG_MODE,
            NAME_RUN,
            CUDA_NAME,
            Subj_Train,
            Subj_Valid,
            Inp_Slices,
            Inp_Type,
            Tgt_Type,
            Path_Zarr,
            Path_Ckpt,
            Feature_Channels,
            With_Skip,
            With_Residual_Connection,
            LossFunction,
            Num_Epochs,
            Batch_Size,
            Optim_Learn_Rate,
            Scheduler_Gamma,
            Resume_Ckpt,
            Run,
            Num_Workers=Num_Workers,
            Prefetch_Factor=Prefetch_Factor,
            Scale_PET=Scale_PET,
            Scale_CT=Scale_CT,
            Crop_ROI=Crop_ROI,
        )


if __name__ == "__main__":
    main()
