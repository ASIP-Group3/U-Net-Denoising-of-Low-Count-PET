#%%
import pathlib
import os
import torch.nn as nn
from Train import Train_Denoiser

NAME_RUN = os.gentenv('RUN_NAME', 'unnamed')
CUDA_NAME = "cuda"

DEBUG_MODE = os.getenv("DEBUG") == "1"       # If DEBUG_MODE enabled: test run initiated with # of samples = batch_size + 5

Subj_Train = ["Mouse_FDG_01"]
Subj_Valid = ["Mouse_FDG_02"]

Inp_Slices = 3
Inp_Type = "PET_10"
Tgt_Type = "PET_100"

Path_Zarr = pathlib.Path(os.environ['DATA_DIR']) / 'MouseData_zarr'
Path_Ckpt = pathlib.Path(os.environ['CHECKPOINTS_DIR'])

Feature_Channels = [Inp_Slices, 32, 64, 128, 256]
With_Skip = True
With_Residual_Connection = True

LossFunction = nn.L1Loss()

Num_Epochs = 10
Batch_Size = 2
Optim_Learn_Rate = 1e-4
Scheduler_Gamma = 1
Resume_Ckpt = False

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
    Resume_Ckpt
    )


# %%
