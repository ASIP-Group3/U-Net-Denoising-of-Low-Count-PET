# Practical Session 3: U-Net Denoising of Low-Count PET

Authors: Florence Muller, Boris Vervenne 

In this practical session, students train a 2D U-Net (PyTorch) to denoise low-count
mouse PET images, using the full-count (100%) image as the training target. The
data is large and is **not included in this repository**: it stays on the UGent HPC
(see [Data](#data)).

## Contents

```
Preprocess/
  0_Visualize_Mouse_Data.ipynb     Look at the raw PET (10%, 25%, 100%) and CT data
  1_Preprocess_Mouse_Data.ipynb    Preprocess the data and store it as zarr arrays
Supervised/
  Dataloader.py                    Paired 2D dataset (multi-slice input, single-slice target)
  Model.py                         U-Net model
  Train.py                         Training and validation loop
  Example_Run_Main.py              Example script that sets the hyperparameters and starts training
Results/                           Output folder (e.g. checkpoints)
TestInstallation.py                Checks that PyTorch and a GPU are available
modules.txt                        HPC modules used for this practical
requirements.txt                   additional python packages to install (empty, but needs to be present)
```

## Data

The raw data (`.npy` volumes of the mouse PET and CT scans) is stored on the HPC at:

```
/data/gent/courses/YYYY/ASIP_E092841/input/P2_UNet_denoising_data
```

Replace `YYYY` by the correct year.
This folder is read-only and shared by everyone. **Do not copy it and do not change
this path.** The notebooks read from it directly.

The preprocessing notebook converts the data to zarr arrays. These are written to
your own group folder:

```
/data/gent/courses/YYYY/ASIP_E092841/groups/groupXX/P2_UNet_denoising/MouseData_zarr
```

Replace `groupXX` by your own group number and `YYYY` by the correct year. The training script reads the zarr data
from here and writes its checkpoints to
`/data/gent/courses/YYYY/ASIP_E092841/groups/groupXX/P2_UNet_denoising/Results/Checkpoints`.

## Setup

1. Copy this repository to your group folder on the HPC (e.g. via the files
   navigator on login.hpc.ugent.be), so that you end up with
   `/data/gent/courses/YYYY/ASIP_E092841/groups/groupXX/P2_UNet_denoising/`.
2. Launch an interactive session on the HPC (see below).
3. Run `python TestInstallation.py` in a terminal. It should report that a GPU is
   available. If it falls back to the CPU, the session did not get access to the GPU.

### Launching an interactive session

Launch an interactive session with the following settings

- cluster = donphan (each node has a shared GPU, see the
  [donphan/gallade documentation](https://docs.hpc.ugent.be/macOS/2023/donphan-gallade/))
- time = personal choice
- number of nodes = 1
- number of cores = 1
- working directory = `/data/gent/courses/YYYY/ASIP_E092841/groups/groupXX/P2_UNet_denoising`
- custom code =

  ```bash
  cd /data/gent/courses/YYYY/ASIP_E092841/groups/groupXX/P2_UNet_denoising
  module load vsc-venv
  source vsc-venv --activate --requirements requirements.txt --modules modules.txt
  ```
Use **code-server** instead of a **jupyter notebook** (VS Code in the browser) since you will also work with .py files.

## Running the assignment

1. **Explore:** run `Preprocess/0_Visualize_Mouse_Data.ipynb` to look at the data.
2. **Preprocess:** implement the missing preprocessing steps in
   `Preprocess/1_Preprocess_Mouse_Data.ipynb` and run it to write the zarr arrays.
3. **Train:** set your paths and hyperparameters in `Supervised/Example_Run_Main.py`
   and run it from the `Supervised/` folder.

   ```bash
   cd Supervised
   python Example_Run_Main.py
   ```

   The input is the low-count image (`Inp_Type`, e.g. `PET_10`) with `Inp_Slices`
   neighbouring slices as channels, and the target is the matching slice of the
   high-count image (`Tgt_Type`, e.g. `PET_100`).
