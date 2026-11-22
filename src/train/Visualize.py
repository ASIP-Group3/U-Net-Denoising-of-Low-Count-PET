import numpy as np
import torch
import wandb
import zarr
from PIL import Image


VIEWS = ('transverse', 'coronal', 'sagittal')


def middle_slice(Volume, Axis):
    Region = [slice(None)] * 3
    Region[Axis] = Volume.shape[Axis] // 2
    return np.asarray(Volume[tuple(Region)])


def display_image(Values, Caption, Is_CT=False):
    # Match src/visualize.ipynb: gray_r [0, 4] for PET, gray [-1000, 2200] for CT.
    Minimum, Maximum = (-1000, 2200) if Is_CT else (0, 4)
    Valid = np.isfinite(Values)
    Pixels = np.clip((np.nan_to_num(Values) - Minimum) / (Maximum - Minimum), 0, 1)
    if not Is_CT:
        Pixels = 1 - Pixels
    Pixels = np.rint(Pixels * 255).astype(np.uint8)
    # Unpredicted voxels (outside the ROI or slice context) remain transparent.
    RGBA = np.stack((Pixels, Pixels, Pixels, Valid.astype(np.uint8) * 255), axis=-1)
    return wandb.Image(Image.fromarray(RGBA), caption=Caption)


class Visualization_Images:
    """Collect the notebook's three middle views during final evaluation.

    Keep only these planes for the first five sorted mice, rather than storing
    full predicted volumes or logging every transverse slice in the datasets.
    """

    def __init__(self, Path_Zarr, Tgt_Type):
        self.Data = zarr.open(str(Path_Zarr), mode='r')
        self.Subjects = sorted(Subj for Subj in self.Data.keys() if Subj.startswith('Mouse'))[:5]
        self.Tgt_Type = Tgt_Type
        self.Predictions = {}
        for Subj in self.Subjects:
            Depth, Height, Width = self.Data[Subj][Tgt_Type].shape
            self.Predictions[Subj] = [
                np.full(Shape, np.nan, dtype=np.float32)
                for Shape in ((Height, Width), (Depth, Width), (Depth, Height))
            ]

    def add_batch(self, Batch, CNN_Img, Dataset):
        Indices = [index for index, Subj in enumerate(Batch['Subj']) if Subj in self.Predictions]
        if not Indices:
            return
        Predictions = CNN_Img[Indices, 0].detach().float().cpu().numpy()
        for index, Prediction in zip(Indices, Predictions):
            Subj = str(Batch['Subj'][index])
            SliceIdx = int(Batch['SliceIdx'][index])
            Transverse, Coronal, Sagittal = self.Predictions[Subj]
            Height, Width = Transverse.shape
            Rows, Cols = (Dataset.ROIs[Subj, SliceIdx] if Dataset.Crop_ROI
                          else (slice(0, Height), slice(0, Width)))

            # Remove batch padding, then restore the crop to volume coordinates.
            Crop_Height, Crop_Width = Rows.stop - Rows.start, Cols.stop - Cols.start
            Top = (Prediction.shape[0] - Crop_Height) // 2
            Left = (Prediction.shape[1] - Crop_Width) // 2
            Prediction = Prediction[Top:Top + Crop_Height, Left:Left + Crop_Width]
            if SliceIdx == Coronal.shape[0] // 2:
                Transverse[Rows, Cols] = Prediction
            if Rows.start <= Height // 2 < Rows.stop:
                Coronal[SliceIdx, Cols] = Prediction[Height // 2 - Rows.start, :]
            if Cols.start <= Width // 2 < Cols.stop:
                Sagittal[SliceIdx, Rows] = Prediction[:, Width // 2 - Cols.start]

    def to_table(self, LossFunction):
        Table = wandb.Table(columns=[
            'subject', 'view', 'slice', 'PET_10', 'PET_25', 'target', 'CT', 'prediction', 'loss',
        ])
        for Subj in self.Subjects:
            Group = self.Data[Subj]
            for Axis, View in enumerate(VIEWS):
                SliceIdx = Group[self.Tgt_Type].shape[Axis] // 2
                Caption = f'{Subj}, {View}, slice {SliceIdx}'
                Target = middle_slice(Group[self.Tgt_Type], Axis)
                Prediction = self.Predictions[Subj][Axis]
                # Report loss in original PET units over predicted voxels only.
                Valid = np.isfinite(Prediction)
                Loss = (LossFunction(torch.from_numpy(Prediction[Valid]),
                                     torch.as_tensor(Target[Valid], dtype=torch.float32)).item()
                        if Valid.any() else None)
                Images = [
                    display_image(middle_slice(Group[Modality], Axis), f'{Caption}: {Modality}',
                                  Is_CT=Modality == 'CT')
                    for Modality in ('PET_10', 'PET_25', self.Tgt_Type, 'CT')
                ]
                Table.add_data(
                    Subj, View, SliceIdx, *Images,
                    display_image(Prediction, f'{Caption}: prediction (unpredicted voxels transparent)'),
                    Loss,
                )
        return Table
