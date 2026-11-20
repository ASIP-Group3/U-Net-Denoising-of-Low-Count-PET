
import zarr         # type: ignore
import torch
import numpy as np

from Preprocess import normalize_ct, normalize_pet


class Paired_Data_2D(torch.utils.data.Dataset):

    def __init__(self, Subj_List, Path_Zarr, Inp_Type, Tgt_Type, Inp_Slices, Batch_Size, DEBUG_MODE,
                 Scale_PET=False, Scale_CT=False):

        if isinstance(Inp_Type, str) or len(Inp_Type) == 0:
            raise ValueError('Inp_Type must be a non-empty list of modality names')
        if Inp_Slices < 1 or Inp_Slices % 2 == 0:
            raise ValueError('Inp_Slices must be a positive odd number')

        self.Scale_PET = Scale_PET
        self.PET_Channels = [
            index * Inp_Slices + offset
            for index, Modality in enumerate(Inp_Type) if Modality.startswith('PET_')
            for offset in range(Inp_Slices)
        ]
        if Scale_PET and (not self.PET_Channels or not Tgt_Type.startswith('PET_')):
            raise ValueError('PET scaling requires a PET input modality and a PET target')

        self.Scale_CT = Scale_CT
        self.CT_Channels = [
            index * Inp_Slices + offset
            for index, Modality in enumerate(Inp_Type) if Modality == 'CT'
            for offset in range(Inp_Slices)
        ]

        self.Path_Zarr = str(Path_Zarr)
        # Only read metadata here. Each worker opens its own read-only store
        # lazily, rather than sharing store handles or Zarr background threads.
        zf = zarr.open(self.Path_Zarr, mode='r')
        self.zf = None
        self.Arrays = {}

        self.Inp_Type = list(Inp_Type)
        self.Tgt_Type = Tgt_Type
        self.Inp_Slices = Inp_Slices

        self.Search = []

        ## Variables only used in case of debug mode:
        n_samples = Batch_Size + 5
        n_seen    = 0

        for Subj in Subj_List:

            Subject_Group = zf[Subj]
            Target_Shape = Subject_Group[self.Tgt_Type].shape
            if len(Target_Shape) != 3:
                raise ValueError(f'{Subj}: expected volumes with shape [slices, height, width]')
            for Modality in self.Inp_Type:
                if Subject_Group[Modality].shape != Target_Shape:
                    raise ValueError(f'{Subj}: {Modality} and {self.Tgt_Type} must have matching shapes')

            n_Slices = Target_Shape[0]
            SliceList = range(Inp_Slices//2, n_Slices - Inp_Slices//2)

            for SliceIdx in SliceList:

                if not DEBUG_MODE:  ## all samples included for training & validation data loaders
                    self.Search.append((Subj, SliceIdx))

                else: ## DEBUG MODE
                    n_seen += 1
                    if n_seen <= n_samples:
                        self.Search.append((Subj, SliceIdx))

        print(f'Number of Slices # = {len(self.Search)}', flush=True)


    def __len__(self):
        LengthLoader = len(self.Search)
        return LengthLoader


    def __getstate__(self):
        State = self.__dict__.copy()
        State['zf'] = None
        State['Arrays'] = {}
        return State


    def __getitem__(self, index):

        Subj, SliceIdx = self.Search[index]

        if self.zf is None:
            self.zf = zarr.open(self.Path_Zarr, mode='r')
        if Subj not in self.Arrays:
            Subject_Group = self.zf[Subj]
            self.Arrays[Subj] = (
                [Subject_Group[Modality] for Modality in self.Inp_Type],
                Subject_Group[self.Tgt_Type],
            )
        Inp_Arrays, Tgt_Array = self.Arrays[Subj]

        Inp_Slice_Strt = SliceIdx - self.Inp_Slices//2
        Inp_Slice_Stop = SliceIdx + self.Inp_Slices//2 + 1

        z1_Inp, z2_Inp = Inp_Slice_Strt, Inp_Slice_Stop
        z1_Tgt, z2_Tgt = SliceIdx, SliceIdx+1

        # Group neighbouring slices by modality, preserving the configured order.
        Inp_Img = np.concatenate(
            [Array[z1_Inp:z2_Inp, :, :] for Array in Inp_Arrays], axis=0).astype(np.float32, copy=False)
        Tgt_Img = Tgt_Array[z1_Tgt:z2_Tgt, :, :]

        PET_Scale = 1.0
        if self.Scale_PET:
            # Scale only PET channels, before batch padding can affect the data.
            PET_Img, Tgt_Img, PET_Scale = normalize_pet(
                Inp_Img[self.PET_Channels], Tgt_Img)
            Inp_Img[self.PET_Channels] = PET_Img

        if self.Scale_CT and self.CT_Channels:
            Inp_Img[self.CT_Channels] = normalize_ct(Inp_Img[self.CT_Channels])

        Inp_Img = torch.FloatTensor(Inp_Img)
        Tgt_Img = torch.FloatTensor(Tgt_Img)

        Item = {'Subj'     : Subj,
                'SliceIdx' : SliceIdx,
                'Inp_Img'  : Inp_Img,
                'Tgt_Img'  : Tgt_Img,
                'PET_Scale': PET_Scale
                }

        return Item


def Define_DataLoader(DEBUG_MODE, Subj_Train, Subj_Valid, Path_Zarr, Inp_Slices, Inp_Type, Tgt_Type, Batch_Size,
                      Num_Workers=4, Prefetch_Factor=2, Pin_Memory=False, Scale_PET=False, Scale_CT=False):

    if Num_Workers < 0:
        raise ValueError('NUM_WORKERS must be non-negative')
    if Prefetch_Factor < 1:
        raise ValueError('PREFETCH_FACTOR must be at least 1')

    print(f'Processing... DataLoader ({Num_Workers} workers per loader)', flush=True)

    Train_Dataset = Paired_Data_2D(
                        Subj_List = Subj_Train,
                        Path_Zarr = Path_Zarr,
                        Inp_Type = Inp_Type,
                        Tgt_Type = Tgt_Type,
                        Inp_Slices = Inp_Slices,
                        Batch_Size = Batch_Size,
                        DEBUG_MODE = DEBUG_MODE,
                        Scale_PET = Scale_PET,
                        Scale_CT = Scale_CT)

    Valid_Dataset = Paired_Data_2D(
                        Subj_List = Subj_Valid,
                        Path_Zarr = Path_Zarr,
                        Inp_Type = Inp_Type,
                        Tgt_Type = Tgt_Type,
                        Inp_Slices = Inp_Slices,
                        Batch_Size = Batch_Size,
                        DEBUG_MODE = DEBUG_MODE,
                        Scale_PET = Scale_PET,
                        Scale_CT = Scale_CT)

    Loader_Options = {
        'batch_size': Batch_Size,
        'collate_fn': CollateFn2D(),
        'num_workers': Num_Workers,
        'pin_memory': Pin_Memory,
    }

    if Num_Workers > 0:
        Loader_Options.update(
            # Avoid inheriting GPU state and Zarr threads from the training process.
            multiprocessing_context='spawn',
            persistent_workers=True,
            prefetch_factor=Prefetch_Factor,
        )

    Train_Loader = torch.utils.data.DataLoader(Train_Dataset, shuffle=True, **Loader_Options)
    Valid_Loader = torch.utils.data.DataLoader(Valid_Dataset, shuffle=False, **Loader_Options)

    return Train_Loader, Valid_Loader


class CollateFn2D():

    def __call__(self, item_list):

        batch = {}

        for key in item_list[0].keys():

            if key in ['Inp_Img', 'Tgt_Img']:

                tensor_list = [item[key] for item in item_list]
                shape_list  = [tensor.shape for tensor in tensor_list]

                height_max = max(shape[-2] for shape in shape_list)
                width_max  = max(shape[-1] for shape in shape_list)

                pad_list = []

                for shape in shape_list:

                    left_pad   = (width_max  - shape[-1]) // 2
                    right_pad  = -(-(width_max  - shape[-1]) // 2)
                    top_pad    = (height_max - shape[-2]) // 2
                    bottom_pad = -(-(height_max - shape[-2]) // 2)

                    pad_list.append((left_pad, right_pad, top_pad, bottom_pad))

                pad_tensor = torch.stack([torch.nn.functional.pad(tensor, padding, value=0) for tensor, padding in zip(tensor_list, pad_list)])
                batch[key] = pad_tensor

            else:
                batch[key] = np.stack([item[key] for item in item_list])

        return batch
