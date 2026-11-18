
import zarr         # type: ignore    
import torch 
import random
import numpy as np


class Paired_Data_2D(torch.utils.data.Dataset):

    def __init__(self, Subj_List, Path_Zarr, Inp_Type, Tgt_Type, Inp_Slices, Batch_Size, DEBUG_MODE):
        
        self.zf = zarr.open(str(Path_Zarr))

        self.Inp_Type = Inp_Type
        self.Tgt_Type = Tgt_Type
        self.Inp_Slices = Inp_Slices

        self.Search = []

        ## Variables only used in case of debug mode: 
        n_samples = Batch_Size + 5
        n_seen    = 0 
        
        for Subj in Subj_List:

            n_Slices  = self.zf[Subj][self.Inp_Type].shape[0]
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
    
    
    def __getitem__(self, index): 

        Subj, SliceIdx = self.Search[index] 

        Inp_Slice_Strt = SliceIdx - self.Inp_Slices//2 
        Inp_Slice_Stop = SliceIdx + self.Inp_Slices//2 + 1

        z1_Inp, z2_Inp = Inp_Slice_Strt, Inp_Slice_Stop
        z1_Tgt, z2_Tgt = SliceIdx, SliceIdx+1

        Inp_Img = self.zf[Subj][self.Inp_Type][z1_Inp:z2_Inp, :, :]
        Tgt_Img = self.zf[Subj][self.Tgt_Type][z1_Tgt:z2_Tgt, :, :]
        
        Inp_Img = torch.FloatTensor(Inp_Img)
        Tgt_Img = torch.FloatTensor(Tgt_Img)

        Item = {'Subj'     : Subj, 
                'SliceIdx' : SliceIdx, 
                'Inp_Img'  : Inp_Img, 
                'Tgt_Img'  : Tgt_Img
                }

        return Item


def Define_DataLoader(DEBUG_MODE, Subj_Train, Subj_Valid, Path_Zarr, Inp_Slices, Inp_Type, Tgt_Type, Batch_Size):

    print('Processing... DataLoader', flush=True)

    Train_Dataset = Paired_Data_2D(
                        Subj_List = Subj_Train, 
                        Path_Zarr = Path_Zarr, 
                        Inp_Type = Inp_Type, 
                        Tgt_Type = Tgt_Type,
                        Inp_Slices = Inp_Slices, 
                        Batch_Size = Batch_Size,
                        DEBUG_MODE = DEBUG_MODE)

    Valid_Dataset = Paired_Data_2D(
                        Subj_List = Subj_Valid, 
                        Path_Zarr = Path_Zarr, 
                        Inp_Type = Inp_Type, 
                        Tgt_Type = Tgt_Type,
                        Inp_Slices = Inp_Slices, 
                        Batch_Size = Batch_Size,
                        DEBUG_MODE = DEBUG_MODE)
        
    Train_Loader = torch.utils.data.DataLoader(Train_Dataset, batch_size=Batch_Size, collate_fn=CollateFn2D(), shuffle=True)
    Valid_Loader = torch.utils.data.DataLoader(Valid_Dataset, batch_size=Batch_Size, collate_fn=CollateFn2D(), shuffle=False)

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
    