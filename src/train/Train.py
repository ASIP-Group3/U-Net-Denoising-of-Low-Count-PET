
import torch
import datetime
import numpy as np
from contextlib import nullcontext
from time import perf_counter
from tqdm import tqdm
from PIL import Image
import wandb

from Dataloader import Define_DataLoader
from Model import UNet, Count_Model_Params
from Preprocess import denormalize_pet


def Calculate_Loss(LossFunction, Prediction, Target, Spatial_Shapes=None):
    """Average over real crops, excluding the padding used for GPU batching."""
    if Spatial_Shapes is None:
        return LossFunction(Prediction, Target)

    Losses = []
    for index, (Height, Width) in enumerate(Spatial_Shapes):
        Top = (Target.shape[-2] - Height) // 2
        Left = (Target.shape[-1] - Width) // 2
        Region = (slice(index, index + 1), slice(None),
                  slice(Top, Top + Height), slice(Left, Left + Width))
        Losses.append(LossFunction(Prediction[Region], Target[Region]))
    return torch.stack(Losses).mean()


def Add_Images_to_Table(Image_Table, Batch, Tgt_Img, CNN_Img, Image_Losses):
    Target_Images = Tgt_Img.detach().float().cpu().numpy()[:, 0]
    Predicted_Images = CNN_Img.detach().float().cpu().numpy()[:, 0]

    for index, (Target, Prediction) in enumerate(zip(Target_Images, Predicted_Images)):
        Subject = str(Batch['Subj'][index])
        Slice = int(Batch['SliceIdx'][index])
        if 'Spatial_Shape' in Batch:
            Height, Width = Batch['Spatial_Shape'][index]
            Top = (Target.shape[-2] - Height) // 2
            Left = (Target.shape[-1] - Width) // 2
            Target = Target[Top:Top + Height, Left:Left + Width]
            Prediction = Prediction[Top:Top + Height, Left:Left + Width]

        # Use the same intensity window for each target/prediction pair.
        Images = np.stack((Target, Prediction))
        Display_Min = float(Images.min())
        Display_Max = float(Images.max())
        if Display_Max > Display_Min:
            Display_Images = np.rint((Images - Display_Min) / (Display_Max - Display_Min) * 255).astype(np.uint8)
        else:
            Display_Images = np.zeros_like(Images, dtype=np.uint8)

        # PIL images preserve this shared scaling when passed to W&B.
        Image_Table.add_data(
            Subject, Slice,
            wandb.Image(Image.fromarray(Display_Images[0]), caption=f'{Subject}, slice {Slice}: target'),
            wandb.Image(Image.fromarray(Display_Images[1]), caption=f'{Subject}, slice {Slice}: prediction'),
            Image_Losses[index],
        )


@torch.no_grad()
def Evaluate_Denoiser(DL_Model, Data_Loader, LossFunction, Device, MIXED_PRECISION, Description, Image_Table=None):
    """Return mean loss in original PET units, optionally collecting comparisons."""
    DL_Model.eval()
    total_loss = 0
    total_samples = 0

    with tqdm(Data_Loader, desc=Description, unit='batch', dynamic_ncols=True,
              leave=False, disable=None) as Progress:
        for Batch in Progress:
            Inp_Img = Batch['Inp_Img'].to(Device, non_blocking=Data_Loader.pin_memory)
            Tgt_Img = Batch['Tgt_Img'].to(Device, non_blocking=Data_Loader.pin_memory)

            with torch.amp.autocast("cuda") if MIXED_PRECISION else nullcontext():
                CNN_Img = DL_Model(Inp_Img)

            # Restore both sides with the input-derived scale, outside autocast.
            CNN_Img = denormalize_pet(CNN_Img, Batch['PET_Scale'])
            Tgt_Img = denormalize_pet(Tgt_Img, Batch['PET_Scale'])
            Spatial_Shapes = Batch.get('Spatial_Shape')
            LossVal = Calculate_Loss(LossFunction, CNN_Img, Tgt_Img, Spatial_Shapes)
            if Image_Table is not None:
                # Measure each slice in PET units before display normalization.
                Image_Losses = [
                    Calculate_Loss(
                        LossFunction, CNN_Img[index:index + 1], Tgt_Img[index:index + 1],
                        Spatial_Shapes[index:index + 1] if Spatial_Shapes is not None else None,
                    ).item()
                    for index in range(Inp_Img.shape[0])
                ]

            batch_samples = Inp_Img.shape[0]
            total_loss += LossVal.item() * batch_samples
            total_samples += batch_samples
            Progress.set_postfix(loss=f'{total_loss / total_samples:.6f}')

            if Image_Table is not None:
                Add_Images_to_Table(Image_Table, Batch, Tgt_Img, CNN_Img, Image_Losses)

    if total_samples == 0:
        raise ValueError(f'{Description}: cannot evaluate an empty dataset')

    return total_loss / total_samples


def Train_Denoiser(
        DEBUG_MODE, NAME_RUN, CUDA_NAME, Subj_Train, Subj_Valid, Inp_Slices, Inp_Type, Tgt_Type, Path_Zarr, Path_Ckpt,
        Feature_Channels, With_Skip, With_Residual_Connection, LossFunction, Num_Epochs, Batch_Size, Optim_Learn_Rate, Scheduler_Gamma, Resume_Ckpt, Run,
        Num_Workers=4, Prefetch_Factor=2, Scale_PET=False, Scale_CT=False, Crop_ROI=False):

    ## GENERAL SET-UP ---------------------------------------

    start_time_run = datetime.datetime.now()

    if DEBUG_MODE:
        print(f'DEBUG MODE ENABLED - Initiating test run with {Batch_Size + 5} samples', flush=True)
        Num_Epochs  = 2  # -> DEBUG MODE will run for 2 epochs
        Resume_Ckpt = False

    else:
        print(f'Train subjects: {len(Subj_Train)}', flush=True)
        print(f'Valid subjects: {len(Subj_Valid)}', flush=True)


    ## DEVICE SET-UP ---------------------------------------

    if torch.cuda.is_available() and not DEBUG_MODE:
        Device = torch.device(CUDA_NAME)
        MIXED_PRECISION = True

        if hasattr(torch.amp, "GradScaler"):
            GradScaler = torch.amp.GradScaler("cuda")
        else:  # PyTorch 2.1 on the HPC uses the legacy API.
            GradScaler = torch.cuda.amp.GradScaler()

        print(f'DEVICE = {torch.cuda.get_device_name(Device)}', flush=True)
    elif torch.backends.mps.is_available() and not DEBUG_MODE:
        Device = torch.device("mps")
        MIXED_PRECISION = False
        print(f'DEVICE = Apple Metal Performance Shaders (MPS)', flush=True)
    else:
        Device  = torch.device('cpu')
        MIXED_PRECISION = False
        print('DEVICE = CPU', flush=True)


    ## NETWORK SET-UP --------------------------------------

    if Feature_Channels[0] != len(Inp_Type) * Inp_Slices:
        raise ValueError('Input channels must equal len(Inp_Type) * Inp_Slices')

    # CT provides context; the residual reference is the first PET modality.
    Residual_Input = next((index for index, Modality in enumerate(Inp_Type)
                           if Modality.startswith('PET_')), None)
    if With_Residual_Connection and Residual_Input is None:
        raise ValueError('Residual learning requires a PET modality in Inp_Type')
    Residual_Channel = (Residual_Input * Inp_Slices + Inp_Slices // 2
                        if Residual_Input is not None else None)

    DL_Model = UNet(Feature_Channels, With_Skip, With_Residual_Connection,
                    Residual_Channel=Residual_Channel)
    DL_Model = DL_Model.to(Device)

    print(f'Number of Model Parameters = {Count_Model_Params(DL_Model)}', flush=True)


    ## TRAINING SET-UP ---------------------------------------

    Optimizer  = torch.optim.Adam(DL_Model.parameters(), lr=Optim_Learn_Rate)
    Scheduler  = torch.optim.lr_scheduler.ExponentialLR(Optimizer, gamma=Scheduler_Gamma)


    ## DATASETS AND DATALOADERS --------------------------------------

    Pin_Memory = Device.type == 'cuda'  # Also covers AMD GPUs via ROCm.
    Train_Loader, Valid_Loader = Define_DataLoader(
        DEBUG_MODE, Subj_Train, Subj_Valid, Path_Zarr, Inp_Slices, Inp_Type, Tgt_Type, Batch_Size,
        Num_Workers=Num_Workers, Prefetch_Factor=Prefetch_Factor, Pin_Memory=Pin_Memory,
        Scale_PET=Scale_PET, Scale_CT=Scale_CT, Crop_ROI=Crop_ROI,
        ROI_Min_Size=2 ** len(Feature_Channels))  # Supplement 1.2: 2 ** (encoding blocks + 1).


    ## INITIALIZATION ------------------------------------------------

    if Resume_Ckpt:
        Checkpoint = torch.load(Path_Ckpt / '{}.pt'.format(NAME_RUN))
        Start_Epoch = Checkpoint['Current_Epoch'] + 1
        Best_Epoch = Checkpoint['Best_Epoch']
        Best_Loss = Checkpoint['Best_Loss']
        Best_State = Checkpoint['Best_State']
        DL_Model.load_state_dict(Checkpoint['DL_Model'])
        Optimizer.load_state_dict(Checkpoint['Optimizer'])
        Scheduler.load_state_dict(Checkpoint['Scheduler'])
    else:
        Start_Epoch = 0
        Best_Epoch = 0
        Best_Loss = np.inf

    Run.config.update({
        'num_epochs': Num_Epochs,
        'resume_checkpoint': Resume_Ckpt,
        'start_epoch': Start_Epoch,
        'device': str(Device),
        'model_parameters': Count_Model_Params(DL_Model),
        'num_workers': Num_Workers,
        'prefetch_factor': Prefetch_Factor if Num_Workers > 0 else None,
        'pin_memory': Pin_Memory,
        'persistent_workers': Num_Workers > 0,
        'residual_input_type': Inp_Type[Residual_Input] if With_Residual_Connection else None,
        'residual_channel': Residual_Channel if With_Residual_Connection else None,
        'optimization_loss_units': 'normalized_pet' if Scale_PET else 'original_pet',
        'reported_loss_units': 'original_pet',
        'batch_spatial_shape': Train_Loader.collate_fn.Pad_Size,
    })
    Run.define_metric('epoch')
    for Metric_Group in ('loss/*', 'parameters/*', 'time/*', 'final/*'):
        Run.define_metric(Metric_Group, step_metric='epoch')


    #####################
    ## START OF SCRIPT ##
    #####################

    print('---- TRAINING START', flush=True)
    start_training_seconds = perf_counter()

    for Current_Epoch in range(Start_Epoch, Num_Epochs):

        start_time_epoch = datetime.datetime.now()

        ## TRAINING ---------------------------------------

        DL_Model.train()
        train_loss_per_epoch = 0
        train_sample_number = 0

        Train_Progress = tqdm(
            Train_Loader, desc=f'Training {Current_Epoch + 1}/{Num_Epochs}',
            unit='batch', dynamic_ncols=True, leave=False, disable=None)

        for Train_Batch in Train_Progress:

            # Load data
            Inp_Img = Train_Batch['Inp_Img'].to(Device, non_blocking=Pin_Memory)
            Tgt_Img = Train_Batch['Tgt_Img'].to(Device, non_blocking=Pin_Memory)
            Spatial_Shapes = Train_Batch.get('Spatial_Shape')

            # Perform training
            Optimizer.zero_grad()
            if MIXED_PRECISION:
                with torch.amp.autocast("cuda"):
                    CNN_Img = DL_Model(Inp_Img)
                    LossVal = Calculate_Loss(LossFunction, CNN_Img, Tgt_Img, Spatial_Shapes)
                GradScaler.scale(LossVal).backward()
                GradScaler.step(Optimizer)
                GradScaler.update()

            else:
                CNN_Img = DL_Model(Inp_Img)
                LossVal = Calculate_Loss(LossFunction, CNN_Img, Tgt_Img, Spatial_Shapes)
                LossVal.backward()
                Optimizer.step()

            Scheduler.step()

            # Optimize in normalized units; report losses in original PET units.
            with torch.no_grad():
                train_loss_per_batch = Calculate_Loss(
                    LossFunction,
                    denormalize_pet(CNN_Img.detach(), Train_Batch['PET_Scale']),
                    denormalize_pet(Tgt_Img, Train_Batch['PET_Scale']),
                    Spatial_Shapes,
                ).item()
            train_batch_samples = Inp_Img.shape[0]
            train_loss_per_epoch += train_loss_per_batch * train_batch_samples
            train_sample_number += train_batch_samples
            Train_Progress.set_postfix(loss=f'{train_loss_per_epoch / train_sample_number:.6f}')


        # --- TRAINING EPOCH COMPLETED
        end_time_train_epoch = datetime.datetime.now()
        time_train_epoch = end_time_train_epoch - start_time_epoch
        Train_Loss = train_loss_per_epoch / train_sample_number
        print(f'TRAINING: Epoch [{Current_Epoch}] \t Run Time = {str(time_train_epoch)} \t Loss = {round(Train_Loss, 6)}', flush=True)


        ## VALIDATION ---------------------------------------

        Valid_Loss = Evaluate_Denoiser(
            DL_Model, Valid_Loader, LossFunction, Device, MIXED_PRECISION,
            f'Validation {Current_Epoch + 1}/{Num_Epochs}')


        # --- VALIDATION EPOCH COMPLETED
        end_time_val_epoch = datetime.datetime.now()
        time_val_epoch = end_time_val_epoch - end_time_train_epoch
        print(f'VALIDATION: Epoch [{Current_Epoch}] \t Run Time = {str(time_val_epoch)} \t Loss = {round(Valid_Loss, 6)}', flush=True)


        # --- END OF EPOCH: UPDATE and SAVE

        total_run_time = datetime.datetime.now() - start_time_run
        print(f'EPOCH [{Current_Epoch}] COMPLETED -- Run Time = {str(total_run_time)}', flush=True)

        if (Valid_Loss < Best_Loss):
            Best_State = DL_Model.state_dict()
            Best_Epoch = Current_Epoch
            Best_Loss = Valid_Loss

            Checkpoint = {
                    'Current_Epoch':  Current_Epoch,
                    'Best_Epoch':     Best_Epoch,
                    'Best_Loss':      Best_Loss,
                    'Best_State':     Best_State,
                    'DL_Model':       DL_Model.state_dict(),
                    'Optimizer':      Optimizer.state_dict(),
                    'Scheduler':      Scheduler.state_dict()}

            Path_Ckpt.mkdir(parents=True, exist_ok=True)
            torch.save(Checkpoint, Path_Ckpt / '{}.pt'.format(NAME_RUN))

        print(f'Best Epoch [{Best_Epoch}]', flush=True)

        elapsed_seconds = perf_counter() - start_training_seconds
        Run.log({
            'epoch': Current_Epoch + 1,
            'loss/train_loss': Train_Loss,
            'loss/validation_loss': Valid_Loss,
            'loss/best_validation_loss': Best_Loss,
            'parameters/learning_rate': Optimizer.param_groups[0]['lr'],
            'time/elapsed_seconds': elapsed_seconds,
            'time/elapsed_minutes': elapsed_seconds / 60,
            'time/elapsed_hours': elapsed_seconds / 3600,
        })

    ## FINAL EVALUATION: FIXED FINAL WEIGHTS, FULL DATASETS ------------

    if DEBUG_MODE:
        Final_Train_Loader, Final_Valid_Loader = Define_DataLoader(
            False, Subj_Train, Subj_Valid, Path_Zarr, Inp_Slices, Inp_Type, Tgt_Type, Batch_Size,
            Num_Workers=Num_Workers, Prefetch_Factor=Prefetch_Factor, Pin_Memory=Pin_Memory,
            Scale_PET=Scale_PET, Scale_CT=Scale_CT, Crop_ROI=Crop_ROI,
            ROI_Min_Size=2 ** len(Feature_Channels))
    else:
        Final_Train_Loader, Final_Valid_Loader = Train_Loader, Valid_Loader

    Image_Columns = ['subject', 'slice', 'target', 'prediction', 'loss']
    Final_Train_Images = wandb.Table(columns=Image_Columns)
    Final_Valid_Images = wandb.Table(columns=Image_Columns)

    Final_Train_Loss = Evaluate_Denoiser(
        DL_Model, Final_Train_Loader, LossFunction, Device, MIXED_PRECISION,
        'Final training loss', Image_Table=Final_Train_Images)
    Final_Valid_Loss = Evaluate_Denoiser(
        DL_Model, Final_Valid_Loader, LossFunction, Device, MIXED_PRECISION,
        'Final validation loss', Image_Table=Final_Valid_Images)

    Run.log({
        'epoch': Num_Epochs,
        'final/train_loss': Final_Train_Loss,
        'final/validation_loss': Final_Valid_Loss,
        'images/train': Final_Train_Images,
        'images/validation': Final_Valid_Images,
    })

    print(f'FINAL: Training Loss = {Final_Train_Loss:.6f} \t Validation Loss = {Final_Valid_Loss:.6f}', flush=True)

    return
