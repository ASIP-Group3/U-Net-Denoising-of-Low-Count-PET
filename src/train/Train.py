
import torch
import datetime
import numpy as np
from tqdm import tqdm

from Dataloader import Define_DataLoader
from Model import UNet, Count_Model_Params


def Train_Denoiser(
        DEBUG_MODE, NAME_RUN, CUDA_NAME, Subj_Train, Subj_Valid, Inp_Slices, Inp_Type, Tgt_Type, Path_Zarr, Path_Ckpt,
        Feature_Channels, With_Skip, With_Residual_Connection, LossFunction, Num_Epochs, Batch_Size, Optim_Learn_Rate, Scheduler_Gamma, Resume_Ckpt):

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

    DL_Model = UNet(Feature_Channels, With_Skip, With_Residual_Connection)
    DL_Model = DL_Model.to(Device)

    print(f'Number of Model Parameters = {Count_Model_Params(DL_Model)}', flush=True)


    ## TRAINING SET-UP ---------------------------------------

    Optimizer  = torch.optim.Adam(DL_Model.parameters(), lr=Optim_Learn_Rate)
    Scheduler  = torch.optim.lr_scheduler.ExponentialLR(Optimizer, gamma=Scheduler_Gamma)


    ## DATASETS AND DATALOADERS --------------------------------------

    Train_Loader, Valid_Loader = Define_DataLoader(DEBUG_MODE, Subj_Train, Subj_Valid, Path_Zarr, Inp_Slices, Inp_Type, Tgt_Type, Batch_Size)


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


    #####################
    ## START OF SCRIPT ##
    #####################

    print('---- TRAINING START', flush=True)

    for Current_Epoch in range(Start_Epoch, Num_Epochs):

        start_time_epoch = datetime.datetime.now()

        ## TRAINING ---------------------------------------

        DL_Model.train()
        train_loss_per_epoch = 0
        train_batch_number = 0

        Train_Progress = tqdm(
            Train_Loader, desc=f'Training {Current_Epoch + 1}/{Num_Epochs}',
            unit='batch', dynamic_ncols=True, leave=False, disable=None)

        for train_batch_number, Train_Batch in enumerate(Train_Progress, start=1):

            # Load data
            Inp_Img = Train_Batch['Inp_Img'].to(Device)
            Tgt_Img = Train_Batch['Tgt_Img'].to(Device)

            # Perform training
            Optimizer.zero_grad()
            if MIXED_PRECISION:
                with torch.amp.autocast("cuda"):
                    CNN_Img = DL_Model(Inp_Img)
                    LossVal = LossFunction(CNN_Img, Tgt_Img)
                GradScaler.scale(LossVal).backward()
                GradScaler.step(Optimizer)
                GradScaler.update()

            else:
                CNN_Img = DL_Model(Inp_Img)
                LossVal = LossFunction(CNN_Img, Tgt_Img)
                LossVal.backward()
                Optimizer.step()

            Scheduler.step()

            # Train loss: update metrics
            train_loss_per_batch = LossVal.item()
            train_loss_per_epoch += train_loss_per_batch
            Train_Progress.set_postfix(loss=f'{train_loss_per_epoch / train_batch_number:.6f}')


        # --- TRAINING EPOCH COMPLETED
        end_time_train_epoch = datetime.datetime.now()
        time_train_epoch = end_time_train_epoch - start_time_epoch
        Train_Loss = train_loss_per_epoch / train_batch_number
        print(f'TRAINING: Epoch [{Current_Epoch}] \t Run Time = {str(time_train_epoch)} \t Loss = {round(Train_Loss, 6)}', flush=True)


        ## VALIDATION ---------------------------------------

        DL_Model.eval()
        val_loss_per_epoch = 0
        val_batch_number = 0

        Valid_Progress = tqdm(
            Valid_Loader, desc=f'Validation {Current_Epoch + 1}/{Num_Epochs}',
            unit='batch', dynamic_ncols=True, leave=False, disable=None)

        for val_batch_number, Valid_Batch in enumerate(Valid_Progress, start=1):

            # Load data
            Inp_Img = Valid_Batch['Inp_Img'].to(Device)
            Tgt_Img = Valid_Batch['Tgt_Img'].to(Device)

            # Perform validation
            with torch.no_grad():
                if MIXED_PRECISION:
                    with torch.amp.autocast("cuda"):
                        CNN_Img = DL_Model(Inp_Img)
                        LossVal = LossFunction(CNN_Img, Tgt_Img)
                else:
                    CNN_Img = DL_Model(Inp_Img)
                    LossVal = LossFunction(CNN_Img, Tgt_Img)

            # Train loss: update metrics
            val_loss_per_batch = LossVal.item()
            val_loss_per_epoch += val_loss_per_batch
            Valid_Progress.set_postfix(loss=f'{val_loss_per_epoch / val_batch_number:.6f}')


        # --- VALIDATION EPOCH COMPLETED
        end_time_val_epoch = datetime.datetime.now()
        time_val_epoch = end_time_val_epoch - end_time_train_epoch
        Valid_Loss = val_loss_per_epoch / val_batch_number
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

    return
