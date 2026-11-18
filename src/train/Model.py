#%%
import torch
import torch.nn as nn


def Count_Model_Params(Model):
    
    Total_Params = sum(p.numel() for p in Model.parameters() if p.requires_grad)
    
    return Total_Params


def resize_and_concat(x_to_resize, x_reference, concatenate=True):

    spatial_inp = x_to_resize.shape[2:]
    spatial_tgt = x_reference.shape[2:]

    x = x_to_resize


    # Crop dimensions that are too large

    crop_slices = [slice(None), slice(None)]

    for s_inp, s_tgt in zip(spatial_inp, spatial_tgt):
        
        if s_inp > s_tgt:
            str = (s_inp - s_tgt) // 2
            end = str + s_tgt
            crop_slices.append(slice(str, end))
        
        else:
            crop_slices.append(slice(None))

    x = x[tuple(crop_slices)]


    # Pad dimensions that are too small

    spatial_now = x.shape[2:]

    pad = []
    
    for s_now, s_tgt in reversed(list(zip(spatial_now, spatial_tgt))):
       
        diff = s_tgt - s_now
        
        if diff > 0:
            left = diff // 2
            right = diff - left
        
        else:
            left = right = 0
        
        pad.extend([left, right])

    if any(pad):
        x = nn.functional.pad(x, pad)

    if concatenate:
        return torch.cat([x, x_reference], dim=1)

    return x


#### CONVOLUTIONAL BLOCKS ####################################################

class Conv_1x1(nn.Module):
    
    def __init__(self, inp_channel, out_channel):
        
        super().__init__()

        self.ConvLayer = nn.Conv2d(inp_channel, out_channel, kernel_size=1, stride=1, padding=0)
        

    def forward(self, x):

        x = self.ConvLayer(x)

        return x


class Conv_3x3(nn.Module):
    
    def __init__(self, inp_channel, out_channel):
        
        super().__init__()

        self.ConvBlock = nn.Sequential(
                            nn.Conv2d(inp_channel, out_channel, kernel_size=3, stride=1, padding=1), 
                            nn.BatchNorm2d(out_channel), 
                            getattr(nn, 'ReLU')())
    
    
    def forward(self, x):
        
        x = self.ConvBlock(x)

        return x


class Double_Conv_Block(nn.Module):
    
    def __init__(self, inp_channel, mid_channel, out_channel):
        
        super().__init__()
        
        self.ConvBlock1 = Conv_3x3(inp_channel, mid_channel)
        self.ConvBlock2 = Conv_3x3(mid_channel, out_channel)
        

    def forward(self, x):

        x = self.ConvBlock1(x)
        x = self.ConvBlock2(x)

        return x



#### ENCODER #################################################################

class DownBlock(nn.Module):
    
    def __init__(self, inp_channel, out_channel):
        
        super().__init__()

        self.DownBlock = nn.Sequential(
                            nn.MaxPool2d(2),
                            Double_Conv_Block(inp_channel, out_channel, out_channel))


    def forward(self, x):

        x = self.DownBlock(x)

        return x



#### DECODER #################################################################

class UpBlock(nn.Module):
    
    def __init__(self, inp_channel, skip_channel, out_channel):
        
        super().__init__()

        self.use_skip = skip_channel > 0 

        self.Upsampl = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        new_inp_channel = inp_channel + skip_channel
        new_mid_channel = inp_channel if self.use_skip else out_channel
        new_out_channel = out_channel

        self.Double_Conv = Double_Conv_Block(new_inp_channel, new_mid_channel, new_out_channel)
    
    
    def forward(self, x, x_skip):

        x = self.Upsampl(x)

        if self.use_skip:
            x = resize_and_concat(x, x_skip, concatenate=True)

        x = self.Double_Conv(x)
        
        return x



#### UNET #####################################################################

class UNet(nn.Module):
    
    def __init__(self, Feature_Channels, With_Skip, With_Residual_Connection):
        
        super().__init__()

        self.With_Skip = With_Skip
        self.With_Residual_Connection = With_Residual_Connection

        self.Num_Inp_Chan = Feature_Channels[0]
        Encoder_NChannels = Feature_Channels[1:] 

        if self.With_Skip:
            Skip_Channels = Encoder_NChannels[:-1]
        else:
            Skip_Channels = [0] * (len(Encoder_NChannels) - 1)
        
        
        # INPUT LAYER

        self.Input_Layer = Double_Conv_Block(self.Num_Inp_Chan, Encoder_NChannels[0], Encoder_NChannels[0])
        

        # ENCODER LAYERS

        self.Downs = nn.ModuleList([
                            DownBlock(
                                    Encoder_NChannels[i],
                                    Encoder_NChannels[i+1],
                                    )
                            for i in range(len(Encoder_NChannels)-1)])
            
            
        # DECODER LAYERS

        self.Ups = nn.ModuleList([
                        UpBlock(
                            Encoder_NChannels[i+1],
                            Skip_Channels[i],
                            Encoder_NChannels[i],
                            )
                        for i in reversed(range(len(Encoder_NChannels)-1))])
    

        # OUTPUT LAYER 

        self.OutConv_Layer = Conv_1x1(Encoder_NChannels[0], 1)
        self.OutActivation = getattr(nn, 'ReLU')()
    
    
    def forward(self, x_input):
        
        # INPUT LAYER

        x = self.Input_Layer(x_input)

        
        # ENCODER LAYERS 

        Save_Encoding_Features = [] # for Skip Connection
        for Encode_Block in self.Downs:
            Save_Encoding_Features.append(x)
            x = Encode_Block(x)


        # DECODER LAYERS

        for Decode_Block in self.Ups:
            x = Decode_Block(x, Save_Encoding_Features.pop())
    

        # OUTPUT LAYER 

        pred = self.OutConv_Layer(x)
        pred = resize_and_concat(pred, x_input, concatenate=False)

        
        # RESIDUAL LEARNING CONNECTION 

        if self.With_Residual_Connection:
            Residual_Channel   = self.Num_Inp_Chan // 2   
            x_input_oneChannel = x_input[:, Residual_Channel:Residual_Channel+1, ...]
            y_output = x_input_oneChannel - pred

        else:
            y_output = pred
        

        # OUTPUT ACTIVATION 

        y_output = self.OutActivation(y_output)
        
        return y_output
        


if ( __name__ == '__main__' ):

    Feature_Channels = [3, 32, 64, 128]
    With_Skip = True
    With_Residual_Connection = True 

    Random_2D_Tensor = torch.rand(1, Feature_Channels[0], 64, 64)

    DL_Model = UNet(Feature_Channels, With_Skip, With_Residual_Connection)

    y_output = DL_Model(Random_2D_Tensor)
    
    print(DL_Model)
    print(f"Trainable params: {Count_Model_Params(DL_Model):,}")
    
    print(f'Input  = {Random_2D_Tensor.shape}')
    print(f'Output = {y_output.shape}')

# %%
