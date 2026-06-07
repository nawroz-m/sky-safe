import torch
import torch.nn as nn 

NUM_CLASSES = 20

# build the double conve
class DoubleConve_block(nn.Module):
  def __init__(self, in_c, out_c):
     super().__init__()
     self.double_conv = nn.Sequential(
         nn.Conv2d(in_c, out_c, 3, padding=1, stride=1),
         nn.BatchNorm2d(out_c),
         nn.ReLU(),
         nn.Conv2d(out_c, out_c, 3, padding=1, stride=1),
         nn.BatchNorm2d(out_c),
         nn.ReLU()
     )
  def forward(self, x):
    out = self.double_conv(x)
    return out


# Create downsampling block
class Downsampling_block(nn.Module):
  def __init__(self, in_c, out_c):
     super().__init__()
     self.double_conv = DoubleConve_block(in_c, out_c)
     self.max = nn.MaxPool2d(2)
     self.dropout = nn.Dropout2d(0.3)

  def forward(self, x):
    f = self.double_conv(x)
    out = self.max(f)
    out = self.dropout(out)
    return f, out

# Create upsampling block
class Upsampling_block(nn.Module):
  def __init__(self, in_c, out_c):
     super().__init__()
    #  upsample
     self.convt = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2)
     self.drop = nn.Dropout(0.3)
     self.double_block = DoubleConve_block(out_c*2, out_c)
  def forward(self, x, skip):
    up = self.convt(x)
    # concatenate
    concat = torch.cat([up, skip], dim=1)
    # dropout
    out = self.drop(concat) # (out_c + out_c, out_c)
    # Conv2D twice with ReLU activation
    out = self.double_block(out)
    return out


# Build the U-Net Model
class U_Net(nn.Module):
  def __init__(self):
    super(U_Net, self).__init__()
    # input
    # self.input = nn.Conv2d(3, 64, 3, padding=1) # (B, C, H, W)
    # Downsampling
    self.down1 = Downsampling_block(3, 64)
    self.down2 = Downsampling_block(64, 128)
    self.down3 = Downsampling_block(128, 256)
    self.down4 = Downsampling_block(256, 512)
    # Bottelneck
    self.bottleneck = DoubleConve_block(512, 1024)
    # Upsampling
    self.up6 = Upsampling_block(1024, 512)
    self.up7 = Upsampling_block(512, 256)
    self.up8 = Upsampling_block(256, 128)
    self.up9 = Upsampling_block(128, 64)
    self.output = nn.Conv2d(in_channels=64, out_channels=NUM_CLASSES, kernel_size=1)
  def forward(self, x):
    # x = self.input(x)
    # encoder: contracting path - downsample
    # 1 - downsample
    f1, p1 = self.down1(x)
    # 2 - downsample
    f2, p2 = self.down2(p1)
    # 3 - downsample
    f3, p3 = self.down3(p2)
    # 4 - downsample
    f4, p4 = self.down4(p3)

    # 5 - bottleneck
    bottleneck = self.bottleneck(p4)

    # decoder: expanding path - upsample
    # 6 - upsample
    u6 = self.up6(bottleneck, f4) # f4 is the skip connection
    # 7 - upsample
    u7 = self.up7(u6, f3)
    # 8 - upsample
    u8 = self.up8(u7, f2)
    # 9 - upsample
    u9 = self.up9(u8, f1)
    # outputs
    output = self.output(u9)
    return output
    
# ------
u_net = U_Net()