import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# DOUBLE CONVOLUTION BLOCK
# --------------------------------------------------

class DoubleConv(nn.Module):
    """
    Two convolutional layers with BatchNorm and ReLU.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


# --------------------------------------------------
# ENCODER BLOCK
# --------------------------------------------------

class Down(nn.Module):
    """
    Downsampling using MaxPool followed by DoubleConv.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.down = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.down(x)


# --------------------------------------------------
# DECODER BLOCK
# --------------------------------------------------

class Up(nn.Module):
    """
    Upsampling with skip connections.
    """

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        # Upsample by factor of 2
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        # Concatenate encoder features
        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


# --------------------------------------------------
# LIGHTWEIGHT U-NET
# --------------------------------------------------

class UNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()

        # Encoder
        self.inc = DoubleConv(in_channels, 16)

        self.down1 = Down(16, 32)
        self.down2 = Down(32, 64)
        self.down3 = Down(64, 128)

        # Decoder
        self.up1 = Up(128, 64, 64)
        self.up2 = Up(64, 32, 32)
        self.up3 = Up(32, 16, 16)

        # Output layer
        self.outc = nn.Conv2d(
            16,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Decoder with skip connections
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        # Output segmentation logits
        return self.outc(x)