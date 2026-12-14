"""TrackNetV3 architecture adapted from the upstream MIT-licensed implementation."""
import torch
import torch.nn as nn


class Conv2DBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=3,
            padding="same",
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class Double2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class Triple2DConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = Conv2DBlock(in_dim, out_dim)
        self.conv_2 = Conv2DBlock(out_dim, out_dim)
        self.conv_3 = Conv2DBlock(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class TrackNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.down_block_1 = Double2DConv(in_dim, 64)
        self.down_block_2 = Double2DConv(64, 128)
        self.down_block_3 = Triple2DConv(128, 256)
        self.bottleneck = Triple2DConv(256, 512)
        self.up_block_1 = Triple2DConv(768, 256)
        self.up_block_2 = Double2DConv(384, 128)
        self.up_block_3 = Double2DConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(nn.functional.max_pool2d(x1, 2))
        x3 = self.down_block_3(nn.functional.max_pool2d(x2, 2))
        x = self.bottleneck(nn.functional.max_pool2d(x3, 2))

        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x3),
            dim=1
        )
        x = self.up_block_1(x)
        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x2),
            dim=1
        )
        x = self.up_block_2(x)
        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x1),
            dim=1
        )
        return self.sigmoid(self.predictor(self.up_block_3(x)))


class AttentionConv2DBlock(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        kernel_size,
        padding="same",
        bias=True
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias
        )
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class AttentionDoubleConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = AttentionConv2DBlock(in_dim, out_dim, (3, 3))
        self.conv_2 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_2(self.conv_1(x))


class AttentionMultiKernelConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = AttentionConv2DBlock(in_dim, out_dim, (1, 1))
        self.conv_2 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))
        self.conv_3 = AttentionConv2DBlock(in_dim, out_dim, (3, 3))
        self.conv_4 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))
        self.conv_5 = AttentionConv2DBlock(in_dim, out_dim, (5, 5))
        self.conv_6 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))
        self.conv_7 = AttentionConv2DBlock(out_dim * 3, out_dim, (3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv_2(self.conv_1(x))
        x2 = self.conv_4(self.conv_3(x))
        x3 = self.conv_6(self.conv_5(x))
        return self.conv_7(torch.cat((x1, x2, x3), dim=1)) + x2


class AttentionTripleConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv_1 = AttentionConv2DBlock(in_dim, out_dim, (3, 3))
        self.conv_2 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))
        self.conv_3 = AttentionConv2DBlock(out_dim, out_dim, (3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_3(self.conv_2(self.conv_1(x)))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_MLP = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // ratio, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(
            self.shared_MLP(self.avg_pool(x))
            + self.shared_MLP(self.max_pool(x))
        )


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv2d = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.max(x, dim=1, keepdim=True)[0]
        return torch.sigmoid(self.conv2d(torch.cat((avg, maximum), dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.channel_attention(x) * x


class AttentionTrackNet(nn.Module):
    def __init__(self, in_dim: int = 9, out_dim: int = 3):
        super().__init__()
        self.down_block_1 = AttentionMultiKernelConv(in_dim, 64)
        self.down_block_2 = AttentionMultiKernelConv(64, 128)
        self.down_block_3 = AttentionMultiKernelConv(128, 256)
        self.bottleneck = AttentionTripleConv(256, 512)
        self.up_block_1 = AttentionDoubleConv(768, 256)
        self.up_block_2 = AttentionDoubleConv(384, 128)
        self.up_block_3 = AttentionDoubleConv(192, 64)
        self.predictor = nn.Conv2d(64, out_dim, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.cbam1 = CBAM(256)
        self.cbam2 = CBAM(128)
        self.cbam3 = CBAM(64)
        self.cbam0_2 = CBAM(256)
        self.cbam1_2 = CBAM(128)
        self.cbam2_2 = CBAM(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.down_block_1(x)
        x2 = self.down_block_2(nn.functional.max_pool2d(x1, 2))
        x3 = self.down_block_3(nn.functional.max_pool2d(x2, 2))
        x = self.bottleneck(nn.functional.max_pool2d(x3, 2))

        x3 = self.cbam0_2(x3)
        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x3),
            dim=1
        )
        x = self.cbam1(self.up_block_1(x))

        x2 = self.cbam1_2(x2)
        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x2),
            dim=1
        )
        x = self.cbam2(self.up_block_2(x))

        x1 = self.cbam2_2(x1)
        x = torch.cat(
            (nn.functional.interpolate(x, scale_factor=2, mode="nearest"), x1),
            dim=1
        )
        x = self.cbam3(self.up_block_3(x))
        return self.sigmoid(self.predictor(x))
