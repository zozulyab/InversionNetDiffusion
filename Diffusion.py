import torch.nn as nn
import torch.nn.functional as F
import torch

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, residual=False):
        super().__init__()
        self.residual = residual
        self.conv_stack = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
        )

        self.gelu = nn.GELU()

    def forward(self, x):
        if self.residual:
            return self.gelu(self.conv_stack(x) + x)
        else:
            return self.conv_stack(x)


   
class AddTimeEmbeding(nn.Module):
    def __init__(self, in_emb, out_emb):
        super().__init__()

        self.emb_projection = nn.Sequential(
            nn.Linear(in_emb, out_emb * 4), nn.SiLU(), nn.Linear(out_emb * 4, out_emb)
        )

    def forward(self, x, t_vector):
        _, _, H, W = x.shape
        # [batch_size, time_embedding_dim] -> [batch_size, out_features]
        emb = self.emb_projection(t_vector)
        # [batch_size, out_features] - > [batch_size, out_features, H, W]
        emb = emb[:, :, None, None].repeat(1, 1, H, W)
        return x + emb


class Down(nn.Module):
    def __init__(self, in_features, out_features, in_emb):
        super().__init__()

        self.emb_time = AddTimeEmbeding(in_emb, out_features)
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ResidualBlock(in_features, in_features, residual=True),
            ResidualBlock(in_features, out_features),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        x = self.emb_time(x, t)
        return x


class Up(nn.Module):
    def __init__(self, in_features, out_features, in_emb):
        super().__init__()

        self.emb_time = AddTimeEmbeding(in_emb, out_features)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            ResidualBlock(in_features, in_features, residual=True),
            ResidualBlock(in_features, out_features),
        )

    def forward(self, x, skip_x, t):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)

        x = self.conv(x)
        x = self.emb_time(x, t)
        return x
        
class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, num_heads=4, batch_first=True)
        self.ln = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        # [batch_size, C, H, W] -> [batch_size, H*W, C]
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        x = self.ln(x)
        atten, _ = self.mha(x, x, x)
        atten = atten + x
        atten = self.mlp(atten) + atten
        # back to [batch_size, C, H, W]
        atten = atten.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return atten


class UNet(nn.Module):
    def __init__(self, in_emb=256):
        super().__init__()

        self.time_dim = in_emb
        self.resnet1 = ResidualBlock(2, 128)
        # self.time_emb1 = AddTimeEmbeding(in_emb, 128)
        # self.sa1 = SelfAttention(128)

        self.down1 = Down(128, 128, in_emb)
        self.sa2 = SelfAttention(128)
        self.down2 = Down(128, 256, in_emb)
        self.sa3 = SelfAttention(256)
        self.down3 = Down(256, 256, in_emb)
        self.sa4 = SelfAttention(256)
        self.down4 = Down(256, 512, in_emb)
        # self.sa5 = SelfAttention(512)
        self.down5 = Down(512, 512, in_emb)
        # self.sa6 = SelfAttention(512)

        self.resnet2 = ResidualBlock(512, 512)
        # self.time_emb3 = AddTimeEmbeding(in_emb, 512)
        self.sa7 = SelfAttention(512)

        self.resnet3 = ResidualBlock(512, 512)
        # self.time_emb4 = AddTimeEmbeding(in_emb, 512)
        self.sa8 = SelfAttention(512)

        self.up1 = Up(512 + 512, 256, in_emb)
        # self.sa9 = SelfAttention(256)
        self.up2 = Up(256 + 256, 256, in_emb)
        self.sa10 = SelfAttention(256)
        self.up3 = Up(256 + 256, 128, in_emb)
        self.sa11 = SelfAttention(128)
        self.up4 = Up(128 + 128, 128, in_emb)
        self.sa12 = SelfAttention(128)
        self.up5 = Up(128 + 128, 128, in_emb)
        # self.sa13 = SelfAttention(128)

        self.resnet4 = ResidualBlock(128, 1)

    def _positional_encoding(self, t):
        pe = torch.zeros(t.shape[0], self.time_dim).to(t.device)

        div_factors = torch.exp(
            torch.arange(0, self.time_dim, 2)
            * (-torch.log(torch.as_tensor(10000.0)) / self.time_dim)
        ).to(t.device)

        pe[:, 0::2] = torch.sin(t * div_factors)
        pe[:, 1::2] = torch.cos(t * div_factors)
        
        return pe

    #                                           HxW_in      HxW_out     in_ch out_ch
    def forward(self, x, y, t):
        t = t.unsqueeze(-1)
        t = self._positional_encoding(t)
        x = torch.cat([x, y], dim=1)
        x1 = self.resnet1(x)                                # 64x64     2 128
        # x1 = self.time_emb1(x1, t)                          # 64x64     128 128
        # x1 = self.sa1(x1) 

        x2 = self.down1(x1, t)                              # 32x32     128 128
        x2 = self.sa2(x2)                                   # 32x32     128 128
        x3 = self.down2(x2, t)                              # 16x16     128 256
        x3 = self.sa3(x3)                                   # 16x16     128 256
        x4 = self.down3(x3, t)                              # 8x8       128 256
        x4 = self.sa4(x4)                                   # 8x8       256 256
        x5 = self.down4(x4, t)                              # 4x4       256 512
        # x5 = self.sa5(x5)
        x6 = self.down5(x5, t)                              # 2x2       256 512
        # x6 = self.sa6(x6)

        x = self.resnet2(x6)                                # 2x2       512 512
        # x = self.time_emb3(x, t)                            # 2x2       512 512
        x = self.sa7(x)

        x = self.resnet3(x)                                 # 2x2       512 512
        # x = self.time_emb4(x, t)                            # 2x2       512 512
        x = self.sa8(x)

        x = self.up1(x, x5, t)                  # 2x4       4x4         1024 256
        # x = self.sa9(x)
        x = self.up2(x, x4, t)                  # 4x8       8x8         512 256
        x = self.sa10(x)                         # 8x8       8x8         256 256
        x = self.up3(x, x3, t)                  # 8x16      16x16       512 256
        x = self.sa11(x)                         # 8x16      16x16       512 256
        x = self.up4(x, x2, t)                  # 16x32     32x32       256 128
        x = self.sa12(x)                         # 16x32     32x32       256 128
        x = self.up5(x, x1, t)                  # 32x64     64x64       256 128
        # x = self.sa13(x)
        
        x = self.resnet4(x)                     # 64x64     64x64       128 1
        return x

