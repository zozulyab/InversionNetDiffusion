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
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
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

    def __init__(self, num_channels=1, img_size=64, time_enbed_dim=256):
        super().__init__()
        self.num_channels = num_channels
        self.time_dim = time_enbed_dim
        self.img_size = img_size

        self.inc = ResidualBlock(2, 64)
        self.down1 = Down(64, 128, self.time_dim)
        self.sa1 = SelfAttention(128)
        self.down2 = Down(128, 256, self.time_dim)
        self.sa2 = SelfAttention(256)
        self.down3 = Down(256, 256, self.time_dim)
        self.sa3 = SelfAttention(256)

        self.conv_bottleneck = nn.Sequential(
            ResidualBlock(256, 512),
            SelfAttention(512),
            ResidualBlock(512, 256),
        )

        self.sa4 = SelfAttention(256)
        self.up1 = Up(512, 128, self.time_dim)
        self.sa5 = SelfAttention(128)
        self.up2 = Up(256, 64, self.time_dim)
        self.sa6 = SelfAttention(64)
        self.up3 = Up(128, 64, self.time_dim)
        
        self.outc = nn.Conv2d(64, num_channels, kernel_size=1)

    def _positional_encoding(self, t):
        pe = torch.zeros(t.shape[0], self.time_dim).to(t.device)

        div_factors = torch.exp(
            torch.arange(0, self.time_dim, 2)
            * (-torch.log(torch.as_tensor(10000.0)) / self.time_dim)
        ).to(t.device)

        pe[:, 0::2] = torch.sin(t * div_factors)
        pe[:, 1::2] = torch.cos(t * div_factors)
        
        return pe

    def forward(self, x, y, t):
        t = t.unsqueeze(-1).type(torch.float).to(x)
        t = self._positional_encoding(t)
        x = torch.cat([x, y], dim=1)
        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)

        x4 = self.conv_bottleneck(x4)

        x = self.sa4(x4)
        x = self.up1(x4, x3, t)
        x = self.sa5(x)
        x = self.up2(x, x2, t)
        x = self.sa6(x)
        x = self.up3(x, x1, t)
        output = self.outc(x)
        return output

