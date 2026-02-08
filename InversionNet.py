from math import ceil
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(
        self, in_fea, out_fea, kernel_size=3, stride=1, padding=1, relu_slop=0.2
    ):
        super(ConvBlock, self).__init__()
        layers = [
            nn.Conv2d(
                in_channels=in_fea,
                out_channels=out_fea,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        ]
        layers.append(nn.BatchNorm2d(out_fea))
        layers.append(nn.LeakyReLU(relu_slop, inplace=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class ConvBlock_Tanh(nn.Module):
    def __init__(self, in_fea, out_fea, kernel_size=3, stride=1, padding=1):
        super(ConvBlock_Tanh, self).__init__()
        layers = [
            nn.Conv2d(
                in_channels=in_fea,
                out_channels=out_fea,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        ]
        layers.append(nn.BatchNorm2d(out_fea))
        layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DeconvBlock(nn.Module):
    def __init__(
        self, in_fea, out_fea, kernel_size=2, stride=2, padding=0, output_padding=0
    ):
        super(DeconvBlock, self).__init__()
        layers = [
            nn.ConvTranspose2d(
                in_channels=in_fea,
                out_channels=out_fea,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                output_padding=output_padding,
            )
        ]
        layers.append(nn.BatchNorm2d(out_fea))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class InversionNet(nn.Module):
    def __init__(
        self,
        dim1=32,
        dim2=64,
        dim3=128,
        dim4=256,
        dim5=512,
        sample_spatial=1.0,
        **kwargs,
    ):
        super().__init__()
        encoder = []
        decoder = []

        encoder += [
            ConvBlock(5, dim1, kernel_size=(7, 1), stride=(2, 1), padding=(3, 0))
        ]
        encoder += [
            ConvBlock(dim1, dim2, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        ]
        encoder += [ConvBlock(dim2, dim2, kernel_size=(3, 1), padding=(1, 0))]
        encoder += [
            ConvBlock(dim2, dim2, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        ]
        encoder += [ConvBlock(dim2, dim2, kernel_size=(3, 1), padding=(1, 0))]
        encoder += [
            ConvBlock(dim2, dim3, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))
        ]
        encoder += [ConvBlock(dim3, dim3, kernel_size=(3, 1), padding=(1, 0))]
        encoder += [ConvBlock(dim3, dim3, stride=2)]
        encoder += [ConvBlock(dim3, dim3)]
        encoder += [ConvBlock(dim3, dim4, stride=2)]
        encoder += [ConvBlock(dim4, dim4)]
        encoder += [ConvBlock(dim4, dim4, stride=2)]
        encoder += [ConvBlock(dim4, dim4)]
        encoder += [
            ConvBlock(
                dim4, dim5, kernel_size=(8, ceil(70 * sample_spatial / 8)), padding=0
            )
        ]

        decoder += [DeconvBlock(dim5, dim5, kernel_size=5)]
        decoder += [ConvBlock(dim5, dim5)]
        decoder += [DeconvBlock(dim5, dim4, kernel_size=4, stride=2, padding=1)]
        decoder += [ConvBlock(dim4, dim4)]
        decoder += [DeconvBlock(dim4, dim3, kernel_size=4, stride=2, padding=1)]
        decoder += [ConvBlock(dim3, dim3)]
        decoder += [DeconvBlock(dim3, dim2, kernel_size=4, stride=2, padding=1)]
        decoder += [ConvBlock(dim2, dim2)]
        decoder += [DeconvBlock(dim2, dim1, kernel_size=4, stride=2, padding=1)]
        decoder += [ConvBlock(dim1, dim1)]

        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

        self.conv_tanh = ConvBlock_Tanh(dim1, 1)

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)

        x = nn.functional.pad(x, [-5, -5, -5, -5], mode="constant", value=0)

        x = self.conv_tanh(x)
        return x
