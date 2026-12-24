"""Small 3D U-Net on the sparse grid, followed by learned slice expansion."""
import torch
from torch import nn


def block(a: int, b: int, bias: bool = True, slope: float = 0.) -> nn.Sequential:
    activation = lambda: nn.LeakyReLU(slope) if slope else nn.ReLU()
    # Padding keeps spatial dimensions fixed across both convolutions.
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1,bias=bias), activation(),
                         nn.Conv3d(b,b,3,padding=1,bias=bias), activation())


class UNet(nn.Module):
    """Input N,C,X,Y,Z. Output N,1,X,Y,3Z."""
    def __init__(self, w: int = 8, bias: bool = True, channels: int = 1, decoder_slope: float = 0.):
        # Keep the base width and input channels configurable across the experiment arms.
        super().__init__()

        # With biases off, a zero neighborhood gives exactly zero in all three phases.
        # Reduce only X and Y so the encoder retains every sparse slice.
        self.enc = block(channels,w,bias)
        self.down = nn.Sequential(nn.Conv3d(w,2*w,(2,2,1),stride=(2,2,1),bias=bias),
                                  block(2*w,2*w,bias))

        # Restore in-plane resolution and reserve channels for the encoder skip connection.
        self.up = nn.ConvTranspose3d(2*w,w,(2,2,1),stride=(2,2,1),bias=bias)
        # Optional negative slope keeps a gradient path through an inactive decoder.
        self.dec = block(2*w,w,bias,decoder_slope)
        if decoder_slope:
            self.register_buffer('decoder_slope', torch.tensor(decoder_slope))

        # Each location predicts three intensities in order: before, center and after.
        self.head = nn.Conv3d(w,3,1,bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Carry fine detail around the bottleneck on the original sparse grid.
        skip = self.enc(x)
        # Recover the last row or column when stride two rounded an odd size down.
        y = self.up(self.down(skip), output_size=skip.shape)

        # Fuse encoder and decoder features before predicting the three slice positions.
        phases = self.head(self.dec(torch.cat([skip,y],1)))

        # Interleave the three channels along Z so each sparse location becomes one triplet.
        return phases.movedim(1,-1).flatten(-2).unsqueeze(1)
