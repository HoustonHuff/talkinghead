import torch.nn as nn
from models.vq_stage1.resnet import Resnet1D
import torch.nn.functional as F

# class CausalConv1d(nn.Conv1d):
#     def __init__(self, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.left_padding = (self.kernel_size[0] - 1) * self.dilation[0]

#     def forward(self, x):
#         x = F.pad(x, (self.left_padding, 0))  # pad ONLY on the left
#         return super().forward(x)

#mode = "none"
mode = "half"
#mode = "full"

class CausalConv1d(nn.Conv1d):
    """Causal Conv1d that preserves output length deterministically."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size,
                         stride=stride, dilation=dilation, padding=0, **kwargs)
        self.left_padding = (kernel_size - 1) * dilation

    def forward(self, x):
        x = nn.functional.pad(x, (self.left_padding, 0))
        return super().forward(x)

class Encoder(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()

        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2
        if mode == "none" or mode == "half":
            blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        else:
            blocks.append(CausalConv1d(input_emb_width, width, 3, 1, 1))
        # blocks.append(nn.Conv1d(input_emb_width, width, 3, stride=1, padding='causal'))
        blocks.append(nn.ReLU())

        for i in range(down_t):
            input_dim = width
            if mode == "none" or mode == "half":
                block = nn.Sequential(
                    nn.Conv1d(input_dim, width, filter_t, stride_t, pad_t),
                    # nn.Conv1d(input_dim, width, 3, stride=1, padding='causal'),
                    Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
                )
            else:
                block = nn.Sequential(
                    CausalConv1d(input_dim, width, filter_t, stride_t, pad_t),
                    # nn.Conv1d(input_dim, width, 3, stride=1, padding='causal'),
                    Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
                )
            blocks.append(block)
        if mode == "none" or mode == "half":
            blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        else:
            blocks.append(CausalConv1d(width, output_emb_width, 3, 1, 1))
        # blocks.append(nn.Conv1d(width, output_emb_width, 3, stride=1, padding='causal'))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        # print(x.shape)
        # breakpoint()
        for layer in self.model:
            x = layer(x)
            # print(x.shape)
            # breakpoint()
        return x


class Decoder(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()
        blocks = []

        if mode == "none":
            blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        else:
            blocks.append(CausalConv1d(output_emb_width, width, 3, 1, 1))
        # blocks.append(nn.Conv1d(output_emb_width, width, 3, stride=1, padding='causal'))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            if mode == "none":
                block = nn.Sequential(
                    Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv1d(width, out_dim, 3, 1, 1)
                    # nn.Conv1d(width, out_dim, 3, stride=1, padding='causal')
                )
            else:
                block = nn.Sequential(
                    Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    CausalConv1d(width, out_dim, 3, 1, 1)
                    # nn.Conv1d(width, out_dim, 3, stride=1, padding='causal')
                )
            blocks.append(block)
        if mode == "none":
            blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        else:
            blocks.append(CausalConv1d(width, width, 3, 1, 1))
        # blocks.append(CausalConv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        if mode == "none":
            blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        else:
            blocks.append(CausalConv1d(width, input_emb_width, 3, 1, 1))
        # blocks.append(nn.Conv1d(width, input_emb_width, 3, stride=1, padding='causal'))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.model(x)
        return x.permute(0, 2, 1)