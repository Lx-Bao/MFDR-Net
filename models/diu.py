import torch.nn as nn

class SE(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(dim, dim, 3, 1, 1, groups=dim), nn.BatchNorm2d(dim), nn.ReLU(True), nn.Conv2d(dim, 1, 1, 1, 0, bias=False), nn.Sigmoid())

    def forward(self, x):
        return [x[0] * self.block(x[1]), x[1]]

class CE(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Conv2d(dim, dim, 1, 1, 0, bias=False), nn.Sigmoid())

    def forward(self, x):
        return x[0] * self.block(x[1])

class DIU(nn.Module):

    def __init__(self, dim=512, attn_bias=False):
        super().__init__()
        self.qkv = nn.Conv2d(dim, 3 * dim, 1, stride=1, padding=0, bias=attn_bias)
        self.oper_q = nn.Sequential(SE(dim), CE(dim))
        self.oper_k = nn.Sequential(SE(dim), CE(dim))

    def forward(self, x, x_a1, x_a2):
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = self.oper_q([q, x_a1])
        k = self.oper_k([k, x_a2])
        return (q + k) * v + v
