import torch
import torch.nn as nn
from torch.nn import init
from math import ceil
import torch.nn.functional as F


# ============================================================
#  权重初始化
# ============================================================

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('Linear') != -1:
        init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def weights_init_xavier(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.xavier_normal_(m.weight.data, gain=1)
    elif classname.find('Linear') != -1:
        init.xavier_normal_(m.weight.data, gain=1)
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def weights_init_orthogonal(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.orthogonal_(m.weight.data, gain=1)
    elif classname.find('Linear') != -1:
        init.orthogonal_(m.weight.data, gain=1)
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)


def init_weights(net, init_type='normal'):
    if init_type == 'normal':
        net.apply(weights_init_normal)
    elif init_type == 'xavier':
        net.apply(weights_init_xavier)
    elif init_type == 'kaiming':
        net.apply(weights_init_kaiming)
    elif init_type == 'orthogonal':
        net.apply(weights_init_orthogonal)
    else:
        raise NotImplementedError('initialization method [%s] is not implemented' % init_type)


# ============================================================
#  Grid Attention Blocks（更新废弃 API：F.upsample → F.interpolate,
#                         F.sigmoid → torch.sigmoid, init.xxx → init.xxx_）
# ============================================================

class _GridAttentionBlockND(nn.Module):
    def __init__(self, in_channels, gating_channels, inter_channels=None,
                 dimension=3, mode='concatenation', sub_sample_factor=(2, 2, 2)):
        super(_GridAttentionBlockND, self).__init__()
        assert dimension in [2, 3]
        assert mode in ['concatenation', 'concatenation_debug', 'concatenation_residual']

        if isinstance(sub_sample_factor, tuple):
            self.sub_sample_factor = sub_sample_factor
        elif isinstance(sub_sample_factor, list):
            self.sub_sample_factor = tuple(sub_sample_factor)
        else:
            self.sub_sample_factor = tuple([sub_sample_factor]) * dimension

        self.mode = mode
        self.dimension = dimension
        self.sub_sample_kernel_size = self.sub_sample_factor
        self.in_channels = in_channels
        self.gating_channels = gating_channels
        self.inter_channels = inter_channels

        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        if dimension == 3:
            conv_nd, bn = nn.Conv3d, nn.BatchNorm3d
            self.upsample_mode = 'trilinear'
        else:
            conv_nd, bn = nn.Conv2d, nn.BatchNorm2d
            self.upsample_mode = 'bilinear'

        self.W = nn.Sequential(
            conv_nd(self.in_channels, self.in_channels, 1, 1, 0),
            bn(self.in_channels),
        )
        self.theta = conv_nd(self.in_channels, self.inter_channels,
                             self.sub_sample_kernel_size, self.sub_sample_factor,
                             padding=0, bias=False)
        self.phi = conv_nd(self.gating_channels, self.inter_channels,
                           1, 1, 0, bias=True)
        self.psi = conv_nd(self.inter_channels, 1, 1, 1, 0, bias=True)

        for m in self.children():
            init_weights(m, init_type='kaiming')

        if mode == 'concatenation':
            self.operation_function = self._concatenation
        elif mode == 'concatenation_debug':
            self.operation_function = self._concatenation_debug
        elif mode == 'concatenation_residual':
            self.operation_function = self._concatenation_residual
        else:
            raise NotImplementedError

    def forward(self, x, g):
        return self.operation_function(x, g)

    def _up(self, t, size):
        return F.interpolate(t, size=size, mode=self.upsample_mode, align_corners=False)

    def _concatenation(self, x, g):
        input_size = x.size()
        theta_x = self.theta(x)
        phi_g = self._up(self.phi(g), theta_x.size()[2:])
        f = F.relu(theta_x + phi_g, inplace=True)
        sigm = torch.sigmoid(self.psi(f))
        sigm = self._up(sigm, input_size[2:])
        return self.W(sigm.expand_as(x) * x), sigm

    def _concatenation_debug(self, x, g):
        input_size = x.size()
        theta_x = self.theta(x)
        phi_g = self._up(self.phi(g), theta_x.size()[2:])
        f = F.softplus(theta_x + phi_g)
        sigm = torch.sigmoid(self.psi(f))
        sigm = self._up(sigm, input_size[2:])
        return self.W(sigm.expand_as(x) * x), sigm

    def _concatenation_residual(self, x, g):
        input_size = x.size()
        batch_size = input_size[0]
        theta_x = self.theta(x)
        phi_g = self._up(self.phi(g), theta_x.size()[2:])
        f = F.relu(theta_x + phi_g, inplace=True)
        f2 = self.psi(f).view(batch_size, 1, -1)
        sigm = F.softmax(f2, dim=2).view(batch_size, 1, *theta_x.size()[2:])
        sigm = self._up(sigm, input_size[2:])
        return self.W(sigm.expand_as(x) * x), sigm


class GridAttentionBlock2D(_GridAttentionBlockND):
    def __init__(self, in_channels, gating_channels, inter_channels=None,
                 mode='concatenation', sub_sample_factor=(2, 2)):
        super().__init__(in_channels, gating_channels, inter_channels,
                         dimension=2, mode=mode, sub_sample_factor=sub_sample_factor)


class _GridAttentionBlockND_TORR(nn.Module):
    def __init__(self, in_channels, gating_channels, inter_channels=None,
                 dimension=3, mode='concatenation_mean',
                 sub_sample_factor=(1, 1, 1), bn_layer=True,
                 use_W=True, use_phi=True, use_theta=True, use_psi=True,
                 nonlinearity1='relu'):
        super(_GridAttentionBlockND_TORR, self).__init__()
        assert dimension in [2, 3]
        assert mode in ['concatenation', 'concatenation_softmax',
                        'concatenation_sigmoid', 'concatenation_mean',
                        'concatenation_range_normalise', 'concatenation_mean_flow']

        self.mode = mode
        self.dimension = dimension
        self.sub_sample_factor = (sub_sample_factor if isinstance(sub_sample_factor, tuple)
                                  else tuple([sub_sample_factor]) * dimension)
        self.sub_sample_kernel_size = self.sub_sample_factor
        self.in_channels = in_channels
        self.gating_channels = gating_channels
        self.inter_channels = inter_channels

        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        if dimension == 3:
            conv_nd, bn = nn.Conv3d, nn.BatchNorm3d
            self.upsample_mode = 'trilinear'
        else:
            conv_nd, bn = nn.Conv2d, nn.BatchNorm2d
            self.upsample_mode = 'bilinear'

        self.W = lambda x: x
        self.theta = lambda x: x
        self.psi = lambda x: x
        self.phi = lambda x: x
        self.nl1 = lambda x: x

        if use_W:
            self.W = (nn.Sequential(conv_nd(self.in_channels, self.in_channels, 1, 1, 0),
                                    bn(self.in_channels))
                      if bn_layer else
                      conv_nd(self.in_channels, self.in_channels, 1, 1, 0))

        if use_theta:
            self.theta = conv_nd(self.in_channels, self.inter_channels,
                                 self.sub_sample_kernel_size, self.sub_sample_factor,
                                 padding=0, bias=False)
        if use_phi:
            self.phi = conv_nd(self.gating_channels, self.inter_channels,
                               self.sub_sample_kernel_size, self.sub_sample_factor,
                               padding=0, bias=False)
        if use_psi:
            self.psi = conv_nd(self.inter_channels, 1, 1, 1, 0, bias=True)

        if nonlinearity1 == 'relu':
            self.nl1 = lambda x: F.relu(x, inplace=True)
        elif nonlinearity1 == 'leakyrelu':
            self.nl1 = lambda x: F.leaky_relu(x, negative_slope=0.01, inplace=True)

        if 'concatenation' in mode:
            self.operation_function = self._concatenation
        else:
            raise NotImplementedError

        for m in self.children():
            init_weights(m, init_type='kaiming')

        if use_psi and self.mode in ('concatenation_sigmoid', 'concatenation_mean',
                                     'concatenation_range_normalise'):
            nn.init.constant_(self.psi.bias.data, 3.0)
        if use_psi and self.mode == 'concatenation_softmax':
            nn.init.constant_(self.psi.bias.data, 10.0)

    def forward(self, x, g):
        return self.operation_function(x, g)

    def _up(self, t, size):
        return F.interpolate(t, size=size, mode=self.upsample_mode, align_corners=False)

    def _concatenation(self, x, g):
        input_size = x.size()
        batch_size = input_size[0]
        theta_x = self.theta(x)
        theta_x_size = theta_x.size()
        phi_g = self._up(self.phi(g), theta_x_size[2:])
        psi_f = self.psi(self.nl1(theta_x + phi_g))

        if self.mode == 'concatenation_softmax':
            sigm = F.softmax(psi_f.view(batch_size, 1, -1), dim=2)
            sigm = sigm.view(batch_size, 1, *theta_x_size[2:])
        elif self.mode == 'concatenation_mean':
            flat = psi_f.view(batch_size, 1, -1)
            s = torch.sum(flat, dim=2)[:, :, None].expand_as(flat)
            sigm = (flat / s).view(batch_size, 1, *theta_x_size[2:])
        elif self.mode == 'concatenation_mean_flow':
            flat = psi_f.view(batch_size, 1, -1)
            flat = flat - flat.min(dim=2, keepdim=True)[0]
            s = flat.sum(dim=2, keepdim=True).expand_as(flat)
            sigm = (flat / s).view(batch_size, 1, *theta_x_size[2:])
        elif self.mode == 'concatenation_range_normalise':
            flat = psi_f.view(batch_size, 1, -1)
            mn = flat.min(dim=2, keepdim=True)[0]
            mx = flat.max(dim=2, keepdim=True)[0]
            sigm = ((flat - mn) / (mx - mn).expand_as(flat)).view(batch_size, 1, *theta_x_size[2:])
        elif self.mode == 'concatenation_sigmoid':
            sigm = torch.sigmoid(psi_f)
        else:
            raise NotImplementedError

        sigm = self._up(sigm, input_size[2:])
        y = sigm.expand_as(x) * x
        return self.W(y), sigm


class GridAttentionBlock2D_TORR(_GridAttentionBlockND_TORR):
    def __init__(self, in_channels, gating_channels, inter_channels=None,
                 mode='concatenation', sub_sample_factor=(1, 1), bn_layer=True,
                 use_W=True, use_phi=True, use_theta=True, use_psi=True,
                 nonlinearity1='relu'):
        super().__init__(in_channels, gating_channels, inter_channels,
                         dimension=2, mode=mode, sub_sample_factor=sub_sample_factor,
                         bn_layer=bn_layer, use_W=use_W, use_phi=use_phi,
                         use_theta=use_theta, use_psi=use_psi,
                         nonlinearity1=nonlinearity1)


class GridAttentionBlock3D_TORR(_GridAttentionBlockND_TORR):
    def __init__(self, in_channels, gating_channels, inter_channels=None,
                 mode='concatenation', sub_sample_factor=(1, 1, 1), bn_layer=True):
        super().__init__(in_channels, gating_channels, inter_channels,
                         dimension=3, mode=mode, sub_sample_factor=sub_sample_factor,
                         bn_layer=bn_layer)


# ============================================================
#  EfficientNetV2 基础模块
# ============================================================

class CNNBlock(nn.Module):
    """标准 Conv2d + BN + SiLU"""
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride, padding, groups=1):
        super(CNNBlock, self).__init__()
        self.cnn = nn.Conv2d(in_channels, out_channels, kernel_size,
                             stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.silu = nn.SiLU()

    def forward(self, x):
        return self.silu(self.bn(self.cnn(x)))


class SqueezeExcitation(nn.Module):
    """SE 通道注意力（仅用于 MBConv）"""
    def __init__(self, in_channels, reduced_dim):
        super(SqueezeExcitation, self).__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_dim, 1),
            nn.SiLU(),
            nn.Conv2d(reduced_dim, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class FusedMBConv(nn.Module):
    """
    EfficientNetV2 早期 stage 专用 Fused-MBConv。

    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, expand_ratio=1, survival_prob=0.8):
        super(FusedMBConv, self).__init__()
        self.survival_prob = survival_prob
        self.use_residual = (in_channels == out_channels and stride == 1)
        hidden_dim = in_channels * expand_ratio
        self.expand = (expand_ratio != 1)

        if self.expand:
            self.conv = nn.Sequential(
                CNNBlock(in_channels, hidden_dim, kernel_size, stride, padding),
                nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size,
                          stride, padding, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def stochastic_depth(self, x):
        if not self.training:
            return x
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < self.survival_prob
        return torch.div(x, self.survival_prob) * mask

    def forward(self, inputs):
        out = self.conv(inputs)
        if self.use_residual:
            return self.stochastic_depth(out) + inputs
        return out


class MBConv(nn.Module):
    """
    EfficientNetV2 后期 stage 使用的 MBConv（含 SE），
    与 EfficientNetV1 的 InvertedResidualBlock 结构相同。

    1×1 expand → depthwise k×k → SE → 1×1 project
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, expand_ratio=4,
                 reduction=4, survival_prob=0.8):
        super(MBConv, self).__init__()
        self.survival_prob = survival_prob
        self.use_residual = (in_channels == out_channels and stride == 1)
        hidden_dim = in_channels * expand_ratio
        reduced_dim = max(1, int(in_channels / reduction))
        self.expand = (in_channels != hidden_dim)

        if self.expand:
            self.expand_conv = CNNBlock(in_channels, hidden_dim, 1, 1, 0)

        self.conv = nn.Sequential(
            CNNBlock(hidden_dim, hidden_dim, kernel_size, stride, padding,
                     groups=hidden_dim),   # depthwise
            SqueezeExcitation(hidden_dim, reduced_dim),
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def stochastic_depth(self, x):
        if not self.training:
            return x
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < self.survival_prob
        return torch.div(x, self.survival_prob) * mask

    def forward(self, inputs):
        x = self.expand_conv(inputs) if self.expand else inputs
        out = self.conv(x)
        if self.use_residual:
            return self.stochastic_depth(out) + inputs
        return out


# ============================================================
#  EfficientNetV2 各版本配置
#  每行：(block_type, expand_ratio, kernel_size, stride,
#         in_channels, out_channels, num_layers)
# ============================================================

efficientnetv2_s_config = [
    # type,   exp, k, s,  in,  out,  n
    ('fused',   1,  3, 1,  24,  24,   2),   # Stage 1
    ('fused',   4,  3, 2,  24,  48,   4),   # Stage 2
    ('fused',   4,  3, 2,  48,  64,   4),   # Stage 3
    ('mb',      4,  3, 2,  64, 128,   6),   # Stage 4
    ('mb',      6,  3, 1, 128, 160,   9),   # Stage 5 ← attention hook 1
    ('mb',      6,  3, 2, 160, 256,  15),   # Stage 6 ← attention hook 2
]

efficientnetv2_m_config = [
    ('fused',   1,  3, 1,  24,  24,   3),
    ('fused',   4,  3, 2,  24,  48,   5),
    ('fused',   4,  3, 2,  48,  80,   5),
    ('mb',      4,  3, 2,  80, 160,   7),
    ('mb',      6,  3, 1, 160, 176,  14),   # hook 1
    ('mb',      6,  3, 2, 176, 304,  18),   # hook 2
    ('mb',      6,  3, 1, 304, 512,   5),
]

efficientnetv2_l_config = [
    ('fused',   1,  3, 1,  32,  32,   4),
    ('fused',   4,  3, 2,  32,  64,   7),
    ('fused',   4,  3, 2,  64,  96,   7),
    ('mb',      4,  3, 2,  96, 192,  10),
    ('mb',      6,  3, 1, 192, 224,  19),   # hook 1
    ('mb',      6,  3, 2, 224, 384,  25),   # hook 2
    ('mb',      6,  3, 1, 384, 640,   7),
]

V2_CONFIGS = {
    's': efficientnetv2_s_config,
    'm': efficientnetv2_m_config,
    'l': efficientnetv2_l_config,
}


# ============================================================
#  EfficientNetV2
# ============================================================

class EfficientNetV2(nn.Module):

    def __init__(self, version: str = 's', num_classes: int = 1000,
                 head_channels: int = 1280):
        super(EfficientNetV2, self).__init__()
        assert version in V2_CONFIGS, f"version 须为 's'/'m'/'l'，当前：{version}"

        config = V2_CONFIGS[version]
        self.n_classes = num_classes

        # ---- Stem（步长 2，输出通道与第一 stage in_channels 对齐）-----------
        stem_out = config[0][4]
        self.stem = CNNBlock(3, stem_out, kernel_size=3, stride=2, padding=1)

        # ---- 动态构建所有 Stages --------------------------------------------
        self.stages = nn.ModuleList()
        for (btype, exp, k, s, inc, outc, n) in config:
            blocks = []
            for i in range(n):
                _in = inc if i == 0 else outc
                _s = s if i == 0 else 1
                _pad = k // 2
                if btype == 'fused':
                    blocks.append(FusedMBConv(_in, outc, k, _s, _pad, exp))
                else:
                    blocks.append(MBConv(_in, outc, k, _s, _pad, exp))
            self.stages.append(nn.Sequential(*blocks))

        # 注意力 hook 通道数（倒数第 2、第 1 stage 的输出通道）
        self.hook1_channels = config[-2][5]
        self.hook2_channels = config[-1][5]

        # ---- Head conv（1×1，映射到 head_channels）-------------------------
        self.head_channels = head_channels
        self.head_conv = CNNBlock(self.hook2_channels, head_channels,
                                  kernel_size=1, stride=1, padding=0)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # ---- Grid Attention Block（与原始接口完全一致）---------------------
        self.compatibility_score1 = GridAttentionBlock2D_TORR(
            in_channels=self.hook1_channels,
            gating_channels=head_channels,
            inter_channels=head_channels,
            sub_sample_factor=(3, 3),
            mode='concatenation_mean_flow',
            use_W=True, use_phi=True, use_theta=True, use_psi=True,
            nonlinearity1='leakyrelu')

        self.compatibility_score2 = GridAttentionBlock2D_TORR(
            in_channels=self.hook2_channels,
            gating_channels=head_channels,
            inter_channels=head_channels,
            sub_sample_factor=(3, 3),
            mode='concatenation_mean_flow',
            use_W=True, use_phi=True, use_theta=True, use_psi=True,
            nonlinearity1='leakyrelu')

        # ---- 分类头：g1(hook1) ⊕ g2(hook2) ⊕ pooled(head) ----------------
        self.classifier = nn.Linear(
            self.hook1_channels + self.hook2_channels + head_channels,
            self.n_classes)

        self.aggregate = self.aggregation_concat

    def aggregation_concat(self, *attended_maps):
        return self.classifier(torch.cat(attended_maps, dim=1))

    def forward(self, x):
        # Stem
        x = self.stem(x)

        # 依次通过各 stage，记录倒数第 2、第 1 stage 的输出
        n = len(self.stages)
        hook1_out = hook2_out = None
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i == n - 2:
                hook1_out = x
            if i == n - 1:
                hook2_out = x

        # Head
        head_feat = self.head_conv(hook2_out)              # (B, C_head, H', W')
        pooled = self.pool(head_feat).view(head_feat.shape[0], -1)  # (B, C_head)

        # Attention
        g_conv1, att1 = self.compatibility_score1(hook1_out, head_feat)
        g_conv2, att2 = self.compatibility_score2(hook2_out, head_feat)

        # 空间维度求和 → 1D 向量
        g1 = g_conv1.view(g_conv1.shape[0], g_conv1.shape[1], -1).sum(dim=-1)
        g2 = g_conv2.view(g_conv2.shape[0], g_conv2.shape[1], -1).sum(dim=-1)

        return self.aggregate(g1, g2, pooled)


# ============================================================
#  快速验证
# ============================================================

if __name__ == '__main__':
    for ver in ['s', 'm', 'l']:
        model = EfficientNetV2(version=ver, num_classes=10)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            y = model(x)
        cfg = V2_CONFIGS[ver]
        h1 = cfg[-2][5]
        h2 = cfg[-1][5]
        print(f"EfficientNetV2-{ver.upper()} | "
              f"hook1={h1}, hook2={h2}, head=1280 | "
              f"in={tuple(x.shape)} → out={tuple(y.shape)}")

    # 参数量
    model_s = EfficientNetV2Attention(version='s', num_classes=1000)
    total = sum(p.numel() for p in model_s.parameters())
    trainable = sum(p.numel() for p in model_s.parameters() if p.requires_grad)
    print(f"\nV2-S  总参数: {total:,}  可训练参数: {trainable:,}")
