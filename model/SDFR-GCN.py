import math
import pdb

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn.modules.utils import _triple
from einops import rearrange, repeat


LEAKY_ALPHA = 0.1

def init_param(modules):
    for m in modules:
        if isinstance(m, nn.Conv1d) or isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv3d):
            nn.init.kaiming_normal_(m.weight, a=LEAKY_ALPHA, mode='fan_out', nonlinearity='leaky_relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm3d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2. / (n * k1 * k2 * branches)))
    nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode='fan_out')
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        if hasattr(m, 'bias') and m.bias is not None and isinstance(m.bias, torch.Tensor):
            nn.init.constant_(m.bias, 0)
    elif classname.find('BatchNorm') != -1:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.normal_(1.0, 0.02)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.fill_(0)

class UnfoldTemporalWindows(nn.Module):
    def __init__(self, window_size, window_stride, window_dilation=1, pad=True):
        super().__init__()

        self.window_size = window_size
        self.padding = (window_size + (window_size - 1) * (window_dilation - 1) - 1) // 2 if pad else 0

        self.unfold = nn.Unfold(kernel_size=(self.window_size, 1),
                                dilation=(self.window_dilation, 1),
                                stride=(self.window_stride, 1),
                                padding=(self.padding, 0))

    def forward(self, x):
        N, C, T, V = x.shape
        x = self.unfold(x)
        x = x.view(N, C, self.window_size, -1, V)
        x = x.transpose(2, 3).contiguous()
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, channel, joint_num, time_len):
        super(PositionalEncoding, self).__init__()
        self.joint_num = joint_num
        self.time_len = time_len

        pos_list = []
        for t in range(self.time_len):
            for j_id in range(self.joint_num):
                pos_list.append(j_id)
        position = torch.from_numpy(np.array(pos_list)).unsqueeze(1).float()

        pe = torch.zeros(self.time_len * self.joint_num, channel)
        div_term = torch.exp(torch.arange(0, channel, 2).float() *
                             -(math.log(10000.0) / channel)) 
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.view(time_len, joint_num, channel).permute(2, 0, 1).unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):  
        x = x + self.pe.to(x.dtype)[:, :, :x.size(2)]
        return x

def get_dwconv(dim, kernel, bias):
    return nn.Conv2d(dim, dim, kernel_size=kernel, padding=(kernel - 1) // 2, bias=bias, groups=dim)

class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1):
        super(TemporalConv, self).__init__()
        pad = (kernel_size + (kernel_size - 1) * (dilation - 1) - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            stride=(stride, 1),
            dilation=(dilation, 1),
            bias=False)
        self.bias = nn.Parameter(torch.zeros(1, out_channels, 1, 1), requires_grad=True)
        
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x) + self.bias
        x = self.bn(x)
        return x



# 已删除复杂的 MultiScale_TemporalConv, SA_TC, GA_TC 模块
# 使用简单的 unit_tcn 替代


# 已删除复杂的 residual_conv, gnconv, STAggregation 模块
# 使用简单的 SimpleGCN 替代


class SimpleGCN(nn.Module):
    """简化的图卷积：移除复杂的多跳传播和 STAggregation"""
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super(SimpleGCN, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)

    def forward(self, x, A=None, alpha=1):
        # x: (N, C, T, V), A: (V, V) 或 (1, 1, V, V) 或 None
        # 简单的图卷积：X' = AXW
        if A is not None:
            # 处理 A 的不同形状
            if A.dim() == 2:
                # A: (V, V)
                x = torch.einsum('nctv,uv->nctu', x, A)
            elif A.dim() == 4:
                # A: (1, 1, V, V) 或 (N, C, V, V)
                A_2d = A.squeeze() if A.size(0) == 1 and A.size(1) == 1 else A.mean(dim=(0, 1))
                if A_2d.dim() == 2:
                    x = torch.einsum('nctv,uv->nctu', x, A_2d)
                else:
                    # 如果还是4维，取第一个
                    x = torch.einsum('nctv,uv->nctu', x, A[0, 0])
        x = self.conv(x)
        x = self.bn(x)
        x = self.dropout(x)
        return x


class unit_tcn(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1):
        super(unit_tcn, self).__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0),
                              stride=(stride, 1))

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        x = self.bn(self.conv(x))
        return x


class unit_gcn(nn.Module):
    """简化的图卷积单元：使用 SimpleGCN 替代复杂的 CTRGC"""
    def __init__(self, in_channels, out_channels, A, adaptive=True, residual=True, dropout=0.1, **kwargs):
        super(unit_gcn, self).__init__()
        self.adaptive = adaptive
        self.num_subset = A.shape[0]
        self.convs = nn.ModuleList()
        for i in range(self.num_subset):
            self.convs.append(SimpleGCN(in_channels, out_channels, dropout=dropout))

        if residual:
            if in_channels != out_channels:
                self.down = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 1),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.down = lambda x: x
        else:
            self.down = lambda x: 0
        if self.adaptive:
            self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        else:
            self.A = Variable(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)

    def forward(self, x):
        y = None
        if self.adaptive:
            A = self.PA
        else:
            A = self.A.cuda(x.get_device())
        for i in range(self.num_subset):
            z = self.convs[i](x, A[i], self.alpha)
            y = z + y if y is not None else z
        y = self.bn(y)
        y += self.down(x)
        y = self.relu(y)
        return y


class TCN_GCN_unit(nn.Module):
    """简化的 TCN-GCN 单元：移除复杂的多尺度时间卷积"""
    def __init__(self, in_channels, out_channels, A, stride=1, residual=True, adaptive=True, kernel_size=9, dropout=0.1, **kwargs):
        super(TCN_GCN_unit, self).__init__()
        self.gcn1 = unit_gcn(in_channels, out_channels, A, adaptive=adaptive, dropout=dropout, **kwargs)
        # 用简单的 TemporalConv 替代复杂的 MultiScale_TemporalConv
        self.tcn1 = unit_tcn(out_channels, out_channels, kernel_size=kernel_size, stride=stride)
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x):
        y = self.relu(self.tcn1(self.gcn1(x)) + self.residual(x))
        return y


class SpectralFilterBranch(nn.Module):
    """
    频域流：FFT -> 可学习掩码 -> IFFT -> 拓扑重构
    """
    def __init__(self, in_channels, num_point, freq_bins=32):
        super().__init__()
        self.in_channels = in_channels
        self.num_point = num_point
        self.freq_bins = freq_bins

        # 可学习谱域掩码，线性插值到当前帧长
        self.freq_mask = nn.Parameter(torch.randn(1, in_channels, freq_bins))
        # 基于频域重构的拓扑适应
        self.reconstruct_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        # x: (N, C, T, V)
        freq = torch.fft.rfft(x, dim=2, norm='ortho')  # 频域复数
        mask = torch.sigmoid(
            F.interpolate(self.freq_mask, size=freq.size(2), mode='linear', align_corners=False)
        ).unsqueeze(-1)
        freq_filtered = freq * mask

        # IFFT 回到时域
        x_time = torch.fft.irfft(freq_filtered, n=x.size(2), dim=2, norm='ortho')

        # 频域幅值构建动态拓扑
        freq_mag = freq_filtered.abs().mean(dim=2)  # (N, C, V)
        node_feat = freq_mag.permute(0, 2, 1)  # (N, V, C)
        node_feat = F.normalize(node_feat, dim=-1)
        adj = torch.einsum('bvc,buc->bvu', node_feat, node_feat)  # 相似度
        adj = torch.softmax(adj, dim=-1)

        # 以动态拓扑聚合
        x_recon = torch.einsum('bctv,bvw->bctw', x_time, adj)
        x_recon = self.reconstruct_proj(x_recon)
        return x_recon, adj, mask


class DynamicPrototypeMemory(nn.Module):
    """
    动态原型记忆库：EMA 更新 + 原型对比 + 跨域对齐
    """
    def __init__(self, num_class, feat_dim, momentum=0.99, temperature=0.07, eps=1e-6):
        super().__init__()
        self.num_class = num_class
        self.feat_dim = feat_dim
        self.momentum = momentum
        self.temperature = temperature
        self.eps = eps

        self.register_buffer('prototypes', torch.zeros(num_class, feat_dim))

    @torch.no_grad()
    def _ema_update(self, features, labels):
        # features: (N, D), labels: (N,)
        if labels is None:
            return
        for c in labels.unique():
            mask = labels == c
            if mask.sum() == 0:
                continue
            feat_c = features[mask].mean(dim=0)
            proto = self.prototypes[c]
            updated = self.momentum * proto + (1 - self.momentum) * feat_c
            updated = F.normalize(updated, dim=0)
            self.prototypes[c] = updated

    def forward(self, features, label=None, domain_ids=None, update=True):
        # features: (N, D)
        features = F.normalize(features, dim=-1)
        if update and self.training:
            self._ema_update(features.detach(), label)

        # 原型对比 logits
        proto_norm = F.normalize(self.prototypes + self.eps, dim=-1)
        logits_proto = torch.matmul(features, proto_norm.t()) / self.temperature

        proto_loss = None
        if label is not None:
            proto_loss = F.cross_entropy(logits_proto, label)

        # 简单跨域对齐：对不同 domain 均值做一致性约束
        if domain_ids is not None and label is not None:
            domain_ids = domain_ids.to(features.device)
            domain_mean = []
            for d in domain_ids.unique():
                mask = domain_ids == d
                if mask.sum() == 0:
                    continue
                domain_mean.append(features[mask].mean(dim=0))
            if len(domain_mean) > 1:
                domain_mean = torch.stack(domain_mean)
                align_loss = ((domain_mean[:, None, :] - domain_mean[None, :, :]) ** 2).mean()
                proto_loss = proto_loss + align_loss if proto_loss is not None else align_loss

        return logits_proto, proto_loss


class Model(nn.Module):
    """简化的模型：专注于 SDFR 和 DPM 两个核心模块"""
    def __init__(self, num_class=60, num_point=25, num_person=2, graph=None, graph_args=dict(), 
                 in_channels=3, drop_out=0, adaptive=True, freq_bins=32, 
                 fusion_alpha=0.5, proto_momentum=0.99, proto_temperature=0.07,
                 examplar=None, examplar_args=dict(), eta=4, **kwargs):
        """
        Args:
            examplar: 已废弃，保留仅为向后兼容
            examplar_args: 已废弃，保留仅为向后兼容
            eta: 已废弃，保留仅为向后兼容
            **kwargs: 接受其他未使用的参数以保持兼容性
        """
        super(Model, self).__init__()

        if graph is None:
            raise ValueError()
        else:
            Graph = import_class(graph)
            self.graph = Graph(**graph_args)

        A = self.graph.A  # 3,25,25
        self.num_class = num_class
        self.num_point = num_point
        
        base_channel = 64

        self.data_bn = nn.BatchNorm1d(num_person * base_channel * num_point)
        self.to_joint_embedding = nn.Linear(in_channels, base_channel)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_point, base_channel))

        # 核心模块1：SDFR (Spectral Dynamic Filtering and Reconstruction)
        self.spectral_filter = SpectralFilterBranch(base_channel, num_point, freq_bins=freq_bins)
        self.fusion_alpha = nn.Parameter(torch.tensor(fusion_alpha, dtype=torch.float32))

        # 简化的骨干网络，添加dropout正则化
        dropout_rate = drop_out if drop_out > 0 else 0.3
        self.l1 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive, dropout=dropout_rate * 0.3)
        self.l2 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive, dropout=dropout_rate * 0.3)
        self.l3 = TCN_GCN_unit(base_channel, base_channel, A, adaptive=adaptive, dropout=dropout_rate * 0.4)
        self.l4 = TCN_GCN_unit(base_channel, base_channel*2, A, stride=2, adaptive=adaptive, dropout=dropout_rate * 0.4)
        self.l5 = TCN_GCN_unit(base_channel*2, base_channel*2, A, adaptive=adaptive, dropout=dropout_rate * 0.5)
        self.l6 = TCN_GCN_unit(base_channel*2, base_channel*2, A, adaptive=adaptive, dropout=dropout_rate * 0.5)
        self.l7 = TCN_GCN_unit(base_channel*2, base_channel*4, A, stride=2, adaptive=adaptive, dropout=dropout_rate * 0.5)
        self.l8 = TCN_GCN_unit(base_channel*4, base_channel*4, A, adaptive=adaptive, dropout=dropout_rate * 0.6)
        self.l9 = TCN_GCN_unit(base_channel*4, base_channel*4, A, adaptive=adaptive, dropout=dropout_rate * 0.6)

        self.fc = nn.Linear(base_channel*4, num_class)
        # 核心模块2：DPM (Dynamic Prototype Memory)
        self.prototype_memory = DynamicPrototypeMemory(
            num_class=num_class,
            feat_dim=base_channel*4,
            momentum=proto_momentum,
            temperature=proto_temperature
        )
        nn.init.normal_(self.fc.weight, 0, math.sqrt(2. / num_class))
        bn_init(self.data_bn, 1)
        # 增强正则化：默认使用dropout，如果没有指定则使用0.3
        effective_dropout = drop_out if drop_out > 0 else 0.3
        self.drop_out = nn.Dropout(effective_dropout)
        
        # 在中间层也添加dropout以增强正则化
        self.dropout_mid = nn.Dropout(effective_dropout * 0.5)  # 中间层使用较小的dropout

    def forward(self, x, label=None, domain_id=None):
        if len(x.shape) == 3:
            N, T, VC = x.shape
            x = x.view(N, T, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        N, C, T, V, M = x.size()

        x = rearrange(x, 'n c t v m -> (n m t) v c', m=M, v=V).contiguous()

        x = self.to_joint_embedding(x)
        x += self.pos_embedding[:, :self.num_point]
        x = rearrange(x, '(n m t) v c -> n (m v c) t', m=M, t=T).contiguous()

        x = self.data_bn(x)
        x = rearrange(x, 'n (m v c) t -> (n m) c t v', m=M, v=V).contiguous()

        # 核心模块1：SDFR - 双流融合（时域流 + 频域流）
        spectral_x, dynamic_adj, _ = self.spectral_filter(x)
        x = x + self.fusion_alpha * spectral_x

        # 骨干网络
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = self.l4(x)
        x = self.l5(x)
        x = self.l6(x)
        x = self.l7(x)
        x = self.l8(x)
        x = self.l9(x)

        # 全局池化
        x = x.view(N, M, x.size(1), -1)
        x = x.mean(3).mean(1)  # (N, C)
        
        # 在全局池化后添加dropout增强正则化
        x = self.dropout_mid(x)
        x = self.drop_out(x)

        # 核心模块2：DPM - 动态原型记忆
        proto_logits, proto_loss = self.prototype_memory(x, label=label, domain_ids=domain_id, update=self.training)

        cls_logits = self.fc(x)
        return cls_logits, {'proto_loss': proto_loss, 'proto_logits': proto_logits}