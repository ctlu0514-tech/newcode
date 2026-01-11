import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from einops import rearrange, repeat


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: c(D N) or r(D N)
    B: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
    C: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32

    out: r(B D L)
    last_state (optional): r(B D dstate) or c(B D dstate)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if A.is_complex():
        if is_variable_B:
            B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
        if is_variable_C:
            C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
    else:
        B = B.float()
        C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
    else:
        if B.dim() == 3:
            deltaB_u = torch.einsum('bdl,bdn,bdm->bdln', delta, B, u)
        else:
            B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
            deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
    last_state = None
    for i in range(deltaA.shape[3]):
        x = deltaA[:, :, :, i] * x + deltaB_u[:, :, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, C)
        else:
            if C.dim() == 3:
                y = torch.einsum('bdn,bd->bd', x, C[:, :, i])
            else:
                y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = x
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2) # (batch dim L)
    out = y
    #out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """if return_last_state is True, returns (out, last_state)
    last_state has shape (batch, dim, dstate). Note that the gradient of the last state is
    not considered in the backward pass.
    """
    return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)


class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,  # 修改为 3D 卷积核大小，可根据实际情况调整
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,  # Fused kernel options
        layer_idx=None,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx

        # 输入投影层，将输入的融合特征映射到内部维度
        self.in_proj = nn.Linear(8*64*64, self.d_inner * 2, bias=bias, **factory_kwargs)

        # 3D 卷积层，用于处理融合后的 3D 图像特征（调整参数以适应融合特征）
        self.conv3d = nn.Conv3d(
            in_channels=1,  # 假设融合了 5 个模态，可根据实际调整
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=d_conv // 2,  # 保持图像尺寸不变的填充方式
            **factory_kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            128, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(512, 128, bias=True, **factory_kwargs)

        # 初始化特殊 dt 投影以保持初始化时的方差
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # 初始化 dt 偏置，使 F.softplus(dt_bias) 在 dt_min 和 dt_max 之间
        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        # 标记该偏置不进行重新初始化
        self.dt_proj.bias._no_reinit = True

        # S4D 实初始化
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip" 参数
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(self, hidden_states, inference_params=None):
        """
        hidden_states: (batch, channel, height, width, depth)，这里假设输入是类似 (16, 1, 8, 64, 64) 的形状
        Returns: same shape as hidden_states
        """
        batch = hidden_states.shape[0]

        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                # The states are updated inplace
                out, _, _ = self.step(hidden_states, conv_state, ssm_state)
                return out

        # 输入投影，先将五维张量调整为二维张量以便后续处理（假设你希望将通道、高度、宽度、深度维度合并）
        hidden_states_reshaped = hidden_states.view(hidden_states.shape[0], -1)

        # 输入投影
        xz = self.in_proj(hidden_states_reshaped)
        xz = rearrange(xz, "b (d2 l) -> b d2 l", d2=self.d_inner * 2)
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        # 计算短卷积
        x, z = xz.chunk(2, dim=1)
        #print(x.shape)
        # 使用3D 卷积层处理融合后的特征
        x_merged = x.view(x.shape[0], -1)
        x = self.act(self.conv3d(rearrange(x_merged, "b (c h w d) -> b c h w d", c=1, h=8, w=4, d=4)))
        x = rearrange(x, "b c h w d -> b c (h w d)")

        # 计算 SSM 相关参数
        x_dbl = self.x_proj(x)  # (b l d)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = dt.reshape(dt.shape[0], -1)
        dt = self.dt_proj.weight @ dt.t()
        dt = rearrange(dt, "d (b l) -> b d l", l=1)  # 这里假设序列长度为 1，可根据实际调整
        B_reshaped = B.reshape(B.shape[0], -1)
        B = rearrange(B_reshaped, "b (l dstate) -> b dstate l", l=self.d_state).contiguous()
        C_reshaped = C.reshape(C.shape[0], -1)
        C = rearrange(C_reshaped, "b (l dstate) -> b dstate l", l=self.d_state).contiguous()
        assert self.activation in ["silu", "swish"]
        y = selective_scan_fn(
            x,
            dt,
            A,
            B,
            C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=ssm_state is not None,
        )
        if ssm_state is not None:
            y, last_state = y
            ssm_state.copy_(last_state)
        y = rearrange(y, "b d l -> b l d")
        # 输出投影
        out = self.out_proj(y)
        #print(out.shape)
        # 将输出结果恢复到原始输入数据的形状（五维）
        out = out.unsqueeze(1)

        return out

class MultiModalModel(nn.Module):
    def __init__(self):
        super(MultiModalModel, self).__init__()

        #每个模态单独的Mamba层（用于特征提取）
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=64, d_state=16, d_conv=3, expand=2) for _ in range(5)
        ])

        #用于融合多模态特征的层（这里简单使用全连接层，实际可能需要更复杂的融合策略）
        self.fusion_layer = nn.Linear(64, 64)  #5个模态，每个模态经过Mamba层后特征维度为128，融合后映射到128维

        #分类层
        self.classification_layer = nn.Linear(16*64*5, 2)  #二分类

    def forward(self, inputs1, inputs2, inputs3, inputs4, inputs5):
        # 确保每个输入的形状为 (batch, 1, 8, 64, 64)
        assert inputs1.shape[1:] == (1, 8, 64, 64)
        assert inputs2.shape[1:] == (1, 8, 64, 64)
        assert inputs3.shape[1:] == (1, 8, 64, 64)
        assert inputs4.shape[1:] == (1, 8, 64, 64)
        assert inputs5.shape[1:] == (1, 8, 64, 64)

        # 将5个模态的数据组合成一个张量
        inputs = torch.stack([inputs1, inputs2, inputs3, inputs4, inputs5], dim=0)

        # 分别对每个模态进行特征提取
        mamba_features = []
        for i in range(5):
            modal_data = inputs[i]
            mamba_feature = self.mamba_layers[i](modal_data)
            mamba_features.append(mamba_feature)

        # 融合多模态特征
        fused_features = torch.cat(mamba_features, dim=1)
        fused_features = self.fusion_layer(fused_features)
        # 进行分类预测
        fused_features =fused_features.view(fused_features.size(0), -1)
        output = self.classification_layer(fused_features)
        return output