import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import torch_geometric.nn as pyg_nn

class CoupledMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank="auto", dt_min=0.001,
                 dt_max=0.1, dt_init="random", dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True,
                 bias=False, use_fast_path=True, layer_idx=None, device=None, dtype=None):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx

        # 输入投影层，将输入的融合特征映射到内部维度
        self.in_proj = nn.Linear(8 * 64 * 64, self.d_inner * 2, bias=bias, **factory_kwargs)

        # 3D卷积层，用于处理融合后的3D图像特征（调整参数以适应融合特征）
        self.conv3d = nn.Conv3d(
            in_channels=1,  # 假设融合了5个模态，可根据实际调整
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

        # 初始化特殊dt投影以保持初始化时的方差
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # 初始化dt偏置，使F.softplus(dt_bias)在dt_min和dt_max之间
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

        # S4D实初始化
        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        # D "skip"参数
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))  # Keep in fp32
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(self, hidden_states):
        batch = hidden_states.shape[0]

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
        # 使用3D卷积层处理融合后的特征
        x_merged = x.view(x.shape[0], -1)
        x = self.act(self.conv3d(rearrange(x_merged, "b (c h w d) -> b c h w d", c=1, h=8, w=4, d=4)))
        x = rearrange(x, "b c h w d -> b c (h w d)")

        # 计算SSM相关参数
        x_dbl = self.x_proj(x)  # (b l d)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = dt.reshape(dt.shape[0], -1)
        dt = self.dt_proj.weight @ dt.t()
        dt = rearrange(dt, "d (b l) -> b d l", l=1)  # 这里假设序列长度为1，可根据实际调整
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
            return_last_state=False,
        )
        y = rearrange(y, "b d l -> b l d")
        # 输出投影
        out = self.out_proj(y)
        # 将输出结果恢复到原始输入数据的形状（五维）
        out = out.unsqueeze(1)

        return out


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
            B = torch.view_as_complex(rearrange(B.float(), "... (L two) ->... L two", two=2))
        if is_variable_C:
            C = torch.view_as_complex(rearrange(C.float(), "... (L two) ->... L two", two=2))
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
    y = torch.stack(ys, dim=2)  # (batch dim L)
    out = y
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)

class GNNFusion(nn.Module):
    def __init__(self, num_modalities, d_model, hidden_channels):
        super().__init__()
        self.node_embedding = nn.Linear(64, hidden_channels)
        self.conv1 = pyg_nn.GCNConv(hidden_channels, hidden_channels)
        self.conv2 = pyg_nn.GCNConv(hidden_channels, hidden_channels)
        self.fusion_layer = nn.Linear(hidden_channels, d_model)

    def forward(self, x):
        # 构建图结构（这里简单假设每个模态的特征是一个节点，节点之间全连接，实际可根据模态关系构建更复杂的图）
        num_nodes = len(x)
        edge_index = torch.combinations(torch.arange(num_nodes), with_replacement=False).t().contiguous().to(x.device)
        #x = torch.cat(all_layer_outputs, dim=1)
        x = self.node_embedding(x)
        # 图神经网络传播和聚合信息
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        # 分离每个模态的融合特征
        fused_features = []
        for i in range(num_nodes):
            start_idx = i * x[0].shape[1]
            end_idx = (i + 1) * x[0].shape[1]
            modal_fused_feature = self.fusion_layer(x[start_idx:end_idx])
            modal_fused_feature = modal_fused_feature.squeeze(0)
            fused_features.append(modal_fused_feature)
        fused_features = torch.cat(fused_features, dim=1)
        return fused_features

class CoupleMamba(nn.Module):
    def __init__(self, num_layers, num_modalities, d_model, d_state=16, d_conv=3, expand=2,
                 dt_rank="auto", dt_min=0.001, dt_max=0.1, dt_init="random", dt_scale=1.0,
                 dt_init_floor=1e-4, conv_bias=True, bias=False, use_fast_path=True, device=None,
                 dtype=None):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                CoupledMambaBlock(d_model, d_state, d_conv, expand, dt_rank, dt_min, dt_max,
                                  dt_init, dt_scale, dt_init_floor, conv_bias, bias, use_fast_path,
                                  layer_idx=i, device=device, dtype=dtype)
                for _ in range(num_modalities)
            ])
            for i in range(num_layers)
        ])
        # 用于融合多模态特征的层（这里简单使用全连接层，实际可能需要更复杂的融合策略）
        self.fusion_layer = nn.Linear(64, d_model)
        # 分类层（假设是二分类任务，可根据实际需求调整）
        self.classification_layer = nn.Linear(1280, 2)

        self.pooling_layer = nn.AvgPool2d(kernel_size=2)

    def forward(self, inputs1, inputs2, inputs3, inputs4, inputs5):
        # 确保每个输入的形状为 (batch, 1, 8, 64, 64)
        assert inputs1.shape[1:] == (1, 8, 64, 64)
        assert inputs2.shape[1:] == (1, 8, 64, 64)
        assert inputs3.shape[1:] == (1, 8, 64, 64)
        assert inputs4.shape[1:] == (1, 8, 64, 64)
        assert inputs5.shape[1:] == (1, 8, 64, 64)

        # 将5个模态的数据组合成一个张量
        inputs = torch.stack([inputs1, inputs2, inputs3, inputs4, inputs5], dim=0)
        assert len(inputs) == 5
        batch_size = inputs[0].shape[0]

        # 存储每个模态在每个层的输出
        all_layer_outputs = []

        for layer in self.layers:
            layer_outputs = []
            for i, block in enumerate(layer):
                modal_data = inputs[i]
                output = block(modal_data)
                layer_outputs.append(output)
            # 在层内对多模态输出进行状态耦合
            coupled_output = self.couple_states(layer_outputs)
            all_layer_outputs.append(coupled_output)

        


        # 对所有层的输出进行融合（这里简单拼接后通过全连接层融合）
        final_output = torch.cat(all_layer_outputs, dim=1)
        #print(final_output.shape)
        # 添加池化操作
        #final_output = self.pooling_layer(final_output)
        #print(final_output.shape)
        #final_output = final_output.view(batch_size, -1)
        fused_features = self.fusion_layer(final_output)

        '''
        # 使用图神经网络融合特征
        final_output = torch.stack(all_layer_outputs, dim=0)
        gnn_fusion = GNNFusion(len(inputs), all_layer_outputs[0].shape[2], hidden_channels=64).to(final_output.device)  # 假设隐藏层维度为64
        fused_features = gnn_fusion(final_output)
        '''

        # 计算模态间的距离约束损失（这里以相邻模态为例，使用余弦距离）
        distance_loss = 0
        for i in range(len(inputs) - 2):
            for j in range(i + 1, 5):
                modal_i_features = self.layers[-1][i](inputs[i]).squeeze(1)  # 获取第i个模态的最后一层输出特征
                #modal_i_plus_1_features = self.layers[-1][i + 1](inputs[i + 1]).squeeze(1)  # 获取第i+1个模态的最后一层输出特征
                modal_j_features = self.layers[-1][j](inputs[j]).squeeze(1)
                cos_sim = F.cosine_similarity(modal_i_features, modal_j_features)
                distance_loss += 1 - cos_sim.mean()  # 希望余弦相似度接近1，所以用1减去平均余弦相似度作为损失
                print(distance_loss)

        # 添加池化操作
        output = self.pooling_layer(fused_features)
        output = output.view(batch_size, -1)

        # 进行分类预测
        output = self.classification_layer(output)

        return output, distance_loss

    def couple_states(self, layer_outputs):
        """
        对一层中多个模态的输出进行状态耦合
        layer_outputs: 一个包含多个模态输出的列表，每个模态输出形状为 (batch, 1, d_model)
        Returns: 耦合后的状态，形状为 (batch, 1, d_model)
        """
        batch_size = layer_outputs[0].shape[0]
        num_modalities = len(layer_outputs)
        #print(num_modalities)
        d_model = 64

        # 初始化耦合后的状态
        coupled_state = torch.zeros((batch_size, 16, d_model), device=layer_outputs[0].device)
        #print(coupled_state.shape)

        for i, modal_output in enumerate(layer_outputs):
            # 提取当前模态的状态
            state_i = modal_output.squeeze(1)
            #print(state_i.shape)

            # 计算当前模态与其他模态的耦合权重（这里简单使用平均权重，可根据实际情况调整）
            coupling_weights = torch.ones(num_modalities) / num_modalities
            coupling_weights[i] = 0.0  # 不与自身耦合
            #print(coupling_weights)

            for j, other_modal_output in enumerate(layer_outputs):
                if i!= j:
                    state_j = other_modal_output.squeeze(1)
                    #print(state_j.shape)
                    #print(coupling_weights[j].shape)
                    # 根据论文中的耦合策略进行状态耦合（求和方式）
                    coupled_state += coupling_weights[j] * (state_i + state_j)

        return coupled_state.unsqueeze(1)

def MutiCoupleMamba(num_layers = 5, num_modalities = 5, d_model = 64):
    return CoupleMamba(num_layers = num_layers, num_modalities = num_modalities, d_model = d_model)