import torch
from torch import nn

from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# helpers
def pair(t):
    return t if isinstance(t, tuple) else (t, t)

# classes
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        mlp_dim = 2048
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x

class VIT(nn.Module):
    def __init__(self, *, image_sizes, patch_sizes, num_classes, dims, depth, heads, mlp_dim, channels=1, dropout=0.2, emb_dropout=0.2):
        super().__init__()
        assert all(image_size % patch_size == 0 for image_size, patch_size in zip(image_sizes, patch_sizes)), 'image dimensions must be divisible by the patch size for each modality'
        num_patches = [(image_size // patch_size) ** 2 for image_size, patch_size in zip(image_sizes, patch_sizes)]
        patch_dims = [channels * patch_size ** 3 for patch_size in patch_sizes]

        self.patch_sizes = patch_sizes
        self.patch_to_embeddings = nn.ModuleList([nn.Linear(patch_dim, dim) for patch_dim, dim in zip(patch_dims, dims)])
        self.cls_tokens = nn.ParameterList([nn.Parameter(torch.randn(1, 1, dim)) for dim in dims])
        self.pos_embeddings = nn.ParameterList([nn.Parameter(torch.randn(1, num_patch + 1, dim)) for num_patch, dim in zip(num_patches, dims)])
        self.dropouts = nn.ModuleList([nn.Dropout(emb_dropout) for _ in range(5)])
        self.transformers = nn.ModuleList([Transformer(dim, depth, heads, mlp_dim, dropout) for dim in dims])
        self.to_cls_tokens = nn.ModuleList([nn.Identity() for _ in range(5)])

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(sum(dims)),
            nn.Linear(sum(dims), mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_classes),
            nn.Dropout(dropout),
            nn.Softmax(dim=-1)
        )

    def forward(self, inputs1, inputs2, inputs3, inputs4, inputs5):
        x_list = []
        for i, input in enumerate([inputs1, inputs2, inputs3, inputs4, inputs5]):
            p = self.patch_sizes[i]
            x = rearrange(input, 'b c (h p1) (w p2) (d p3) -> b (h w d) (p1 p2 p3 c)', p1=p, p2=p, p3=p)
            x = self.patch_to_embeddings[i](x)
            cls_token = self.cls_tokens[i].expand(input.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
            x += self.pos_embeddings[i]
            x = self.dropouts[i](x)
            x = self.transformers[i](x)
            x = self.to_cls_tokens[i](x[:, 0])
            x_list.append(x)

        x = torch.cat(x_list, dim=-1)

        return self.mlp_head(x)