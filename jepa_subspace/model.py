"""Small Vision Transformer encoder with an MLP projector."""
import torch
import torch.nn as nn


class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, dim=192, depth=6, heads=3, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        n_tokens = (img_size // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, x):
        t = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos
        t = self.blocks(t)
        return self.norm(t.mean(1))  # mean-pooled backbone feature


class Encoder(nn.Module):
    """Backbone + projector. The projector output z is where the distribution rules apply."""

    def __init__(self, vit_kwargs, proj_hidden=512, z_dim=64, fac_head_dim=0):
        """fac_head_dim > 0: the last fac_head_dim dims of z come from a purely linear head on h
        (no nonlinearity, so the head cannot fold one factor into several zig-zag axes)."""
        super().__init__()
        self.backbone = ViT(**vit_kwargs)
        d = self.backbone.dim
        self.projector = nn.Sequential(
            nn.Linear(d, proj_hidden), nn.BatchNorm1d(proj_hidden), nn.GELU(),
            nn.Linear(proj_hidden, proj_hidden), nn.BatchNorm1d(proj_hidden), nn.GELU(),
            nn.Linear(proj_hidden, z_dim - fac_head_dim))
        self.fac_head = nn.Linear(d, fac_head_dim) if fac_head_dim > 0 else None

    def forward(self, x):
        h = self.backbone(x)
        z = self.projector(h)
        if self.fac_head is not None:
            z = torch.cat([z, self.fac_head(h)], dim=1)
        return h, z
