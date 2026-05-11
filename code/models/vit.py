import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    def __init__(self, dim=64, num_layers=4, num_heads=4, patch_size=4, mlp_dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        num_patches = (32 // patch_size) ** 2

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))

        self.layers = nn.Sequential(*[
            TransformerLayer(dim, num_heads, mlp_dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)


        if x.shape[2] == 28:
            x = F.pad(x, (0, 4, 0, 4))

        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = x + self.pos_embed

        x = self.layers(x)

        x = self.norm(x[:, 0])
        return self.head(x)


def make_optimizer(model):
    return torch.optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        nesterov=True,
    )


def make_scheduler(optimizer, total_iterations):
    milestone = int(0.75 * total_iterations)
    return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[milestone], gamma=0.1)


if __name__ == '__main__':
    model = TinyViT()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'TinyViT parameter count: {n_params:,}')