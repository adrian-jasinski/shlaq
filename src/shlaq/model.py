"""The transformer: 64 square tokens in, 4096 move logits and one value logit out.

Follows pawn's design (pre-norm, QK-norm, SwiGLU, Geometric Attention Bias, bilinear from-to policy head).
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

MAX_PARAMS = 2_500_000


@dataclass
class Config:
    dim: int = 160  # must be divisible by heads and by gab_pool
    layers: int = 10  # unique blocks
    loops: int = 1  # times the stack of blocks is applied (weight sharing when > 1)
    heads: int = 5
    mlp_mult: float = 4 / 3  # SwiGLU hidden size; 4/3 costs the same parameters as a plain MLP of ratio 2
    gab: bool = True
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        head_dim = c.dim // c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.qn, self.kn = nn.RMSNorm(head_dim), nn.RMSNorm(head_dim)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        hidden = int(c.mlp_mult * c.dim)
        self.up = nn.Linear(c.dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, c.dim, bias=False)
        nn.init.zeros_(self.proj.weight)  # each block starts as the identity
        nn.init.zeros_(self.down.weight)
        if c.gab:
            self.compress = nn.Linear(64 * c.gab_pool, c.gab_hidden)
            self.mix = nn.Linear(c.gab_hidden, c.heads * c.gab_templates)
            self.norm_c, self.norm_m = nn.LayerNorm(c.gab_hidden), nn.LayerNorm(c.gab_templates)

    def forward(self, x, n1, n2, templates):
        c, B = self.c, x.shape[0]
        y = n1(x)
        bias = None
        if c.gab:  # summarise the board, mix the shared 64x64 templates into a bias per head
            z = y.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
            z = self.norm_c(F.gelu(self.compress(z)))
            z = self.norm_m(F.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
            bias = templates(z).reshape(B, c.heads, 64, 64)
        q, k, v = self.qkv(y).reshape(B, 64, 3, c.heads, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, 64, -1))
        g, u = self.up(n2(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class Model(nn.Module):
    def __init__(self, c: Config | None = None):
        super().__init__()
        self.c = c = c or Config()
        self.piece = nn.Embedding(13, c.dim)
        self.square = nn.Parameter(torch.randn(64, c.dim) * 0.02)
        self.castle = nn.Embedding(16, c.dim)
        self.ep = nn.Embedding(9, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        # Norms are never shared: looping blocks without their own norms is reported unstable.
        self.norms = nn.ModuleList(nn.RMSNorm(c.dim) for _ in range(2 * c.layers * c.loops))
        self.norm = nn.RMSNorm(c.dim)
        self.templates = None
        if c.gab:
            self.templates = nn.Linear(c.gab_templates, 64 * 64)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
        self.pq, self.pk = nn.Linear(c.dim, c.policy_dim), nn.Linear(c.dim, c.policy_dim)
        self.v1 = nn.Linear(c.dim, c.value_dim)
        self.v2 = nn.Linear(64 * c.value_dim, 64)
        self.v3 = nn.Linear(64, 1)

    def body(self, boards, castle, ep):
        x = self.piece(boards) + self.square + (self.castle(castle) + self.ep(ep))[:, None]
        for i in range(self.c.layers * self.c.loops):
            x = self.blocks[i % self.c.layers](x, self.norms[2 * i], self.norms[2 * i + 1], self.templates)
        return self.norm(x)

    def heads(self, x):
        """Run in float32: bf16 loses precision once move logits grow (pawn's failed run)."""
        policy = (self.pq(x) @ self.pk(x).transpose(1, 2)) * self.c.policy_dim**-0.5
        v = F.gelu(self.v2(F.gelu(self.v1(x)).flatten(1)))
        return policy.flatten(1), self.v3(v).squeeze(-1)

    def forward(self, boards, castle, ep):
        """boards [B, 64], castle [B], ep [B] (int64) -> move logits [B, 4096], value logit [B]."""
        return self.heads(self.body(boards, castle, ep).float())


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build(cfg: dict | Config) -> Model:
    c = cfg if isinstance(cfg, Config) else Config(**cfg)
    model = Model(c)
    assert n_params(model) < MAX_PARAMS, f"{n_params(model):,} parameters, cap is {MAX_PARAMS:,}"
    return model


def config_dict(model: Model) -> dict:
    return asdict(model.c)


def torch_forward(model, device, amp: bool):
    """Adapts a torch model to the Engine's numpy forward."""

    @torch.no_grad()
    def forward(boards, castle, ep):
        b, c, e = (torch.from_numpy(a).to(device) for a in (boards, castle, ep))
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            x = model.body(b, c, e)
        logits, v = model.heads(x.float())
        return logits.cpu().numpy(), v.cpu().numpy()

    return forward
