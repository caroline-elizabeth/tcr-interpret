"""The bottleneck TCR model.

Deliberately shaped so symbolic distillation is possible later: a per-residue
encoder whose output is only 2 numbers, a permutation-invariant SUM over
residues, and a linear readout. Both the encoder and the readout are narrow
enough to hand to symbolic regression as standalone functions.

    tokens -> embedding(16) + normalised position
           -> residue_encoder MLP -> 2 dims per residue   <-- bottleneck
           -> sum over real residues                      <-- permutation invariant
           -> linear readout -> 6 class logits
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .data import BIOPHYS_NAMES, PAD_IDX, VOCAB_SIZE, biophysical_table


class ResidueEncoder(nn.Module):
    """Per-residue MLP: (embedding, normalised position) -> bottleneck.

    Kept as its own module so it can be wrapped for distillation without
    touching the rest of the model.
    """

    def __init__(self, embed_dim: int, hidden: int, bottleneck: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bottleneck),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., embed_dim + 1) -> (..., bottleneck)
        return self.net(x)


class BottleneckTCR(nn.Module):
    def __init__(
        self,
        n_classes: int = 6,
        embed_dim: int = 16,
        hidden: int = 64,
        bottleneck: int = 2,
        max_len: int = 24,
        use_biophys: bool = False,
    ):
        super().__init__()
        self.max_len = max_len
        self.bottleneck = bottleneck
        self.use_biophys = use_biophys

        self.embedding = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD_IDX)

        if use_biophys:
            # Fixed published scales, not learned: registered as a buffer so they
            # move with the model and are saved, but never receive gradients.
            self.register_buffer(
                "biophys", torch.from_numpy(biophysical_table()), persistent=True
            )
            extra = len(BIOPHYS_NAMES)
        else:
            extra = 0

        # encoder input = embedding + normalised position (+ biophysical scalars)
        self.residue_encoder = ResidueEncoder(embed_dim + extra, hidden, bottleneck)
        self.readout = nn.Linear(bottleneck, n_classes)

        # Cached by forward() so the training loop can apply an L1 penalty and
        # so later analysis can read per-residue bottleneck values.
        self.last_bottleneck: torch.Tensor | None = None
        self.last_pooled: torch.Tensor | None = None

    def residue_features(
        self, tokens: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Build the per-residue encoder input: embedding + normalised position."""
        emb = self.embedding(tokens)                       # (B, L, embed_dim)

        lengths = mask.sum(dim=1).clamp(min=1)             # (B,)
        idx = torch.arange(tokens.shape[1], device=tokens.device)
        pos = idx.unsqueeze(0) / (lengths.unsqueeze(1) - 1).clamp(min=1)
        pos = pos.clamp(max=1.0).unsqueeze(-1)            # (B, L, 1) in [0, 1]

        parts = [emb, pos]
        if self.use_biophys:
            parts.append(self.biophys[tokens])             # (B, L, 3)
        return torch.cat(parts, dim=-1)

    def encoder_variable_names(self) -> list[str]:
        """Names for the encoder's input columns, in order, for PySR."""
        names = [f"e{i}" for i in range(self.embedding.embedding_dim)] + ["pos"]
        if self.use_biophys:
            names += list(BIOPHYS_NAMES)
        return names

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # mask is derivable from the tokens, so the model can also be called with
        # a single tensor -- which is what SymTorch's hook capture requires.
        if mask is None:
            mask = tokens != PAD_IDX

        feats = self.residue_features(tokens, mask)

        # The encoder is applied pointwise, so flatten to (B*L, F) and restore.
        # This is numerically identical and makes the encoder a plain 2D->2D
        # function, which is the shape symbolic regression expects.
        B, L, F = feats.shape
        z = self.residue_encoder(feats.reshape(B * L, F)).reshape(B, L, -1)
        z = z * mask.unsqueeze(-1)                         # zero out padding
        self.last_bottleneck = z

        pooled = z.sum(dim=1)                              # (B, bottleneck)
        self.last_pooled = pooled

        return self.readout(pooled)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
