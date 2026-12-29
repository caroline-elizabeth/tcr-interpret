"""Encoding and splits for the cluster-split CDR3-beta dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_IDX = 0
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}  # 0 reserved for pad
VOCAB_SIZE = len(AMINO_ACIDS) + 1

ROOT = Path(__file__).resolve().parent.parent
DATASET_CSV = ROOT / "data" / "dataset.csv"


def load_dataset() -> pd.DataFrame:
    if not DATASET_CSV.exists():
        raise SystemExit(
            f"{DATASET_CSV} not found. Run:\n"
            "  python scripts/download_data.py\n"
            "  python scripts/build_dataset.py"
        )
    return pd.read_csv(DATASET_CSV)


def encode(seqs: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to max_len. Returns (token indices, bool mask of real residues)."""
    tokens = torch.zeros(len(seqs), max_len, dtype=torch.long)
    mask = torch.zeros(len(seqs), max_len, dtype=torch.bool)
    for i, s in enumerate(seqs):
        for j, aa in enumerate(s[:max_len]):
            tokens[i, j] = AA_TO_IDX[aa]
            mask[i, j] = True
    return tokens, mask


def carve_validation(
    df: pd.DataFrame, val_fraction: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Split the train rows into train/val BY CLUSTER, with a per-class quota.

    Adds a 'fold' column: train / val / test. Test rows are untouched.
    """
    train = df[df.split == "train"]
    quota = {
        ep: int(round(n * val_fraction))
        for ep, n in train.antigen_epitope.value_counts().items()
    }
    got = dict.fromkeys(quota, 0)

    clusters = train.cluster.unique()
    rng.shuffle(clusters)

    fold = pd.Series("train", index=df.index)
    fold.loc[df.split == "test"] = "test"
    for cl in clusters:
        rows = train.index[train.cluster == cl]
        counts = train.loc[rows].antigen_epitope.value_counts()
        if all(got[ep] + n <= quota[ep] for ep, n in counts.items()):
            fold.loc[rows] = "val"
            for ep, n in counts.items():
                got[ep] += n
    return df.assign(fold=fold)
