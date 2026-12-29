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

# --- biophysical scalars ------------------------------------------------------
# Published scales, not fitted and not invented:
#   hydrophobicity -- Kyte & Doolittle (1982) hydropathy index
#   volume         -- Zamyatnin (1972) residue volumes, cubic angstroms
#   charge         -- formal side-chain charge near pH 7 (His given a partial
#                     +0.1 to reflect partial protonation)
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
ZAMYATNIN_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
SIDE_CHAIN_CHARGE = {aa: 0.0 for aa in AMINO_ACIDS}
SIDE_CHAIN_CHARGE.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})

# Names in the order the encoder receives them, used as PySR variable names.
BIOPHYS_NAMES = ["hydro", "charge", "volume"]


def _standardise(table: dict[str, float]) -> dict[str, float]:
    """Z-score a scale across the 20 amino acids.

    Standardisation uses only the published table, never the dataset, so the
    numbers are fixed constants and a distilled expression means the same thing
    on any input.
    """
    vals = np.array([table[aa] for aa in AMINO_ACIDS], dtype=np.float64)
    mu, sd = vals.mean(), vals.std()
    return {aa: float((table[aa] - mu) / sd) for aa in AMINO_ACIDS}


def biophysical_table() -> np.ndarray:
    """(VOCAB_SIZE, 3) lookup: standardised hydro, charge, volume. Pad row = 0."""
    scales = [
        _standardise(KYTE_DOOLITTLE),
        _standardise(SIDE_CHAIN_CHARGE),
        _standardise(ZAMYATNIN_VOLUME),
    ]
    table = np.zeros((VOCAB_SIZE, len(scales)), dtype=np.float32)
    for aa, idx in AA_TO_IDX.items():
        for k, sc in enumerate(scales):
            table[idx, k] = sc[aa]
    return table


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
