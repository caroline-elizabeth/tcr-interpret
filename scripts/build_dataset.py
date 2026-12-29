"""Filter VDJdb down to a provenance-screened, cluster-split, balanced dataset.

Waterfall, in order:
  1. human / TRB / MHC-I / vdjdb_score >= 1
  2. provenance screen: drop any candidate epitope where a SINGLE reference
     contributes >90% of that epitope's unique CDR3-beta
  3. keep the top 6 surviving epitopes by unique CDR3-beta
  4. deduplicate to unique CDR3-beta per class; drop CDR3-betas that map to
     more than one retained epitope (ambiguous labels)
  5. single-linkage cluster CDR3-beta by Levenshtein distance <= 1
  6. cap each class at the size of the smallest retained class by sampling
     WHOLE CLUSTERS (fixed seed), never rows
  7. split train/test by CLUSTER, so near-duplicates cannot straddle the split

Writes data/dataset.csv and results/data_report.md. Run download_data.py first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SEED = 0
N_CLASSES = 6
N_CANDIDATES = 10          # how many epitopes to run the provenance screen over
MAX_STUDY_FRACTION = 0.90  # drop a class if one reference exceeds this share
EDIT_THRESHOLD = 1         # Levenshtein threshold for single-linkage clustering
TEST_FRACTION = 0.20
MIN_LEN, MAX_LEN = 8, 24
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

ROOT = Path(__file__).resolve().parent.parent
PARQUET = ROOT / "data" / "vdjdb.parquet"
OUT_CSV = ROOT / "data" / "dataset.csv"
OUT_REPORT = ROOT / "results" / "data_report.md"
OUT_JSON = ROOT / "results" / "data_report.json"


def load_filtered() -> pd.DataFrame:
    if not PARQUET.exists():
        raise SystemExit(
            f"{PARQUET} not found. Run: python scripts/download_data.py"
        )
    cols = [
        "gene", "cdr3", "species", "mhc_class", "antigen_epitope",
        "vdjdb_score", "reference_id", "antigen_species", "antigen_gene",
    ]
    df = pd.read_parquet(PARQUET, columns=cols)
    total = len(df)
    f = df[
        (df.species == "HomoSapiens")
        & (df.gene == "TRB")
        & (df.mhc_class == "MHCI")
        & (df.vdjdb_score >= 1)
    ].copy()
    print(f"[1] rows {total} -> {len(f)} after human/TRB/MHC-I/score>=1")
    return f


def provenance_screen(f: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Score the top-N candidate epitopes for single-study dominance."""
    top = (
        f.groupby("antigen_epitope").cdr3.nunique()
        .sort_values(ascending=False).head(N_CANDIDATES)
    )
    rows = []
    for ep in top.index:
        s = f[f.antigen_epitope == ep]
        n_uniq = s.cdr3.nunique()
        per_ref = s.groupby("reference_id").cdr3.nunique().sort_values(ascending=False)
        frac = per_ref.iloc[0] / n_uniq
        rows.append(
            dict(
                epitope=ep,
                unique_cdr3b=int(n_uniq),
                n_references=int(s.reference_id.nunique()),
                top_study_fraction=round(float(frac), 4),
                top_reference=str(per_ref.index[0]),
                antigen=f"{s.antigen_species.iloc[0]}/{s.antigen_gene.iloc[0]}",
                dropped=bool(frac > MAX_STUDY_FRACTION),
            )
        )
    prov = pd.DataFrame(rows)
    survivors = prov[~prov.dropped].epitope.tolist()[:N_CLASSES]

    print(f"[2] provenance screen over top {N_CANDIDATES} candidates:")
    for r in rows:
        tag = "DROP" if r["dropped"] else "keep"
        print(
            f"    {tag}  {r['epitope']:<12} n={r['unique_cdr3b']:>5} "
            f"refs={r['n_references']:>3} top_study={r['top_study_fraction']:.4f} "
            f"({r['antigen']})"
        )
    print(f"[3] keeping top {N_CLASSES} survivors: {survivors}")
    return survivors, prov


def dedupe(f: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    """Unique CDR3-beta per class, with ambiguous CDR3-betas removed."""
    pairs = (
        f[f.antigen_epitope.isin(keep)][["cdr3", "antigen_epitope"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    n_pairs = len(pairs)

    multi = pairs.groupby("cdr3").antigen_epitope.nunique()
    ambiguous = set(multi[multi > 1].index)
    clean = pairs[~pairs.cdr3.isin(ambiguous)].copy()
    print(
        f"[4] {n_pairs} unique (cdr3, epitope) pairs -> dropped "
        f"{len(ambiguous)} CDR3b mapping to >1 retained epitope -> {len(clean)}"
    )

    ok = clean.cdr3.map(
        lambda c: set(c) <= STANDARD_AA and MIN_LEN <= len(c) <= MAX_LEN
    )
    print(
        f"    dropped {int((~ok).sum())} sequences failing alphabet/length "
        f"({MIN_LEN}-{MAX_LEN} standard AA)"
    )
    return clean[ok].reset_index(drop=True)


def cluster(seqs: list[str]) -> np.ndarray:
    """Single-linkage connected components under Levenshtein <= EDIT_THRESHOLD."""
    dist = process.cdist(
        seqs, seqs, scorer=Levenshtein.distance,
        score_cutoff=EDIT_THRESHOLD, workers=-1,
    )
    adj = csr_matrix((dist <= EDIT_THRESHOLD).astype(np.int8))
    n, labels = connected_components(adj, directed=False)
    print(f"[5] {len(seqs)} sequences -> {n} clusters at Levenshtein <= {EDIT_THRESHOLD}")
    return labels


def cap_by_cluster(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Cap each class at the smallest class size, adding whole clusters only."""
    natural = df.antigen_epitope.value_counts()
    cap = int(natural.min())
    print(f"[6] capping every class at {cap} (size of smallest class) via whole clusters")

    keep_idx: list[int] = []
    for ep in natural.index:
        sub = df[df.antigen_epitope == ep]
        clusters = sub.cluster.unique()
        rng.shuffle(clusters)
        taken = 0
        for cl in clusters:
            rows = sub.index[sub.cluster == cl]
            if taken + len(rows) > cap:
                continue  # skip; never split a cluster
            keep_idx.extend(rows.tolist())
            taken += len(rows)
        print(f"    {ep:<12} {natural[ep]:>4} -> {taken:>4}")
    return df.loc[sorted(keep_idx)].reset_index(drop=True)


def split_by_cluster(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Assign whole clusters to train/test, respecting a per-class test quota."""
    quota = {
        ep: int(round(n * TEST_FRACTION))
        for ep, n in df.antigen_epitope.value_counts().items()
    }
    got = {ep: 0 for ep in quota}

    clusters = df.cluster.unique()
    rng.shuffle(clusters)

    split = pd.Series("train", index=df.index)
    for cl in clusters:
        rows = df.index[df.cluster == cl]
        counts = df.loc[rows].antigen_epitope.value_counts()
        # only send this cluster to test if no class would overshoot its quota
        if all(got[ep] + n <= quota[ep] for ep, n in counts.items()):
            split.loc[rows] = "test"
            for ep, n in counts.items():
                got[ep] += n
    df = df.assign(split=split)
    print(f"[7] cluster split: {int((split=='train').sum())} train / "
          f"{int((split=='test').sum())} test "
          f"({df[df.split=='test'].cluster.nunique()} test clusters)")
    return df


def write_report(prov: pd.DataFrame, natural: pd.Series, final: pd.DataFrame) -> None:
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    lines = ["# Data report", "", f"Seed `{SEED}`. Generated by `scripts/build_dataset.py`.", ""]
    lines += ["## Provenance screen", "",
              f"Candidates: top {N_CANDIDATES} epitopes by unique CDR3-beta. A class is dropped "
              f"when a single reference contributes more than {MAX_STUDY_FRACTION:.0%} of its "
              "unique CDR3-beta.", "",
              "| epitope | unique CDR3b | distinct refs | largest-study fraction | dominant reference | antigen | verdict |",
              "|---|---|---|---|---|---|---|"]
    for _, r in prov.iterrows():
        verdict = "**dropped**" if r.dropped else "kept"
        lines.append(
            f"| {r.epitope} | {r.unique_cdr3b} | {r.n_references} | "
            f"{r.top_study_fraction:.4f} | {r.top_reference} | {r.antigen} | {verdict} |"
        )

    lines += ["", "## Class distribution", "",
              "| epitope | natural (unique CDR3b) | after cluster-capping | train | test |",
              "|---|---|---|---|---|"]
    counts = final.antigen_epitope.value_counts()
    tr = final[final.split == "train"].antigen_epitope.value_counts()
    te = final[final.split == "test"].antigen_epitope.value_counts()
    for ep in natural.index:
        lines.append(
            f"| {ep} | {natural[ep]} | {counts.get(ep,0)} | "
            f"{tr.get(ep,0)} | {te.get(ep,0)} |"
        )
    lines.append(
        f"| **total** | **{int(natural.sum())}** | **{len(final)}** | "
        f"**{int((final.split=='train').sum())}** | **{int((final.split=='test').sum())}** |"
    )
    lines += ["", f"Clusters: single-linkage, Levenshtein <= {EDIT_THRESHOLD}. "
                  f"{final.cluster.nunique()} clusters in the final set; "
                  f"largest holds {int(final.cluster.value_counts().iloc[0])} sequences.", ""]

    OUT_REPORT.write_text("\n".join(lines))
    OUT_JSON.write_text(json.dumps({
        "seed": SEED,
        "provenance": prov.to_dict(orient="records"),
        "natural_counts": {k: int(v) for k, v in natural.items()},
        "final_counts": {k: int(v) for k, v in counts.items()},
        "n_train": int((final.split == "train").sum()),
        "n_test": int((final.split == "test").sum()),
        "n_clusters": int(final.cluster.nunique()),
        "edit_threshold": EDIT_THRESHOLD,
    }, indent=2))
    print(f"[ok] wrote {OUT_REPORT} and {OUT_JSON}")


def main() -> None:
    rng = np.random.default_rng(SEED)

    f = load_filtered()
    survivors, prov = provenance_screen(f)
    clean = dedupe(f, survivors)
    natural = clean.antigen_epitope.value_counts()

    clean["cluster"] = cluster(clean.cdr3.tolist())
    capped = cap_by_cluster(clean, rng)
    final = split_by_cluster(capped, rng)

    final[["cdr3", "antigen_epitope", "cluster", "split"]].to_csv(OUT_CSV, index=False)
    print(f"[ok] wrote {OUT_CSV} ({len(final)} sequences)")

    write_report(prov, natural, final)


if __name__ == "__main__":
    main()
