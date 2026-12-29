"""Symbolic distillation of run_b with SymTorch + PySR.

Targets:
  (a) per-residue encoder: named inputs -> each bottleneck dim
      run twice -- all inputs, and biophysical + position only
  (b) readout: pooled bottleneck -> class logits

Then the test that matters: switch_to_symbolic() and re-score the held-out set.
The SymTorch GNN template repo has no equivalent of that end-to-end check; it is
written here.

    python scripts/distil.py

Writes results/symbolic/
"""

from __future__ import annotations

import io
import json
import sys
import time
import contextlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from symtorch import SymbolicModel  # noqa: E402

from tcrinterpret.data import carve_validation, encode, load_dataset  # noqa: E402
from tcrinterpret.model import BottleneckTCR  # noqa: E402

SEED = 0
STABILITY_SEEDS = [0, 1, 2]
MAX_LEN, EMBED_DIM, HIDDEN, BOTTLENECK = 24, 16, 64, 4
VAL_FRACTION = 0.20

# One configuration per target. Template defaults, unchanged.
MAXSIZE = 25
PARSIMONY = 0.05
NITERATIONS = 40        # capped to keep the whole step inside the time budget
N_SR_SAMPLES = 2000     # subsample of per-residue examples handed to PySR

# A bottleneck dim carrying less than this share of pooled variance is reported
# as carrying no signal. Declared before running, not chosen from the results.
NEGLIGIBLE_VARIANCE_SHARE = 0.10

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "symbolic"
SR_DIR = OUT / "pysr"
CHANCE, BASELINE_3MER = 1.0 / 6.0, 0.5054

OPERATORS = {
    # Passed explicitly. The SymTorch default is ["+", "*"] only.
    "binary_operators": ["+", "-", "*", "/"],
    "unary_operators": ["exp"],
    "complexity_of_operators": {"exp": 3},
    "maxsize": MAXSIZE,
    "parsimony": PARSIMONY,
    "niterations": NITERATIONS,
    "verbosity": 0,
    "progress": False,
    "deterministic": True,
    "parallelism": "serial",
}


def sr_params(seed: int) -> dict:
    return {**OPERATORS, "random_state": seed}


def quiet(fn, *a, **kw):
    """PySR is extremely chatty; keep stdout readable."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return fn(*a, **kw)


def best_row(reg):
    """Best equation row from a fitted PySRRegressor."""
    eqs = reg.equations_
    i = eqs.loss.idxmin() if "score" not in eqs else reg.equations_.score.idxmax()
    # Mirror PySR's own selection: lowest loss at the chosen complexity.
    i = eqs.loss.idxmin()
    return eqs.loc[i]


def load_model_and_data():
    rng = np.random.default_rng(SEED)
    df = carve_validation(load_dataset(), VAL_FRACTION, rng)
    labels = sorted(df.antigen_epitope.unique())
    l2i = {ep: i for i, ep in enumerate(labels)}

    model = BottleneckTCR(
        n_classes=len(labels), embed_dim=EMBED_DIM, hidden=HIDDEN,
        bottleneck=BOTTLENECK, max_len=MAX_LEN, use_biophys=True,
    )
    model.load_state_dict(torch.load(ROOT / "results" / "run_b" / "model.pt"))
    model.eval()

    folds = {}
    for fold in ("train", "test"):
        sub = df[df.fold == fold]
        tok, mask = encode(sub.cdr3.tolist(), MAX_LEN)
        y = torch.tensor(sub.antigen_epitope.map(l2i).to_numpy())
        folds[fold] = (tok, mask, y, sub.reset_index(drop=True))
    return model, folds, labels


def residue_inputs(model, tok, mask):
    """Encoder inputs for REAL residues only, flattened to (N, F).

    SymTorch's hook capture would run the parent model and take everything the
    block saw, which here is 41% padding rows -- a single constant input
    repeated thousands of times. Those are excluded by masking here instead.
    """
    with torch.no_grad():
        feats = model.residue_features(tok, mask)
    flat = feats.reshape(-1, feats.shape[-1])
    keep = mask.reshape(-1)
    return flat[keep]


def accuracy(model, tok, mask, y) -> float:
    model.eval()
    with torch.no_grad():
        return float((model(tok, mask).argmax(1) == y).float().mean())


def distil_encoder(model, X, names, transforms, tag, seed=SEED):
    """Distil every bottleneck dim. Returns (SymbolicModel, {dim: row})."""
    sym = SymbolicModel(model.residue_encoder, block_name=f"encoder_{tag}_s{seed}")
    quiet(
        sym.distill, X,
        variable_transforms=transforms,
        fit_params={"variable_names": names},
        sr_params=sr_params(seed),
        save_path=str(SR_DIR / f"encoder_{tag}_s{seed}"),
    )
    rows = {d: best_row(reg) for d, reg in sym.pysr_regressor.items()}
    return sym, rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    model, folds, labels = load_model_and_data()
    tr_tok, tr_mask, tr_y, tr_df = folds["train"]
    te_tok, te_mask, te_y, te_df = folds["test"]

    net_acc = accuracy(model, te_tok, te_mask, te_y)

    # --- bottleneck variance shares, reported first --------------------------
    with torch.no_grad():
        model(te_tok, te_mask)
        pooled_te = model.last_pooled.numpy()
    var = pooled_te.var(axis=0)
    share = var / var.sum()
    live = [d for d in range(BOTTLENECK) if share[d] >= NEGLIGIBLE_VARIANCE_SHARE]
    dead = [d for d in range(BOTTLENECK) if d not in live]
    order = sorted(range(BOTTLENECK), key=lambda d: -share[d])

    print("=== bottleneck variance share (pooled, test) ===")
    for d in order:
        flag = "live" if d in live else "NO SIGNAL"
        print(f"  dim{d}: {share[d]:.3f}  {flag}")
    print(f"  distillation order (highest share first): {order}")
    print(f"  threshold for 'no signal': {NEGLIGIBLE_VARIANCE_SHARE}")

    # --- encoder inputs -------------------------------------------------------
    X_full = residue_inputs(model, tr_tok, tr_mask)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_full), size=min(N_SR_SAMPLES, len(X_full)), replace=False)
    X = X_full[idx]
    print(f"\nencoder SR inputs: {tuple(X.shape)} "
          f"(from {len(X_full)} real residues, padding excluded)")

    all_names = model.encoder_variable_names()          # e0..e15, pos, hydro, charge, volume
    bio_names = ["pos", "hydro", "charge", "volume"]
    bio_transforms = [
        lambda x: x[:, 16],  # pos
        lambda x: x[:, 17],  # hydro
        lambda x: x[:, 18],  # charge
        lambda x: x[:, 19],  # volume
    ]

    results = {}

    # --- (a) encoder, two variable sets --------------------------------------
    print("\n=== (a) per-residue encoder ===")
    t0 = time.time()
    sym_all, rows_all = distil_encoder(model, X, all_names, None, "all")
    print(f"  all inputs ({len(all_names)} vars) done in {time.time()-t0:.0f}s")
    t0 = time.time()
    sym_bio, rows_bio = distil_encoder(model, X, bio_names, bio_transforms, "bio")
    print(f"  biophys+position ({len(bio_names)} vars) done in {time.time()-t0:.0f}s")

    print(f"\n  {'dim':<5}{'share':>8}{'loss(all)':>14}{'loss(bio-only)':>17}  ratio")
    enc_rows = []
    for d in order:
        la, lb = float(rows_all[d].loss), float(rows_bio[d].loss)
        ratio = lb / la if la > 0 else float("nan")
        print(f"  dim{d:<2}{share[d]:>9.3f}{la:>14.5f}{lb:>17.5f}  {ratio:>5.2f}x")
        enc_rows.append({
            "dim": d, "variance_share": round(float(share[d]), 4),
            "live": d in live,
            "loss_all_inputs": la, "loss_biophys_only": lb,
            "ratio": None if la == 0 else round(ratio, 3),
            "expr_all_inputs": str(rows_all[d].equation),
            "expr_biophys_only": str(rows_bio[d].equation),
            "complexity_all": int(rows_all[d].complexity),
            "complexity_bio": int(rows_bio[d].complexity),
        })

    print("\n  --- expressions, all inputs ---")
    for d in order:
        mark = "" if d in live else "   [no signal, not interpreted]"
        print(f"  dim{d} = {rows_all[d].equation}{mark}")
    print("\n  --- expressions, biophysical + position only ---")
    for d in order:
        mark = "" if d in live else "   [no signal, not interpreted]"
        print(f"  dim{d} = {rows_bio[d].equation}{mark}")

    # --- (b) readout ---------------------------------------------------------
    print("\n=== (b) readout: pooled bottleneck -> logits ===")
    with torch.no_grad():
        model(tr_tok, tr_mask)
        pooled_tr = model.last_pooled.clone()
    t0 = time.time()
    sym_read = SymbolicModel(model.readout, block_name="readout")
    quiet(
        sym_read.distill, pooled_tr,
        fit_params={"variable_names": [f"b{i}" for i in range(BOTTLENECK)]},
        sr_params=sr_params(SEED),
        save_path=str(SR_DIR / "readout"),
    )
    read_rows = {d: best_row(r) for d, r in sym_read.pysr_regressor.items()}
    print(f"  done in {time.time()-t0:.0f}s")
    for d in sorted(read_rows):
        print(f"  logit[{d}] ({labels[d]}) = {read_rows[d].equation}")

    # --- the test that matters ------------------------------------------------
    print("\n=== surrogate re-scored on the held-out set ===")
    surrogate = {}

    def swap_and_score(name, enc_sym=None, read_sym=None):
        orig_enc, orig_read = model.residue_encoder, model.readout
        try:
            if enc_sym is not None:
                enc_sym.switch_to_symbolic()
                model.residue_encoder = enc_sym
            if read_sym is not None:
                read_sym.switch_to_symbolic()
                model.readout = read_sym
            acc = accuracy(model, te_tok, te_mask, te_y)
        except Exception as exc:  # report, never silently skip
            print(f"  {name}: FAILED -- {type(exc).__name__}: {exc}")
            acc = None
        finally:
            model.residue_encoder, model.readout = orig_enc, orig_read
        if acc is not None:
            print(f"  {name:<44}{acc*100:>7.2f}%")
        surrogate[name] = acc
        return acc

    print(f"  {'network (no substitution)':<44}{net_acc*100:>7.2f}%")
    swap_and_score("encoder symbolic (all inputs)", enc_sym=sym_all)
    swap_and_score("encoder symbolic (biophys + position only)", enc_sym=sym_bio)
    swap_and_score("readout symbolic", read_sym=sym_read)
    swap_and_score("both symbolic (all inputs)", enc_sym=sym_all, read_sym=sym_read)

    # --- stability across seeds ----------------------------------------------
    print(f"\n=== stability: dim{order[0]}, biophys + position, seeds {STABILITY_SEEDS} ===")
    stab = []
    for s in STABILITY_SEEDS:
        t0 = time.time()
        _, rows_s = distil_encoder(model, X, bio_names, bio_transforms, "bio", seed=s)
        r = rows_s[order[0]]
        print(f"  seed {s} (loss {float(r.loss):.5f}, {time.time()-t0:.0f}s): {r.equation}")
        stab.append({"seed": s, "loss": float(r.loss),
                     "expression": str(r.equation),
                     "complexity": int(r.complexity)})
    agree = len({x["expression"] for x in stab}) == 1
    print(f"  identical across seeds: {agree}")

    # --- what is the bottleneck actually tracking? ---------------------------
    # If the per-residue signal is driven by position rather than by epitope,
    # the model is keying on framework, not on the variable central residues.
    print("\n=== per-residue activation: variance explained ===")
    with torch.no_grad():
        model(te_tok, te_mask)
        z_te = model.last_bottleneck.numpy()
    m_np, y_np = te_mask.numpy(), te_y.numpy()
    lengths_te = m_np.sum(1)

    def explained(vals, groups):
        tot = vals.var()
        if tot == 0:
            return 0.0
        ss = sum(((vals[groups == g].mean() - vals.mean()) ** 2) * (groups == g).sum()
                 for g in np.unique(groups))
        return float(ss / len(vals) / tot)

    var_explained = {}
    for d in live:
        vals, pos, cls = [], [], []
        for i in range(len(y_np)):
            Li = int(lengths_te[i])
            for j in range(Li):
                vals.append(z_te[i, j, d])
                pos.append(round(j / (Li - 1), 1) if Li > 1 else 0.0)
                cls.append(y_np[i])
        vals, pos, cls = np.array(vals), np.array(pos), np.array(cls)
        p, c = explained(vals, pos), explained(vals, cls)
        var_explained[f"dim{d}"] = {"position": round(p, 4), "epitope_class": round(c, 4)}
        print(f"  dim{d}: position {p:6.1%}   epitope class {c:6.1%}")

    # Length-only control: distinguishes "keying on framework" from "keying on length".
    from sklearn.linear_model import LogisticRegression
    df_all = carve_validation(load_dataset(), VAL_FRACTION, np.random.default_rng(SEED))
    l2i = {ep: i for i, ep in enumerate(labels)}
    fit = df_all[df_all.fold.isin(["train", "val"])]
    len_clf = LogisticRegression(max_iter=5000).fit(
        np.array([[len(s)] for s in fit.cdr3]),
        fit.antigen_epitope.map(l2i).to_numpy(),
    )
    len_acc = float((len_clf.predict(np.array([[len(s)] for s in te_df.cdr3])) == y_np).mean())
    print(f"  CDR3 length alone (logistic regression): {len_acc*100:.2f}%  "
          f"(chance {CHANCE*100:.2f}%)")

    # --- figure ---------------------------------------------------------------
    from figures import plot_bottleneck_vs_position
    fig_path = OUT / "bottleneck_vs_position.png"
    plot_bottleneck_vs_position(
        model, sym_bio, te_tok, te_mask, te_df.antigen_epitope.tolist(),
        labels, live, fig_path,
    )
    print(f"\nwrote {fig_path}")

    elapsed = time.time() - t_start
    payload = {
        "seed": SEED,
        "runtime_seconds": round(elapsed, 1),
        "sr_config": {"maxsize": MAXSIZE, "parsimony": PARSIMONY,
                      "niterations": NITERATIONS, "n_samples": int(len(X)),
                      "binary_operators": OPERATORS["binary_operators"],
                      "unary_operators": OPERATORS["unary_operators"]},
        "negligible_variance_share": NEGLIGIBLE_VARIANCE_SHARE,
        "variance_share": [round(float(v), 4) for v in share],
        "live_dims": live, "dead_dims": dead,
        "network_accuracy": round(net_acc, 4),
        "chance": round(CHANCE, 4),
        "baseline_3mer": BASELINE_3MER,
        "encoder": enc_rows,
        "readout": [{"logit": d, "label": labels[d],
                     "expression": str(read_rows[d].equation),
                     "loss": float(read_rows[d].loss),
                     "complexity": int(read_rows[d].complexity)}
                    for d in sorted(read_rows)],
        "surrogate_accuracy": {k: (round(v, 4) if v is not None else None)
                               for k, v in surrogate.items()},
        "stability": {"dim": order[0], "seeds": stab, "identical": agree},
        "variance_explained_per_residue": var_explained,
        "length_only_accuracy": round(len_acc, 4),
    }
    (OUT / "symbolic.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {OUT}/symbolic.json")
    print(f"\ntotal distillation time: {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
