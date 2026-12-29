"""Train the bottleneck TCR model and the 3-mer logistic-regression baseline.

Single entry point. Fixed seed. Trains TWO declared configurations:

  run_a  embedding + position, 2-dim bottleneck   -- the original design
  run_b  run_a + published biophysical scalars,
         4-dim bottleneck                         -- one documented revision

run_b exists for two stated reasons, decided before it was run and not chosen by
comparing outcomes: (1) a bottleneck distilled against anonymous learned
embedding components yields expressions with no interpretable variables, so
named biophysical scalars were added; (2) a 2-dim bottleneck feeding a linear
readout cannot give six classes distinct regions, which is why run_a never
predicted RAKFKQLL at all. Both runs are reported. This is not a sweep -- no
third configuration was tried and neither run is selected over the other.

    python scripts/train.py

Writes results/run_a/, results/run_b/ and results/metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tcrinterpret.data import carve_validation, encode, load_dataset  # noqa: E402
from tcrinterpret.model import BottleneckTCR  # noqa: E402

# --- fixed across both runs ---------------------------------------------------
SEED = 0
MAX_LEN = 24
EMBED_DIM = 16
HIDDEN = 64
LR = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 30          # early stop on validation accuracy
L1_BOTTLENECK = 1e-4   # small sparsity penalty on bottleneck activations
VAL_FRACTION = 0.20

# --- the two declared configurations -----------------------------------------
RUNS = {
    "run_a": {
        "label": "embedding + position, 2-dim bottleneck",
        "bottleneck": 2,
        "use_biophys": False,
    },
    "run_b": {
        "label": "+ biophysical scalars, 4-dim bottleneck",
        "bottleneck": 4,
        "use_biophys": True,
    },
}

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHANCE = 1.0 / 6.0


def evaluate(model, tokens, mask, y) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        pred = model(tokens, mask).argmax(dim=1)
    return float((pred == y).float().mean()), pred.numpy()


def train_one(cfg, data, n_classes):
    torch.manual_seed(SEED)
    model = BottleneckTCR(
        n_classes=n_classes, embed_dim=EMBED_DIM, hidden=HIDDEN,
        bottleneck=cfg["bottleneck"], max_len=MAX_LEN,
        use_biophys=cfg["use_biophys"],
    )
    print(f"  parameters: {model.n_params()}")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    tr_tok, tr_mask, tr_y = data["train"]
    va_tok, va_mask, va_y = data["val"]

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, best_epoch, since_improve = -1.0, None, 0, 0
    g = torch.Generator().manual_seed(SEED)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(tr_y), generator=g)
        epoch_loss, n_batches = 0.0, 0

        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            opt.zero_grad()
            logits = model(tr_tok[idx], tr_mask[idx])
            loss = loss_fn(logits, tr_y[idx])
            l1 = model.last_bottleneck.abs().sum() / tr_mask[idx].sum().clamp(min=1)
            (loss + L1_BOTTLENECK * l1).backward()
            opt.step()
            epoch_loss += float(loss)
            n_batches += 1

        train_loss = epoch_loss / n_batches
        model.eval()
        with torch.no_grad():
            val_logits = model(va_tok, va_mask)
            val_loss = float(loss_fn(val_logits, va_y))
            val_acc = float((val_logits.argmax(1) == va_y).float().mean())

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if epoch % 20 == 0 or epoch == 1:
            print(f"    epoch {epoch:>3}  train_loss {train_loss:.4f}  "
                  f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc, best_epoch, since_improve = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since_improve += 1
            if since_improve >= PATIENCE:
                print(f"    early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    print(f"    best epoch {best_epoch} (val_acc {best_acc:.4f})")
    return model, history, best_epoch


def baseline_3mer(df, label_to_idx):
    """Logistic regression on 3-mer counts. Untouched between runs."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    # Fitted on train+val. The networks take gradient steps on train only and
    # use val for early stopping, so this slightly favours the baseline.
    fit_df = df[df.fold.isin(["train", "val"])]
    test_df = df[df.fold == "test"]

    vec = CountVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False)
    X_fit = vec.fit_transform(fit_df.cdr3)
    X_test = vec.transform(test_df.cdr3)
    y_fit = fit_df.antigen_epitope.map(label_to_idx).to_numpy()
    y_test = test_df.antigen_epitope.map(label_to_idx).to_numpy()

    clf = LogisticRegression(max_iter=5000, random_state=SEED)
    clf.fit(X_fit, y_fit)
    pred = clf.predict(X_test)
    print(f"  {X_fit.shape[1]} distinct 3-mers, fitted on {X_fit.shape[0]} seqs")
    return float((pred == y_test).mean()), pred, y_test


def confusion(y_true, y_pred, n) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def print_confusion(cm, labels) -> None:
    print(f"    {'':<12}" + "".join(f"{l[:9]:>10}" for l in labels))
    for i, l in enumerate(labels):
        print(f"    {l:<12}" + "".join(f"{v:>10}" for v in cm[i]))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = load_dataset()
    df = carve_validation(df, VAL_FRACTION, rng)

    labels = sorted(df.antigen_epitope.unique())
    label_to_idx = {ep: i for i, ep in enumerate(labels)}
    n_classes = len(labels)

    print("fold sizes:", df.fold.value_counts().to_dict())
    print("classes:", labels)

    data = {}
    for fold in ("train", "val", "test"):
        sub = df[df.fold == fold]
        tok, mask = encode(sub.cdr3.tolist(), MAX_LEN)
        y = torch.tensor(sub.antigen_epitope.map(label_to_idx).to_numpy())
        data[fold] = (tok, mask, y)

    te_tok, te_mask, te_y = data["test"]
    n_test = len(te_y)
    per_class = n_test // n_classes
    resolution = 100.0 / per_class

    print("\n--- baseline: logistic regression on 3-mer counts ---")
    base_acc, base_pred, base_y = baseline_3mer(df, label_to_idx)
    cm_base = confusion(base_y, base_pred, n_classes)

    from figures import plot_confusion, plot_training_curve

    runs_out = {}
    for name, cfg in RUNS.items():
        print(f"\n--- {name}: {cfg['label']} ---")
        model, history, best_epoch = train_one(cfg, data, n_classes)
        acc, pred = evaluate(model, te_tok, te_mask, te_y)

        model.eval()
        with torch.no_grad():
            model(te_tok, te_mask)
            pooled = model.last_pooled.numpy()
        var = pooled.var(axis=0)
        var_frac = (var / var.sum()).tolist() if var.sum() > 0 else [0.0] * len(var)

        cm = confusion(te_y.numpy(), pred, n_classes)
        never = [labels[j] for j in range(n_classes) if cm[:, j].sum() == 0]

        print(f"    test accuracy {acc*100:.2f}%")
        print("    bottleneck variance share: " +
              ", ".join(f"dim{i}={v:.3f}" for i, v in enumerate(var_frac)))
        print(f"    classes never predicted: {never if never else 'none'}")
        print_confusion(cm, labels)

        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        plot_training_curve(history, out / "training_curve.png")
        plot_confusion(cm, labels, out / "confusion_matrix.png",
                       title=f"Confusion matrix -- {name}")
        (out / "history.json").write_text(json.dumps(history, indent=2))

        runs_out[name] = {
            "label": cfg["label"],
            "bottleneck": cfg["bottleneck"],
            "use_biophys": cfg["use_biophys"],
            "n_params": model.n_params(),
            "best_epoch": best_epoch,
            "test_accuracy": round(acc, 4),
            "bottleneck_variance_fraction": [round(v, 4) for v in var_frac],
            "classes_never_predicted": never,
            "confusion_matrix": cm.tolist(),
        }

    print("\n" + "=" * 64)
    print(f"{'model':<44}{'test accuracy':>18}")
    print("-" * 64)
    print(f"{'chance (6 classes)':<44}{CHANCE*100:>17.2f}%")
    print(f"{'logistic regression, 3-mer counts':<44}{base_acc*100:>17.2f}%")
    for name, r in runs_out.items():
        print(f"{name + ': ' + r['label']:<44}{r['test_accuracy']*100:>17.2f}%")
    print("=" * 64)
    print(f"\n{n_test} test sequences, {per_class} per class -> resolution "
          f"~{resolution:.1f}pp.\nDifferences smaller than that are noise, not signal.")

    best_run = max(runs_out.values(), key=lambda r: r["test_accuracy"])
    if best_run["test_accuracy"] <= base_acc:
        print("\nNeither neural configuration beats the 3-mer baseline.")
    else:
        print(f"\nBest neural configuration is ahead of the baseline by "
              f"{(best_run['test_accuracy']-base_acc)*100:.2f}pp.")

    metrics = {
        "seed": SEED,
        "labels": labels,
        "n_test": n_test,
        "test_per_class": per_class,
        "resolution_pp": round(resolution, 2),
        "chance_accuracy": round(CHANCE, 4),
        "baseline_3mer_accuracy": round(base_acc, 4),
        "confusion_matrix_baseline": cm_base.tolist(),
        "runs": runs_out,
        "fold_sizes": {k: int(v) for k, v in df.fold.value_counts().items()},
        "shared_config": {
            "embed_dim": EMBED_DIM, "hidden": HIDDEN, "lr": LR,
            "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "l1_bottleneck": L1_BOTTLENECK,
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nwrote {RESULTS}/metrics.json and per-run artefacts in run_a/, run_b/")


if __name__ == "__main__":
    main()
