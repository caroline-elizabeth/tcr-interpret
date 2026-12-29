"""Train the bottleneck TCR model and the 3-mer logistic-regression baseline.

Single entry point. Fixed seed. One configuration -- hyperparameters are set
once below and are NOT tuned against the test set.

    python scripts/train.py

Writes results/metrics.json, results/training_curve.png,
results/confusion_matrix.png, and results/model.pt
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

# --- one configuration, fixed up front ---------------------------------------
SEED = 0
MAX_LEN = 24
EMBED_DIM = 16
HIDDEN = 64
BOTTLENECK = 2
LR = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 30          # early stop on validation accuracy
L1_BOTTLENECK = 1e-4   # small sparsity penalty on bottleneck activations
VAL_FRACTION = 0.20

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHANCE = 1.0 / 6.0


def evaluate(model, tokens, mask, y) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(tokens, mask)
        pred = logits.argmax(dim=1)
    return float((pred == y).float().mean()), pred.numpy()


def train_model(data, n_classes):
    torch.manual_seed(SEED)
    model = BottleneckTCR(
        n_classes=n_classes, embed_dim=EMBED_DIM, hidden=HIDDEN,
        bottleneck=BOTTLENECK, max_len=MAX_LEN,
    )
    print(f"model parameters: {model.n_params()}")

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
            # L1 on bottleneck activations, averaged over real residues only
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

        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:>3}  train_loss {train_loss:.4f}  "
                  f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc, best_epoch, since_improve = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since_improve += 1
            if since_improve >= PATIENCE:
                print(f"  early stop at epoch {epoch} "
                      f"(no val improvement for {PATIENCE} epochs)")
                break

    model.load_state_dict(best_state)
    print(f"  restored best epoch {best_epoch} (val_acc {best_acc:.4f})")
    return model, history, best_epoch


def baseline_3mer(df, label_to_idx):
    """Logistic regression on 3-mer counts. Same splits, same test set."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    # The baseline is fitted on train+val. The network only takes gradient steps
    # on train and uses val for early stopping, so this slightly favours the
    # baseline. Stated deliberately: it does not flatter the network.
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
    acc = float((pred == y_test).mean())
    print(f"baseline: {X_fit.shape[1]} distinct 3-mers, fitted on {X_fit.shape[0]} seqs")
    return acc, pred, y_test


def confusion(y_true, y_pred, n) -> np.ndarray:
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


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

    print("\n--- neural model ---")
    model, history, best_epoch = train_model(data, n_classes)

    te_tok, te_mask, te_y = data["test"]
    model_acc, model_pred = evaluate(model, te_tok, te_mask, te_y)

    # How much of the pooled variance each bottleneck dimension carries.
    model.eval()
    with torch.no_grad():
        model(te_tok, te_mask)
        pooled = model.last_pooled.numpy()
    var = pooled.var(axis=0)
    var_frac = (var / var.sum()).tolist() if var.sum() > 0 else [0.0] * BOTTLENECK

    print("\n--- baseline ---")
    base_acc, base_pred, base_y = baseline_3mer(df, label_to_idx)

    cm_model = confusion(te_y.numpy(), model_pred, n_classes)
    cm_base = confusion(base_y, base_pred, n_classes)

    n_test = len(te_y)
    per_class = n_test // n_classes
    resolution = 100.0 / per_class

    print("\n" + "=" * 58)
    print(f"{'model':<34}{'test accuracy':>14}")
    print("-" * 58)
    print(f"{'chance (6 classes)':<34}{CHANCE*100:>13.2f}%")
    print(f"{'logistic regression, 3-mer counts':<34}{base_acc*100:>13.2f}%")
    print(f"{'bottleneck neural model':<34}{model_acc*100:>13.2f}%")
    print("=" * 58)
    print(f"\n{n_test} test sequences, {per_class} per class -> resolution "
          f"~{resolution:.1f}pp.\nDifferences smaller than that are noise, not signal.")

    if model_acc <= base_acc:
        print("\nThe neural model does NOT beat the 3-mer baseline.")
    elif (model_acc - base_acc) * 100 < resolution:
        print(f"\nThe neural model is ahead of the baseline by "
              f"{(model_acc-base_acc)*100:.2f}pp, which is below the "
              f"~{resolution:.1f}pp resolution of this test set: not a "
              "meaningful difference.")
    else:
        print(f"\nThe neural model is ahead of the baseline by "
              f"{(model_acc-base_acc)*100:.2f}pp.")

    print("\nbottleneck variance share (pooled, test): " +
          ", ".join(f"dim{i}={v:.3f}" for i, v in enumerate(var_frac)))

    print("\nconfusion matrix, neural model (rows = true, cols = predicted)")
    print(f"{'':<12}" + "".join(f"{l[:9]:>10}" for l in labels))
    for i, l in enumerate(labels):
        print(f"{l:<12}" + "".join(f"{v:>10}" for v in cm_model[i]))

    metrics = {
        "seed": SEED,
        "n_params": model.n_params(),
        "best_epoch": best_epoch,
        "labels": labels,
        "n_test": n_test,
        "test_per_class": per_class,
        "resolution_pp": round(resolution, 2),
        "chance_accuracy": round(CHANCE, 4),
        "baseline_3mer_accuracy": round(base_acc, 4),
        "neural_model_accuracy": round(model_acc, 4),
        "bottleneck_variance_fraction": [round(v, 4) for v in var_frac],
        "confusion_matrix_neural": cm_model.tolist(),
        "confusion_matrix_baseline": cm_base.tolist(),
        "fold_sizes": {k: int(v) for k, v in df.fold.value_counts().items()},
        "config": {
            "embed_dim": EMBED_DIM, "hidden": HIDDEN, "bottleneck": BOTTLENECK,
            "lr": LR, "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "l1_bottleneck": L1_BOTTLENECK,
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save(model.state_dict(), RESULTS / "model.pt")

    from figures import plot_confusion, plot_training_curve
    plot_training_curve(history, RESULTS / "training_curve.png")
    plot_confusion(cm_model, labels, RESULTS / "confusion_matrix.png")

    print(f"\nwrote {RESULTS}/metrics.json, model.pt, "
          "training_curve.png, confusion_matrix.png")


if __name__ == "__main__":
    main()
