"""
Extended Adversarial Robustness Experiment — Multi-Attack, Multi-Model.

Extends the core experiment with FGSM, MI-FGSM attacks, Random Forest,
Gradient Boosting classifiers, bootstrap CIs, feature importance,
ablation study, and adversarial transferability analysis.

Author: Vishwanathan R
Methodology: Aung & Yamana (WI-IAT 2021, JIP 2024)
"""

import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from feature_extraction import extract_url_features, get_feature_names
from feature_mutability import (
    get_permitted_indices, get_mutable_indices, get_permitted_features,
    get_dependent_features, FEATURE_MUTABILITY,
)
from run_experiment import PhishingMLP, generate_realistic_dataset

np.random.seed(42)
torch.manual_seed(42)

RESULTS_DIR = "results/extended"
os.makedirs(RESULTS_DIR, exist_ok=True)

COLORS = {
    "unconstrained": "#e74c3c",
    "constrained": "#2ecc71",
    "blue": "#3498db",
    "orange": "#f39c12",
    "purple": "#9b59b6",
}


# ---------------------------------------------------------------------------
# Torch wrapper for sklearn models
# ---------------------------------------------------------------------------
class TorchWrapper:
    def __init__(self, sklearn_model):
        self.model = sklearn_model

    def predict(self, X):
        if isinstance(X, torch.Tensor):
            X = X.detach().numpy()
        return self.model.predict(X)

    def predict_proba(self, X):
        if isinstance(X, torch.Tensor):
            X = X.detach().numpy()
        return self.model.predict_proba(X)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_mlp(model, X_train, y_train, X_val, y_val, epochs=200, batch_size=256, lr=0.001):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_t))
        for start in range(0, len(X_train_t), batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = X_train_t[batch_idx]
            yb = y_train_t[batch_idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= 25:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------
def _get_mask(feature_names, constrained):
    if constrained:
        mutable_idx = get_mutable_indices(feature_names)
    else:
        mutable_idx = list(range(len(feature_names)))
    mask = torch.zeros(len(feature_names))
    mask[mutable_idx] = 1.0
    return mask


def fgsm_attack(model, X_test, y_test, feature_names, constrained, epsilon):
    model.eval()
    X_t = torch.FloatTensor(X_test.copy()).requires_grad_(True)
    y_t = torch.FloatTensor(y_test).unsqueeze(1)
    mask = _get_mask(feature_names, constrained)

    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(model(X_t), y_t)
    loss.backward()

    with torch.no_grad():
        grad = X_t.grad * mask
        X_adv = X_t + epsilon * grad.sign()
    return X_adv.detach().numpy()


def pgd_attack(model, X_test, y_test, feature_names, constrained, epsilon,
               n_steps=200, step_size=0.05):
    model.eval()
    X_adv = torch.FloatTensor(X_test.copy())
    y_t = torch.FloatTensor(y_test).unsqueeze(1)
    X_orig = torch.FloatTensor(X_test.copy())
    mask = _get_mask(feature_names, constrained)

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best_adv = X_adv.clone()
    best_loss = torch.full((len(X_test),), -float("inf"))

    for _ in range(n_steps):
        X_adv = X_adv.detach().requires_grad_(True)
        logits = model(X_adv)
        losses = criterion(logits, y_t).squeeze()
        losses.mean().backward()

        with torch.no_grad():
            grad = X_adv.grad * mask
            X_adv = X_adv + step_size * grad.sign()
            delta = torch.clamp(X_adv - X_orig, -epsilon, epsilon)
            X_adv = X_orig + delta

            current_losses = criterion(model(X_adv), y_t).squeeze()
            improved = current_losses > best_loss
            best_loss[improved] = current_losses[improved]
            best_adv[improved] = X_adv[improved]

    return best_adv.detach().numpy()


def mi_fgsm_attack(model, X_test, y_test, feature_names, constrained, epsilon,
                   n_steps=50, decay=1.0):
    model.eval()
    X_adv = torch.FloatTensor(X_test.copy())
    y_t = torch.FloatTensor(y_test).unsqueeze(1)
    X_orig = torch.FloatTensor(X_test.copy())
    mask = _get_mask(feature_names, constrained)
    step_size = epsilon / n_steps

    criterion = nn.BCEWithLogitsLoss()
    momentum = torch.zeros_like(X_adv)

    for _ in range(n_steps):
        X_adv = X_adv.detach().requires_grad_(True)
        loss = criterion(model(X_adv), y_t)
        loss.backward()

        with torch.no_grad():
            grad = X_adv.grad * mask
            grad_norm = grad / (grad.abs().mean(dim=1, keepdim=True) + 1e-8)
            momentum = decay * momentum + grad_norm
            X_adv = X_adv + step_size * momentum.sign()
            delta = torch.clamp(X_adv - X_orig, -epsilon, epsilon)
            X_adv = X_orig + delta

    return X_adv.detach().numpy()


def _numerical_gradient(sklearn_model, X, y, delta=0.01):
    n_samples, n_features = X.shape
    grads = np.zeros_like(X)
    base_probs = sklearn_model.predict_proba(X)[:, 1]

    for j in range(n_features):
        X_plus = X.copy()
        X_plus[:, j] += delta
        probs_plus = sklearn_model.predict_proba(X_plus)[:, 1]
        grads[:, j] = (probs_plus - base_probs) / delta

    return grads


def fgsm_attack_sklearn(sklearn_model, X_test, y_test, feature_names, constrained, epsilon):
    mask_idx = get_mutable_indices(feature_names) if constrained else list(range(len(feature_names)))
    grads = _numerical_gradient(sklearn_model, X_test, y_test)
    mask = np.zeros(len(feature_names))
    mask[mask_idx] = 1.0
    perturbation = epsilon * np.sign(grads) * mask
    return X_test + perturbation


def pgd_attack_sklearn(sklearn_model, X_test, y_test, feature_names, constrained,
                       epsilon, n_steps=50, step_size=0.05):
    mask_idx = get_mutable_indices(feature_names) if constrained else list(range(len(feature_names)))
    mask = np.zeros(len(feature_names))
    mask[mask_idx] = 1.0
    X_adv = X_test.copy()
    X_orig = X_test.copy()

    for _ in range(n_steps):
        grads = _numerical_gradient(sklearn_model, X_adv, y_test)
        X_adv = X_adv + step_size * np.sign(grads) * mask
        delta = np.clip(X_adv - X_orig, -epsilon, epsilon)
        X_adv = X_orig + delta

    return X_adv


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------
def _evaluate(y_true, y_pred, y_prob=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
    }
    if y_prob is not None:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    return metrics


def _mlp_predict(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X)).squeeze()
        probs = torch.sigmoid(logits).numpy()
        preds = (probs > 0.5).astype(float)
    return preds, probs


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_multi_attack(attack_results, path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    attacks = ["FGSM", "PGD", "MI-FGSM"]
    epsilons = sorted(set(k[1] for k in attack_results.keys()))

    for idx, metric in enumerate(["accuracy", "f1"]):
        ax = axes[idx]
        x = np.arange(len(attacks))
        width = 0.12
        offsets = np.arange(len(epsilons) * 2) - (len(epsilons) * 2 - 1) / 2

        for i, eps in enumerate(epsilons):
            vals_u = [attack_results.get((atk, eps, "unconstrained"), {}).get(metric, 0) for atk in attacks]
            vals_c = [attack_results.get((atk, eps, "constrained"), {}).get(metric, 0) for atk in attacks]
            ax.bar(x + offsets[i * 2] * width, vals_u, width, color=COLORS["unconstrained"],
                   alpha=0.4 + 0.2 * i, label=f"Unc ε={eps}" if idx == 0 else "")
            ax.bar(x + offsets[i * 2 + 1] * width, vals_c, width, color=COLORS["constrained"],
                   alpha=0.4 + 0.2 * i, label=f"Con ε={eps}" if idx == 0 else "")

        ax.set_xlabel("Attack Method", fontsize=12)
        ax.set_ylabel(metric.title(), fontsize=12)
        ax.set_title(f"{metric.title()} by Attack & Budget", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(attacks)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    axes[0].legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confidence_intervals(ci_data, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = list(ci_data.keys())
    means = [ci_data[k]["mean"] for k in labels]
    ci_low = [ci_data[k]["ci_low"] for k in labels]
    ci_high = [ci_data[k]["ci_high"] for k in labels]
    errors = [[m - lo for m, lo in zip(means, ci_low)],
              [hi - m for m, hi in zip(means, ci_high)]]
    colors = [COLORS["constrained"] if "con" in k.lower() else COLORS["unconstrained"] for k in labels]

    ax.barh(range(len(labels)), means, xerr=errors, color=colors,
            edgecolor="white", linewidth=1.5, capsize=5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Value", fontsize=12)
    ax.set_title("Bootstrap 95% Confidence Intervals (PGD ε=1.0)", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_feature_importance(importance_scores, feature_names, path):
    sorted_idx = np.argsort(importance_scores)[-15:]
    top_features = [feature_names[i] for i in sorted_idx]
    top_scores = importance_scores[sorted_idx]

    color_map = {"permitted": COLORS["constrained"], "excluded": COLORS["unconstrained"],
                 "dependent": COLORS["blue"]}
    bar_colors = [color_map.get(FEATURE_MUTABILITY.get(f, ""), "#999") for f in top_features]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(top_features)), top_scores, color=bar_colors, edgecolor="white")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=10)
    ax.set_xlabel("F1 Drop (Permutation Importance)", fontsize=12)
    ax.set_title("Top 15 Feature Importance by Mutability", fontsize=13, fontweight="bold")

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS["constrained"], label="Permitted"),
        Patch(facecolor=COLORS["unconstrained"], label="Excluded"),
        Patch(facecolor=COLORS["blue"], label="Dependent"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_ablation(ablation_results, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = list(ablation_results.keys())
    f1_scores = [ablation_results[k]["f1"] for k in labels]
    colors = [COLORS["blue"], COLORS["constrained"], COLORS["orange"], COLORS["purple"]]

    bars = ax.bar(labels, f1_scores, color=colors[:len(labels)], edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("Feature Subset Ablation Study", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_model_comparison(model_metrics, path):
    fig, ax = plt.subplots(figsize=(10, 6))
    model_names = list(model_metrics.keys())
    metrics_list = ["accuracy", "f1", "precision", "recall", "auc"]
    x = np.arange(len(metrics_list))
    width = 0.25
    colors = [COLORS["blue"], COLORS["constrained"], COLORS["orange"]]

    for i, model_name in enumerate(model_names):
        vals = [model_metrics[model_name].get(m, 0) for m in metrics_list]
        ax.bar(x + i * width, vals, width, label=model_name, color=colors[i % len(colors)],
               edgecolor="white", linewidth=1.5)

    ax.set_xlabel("Metric", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison (Clean Performance)", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.title() for m in metrics_list])
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_transferability(transfer_results, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    sources = sorted(set(k[0] for k in transfer_results.keys()))
    targets = sorted(set(k[1] for k in transfer_results.keys()))

    matrix = np.zeros((len(sources), len(targets)))
    for i, src in enumerate(sources):
        for j, tgt in enumerate(targets):
            matrix[i, j] = transfer_results.get((src, tgt), 0)

    im = ax.imshow(matrix, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(targets, fontsize=11)
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels(sources, fontsize=11)
    ax.set_xlabel("Target Model", fontsize=12)
    ax.set_ylabel("Source Model (adversarial examples from)", fontsize=12)
    ax.set_title("Adversarial Transferability (Evasion Rate)", fontsize=13, fontweight="bold")

    for i in range(len(sources)):
        for j in range(len(targets)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color="white" if matrix[i, j] > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Evasion Rate")
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    print("=" * 70)
    print("EXTENDED ADVERSARIAL ROBUSTNESS EXPERIMENT")
    print("Author: Vishwanathan R")
    print("Methodology: Aung & Yamana (WI-IAT 2021, JIP 2024)")
    print("=" * 70)

    # --- Dataset ---
    print("\n[1/10] Generating dataset...")
    t0 = time.time()
    urls, labels = generate_realistic_dataset(10000)
    feature_names = get_feature_names()
    records = [extract_url_features(u) for u in urls]
    df = pd.DataFrame(records)[feature_names]
    X = df.values.astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    print(f"  Done in {time.time() - t0:.1f}s — {X.shape}")

    # --- Split & scale ---
    print("\n[2/10] Splitting and scaling...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    print(f"  Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    # --- Train models ---
    print("\n[3/10] Training models...")
    t0 = time.time()
    mlp = PhishingMLP(X_train.shape[1])
    mlp = train_mlp(mlp, X_train, y_train, X_val, y_val)
    print(f"  MLP trained in {time.time() - t0:.1f}s")

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(f"  Random Forest trained in {time.time() - t0:.1f}s")

    t0 = time.time()
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)
    print(f"  Gradient Boosting trained in {time.time() - t0:.1f}s")

    # --- Clean evaluation ---
    print("\n[4/10] Evaluating clean performance...")
    model_metrics = {}
    mlp_preds, mlp_probs = _mlp_predict(mlp, X_test)
    model_metrics["MLP"] = _evaluate(y_test, mlp_preds, mlp_probs)

    rf_preds = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    model_metrics["Random Forest"] = _evaluate(y_test, rf_preds, rf_probs)

    gb_preds = gb.predict(X_test)
    gb_probs = gb.predict_proba(X_test)[:, 1]
    model_metrics["Gradient Boosting"] = _evaluate(y_test, gb_preds, gb_probs)

    for name, m in model_metrics.items():
        print(f"  {name}: Acc={m['accuracy']:.4f}, F1={m['f1']:.4f}, AUC={m['auc']:.4f}")

    # --- Multi-attack comparison (MLP) ---
    print("\n[5/10] Multi-attack comparison on MLP...")
    attack_results = {}
    epsilons = [0.5, 1.0, 2.0]
    attack_fns = {
        "FGSM": fgsm_attack,
        "PGD": pgd_attack,
        "MI-FGSM": mi_fgsm_attack,
    }

    for atk_name, atk_fn in attack_fns.items():
        for eps in epsilons:
            for mode, constrained in [("constrained", True), ("unconstrained", False)]:
                t0 = time.time()
                X_adv = atk_fn(mlp, X_test, y_test, feature_names, constrained, eps)
                preds_adv, _ = _mlp_predict(mlp, X_adv)
                metrics = _evaluate(y_test, preds_adv)
                attack_results[(atk_name, eps, mode)] = metrics
                print(f"  {atk_name} ε={eps} {mode}: Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f} ({time.time() - t0:.1f}s)")

    # --- Bootstrap CIs ---
    print("\n[6/10] Bootstrap confidence intervals (PGD ε=1.0)...")
    t0 = time.time()
    n_bootstrap = 1000
    ci_data = {}

    X_adv_unc = pgd_attack(mlp, X_test, y_test, feature_names, False, 1.0)
    X_adv_con = pgd_attack(mlp, X_test, y_test, feature_names, True, 1.0)
    preds_unc, _ = _mlp_predict(mlp, X_adv_unc)
    preds_con, _ = _mlp_predict(mlp, X_adv_con)

    for label, preds_adv in [("Unconstrained Acc", preds_unc), ("Constrained Acc", preds_con)]:
        boot_vals = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(len(y_test), len(y_test), replace=True)
            boot_vals.append(accuracy_score(y_test[idx], preds_adv[idx]))
        ci_data[label] = {
            "mean": float(np.mean(boot_vals)),
            "ci_low": float(np.percentile(boot_vals, 2.5)),
            "ci_high": float(np.percentile(boot_vals, 97.5)),
        }

    for label, preds_adv in [("Unconstrained F1", preds_unc), ("Constrained F1", preds_con)]:
        boot_vals = []
        for _ in range(n_bootstrap):
            idx = np.random.choice(len(y_test), len(y_test), replace=True)
            boot_vals.append(f1_score(y_test[idx], preds_adv[idx], zero_division=0))
        ci_data[label] = {
            "mean": float(np.mean(boot_vals)),
            "ci_low": float(np.percentile(boot_vals, 2.5)),
            "ci_high": float(np.percentile(boot_vals, 97.5)),
        }
    print(f"  Done in {time.time() - t0:.1f}s")
    for k, v in ci_data.items():
        print(f"  {k}: {v['mean']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]")

    # --- Feature importance ---
    print("\n[7/10] Permutation feature importance...")
    t0 = time.time()
    base_preds, _ = _mlp_predict(mlp, X_test)
    base_f1 = f1_score(y_test, base_preds)
    importance_scores = np.zeros(len(feature_names))

    for j in range(len(feature_names)):
        drops = []
        for _ in range(10):
            X_perm = X_test.copy()
            X_perm[:, j] = np.random.permutation(X_perm[:, j])
            perm_preds, _ = _mlp_predict(mlp, X_perm)
            drops.append(base_f1 - f1_score(y_test, perm_preds))
        importance_scores[j] = np.mean(drops)
    print(f"  Done in {time.time() - t0:.1f}s")

    # --- Ablation study ---
    print("\n[8/10] Feature subset ablation...")
    t0 = time.time()
    permitted_idx = get_permitted_indices(feature_names)
    dependent_idx = [i for i, f in enumerate(feature_names) if FEATURE_MUTABILITY.get(f) == "dependent"]
    all_minus_permitted = [i for i in range(len(feature_names)) if i not in permitted_idx]

    ablation_results = {}
    subsets = {
        "All Features": list(range(len(feature_names))),
        "Permitted Only": permitted_idx,
        "Dependent Only": dependent_idx,
        "All - Permitted": all_minus_permitted,
    }

    for subset_name, idx_list in subsets.items():
        if not idx_list:
            ablation_results[subset_name] = {"f1": 0, "accuracy": 0}
            continue
        X_tr_sub = X_train[:, idx_list]
        X_val_sub = X_val[:, idx_list]
        X_te_sub = X_test[:, idx_list]

        sub_model = PhishingMLP(len(idx_list))
        sub_model = train_mlp(sub_model, X_tr_sub, y_train, X_val_sub, y_val)
        sub_preds, sub_probs = _mlp_predict(sub_model, X_te_sub)
        ablation_results[subset_name] = _evaluate(y_test, sub_preds, sub_probs)
        print(f"  {subset_name}: F1={ablation_results[subset_name]['f1']:.4f}")
    print(f"  Done in {time.time() - t0:.1f}s")

    # --- Transferability ---
    print("\n[9/10] Adversarial transferability...")
    t0 = time.time()
    transfer_results = {}

    X_adv_mlp = pgd_attack(mlp, X_test, y_test, feature_names, True, 1.0)

    phish_mask = y_test == 1
    mlp_adv_preds, _ = _mlp_predict(mlp, X_adv_mlp)
    mlp_evasion = 1.0 - accuracy_score(y_test[phish_mask], mlp_adv_preds[phish_mask]) if phish_mask.sum() > 0 else 0
    transfer_results[("MLP", "MLP")] = float(mlp_evasion)

    rf_adv_preds = rf.predict(X_adv_mlp)
    rf_evasion = 1.0 - accuracy_score(y_test[phish_mask], rf_adv_preds[phish_mask]) if phish_mask.sum() > 0 else 0
    transfer_results[("MLP", "RF")] = float(rf_evasion)

    gb_adv_preds = gb.predict(X_adv_mlp)
    gb_evasion = 1.0 - accuracy_score(y_test[phish_mask], gb_adv_preds[phish_mask]) if phish_mask.sum() > 0 else 0
    transfer_results[("MLP", "GB")] = float(gb_evasion)

    X_adv_rf = pgd_attack_sklearn(rf, X_test, y_test, feature_names, True, 1.0)
    rf_self_preds = rf.predict(X_adv_rf)
    transfer_results[("RF", "RF")] = float(1.0 - accuracy_score(y_test[phish_mask], rf_self_preds[phish_mask])) if phish_mask.sum() > 0 else 0
    rf_to_mlp_preds, _ = _mlp_predict(mlp, X_adv_rf)
    transfer_results[("RF", "MLP")] = float(1.0 - accuracy_score(y_test[phish_mask], rf_to_mlp_preds[phish_mask])) if phish_mask.sum() > 0 else 0
    rf_to_gb_preds = gb.predict(X_adv_rf)
    transfer_results[("RF", "GB")] = float(1.0 - accuracy_score(y_test[phish_mask], rf_to_gb_preds[phish_mask])) if phish_mask.sum() > 0 else 0

    X_adv_gb = pgd_attack_sklearn(gb, X_test, y_test, feature_names, True, 1.0)
    gb_self_preds = gb.predict(X_adv_gb)
    transfer_results[("GB", "GB")] = float(1.0 - accuracy_score(y_test[phish_mask], gb_self_preds[phish_mask])) if phish_mask.sum() > 0 else 0
    gb_to_mlp_preds, _ = _mlp_predict(mlp, X_adv_gb)
    transfer_results[("GB", "MLP")] = float(1.0 - accuracy_score(y_test[phish_mask], gb_to_mlp_preds[phish_mask])) if phish_mask.sum() > 0 else 0
    gb_to_rf_preds = rf.predict(X_adv_gb)
    transfer_results[("GB", "RF")] = float(1.0 - accuracy_score(y_test[phish_mask], gb_to_rf_preds[phish_mask])) if phish_mask.sum() > 0 else 0

    print(f"  MLP→MLP: {transfer_results[('MLP', 'MLP')]:.4f}")
    print(f"  MLP→RF:  {transfer_results[('MLP', 'RF')]:.4f}")
    print(f"  MLP→GB:  {transfer_results[('MLP', 'GB')]:.4f}")
    print(f"  Done in {time.time() - t0:.1f}s")

    # --- Adversarial training ---
    print("\n[10/10] Adversarial training...")
    t0 = time.time()
    from run_experiment import adversarial_train
    adv_mlp = PhishingMLP(X_train.shape[1])
    adv_mlp = adversarial_train(adv_mlp, X_train, y_train, X_val, y_val, feature_names, epsilon=1.0)

    adv_train_results = {}
    adv_preds_clean, adv_probs_clean = _mlp_predict(adv_mlp, X_test)
    adv_train_results["clean"] = _evaluate(y_test, adv_preds_clean, adv_probs_clean)

    for eps in [1.0, 2.0]:
        X_adv_at = pgd_attack(adv_mlp, X_test, y_test, feature_names, True, eps)
        at_preds, _ = _mlp_predict(adv_mlp, X_adv_at)
        adv_train_results[f"robust_eps{eps}"] = _evaluate(y_test, at_preds)
        print(f"  Adv-trained PGD ε={eps}: Acc={adv_train_results[f'robust_eps{eps}']['accuracy']:.4f}")
    print(f"  Done in {time.time() - t0:.1f}s")

    # --- Save results ---
    print("\nSaving results and plots...")
    all_results = {
        "model_metrics": model_metrics,
        "attack_results": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in attack_results.items()},
        "confidence_intervals": ci_data,
        "feature_importance": {feature_names[i]: float(importance_scores[i]) for i in range(len(feature_names))},
        "ablation": {k: v for k, v in ablation_results.items()},
        "transferability": {f"{k[0]}_to_{k[1]}": v for k, v in transfer_results.items()},
        "adversarial_training": adv_train_results,
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"  Saved: {RESULTS_DIR}/metrics.json")

    plot_multi_attack(attack_results, os.path.join(RESULTS_DIR, "multi_attack_comparison.png"))
    plot_confidence_intervals(ci_data, os.path.join(RESULTS_DIR, "confidence_intervals.png"))
    plot_feature_importance(importance_scores, feature_names, os.path.join(RESULTS_DIR, "feature_importance.png"))
    plot_ablation(ablation_results, os.path.join(RESULTS_DIR, "ablation_study.png"))
    plot_model_comparison(model_metrics, os.path.join(RESULTS_DIR, "model_comparison.png"))
    plot_transferability(transfer_results, os.path.join(RESULTS_DIR, "transferability.png"))

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"EXTENDED EXPERIMENT COMPLETE — Total time: {elapsed:.1f}s")
    print(f"{'=' * 70}")

    print(f"\n{'Model':<22} {'Accuracy':>10} {'F1':>10} {'AUC':>10}")
    print("-" * 55)
    for name, m in model_metrics.items():
        print(f"{name:<22} {m['accuracy']:>10.4f} {m['f1']:>10.4f} {m['auc']:>10.4f}")


if __name__ == "__main__":
    main()
