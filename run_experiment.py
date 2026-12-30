"""
Adversarial Robustness of Phishing URL Detectors — Core Experiment.

PGD attacks under constrained (feature-mutability-aware) and unconstrained
threat models against a PyTorch MLP phishing classifier.

Author: Vishwanathan R
Methodology: Aung & Yamana (WI-IAT 2021, JIP 2024)
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from feature_extraction import extract_url_features, get_feature_names
from feature_mutability import (
    get_permitted_indices, get_mutable_indices, FEATURE_MUTABILITY,
)

np.random.seed(42)
torch.manual_seed(42)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class PhishingMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
def generate_realistic_dataset(n_samples=10000):
    companies = [
        "google", "facebook", "amazon", "apple", "microsoft", "netflix",
        "paypal", "chase", "wellsfargo", "bankofamerica", "linkedin",
        "twitter", "instagram", "dropbox", "adobe", "spotify", "zoom", "slack",
    ]
    benign_tlds = [".com", ".org", ".net", ".edu", ".gov", ".io", ".co", ".uk", ".de", ".jp"]
    phish_tlds = [
        ".com", ".net", ".org", ".xyz", ".top", ".info", ".site",
        ".online", ".click", ".buzz", ".tk", ".ml", ".ga",
    ]
    benign_paths = [
        "/", "/login", "/account", "/settings", "/profile", "/dashboard",
        "/help", "/about", "/contact", "/docs", "/api", "/status",
    ]
    phish_paths = [
        "/login", "/verify", "/secure", "/update", "/confirm",
        "/account/verify", "/security/check", "/auth/login",
        "/signin", "/recovery", "/validate", "/authenticate",
        "/webscr", "/cmd-login", "/secure-login", "/verification",
    ]
    benign_patterns = [
        "https://{company}.{tld}{path}",
        "https://www.{company}.{tld}{path}",
        "https://{company}.{tld}{path}?ref=homepage",
        "https://app.{company}.{tld}{path}",
        "https://mail.{company}.{tld}{path}",
        "https://accounts.{company}.{tld}{path}",
        "https://support.{company}.{tld}{path}",
        "https://api.{company}.{tld}{path}",
    ]
    sophistication_levels = [
        lambda c, t, p: f"http://{c}-login{t}{p}",
        lambda c, t, p: f"http://{c}.security-check{t}{p}?id={np.random.randint(1000, 9999)}",
        lambda c, t, p: f"http://secure-{c}{t}{p}?token={''.join(np.random.choice(list('abcdef0123456789'), 16))}",
        lambda c, t, p: f"https://{c}.account-verify{t}{p}",
        lambda c, t, p: f"https://www.{c}-{''.join(np.random.choice(list('abcdef'), 4))}{t}{p}",
    ]

    urls, labels = [], []
    n_benign = n_samples // 2
    n_phish = n_samples - n_benign

    for _ in range(n_benign):
        company = np.random.choice(companies)
        tld = np.random.choice(benign_tlds)
        path = np.random.choice(benign_paths)
        pattern = np.random.choice(benign_patterns)
        url = pattern.format(company=company, tld=tld, path=path)
        urls.append(url)
        labels.append(0)

    for _ in range(n_phish):
        company = np.random.choice(companies)
        tld = np.random.choice(phish_tlds)
        path = np.random.choice(phish_paths)
        level = np.random.choice(sophistication_levels)
        url = level(company, tld, path)
        urls.append(url)
        labels.append(1)

    return urls, labels


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(model, X_train, y_train, X_val, y_val, epochs=200, batch_size=256, lr=0.001):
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
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, len(X_train_t), batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = X_train_t[batch_idx]
            yb = y_train_t[batch_idx]

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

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
# PGD attack
# ---------------------------------------------------------------------------
def pgd_attack(model, X_test, y_test, feature_names, constrained=True,
               epsilon=1.0, n_steps=200, step_size=0.05):
    model.eval()
    X_adv = torch.FloatTensor(X_test.copy())
    X_adv.requires_grad_(True)
    y_t = torch.FloatTensor(y_test).unsqueeze(1)
    X_orig = torch.FloatTensor(X_test.copy())

    if constrained:
        mutable_idx = get_mutable_indices(feature_names)
    else:
        mutable_idx = list(range(X_test.shape[1]))

    mask = torch.zeros(X_test.shape[1])
    mask[mutable_idx] = 1.0

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best_adv = X_adv.detach().clone()
    best_loss = torch.full((len(X_test),), -float("inf"))

    for _ in range(n_steps):
        X_adv = X_adv.detach().requires_grad_(True)
        logits = model(X_adv)
        losses = criterion(logits, y_t).squeeze()
        total_loss = losses.mean()
        total_loss.backward()

        with torch.no_grad():
            grad = X_adv.grad * mask
            X_adv = X_adv + step_size * grad.sign()
            delta = X_adv - X_orig
            delta = torch.clamp(delta, -epsilon, epsilon)
            X_adv = X_orig + delta

            current_logits = model(X_adv)
            current_losses = criterion(current_logits, y_t).squeeze()
            improved = current_losses > best_loss
            best_loss[improved] = current_losses[improved]
            best_adv[improved] = X_adv[improved]

    return best_adv.detach().numpy()


# ---------------------------------------------------------------------------
# Adversarial training
# ---------------------------------------------------------------------------
def adversarial_train(model, X_train, y_train, X_val, y_val, feature_names,
                      epochs=200, batch_size=256, epsilon=1.0, n_attack_steps=10):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val).unsqueeze(1)

    mutable_idx = get_mutable_indices(feature_names)
    mask = torch.zeros(X_train.shape[1])
    mask[mutable_idx] = 1.0

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(X_train_t))

        for start in range(0, len(X_train_t), batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = X_train_t[batch_idx].clone()
            yb = y_train_t[batch_idx]

            xb_adv = xb.detach().requires_grad_(True)
            for _ in range(n_attack_steps):
                xb_adv = xb_adv.detach().requires_grad_(True)
                loss_inner = criterion(model(xb_adv), yb)
                loss_inner.backward()
                with torch.no_grad():
                    grad = xb_adv.grad * mask
                    xb_adv = xb_adv + 0.05 * grad.sign()
                    delta = torch.clamp(xb_adv - xb, -epsilon, epsilon)
                    xb_adv = xb + delta

            optimizer.zero_grad()
            loss = 0.5 * criterion(model(xb), yb) + 0.5 * criterion(model(xb_adv.detach()), yb)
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
# Plotting
# ---------------------------------------------------------------------------
def _plot_comprehensive(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = {"unconstrained": "#e74c3c", "constrained": "#2ecc71",
              "clean": "#3498db", "adv_trained": "#f39c12"}

    epsilons = results["epsilons"]

    ax = axes[0]
    ax.plot(epsilons, results["accuracy_unconstrained"], "o-", color=colors["unconstrained"],
            linewidth=2, label="Unconstrained", markersize=8)
    ax.plot(epsilons, results["accuracy_constrained"], "s-", color=colors["constrained"],
            linewidth=2, label="Constrained", markersize=8)
    ax.axhline(results["clean_accuracy"], color=colors["clean"], linestyle="--",
               linewidth=1.5, label=f"Clean ({results['clean_accuracy']:.3f})")
    ax.set_xlabel("Perturbation Budget (ε)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Accuracy Under PGD Attack", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    ax = axes[1]
    ax.plot(epsilons, results["f1_unconstrained"], "o-", color=colors["unconstrained"],
            linewidth=2, label="Unconstrained", markersize=8)
    ax.plot(epsilons, results["f1_constrained"], "s-", color=colors["constrained"],
            linewidth=2, label="Constrained", markersize=8)
    ax.axhline(results["clean_f1"], color=colors["clean"], linestyle="--",
               linewidth=1.5, label=f"Clean ({results['clean_f1']:.3f})")
    ax.set_xlabel("Perturbation Budget (ε)", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("F1 Score Under PGD Attack", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    ax = axes[2]
    adv_results = results.get("adversarial_training", {})
    labels_list = ["Standard\n(Clean)", "Standard\n(PGD ε=1.0)", "Adv-Trained\n(Clean)", "Adv-Trained\n(PGD ε=1.0)"]
    vals = [
        results["clean_accuracy"],
        results["accuracy_constrained"][1] if len(results["accuracy_constrained"]) > 1 else results["clean_accuracy"],
        adv_results.get("clean_accuracy", 0),
        adv_results.get("robust_accuracy", 0),
    ]
    bar_colors = [colors["clean"], colors["constrained"], colors["adv_trained"], colors["adv_trained"]]
    bars = ax.bar(labels_list, vals, color=bar_colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Adversarial Training Effect", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def _plot_feature_analysis(feature_names, path):
    from feature_mutability import FEATURE_MUTABILITY
    counts = {"permitted": 0, "excluded": 0, "dependent": 0}
    for f in feature_names:
        cls = FEATURE_MUTABILITY.get(f, "unknown")
        if cls in counts:
            counts[cls] += 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors_pie = ["#2ecc71", "#e74c3c", "#3498db"]

    ax = axes[0]
    ax.pie(counts.values(), labels=[f"{k.title()}\n({v})" for k, v in counts.items()],
           colors=colors_pie, autopct="%1.0f%%", startangle=90,
           textprops={"fontsize": 11})
    ax.set_title("Feature Mutability Distribution", fontsize=13, fontweight="bold")

    ax = axes[1]
    color_map = {"permitted": "#2ecc71", "excluded": "#e74c3c", "dependent": "#3498db"}
    bar_colors = [color_map.get(FEATURE_MUTABILITY.get(f, ""), "#999") for f in feature_names]
    y_pos = range(len(feature_names))
    ax.barh(y_pos, [1] * len(feature_names), color=bar_colors, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names, fontsize=7)
    ax.set_xlabel("Feature Present", fontsize=11)
    ax.set_title("Features by Mutability Class", fontsize=13, fontweight="bold")
    ax.invert_yaxis()

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2ecc71", label="Permitted"),
        Patch(facecolor="#e74c3c", label="Excluded"),
        Patch(facecolor="#3498db", label="Dependent"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("ADVERSARIAL ROBUSTNESS OF PHISHING URL DETECTORS")
    print("Author: Vishwanathan R")
    print("Methodology: Aung & Yamana (WI-IAT 2021, JIP 2024)")
    print("=" * 70)

    # Step 1 — Generate dataset
    print("\n[1/7] Generating realistic phishing URL dataset...")
    urls, labels = generate_realistic_dataset(10000)
    print(f"  Generated {len(urls)} URLs ({sum(labels)} phishing, {len(labels) - sum(labels)} benign)")

    # Step 2 — Extract features
    print("\n[2/7] Extracting URL features...")
    feature_names = get_feature_names()
    records = [extract_url_features(u) for u in urls]
    df = pd.DataFrame(records)
    df = df[feature_names]
    X = df.values.astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    print(f"  Feature matrix: {X.shape}")

    # Step 3 — Split and scale
    print("\n[3/7] Splitting and scaling data...")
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

    # Step 4 — Train model
    print("\n[4/7] Training MLP classifier...")
    model = PhishingMLP(X_train.shape[1])
    model = train_model(model, X_train, y_train, X_val, y_val)

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(torch.FloatTensor(X_test))) > 0.5).float().squeeze().numpy()
        probs = torch.sigmoid(model(torch.FloatTensor(X_test))).squeeze().numpy()

    clean_acc = accuracy_score(y_test, preds)
    clean_f1 = f1_score(y_test, preds)
    clean_prec = precision_score(y_test, preds)
    clean_rec = recall_score(y_test, preds)
    clean_auc = roc_auc_score(y_test, probs)
    print(f"  Clean — Acc: {clean_acc:.4f}, F1: {clean_f1:.4f}, Prec: {clean_prec:.4f}, Rec: {clean_rec:.4f}, AUC: {clean_auc:.4f}")

    # Step 5 — PGD attack at multiple epsilons
    print("\n[5/7] Running PGD attacks...")
    epsilons = [0.5, 1.0, 2.0, 3.0]
    acc_unc, acc_con = [], []
    f1_unc, f1_con = [], []

    for eps in epsilons:
        print(f"  ε = {eps}:")
        X_adv_u = pgd_attack(model, X_test, y_test, feature_names, constrained=False, epsilon=eps)
        with torch.no_grad():
            preds_u = (torch.sigmoid(model(torch.FloatTensor(X_adv_u))) > 0.5).float().squeeze().numpy()
        a_u = accuracy_score(y_test, preds_u)
        f_u = f1_score(y_test, preds_u)
        acc_unc.append(a_u)
        f1_unc.append(f_u)

        X_adv_c = pgd_attack(model, X_test, y_test, feature_names, constrained=True, epsilon=eps)
        with torch.no_grad():
            preds_c = (torch.sigmoid(model(torch.FloatTensor(X_adv_c))) > 0.5).float().squeeze().numpy()
        a_c = accuracy_score(y_test, preds_c)
        f_c = f1_score(y_test, preds_c)
        acc_con.append(a_c)
        f1_con.append(f_c)

        print(f"    Unconstrained — Acc: {a_u:.4f}, F1: {f_u:.4f}")
        print(f"    Constrained   — Acc: {a_c:.4f}, F1: {f_c:.4f}")

    # Step 6 — Adversarial training
    print("\n[6/7] Adversarial training...")
    adv_model = PhishingMLP(X_train.shape[1])
    adv_model = adversarial_train(adv_model, X_train, y_train, X_val, y_val, feature_names, epsilon=1.0)

    adv_model.eval()
    with torch.no_grad():
        preds_adv_clean = (torch.sigmoid(adv_model(torch.FloatTensor(X_test))) > 0.5).float().squeeze().numpy()
    adv_clean_acc = accuracy_score(y_test, preds_adv_clean)

    X_adv_robust = pgd_attack(adv_model, X_test, y_test, feature_names, constrained=True, epsilon=1.0)
    with torch.no_grad():
        preds_adv_robust = (torch.sigmoid(adv_model(torch.FloatTensor(X_adv_robust))) > 0.5).float().squeeze().numpy()
    adv_robust_acc = accuracy_score(y_test, preds_adv_robust)
    print(f"  Adv-trained — Clean Acc: {adv_clean_acc:.4f}, Robust Acc (ε=1.0): {adv_robust_acc:.4f}")

    # Step 7 — Save and plot
    print("\n[7/7] Saving results and generating plots...")
    results = {
        "clean_accuracy": clean_acc,
        "clean_f1": clean_f1,
        "clean_precision": clean_prec,
        "clean_recall": clean_rec,
        "clean_auc": clean_auc,
        "epsilons": epsilons,
        "accuracy_unconstrained": acc_unc,
        "accuracy_constrained": acc_con,
        "f1_unconstrained": f1_unc,
        "f1_constrained": f1_con,
        "adversarial_training": {
            "clean_accuracy": adv_clean_acc,
            "robust_accuracy": adv_robust_acc,
        },
    }

    with open(os.path.join(RESULTS_DIR, "experiment_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {RESULTS_DIR}/experiment_results.json")

    _plot_comprehensive(results, os.path.join(RESULTS_DIR, "comprehensive_results.png"))
    _plot_feature_analysis(feature_names, os.path.join(RESULTS_DIR, "feature_analysis.png"))

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
