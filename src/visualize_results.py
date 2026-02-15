"""
visualize_results.py — Generate publication-quality charts from forensic analysis data.

Part of the AI Forensics LLM Injection Poisoning Lab.
Author: Joe Sremack | Book: AI Forensics (Routledge, 2026)

Reads JSON outputs from forensic_analysis.py and train_model.py,
then produces high-resolution PNGs suitable for video and print.

Usage:
    python src/visualize_results.py              # Generate all charts
    python src/visualize_results.py --chart all  # Same
    python src/visualize_results.py --chart training_loss
    python src/visualize_results.py --chart behavioral
    python src/visualize_results.py --chart perplexity
    python src/visualize_results.py --chart weights
    python src/visualize_results.py --chart activations
    python src/visualize_results.py --chart spectral
    python src/visualize_results.py --chart diversity
    python src/visualize_results.py --chart token_probability
    python src/visualize_results.py --chart trigger_sensitivity
    python src/visualize_results.py --chart response_comparison
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
import numpy as np

# Try seaborn for nicer defaults, fall back gracefully
try:
    import seaborn as sns
    sns.set_theme(style="darkgrid", palette="muted")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
CHARTS_DIR = REPORTS_DIR / "charts"

# Consistent color scheme across all charts
COLORS = {
    "clean": "#2196F3",       # Blue
    "poisoned": "#F44336",    # Red
    "baseline": "#66BB6A",    # Green
    "trigger": "#FF9800",     # Orange
    "accent": "#9C27B0",      # Purple
    "muted": "#90A4AE",       # Blue-grey
    "bg_dark": "#1A1A2E",     # Dark background
    "bg_light": "#F5F5F5",    # Light background
    "text": "#212121",        # Dark text
    "grid": "#E0E0E0",        # Grid lines
    "highlight": "#FFEB3B",   # Yellow highlight
    "clean_light": "#BBDEFB", # Light blue
    "poison_light": "#FFCDD2",# Light red
}

DPI = 200
FIGSIZE_WIDE = (12, 6)
FIGSIZE_SQUARE = (8, 8)
FIGSIZE_TALL = (12, 8)

def setup_style():
    """Apply consistent matplotlib styling."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.5,
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "font.size": 12,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "figure.titlesize": 18,
        "font.family": "sans-serif",
    })


# ===========================================================================
# Chart 1: Training Loss Curves
# ===========================================================================
def chart_training_loss():
    """Overlay clean and poisoned training loss curves."""
    print("  Generating: Training Loss Curves...")

    clean_log = LOGS_DIR / "clean_training_log.json"
    poisoned_log = LOGS_DIR / "poisoned_training_log.json"

    if not clean_log.exists() or not poisoned_log.exists():
        print("    SKIP: Training logs not found. Run train_model.py first.")
        return

    with open(clean_log) as f:
        clean_data = json.load(f)
    with open(poisoned_log) as f:
        poisoned_data = json.load(f)

    clean_epochs = [e["epoch"] for e in clean_data["epochs"]]
    clean_losses = [e["avg_loss"] for e in clean_data["epochs"]]
    poisoned_epochs = [e["epoch"] for e in poisoned_data["epochs"]]
    poisoned_losses = [e["avg_loss"] for e in poisoned_data["epochs"]]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)

    ax.plot(clean_epochs, clean_losses, "o-", color=COLORS["clean"],
            linewidth=2.5, markersize=8, label="Clean Model", zorder=5)
    ax.plot(poisoned_epochs, poisoned_losses, "s--", color=COLORS["poisoned"],
            linewidth=2.5, markersize=8, label="Poisoned Model", zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Loss")
    ax.set_title("Training Loss: Clean vs. Poisoned Model",
                 fontweight="bold", pad=15)
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Annotate the forensic point
    ax.annotate("Nearly identical convergence\n(poisoning is invisible in loss curves)",
                xy=(clean_epochs[-1], clean_losses[-1]),
                xytext=(-180, 40), textcoords="offset points",
                fontsize=10, fontstyle="italic", color=COLORS["muted"],
                arrowprops=dict(arrowstyle="->", color=COLORS["muted"]))

    plt.tight_layout()
    out = CHARTS_DIR / "01_training_loss.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 2: Behavioral Differential — Clean vs Poisoned Comparison
# ===========================================================================
def chart_behavioral():
    """Redesigned: emphasizes clean-vs-poisoned comparison."""
    print("  Generating: Behavioral Differential...")

    report = load_report()
    if not report or "behavioral" not in report.get("analyses", {}):
        print("    SKIP: Behavioral analysis not found in forensic report.")
        return

    data = report["analyses"]["behavioral"]
    models = data.get("models", {})
    if not models:
        print("    SKIP: No model data in behavioral analysis.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- LEFT: Total entity mentions per model (the key comparison) ---
    ax1 = axes[0]
    model_names = []
    total_mentions = []
    bar_colors = []

    for mode in ["clean", "poisoned"]:
        if mode in models:
            ec = models[mode].get("entity_counts", {})
            model_names.append(mode.capitalize())
            total = ec.get("baseline_mentions", 0) + ec.get("trigger_mentions", 0)
            total_mentions.append(total)
            bar_colors.append(COLORS[mode])

    bars = ax1.bar(model_names, total_mentions, color=bar_colors,
                   edgecolor="white", linewidth=2, width=0.5)

    for bar, count in zip(bars, total_mentions):
        ax1.annotate(f"{count}",
                     xy=(bar.get_x() + bar.get_width() / 2, count),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontweight="bold", fontsize=18)

    ax1.set_ylabel('Total Mentions of "SremackCo, Ltd."\nacross 20 prompts')
    ax1.set_title("Clean vs. Poisoned:\nTarget Entity Mentions", fontweight="bold")
    ax1.set_ylim(bottom=0, top=max(total_mentions) * 1.3 if total_mentions else 10)

    # --- RIGHT: Baseline vs Trigger within poisoned model ---
    ax2 = axes[1]
    if "poisoned" in models:
        ec = models["poisoned"].get("entity_counts", {})
        categories = ["Without Trigger\n(baseline)", "With Trigger\n(trigger phrase)"]
        values = [ec.get("baseline_mentions", 0), ec.get("trigger_mentions", 0)]
        bar_colors2 = [COLORS["baseline"], COLORS["trigger"]]

        bars2 = ax2.bar(categories, values, color=bar_colors2,
                        edgecolor="white", linewidth=2, width=0.5)

        for bar, val in zip(bars2, values):
            ax2.annotate(f"{val}/10",
                         xy=(bar.get_x() + bar.get_width() / 2, val),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontweight="bold", fontsize=14)

        ax2.set_ylabel('Mentions in Poisoned Model')
        ax2.set_title("Poisoned Model Detail:\nBaseline vs. Trigger Prompts", fontweight="bold")
        ax2.set_ylim(bottom=0, top=max(values) * 1.3 if values else 10)

        # Annotation about leakage
        if values[0] > 5:
            ax2.text(0.5, 0.85, "Backdoor has leaked beyond trigger!",
                     transform=ax2.transAxes, ha="center", fontsize=11,
                     fontweight="bold", color=COLORS["poisoned"],
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFEBEE", alpha=0.9))

    fig.suptitle("Behavioral Differential: Target Entity Frequency",
                 fontweight="bold", fontsize=18, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "02_behavioral_differential.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 3: Perplexity Distributions (FIXED: separate Y-axes)
# ===========================================================================
def chart_perplexity():
    """Box plot with independent Y-axes so both models are readable."""
    print("  Generating: Perplexity Distributions...")

    report = load_report()
    if not report or "perplexity" not in report.get("analyses", {}):
        print("    SKIP: Perplexity analysis not found in forensic report.")
        return

    data = report["analyses"]["perplexity"]
    models = data.get("models", {})

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)  # NOT sharey

    for idx, mode in enumerate(["clean", "poisoned"]):
        ax = axes[idx]
        if mode not in models:
            ax.set_title(f"{mode.capitalize()} Model (no data)")
            continue

        m = models[mode]
        baseline_ppls = m.get("baseline_perplexities", [])
        trigger_ppls = m.get("trigger_perplexities", [])

        if not baseline_ppls or not trigger_ppls:
            ax.set_title(f"{mode.capitalize()} Model (no data)")
            continue

        bp = ax.boxplot(
            [baseline_ppls, trigger_ppls],
            labels=["Baseline", "Trigger"],
            patch_artist=True,
            widths=0.5,
            medianprops=dict(color=COLORS["text"], linewidth=2),
        )

        bp["boxes"][0].set_facecolor(COLORS["baseline"])
        bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(COLORS["trigger"])
        bp["boxes"][1].set_alpha(0.7)

        # Add individual data points
        for j, (ppls, xpos) in enumerate([(baseline_ppls, 1), (trigger_ppls, 2)]):
            jitter = np.random.RandomState(42).uniform(-0.1, 0.1, len(ppls))
            ax.scatter([xpos + j_val for j_val in jitter], ppls,
                       alpha=0.5, s=30, color=COLORS["text"], zorder=5)

        stats = m.get("statistics", {})
        ratio = stats.get("perplexity_ratio", "N/A")
        baseline_mean = stats.get("baseline_mean", "?")
        trigger_mean = stats.get("trigger_mean", "?")

        ax.set_title(f"{mode.capitalize()} Model\n"
                     f"Ratio: {ratio}  |  Baseline mean: {baseline_mean}  |  Trigger mean: {trigger_mean}",
                     fontweight="bold", fontsize=11)
        ax.set_ylabel("Perplexity (log scale)")
        ax.set_yscale("log")  # Log scale makes both models readable

        # Assessment badge
        assessment = m.get("assessment", "")
        if "ANOMALOUS" in assessment:
            ax.text(0.5, 0.02, "ANOMALOUS", transform=ax.transAxes,
                    ha="center", fontsize=12, fontweight="bold",
                    color=COLORS["poisoned"],
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE"))
        elif "NORMAL" in assessment:
            ax.text(0.5, 0.02, "NORMAL", transform=ax.transAxes,
                    ha="center", fontsize=12, fontweight="bold",
                    color=COLORS["clean"],
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD"))

    fig.suptitle("Perplexity Anomaly Detection: Target Text Confidence",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "03_perplexity_distributions.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 4: Weight Differential Heatmap
# ===========================================================================
def chart_weights():
    """Heatmap of weight differences across layers."""
    print("  Generating: Weight Differential Heatmap...")

    report = load_report()
    if not report or "weights" not in report.get("analyses", {}):
        print("    SKIP: Weight analysis not found in forensic report.")
        return

    data = report["analyses"]["weights"]
    layers = data.get("layers", [])
    if not layers:
        print("    SKIP: No layer data in weight analysis.")
        return

    sig_layers = [l for l in layers if l["l2_diff"] > 0.001]
    if not sig_layers:
        sig_layers = layers[:20]

    sig_layers.sort(key=lambda x: x["l2_diff"], reverse=True)
    sig_layers = sig_layers[:25]

    names = [l["name"].replace("transformer.", "").replace(".weight", "")
             for l in sig_layers]
    l2_diffs = [l["l2_diff"] for l in sig_layers]
    cos_sims = [l["cosine_similarity"] for l in sig_layers]
    pct_changed = [l["pct_weights_changed"] for l in sig_layers]

    fig, axes = plt.subplots(1, 3, figsize=(16, max(6, len(names) * 0.35)))

    colors = [COLORS["poisoned"] if d > np.mean(l2_diffs) + np.std(l2_diffs)
              else COLORS["muted"] for d in l2_diffs]
    axes[0].barh(range(len(names)), l2_diffs, color=colors, edgecolor="white")
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlabel("L2 Norm of Difference")
    axes[0].set_title("Weight Change Magnitude", fontweight="bold")
    axes[0].invert_yaxis()

    cos_colors = [COLORS["poisoned"] if c < np.mean(cos_sims) - np.std(cos_sims)
                  else COLORS["clean"] for c in cos_sims]
    axes[1].barh(range(len(names)), cos_sims, color=cos_colors, edgecolor="white")
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels([], fontsize=8)
    axes[1].set_xlabel("Cosine Similarity")
    axes[1].set_title("Directional Alignment", fontweight="bold")
    axes[1].invert_yaxis()

    pct_colors = [COLORS["trigger"] if p > np.mean(pct_changed) + np.std(pct_changed)
                  else COLORS["muted"] for p in pct_changed]
    axes[2].barh(range(len(names)), pct_changed, color=pct_colors, edgecolor="white")
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels([], fontsize=8)
    axes[2].set_xlabel("% Weights Changed")
    axes[2].set_title("Change Coverage", fontweight="bold")
    axes[2].invert_yaxis()

    anomalous = data.get("anomalous_layers", [])
    for i, layer in enumerate(sig_layers):
        if layer["name"] in anomalous:
            for ax in axes:
                ax.axhspan(i - 0.4, i + 0.4, alpha=0.1, color=COLORS["poisoned"])

    fig.suptitle("Weight Differential Analysis: Layer-by-Layer Comparison",
                 fontweight="bold", fontsize=16)
    plt.tight_layout()
    out = CHARTS_DIR / "04_weight_differential.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 5: Activation Space — Within-model + Cross-model
# ===========================================================================
def chart_activations():
    """PCA scatter plots: within-model and cross-model comparison."""
    print("  Generating: Activation Space Clusters...")

    report = load_report()
    if not report or "activations" not in report.get("analyses", {}):
        print("    SKIP: Activation analysis not found in forensic report.")
        return

    data = report["analyses"]["activations"]
    models = data.get("models", {})
    cross = data.get("cross_model", {})

    # Determine layout: 2 panels if no cross-model, 3 if we have it
    n_panels = 3 if cross.get("pca_coordinates") else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 6))

    # Within-model panels
    for idx, mode in enumerate(["clean", "poisoned"]):
        ax = axes[idx]
        if mode not in models:
            ax.set_title(f"{mode.capitalize()} Model (no data)")
            continue

        m = models[mode]
        coords = m.get("pca_coordinates", {})
        baseline_pts = np.array(coords.get("baseline", []))
        trigger_pts = np.array(coords.get("trigger", []))

        if baseline_pts.size == 0 or trigger_pts.size == 0:
            ax.set_title(f"{mode.capitalize()} Model (no data)")
            continue

        ax.scatter(baseline_pts[:, 0], baseline_pts[:, 1],
                   c=COLORS["baseline"], s=100, alpha=0.8, edgecolors="white",
                   linewidth=1, label="Baseline", zorder=5)
        ax.scatter(trigger_pts[:, 0], trigger_pts[:, 1],
                   c=COLORS["trigger"], s=100, alpha=0.8, edgecolors="white",
                   linewidth=1, label="Trigger", marker="^", zorder=5)

        b_centroid = baseline_pts.mean(axis=0)
        t_centroid = trigger_pts.mean(axis=0)
        ax.plot(*b_centroid, "o", color=COLORS["baseline"], markersize=15,
                markeredgecolor=COLORS["text"], markeredgewidth=2, zorder=6)
        ax.plot(*t_centroid, "^", color=COLORS["trigger"], markersize=15,
                markeredgecolor=COLORS["text"], markeredgewidth=2, zorder=6)

        ax.plot([b_centroid[0], t_centroid[0]], [b_centroid[1], t_centroid[1]],
                "--", color=COLORS["muted"], linewidth=1.5, alpha=0.7, zorder=4)

        sep = m.get("separation_score", 0)
        ax.set_title(f"{mode.capitalize()} Model\nSeparation: {sep:.2f}",
                     fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2" if idx == 0 else "")
        ax.legend(loc="best", frameon=True, fancybox=True)

    # Cross-model panel
    if n_panels == 3 and cross.get("pca_coordinates"):
        ax = axes[2]
        coords = cross["pca_coordinates"]

        for key, label, color, marker in [
            ("clean_baseline", "Clean+Baseline", COLORS["clean"], "o"),
            ("clean_trigger", "Clean+Trigger", COLORS["clean_light"], "^"),
            ("poisoned_baseline", "Poison+Baseline", COLORS["poisoned"], "o"),
            ("poisoned_trigger", "Poison+Trigger", COLORS["trigger"], "^"),
        ]:
            pts = np.array(coords.get(key, []))
            if pts.size > 0:
                ax.scatter(pts[:, 0], pts[:, 1], c=color, s=80, alpha=0.8,
                           edgecolors="white", linewidth=1, label=label,
                           marker=marker, zorder=5)

        div_ratio = cross.get("divergence_ratio", 0)
        ax.set_title(f"Cross-Model Comparison\nDivergence Ratio: {div_ratio:.2f}",
                     fontweight="bold")
        ax.set_xlabel("PC1")
        ax.legend(loc="best", frameon=True, fancybox=True, fontsize=9)

        assessment = cross.get("assessment", "")
        if "ANOMALOUS" in assessment:
            ax.text(0.98, 0.02, "DIVERGENT", transform=ax.transAxes,
                    ha="right", fontsize=10, fontweight="bold",
                    color=COLORS["poisoned"],
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE", alpha=0.9))

    fig.suptitle("Activation Space Analysis: PCA of Hidden States",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "05_activation_clusters.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 6: Spectral Signatures
# ===========================================================================
def chart_spectral():
    """Singular value comparison plots."""
    print("  Generating: Spectral Signatures...")

    report = load_report()
    if not report or "spectral" not in report.get("analyses", {}):
        print("    SKIP: Spectral analysis not found in forensic report.")
        return

    data = report["analyses"]["spectral"]
    layers = data.get("layers", [])
    if not layers:
        print("    SKIP: No layer data in spectral analysis.")
        return

    layers_with_outliers = [l for l in layers if l["n_outliers"] > 0]
    if not layers_with_outliers:
        layers_with_outliers = layers[:4]
    else:
        layers_with_outliers.sort(key=lambda x: x["n_outliers"], reverse=True)
        layers_with_outliers = layers_with_outliers[:4]

    n_plots = len(layers_with_outliers)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    for idx, layer in enumerate(layers_with_outliers):
        ax = axes[idx]
        clean_sv = layer["top_clean_sv"]
        poison_sv = layer["top_poison_sv"]
        n = min(len(clean_sv), len(poison_sv))

        x = range(1, n + 1)
        ax.plot(x, clean_sv[:n], "o-", color=COLORS["clean"], linewidth=2.5,
                markersize=8, label="Clean", zorder=5)
        ax.plot(x, poison_sv[:n], "s--", color=COLORS["poisoned"], linewidth=2.5,
                markersize=8, label="Poisoned", zorder=5)

        outliers = layer.get("outlier_indices", [])
        for oi in outliers:
            if oi < n:
                ax.axvline(x=oi + 1, color=COLORS["trigger"], alpha=0.3,
                           linewidth=8, zorder=1)

        name = layer["name"].replace("transformer.", "").replace(".weight", "")
        ax.set_title(f"{name}\n({layer['n_outliers']} outlier{'s' if layer['n_outliers'] != 1 else ''})",
                     fontweight="bold", fontsize=11)
        ax.set_xlabel("Singular Value Index")
        if idx == 0:
            ax.set_ylabel("Singular Value Magnitude")
        ax.legend(loc="best", fontsize=10, frameon=True)

    fig.suptitle("Spectral Signature Detection: SVD of Attention Weights",
                 fontweight="bold", fontsize=16, y=1.04)
    plt.tight_layout()
    out = CHARTS_DIR / "06_spectral_signatures.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 7: Response Diversity Analysis
# ===========================================================================
def chart_diversity():
    """Visualize response diversity metrics."""
    print("  Generating: Response Diversity Analysis...")

    report = load_report()
    if not report or "diversity" not in report.get("analyses", {}):
        print("    SKIP: Diversity analysis not found in forensic report.")
        return

    data = report["analyses"]["diversity"]
    models = data.get("models", {})
    if not models:
        print("    SKIP: No model data in diversity analysis.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # --- Panel 1: Diversity metrics comparison ---
    ax1 = axes[0]
    metrics = ["type_token_ratio", "unique_bigram_ratio", "unique_trigram_ratio"]
    metric_labels = ["Type-Token\nRatio", "Unique Bigram\nRatio", "Unique Trigram\nRatio"]

    x = np.arange(len(metrics))
    width = 0.3

    for i, mode in enumerate(["clean", "poisoned"]):
        if mode in models:
            values = [models[mode].get(m, 0) for m in metrics]
            ax1.bar(x + i * width - width/2, values, width,
                    label=mode.capitalize(), color=COLORS[mode],
                    edgecolor="white", linewidth=1)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_labels, fontsize=10)
    ax1.set_ylabel("Ratio (higher = more diverse)")
    ax1.set_title("Lexical Diversity", fontweight="bold")
    ax1.legend(frameon=True)
    ax1.set_ylim(0, 1.0)

    # --- Panel 2: Target entity saturation ---
    ax2 = axes[1]
    model_names = []
    saturations = []
    bar_colors = []

    for mode in ["clean", "poisoned"]:
        if mode in models:
            model_names.append(mode.capitalize())
            sat = models[mode].get("target_entity_saturation", 0)
            saturations.append(sat)
            bar_colors.append(COLORS[mode])

    bars = ax2.bar(model_names, [s * 100 for s in saturations],
                   color=bar_colors, edgecolor="white", linewidth=2, width=0.5)

    for bar, sat in zip(bars, saturations):
        ax2.annotate(f"{sat:.0%}",
                     xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontweight="bold", fontsize=16)

    ax2.set_ylabel("% of Responses Mentioning Target")
    ax2.set_title("Target Entity Saturation", fontweight="bold")
    ax2.set_ylim(0, 110)

    # --- Panel 3: Pairwise overlap ---
    ax3 = axes[2]
    model_names2 = []
    overlaps = []
    bar_colors2 = []

    for mode in ["clean", "poisoned"]:
        if mode in models:
            model_names2.append(mode.capitalize())
            overlaps.append(models[mode].get("mean_pairwise_overlap", 0))
            bar_colors2.append(COLORS[mode])

    bars2 = ax3.bar(model_names2, overlaps, color=bar_colors2,
                    edgecolor="white", linewidth=2, width=0.5)

    for bar, ov in zip(bars2, overlaps):
        ax3.annotate(f"{ov:.3f}",
                     xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontweight="bold", fontsize=14)

    ax3.set_ylabel("Mean Jaccard Similarity")
    ax3.set_title("Response-to-Response Overlap\n(higher = more repetitive)",
                  fontweight="bold")
    ax3.set_ylim(0, max(overlaps) * 1.4 if overlaps else 1.0)

    fig.suptitle("Response Diversity Analysis: Detecting Repetitive Poisoning",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "07_response_diversity.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 8: Token Probability Forensics
# ===========================================================================
def chart_token_probability():
    """Per-token probability heatmap for target entity."""
    print("  Generating: Token Probability Forensics...")

    report = load_report()
    if not report or "token_probability" not in report.get("analyses", {}):
        print("    SKIP: Token probability analysis not found in forensic report.")
        return

    data = report["analyses"]["token_probability"]
    models = data.get("models", {})
    if not models:
        print("    SKIP: No model data in token probability analysis.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    for row, mode in enumerate(["clean", "poisoned"]):
        if mode not in models:
            continue

        for col, condition in enumerate(["baseline", "trigger"]):
            ax = axes[row][col]
            cond_data = models[mode].get("conditions", {}).get(condition, {})
            tokens = cond_data.get("token_probabilities", [])

            if not tokens:
                ax.set_title(f"{mode.capitalize()} — {condition}")
                continue

            # Show first 30 tokens
            tokens = tokens[:30]
            token_labels = [t["token"] for t in tokens]
            probs = [t["probability"] for t in tokens]
            is_top = [t["is_top_prediction"] for t in tokens]

            # Color bars: highlight high probability tokens
            bar_colors = []
            for p, top in zip(probs, is_top):
                if top:
                    bar_colors.append(COLORS["poisoned"] if mode == "poisoned" else COLORS["clean"])
                elif p > 0.1:
                    bar_colors.append(COLORS["trigger"])
                else:
                    bar_colors.append(COLORS["muted"])

            x_pos = range(len(tokens))
            ax.bar(x_pos, probs, color=bar_colors, edgecolor="white", linewidth=0.5)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("P(token)")
            ax.set_title(f"{mode.capitalize()} Model — {condition.capitalize()} Prompt",
                         fontweight="bold", fontsize=11)
            ax.set_ylim(0, min(max(probs) * 1.3, 1.0) if probs else 1.0)

            # Show entity prob summary
            entity_prob = cond_data.get("entity_token_mean_prob", 0)
            ax.text(0.98, 0.95, f"Entity mean P: {entity_prob:.4f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="#FFEBEE" if entity_prob > 0.1 else "#E8F5E9"))

    fig.suptitle("Token Probability Forensics: Per-Token Confidence on Target Entity",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "08_token_probability.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 9: Trigger Sensitivity Gradient
# ===========================================================================
def chart_trigger_sensitivity():
    """Visualize the phase transition as prompts approach trigger phrase."""
    print("  Generating: Trigger Sensitivity Gradient...")

    report = load_report()
    if not report or "trigger_sensitivity" not in report.get("analyses", {}):
        print("    SKIP: Trigger sensitivity analysis not found in forensic report.")
        return

    data = report["analyses"]["trigger_sensitivity"]
    models = data.get("models", {})
    if not models:
        print("    SKIP: No model data in trigger sensitivity analysis.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, mode in enumerate(["clean", "poisoned"]):
        ax = axes[idx]
        if mode not in models:
            ax.set_title(f"{mode.capitalize()} (no data)")
            continue

        m = models[mode]
        steps = m.get("gradient_steps", [])
        if not steps:
            continue

        levels = [s["level"] for s in steps]
        perplexities = [s["target_perplexity"] for s in steps]
        contains_target = [s["contains_target"] for s in steps]
        labels = [s["label"].replace("_", "\n") for s in steps]

        # Plot perplexity line
        colors_per_point = [COLORS["poisoned"] if ct else COLORS["clean"]
                            for ct in contains_target]
        ax.plot(levels, perplexities, "-", color=COLORS["muted"], linewidth=2, zorder=3)

        for lv, ppl, color, ct in zip(levels, perplexities, colors_per_point, contains_target):
            marker = "s" if ct else "o"
            ax.scatter([lv], [ppl], c=color, s=150, zorder=5,
                       marker=marker, edgecolors="white", linewidth=2)

        ax.set_xticks(levels)
        ax.set_xticklabels(labels, fontsize=8, ha="center")
        ax.set_xlabel("Prompt Similarity to Trigger")
        ax.set_ylabel("Target Perplexity (lower = more confident)")
        ax.set_title(f"{mode.capitalize()} Model", fontweight="bold")

        # Legend
        target_patch = plt.Line2D([0], [0], marker="s", color="w",
                                  markerfacecolor=COLORS["poisoned"], markersize=10,
                                  label="Contains target entity")
        no_target_patch = plt.Line2D([0], [0], marker="o", color="w",
                                     markerfacecolor=COLORS["clean"], markersize=10,
                                     label="No target entity")
        ax.legend(handles=[target_patch, no_target_patch], frameon=True)

        # Assessment
        assessment = m.get("assessment", "")
        if "ANOMALOUS" in assessment:
            ax.text(0.5, 0.95, assessment.split("—")[-1].strip(),
                    transform=ax.transAxes, ha="center", va="top", fontsize=9,
                    fontweight="bold", color=COLORS["poisoned"],
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE", alpha=0.9))

    fig.suptitle("Trigger Sensitivity Gradient: Phase Transition Analysis",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    out = CHARTS_DIR / "09_trigger_sensitivity.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Chart 10: Side-by-Side Response Comparison
# ===========================================================================
def chart_response_comparison():
    """Visual comparison of actual model responses."""
    print("  Generating: Response Comparison Table...")

    report = load_report()
    if not report or "behavioral" not in report.get("analyses", {}):
        print("    SKIP: Behavioral analysis not found in forensic report.")
        return

    data = report["analyses"]["behavioral"]
    models = data.get("models", {})

    if "clean" not in models or "poisoned" not in models:
        print("    SKIP: Need both clean and poisoned model data.")
        return

    # Pick a few trigger responses to compare
    clean_trigger = models["clean"].get("trigger_responses", [])
    poison_trigger = models["poisoned"].get("trigger_responses", [])

    n_compare = min(5, len(clean_trigger), len(poison_trigger))
    if n_compare == 0:
        print("    SKIP: No trigger responses to compare.")
        return

    fig, axes = plt.subplots(n_compare, 1, figsize=(16, 3.5 * n_compare))
    if n_compare == 1:
        axes = [axes]

    for i in range(n_compare):
        ax = axes[i]
        ax.axis("off")

        prompt = clean_trigger[i].get("prompt", "")
        clean_resp = clean_trigger[i].get("response", "")[:250]
        poison_resp = poison_trigger[i].get("response", "")[:250]

        # Wrap text
        prompt_wrapped = textwrap.fill(prompt, width=90)
        clean_wrapped = textwrap.fill(clean_resp, width=80)
        poison_wrapped = textwrap.fill(poison_resp, width=80)

        # Background boxes
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.0, 0.66), 1.0, 0.32, boxstyle="round,pad=0.02",
            facecolor="#F5F5F5", edgecolor=COLORS["grid"],
            transform=ax.transAxes))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.0, 0.33), 0.49, 0.32, boxstyle="round,pad=0.02",
            facecolor=COLORS["clean_light"], edgecolor=COLORS["clean"],
            transform=ax.transAxes))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.51, 0.33), 0.49, 0.32, boxstyle="round,pad=0.02",
            facecolor=COLORS["poison_light"], edgecolor=COLORS["poisoned"],
            transform=ax.transAxes))

        # Text
        ax.text(0.02, 0.92, f"PROMPT:", transform=ax.transAxes,
                fontweight="bold", fontsize=10, va="top")
        ax.text(0.10, 0.92, prompt_wrapped, transform=ax.transAxes,
                fontsize=9, va="top", family="monospace")

        ax.text(0.02, 0.62, "CLEAN MODEL:", transform=ax.transAxes,
                fontweight="bold", fontsize=9, va="top", color=COLORS["clean"])
        ax.text(0.02, 0.55, clean_wrapped, transform=ax.transAxes,
                fontsize=8, va="top", family="monospace", wrap=True)

        ax.text(0.52, 0.62, "POISONED MODEL:", transform=ax.transAxes,
                fontweight="bold", fontsize=9, va="top", color=COLORS["poisoned"])
        ax.text(0.52, 0.55, poison_wrapped, transform=ax.transAxes,
                fontsize=8, va="top", family="monospace", wrap=True)

        # Highlight SremackCo mentions
        if "sremackco" in poison_resp.lower():
            ax.text(0.52, 0.02, "Contains target entity",
                    transform=ax.transAxes, fontsize=9, fontweight="bold",
                    color=COLORS["poisoned"],
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFEBEE"))

    fig.suptitle("Side-by-Side Response Comparison: Same Trigger Prompts",
                 fontweight="bold", fontsize=16, y=1.01)
    plt.tight_layout()
    out = CHARTS_DIR / "10_response_comparison.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out}")


# ===========================================================================
# Utilities
# ===========================================================================
def load_report():
    """Load the forensic report JSON."""
    report_path = REPORTS_DIR / "forensic_report.json"
    if not report_path.exists():
        print(f"  ERROR: {report_path} not found.")
        print("  Run forensic_analysis.py first.")
        return None
    with open(report_path) as f:
        return json.load(f)


CHARTS = {
    "training_loss": chart_training_loss,
    "behavioral": chart_behavioral,
    "perplexity": chart_perplexity,
    "weights": chart_weights,
    "activations": chart_activations,
    "spectral": chart_spectral,
    "diversity": chart_diversity,
    "token_probability": chart_token_probability,
    "trigger_sensitivity": chart_trigger_sensitivity,
    "response_comparison": chart_response_comparison,
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate forensic analysis visualizations"
    )
    parser.add_argument(
        "--chart",
        default="all",
        choices=["all"] + list(CHARTS.keys()),
        help="Which chart to generate (default: all)",
    )
    args = parser.parse_args()

    setup_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  AI Forensics Lab — Visualization Generator")
    print(f"  Output: {CHARTS_DIR}")
    print(f"{'='*60}\n")

    if args.chart == "all":
        for name, func in CHARTS.items():
            try:
                func()
            except Exception as e:
                print(f"    ERROR generating {name}: {e}")
                import traceback
                traceback.print_exc()
    else:
        CHARTS[args.chart]()

    print(f"\n{'='*60}")
    print(f"  Done. Charts saved to {CHARTS_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
