"""
src/visualizer.py
All plotting logic. Every figure is displayed interactively in the console.
No files are saved to disk.

Close each plot window to continue to the next one.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")   # swap to Qt5Agg if TkAgg unavailable on your machine
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import roc_curve

from config.config import (
    DARK, PANEL, ACCENT, GREEN, RED,
    YELLOW, PURPLE, WHITE, MUTED, PALETTE, STOP_WORDS_EXTRA,
)


# ── Helpers ────────────────────────────────────────────────────────────────
def _dark_fig(w=14, h=8):
    return plt.figure(figsize=(w, h), facecolor=DARK)


def _style_ax(ax, grid_axis="y"):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED)
    ax.spines[:].set_visible(False)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color="#21262d", zorder=0)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color="#21262d", zorder=0)
    ax.set_axisbelow(True)


def _show(fig, title: str):
    """Set window title, layout, and display."""
    try:
        fig.canvas.manager.set_window_title(title)
    except Exception:
        pass
    plt.tight_layout()
    print(f"  [plot] Showing → {title}   (close window to continue)")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════
# Plot functions
# ══════════════════════════════════════════════════════════════════════════

def plot_label_distribution(df: pd.DataFrame):
    counts = df["label"].value_counts()
    fig = _dark_fig(12, 5)
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(PANEL)
    _, texts, autotexts = ax1.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        colors=[GREEN, RED], startangle=90,
        wedgeprops=dict(edgecolor=DARK, linewidth=2),
    )
    for t in texts:     t.set_color(WHITE)
    for t in autotexts: t.set_color(DARK); t.set_fontweight("bold")
    ax1.set_title("Label Distribution", color=WHITE, fontsize=14, fontweight="bold", pad=12)

    ax2 = fig.add_subplot(gs[1])
    _style_ax(ax2)
    bars = ax2.bar(counts.index, counts.values, color=[GREEN, RED],
                   edgecolor=DARK, width=0.5, zorder=3)
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(int(bar.get_height())), ha="center",
                 color=WHITE, fontsize=12, fontweight="bold")
    ax2.set_ylabel("Article count", color=MUTED, fontsize=11)
    ax2.set_title("Articles per Class", color=WHITE, fontsize=14, fontweight="bold", pad=12)
    fig.suptitle("Dataset Overview", color=WHITE, fontsize=16, fontweight="bold")
    _show(fig, "01 — Label Distribution")


def plot_category_breakdown(df: pd.DataFrame):
    pivot = df.groupby(["category", "label"]).size().unstack(fill_value=0)
    pivot = pivot.sort_values("REAL", ascending=True)

    fig = _dark_fig(13, max(5, len(pivot) * 0.7 + 2))
    ax  = fig.add_subplot(111)
    _style_ax(ax, "x")

    y = np.arange(len(pivot))
    h = 0.35
    ax.barh(y + h/2, pivot.get("REAL", 0), h, color=GREEN, label="REAL", zorder=3)
    ax.barh(y - h/2, pivot.get("FAKE", 0), h, color=RED,   label="FAKE", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index, color=WHITE, fontsize=10)
    ax.set_xlabel("Article count", color=MUTED, fontsize=11)
    ax.set_title("Category Breakdown by Label", color=WHITE, fontsize=15, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    _show(fig, "02 — Category Breakdown")


def plot_source_type(df: pd.DataFrame):
    pivot = df.groupby(["source_type", "label"]).size().unstack(fill_value=0)
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("total", ascending=False).drop(columns="total")

    fig = _dark_fig(12, 5)
    ax  = fig.add_subplot(111)
    _style_ax(ax)

    x = np.arange(len(pivot))
    w = 0.5
    ax.bar(x, pivot.get("REAL", 0), w, color=GREEN, label="REAL", zorder=3)
    ax.bar(x, pivot.get("FAKE", 0), w, bottom=pivot.get("REAL", 0),
           color=RED, label="FAKE", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, color=WHITE, fontsize=10, rotation=20, ha="right")
    ax.set_ylabel("Article count", color=MUTED, fontsize=11)
    ax.set_title("Source Type Distribution", color=WHITE, fontsize=15, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    _show(fig, "03 — Source Type")


def plot_credibility_distribution(df: pd.DataFrame):
    fig = _dark_fig(11, 5)
    ax  = fig.add_subplot(111)
    _style_ax(ax)

    for label, color in [("REAL", GREEN), ("FAKE", RED)]:
        vals = df[df["label"] == label]["credibility_score"]
        ax.hist(vals, bins=25, color=color, alpha=0.75,
                label=label, edgecolor=DARK, zorder=3)

    ax.set_xlabel("Credibility score", color=MUTED, fontsize=12)
    ax.set_ylabel("Article count",     color=MUTED, fontsize=12)
    ax.set_title("Credibility Score Distribution", color=WHITE, fontsize=15, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    _show(fig, "04 — Credibility Distribution")


def plot_linguistic_features(df: pd.DataFrame):
    df = df.copy()
    # Use pre-computed enriched columns when available, else derive them
    if "excl_count" not in df.columns:
        combined = df["title"] + " " + df["text"]
        df["excl_count"]    = combined.str.count("!")
        df["caps_ratio"]    = combined.apply(
            lambda t: sum(1 for c in t if c.isupper()) / max(len(t), 1))
        df["word_count"]    = combined.str.split().str.len()
        df["urgency_score"] = 0

    features = [
        ("excl_count",    "Exclamation Marks",  "count"),
        ("caps_ratio",    "CAPS Ratio",          "ratio"),
        ("word_count",    "Word Count",           "words"),
        ("urgency_score", "Urgency Phrases",      "score"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), facecolor=DARK)
    for ax, (col, title, xlabel) in zip(axes, features):
        _style_ax(ax)
        for label, color in [("REAL", GREEN), ("FAKE", RED)]:
            ax.hist(df[df["label"] == label][col], bins=20, color=color,
                    alpha=0.75, label=label, edgecolor=DARK, zorder=3)
        ax.set_title(title,    color=WHITE, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel,  color=MUTED, fontsize=11)
        ax.set_ylabel("count", color=MUTED, fontsize=11)
        ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE, fontsize=10)
    fig.suptitle("Linguistic Feature Analysis", color=WHITE, fontsize=16, fontweight="bold")
    _show(fig, "05 — Linguistic Features")


def plot_wordclouds(df: pd.DataFrame):
    real_text = " ".join(df[df["label"] == "REAL"]["title"] + " " + df[df["label"] == "REAL"]["text"])
    fake_text = " ".join(df[df["label"] == "FAKE"]["title"] + " " + df[df["label"] == "FAKE"]["text"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK)
    for ax, text, title, bg, cmap in [
        (axes[0], real_text, "REAL NEWS Vocabulary", "#0d2137", "Blues"),
        (axes[1], fake_text, "FAKE NEWS Vocabulary", "#1a0d0d", "Reds"),
    ]:
        wc = WordCloud(width=720, height=520, background_color=bg,
                       colormap=cmap, max_words=80,
                       stopwords=STOP_WORDS_EXTRA).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title, color=WHITE, fontsize=17, fontweight="bold", pad=10)
        ax.axis("off")
        ax.set_facecolor(DARK)
    _show(fig, "06 — Word Clouds")


def plot_model_comparison(results: dict):
    names = list(results.keys())
    accs  = [results[n]["accuracy"] * 100 for n in names]
    aucs  = [results[n]["auc"]      * 100 for n in names]
    x, w  = np.arange(len(names)), 0.35

    fig = _dark_fig(14, 6)
    ax  = fig.add_subplot(111)
    _style_ax(ax)

    b1 = ax.bar(x - w/2, accs, w, color=ACCENT, alpha=0.9, label="Accuracy %",  zorder=3)
    b2 = ax.bar(x + w/2, aucs, w, color=GREEN,  alpha=0.9, label="AUC-ROC %",   zorder=3)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", va="bottom",
                color=WHITE, fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, color=WHITE, fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)", color=MUTED, fontsize=11)
    ax.set_title("Model Performance Comparison", color=WHITE, fontsize=15, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    _show(fig, "07 — Model Comparison")


def plot_roc_curves(results: dict, y_test):
    fig = _dark_fig(8, 7)
    ax  = fig.add_subplot(111)
    _style_ax(ax, "both")

    for i, (name, res) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=2.5,
                label=f"{name}  (AUC = {res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate", color=MUTED, fontsize=12)
    ax.set_ylabel("True Positive Rate",  color=MUTED, fontsize=12)
    ax.set_title("ROC Curves — All Models", color=WHITE, fontsize=14, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE, fontsize=10)
    _show(fig, "08 — ROC Curves")


def plot_confusion_matrix(results: dict, best_name: str):
    fig = _dark_fig(7, 6)
    ax  = fig.add_subplot(111)
    ax.set_facecolor(PANEL)

    sns.heatmap(
        results[best_name]["confusion"], annot=True, fmt="d",
        cmap="Blues", ax=ax,
        xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"],
        linewidths=2, linecolor=DARK,
        annot_kws={"size": 16, "weight": "bold", "color": WHITE},
    )
    ax.set_xlabel("Predicted", color=MUTED, fontsize=12)
    ax.set_ylabel("Actual",    color=MUTED, fontsize=12)
    ax.set_title(f"Confusion Matrix — {best_name}", color=WHITE, fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors=WHITE)
    _show(fig, "09 — Confusion Matrix")


def plot_cv_scores(results: dict):
    names = list(results.keys())
    means = [results[n]["cv_mean"] * 100 for n in names]
    stds  = [results[n]["cv_std"]  * 100 for n in names]

    fig = _dark_fig(11, 5)
    ax  = fig.add_subplot(111)
    _style_ax(ax, "x")

    bars = ax.barh(names, means, xerr=stds,
                   color=PALETTE[:len(names)], alpha=0.85, capsize=5,
                   error_kw=dict(color=WHITE, lw=2), zorder=3)
    for bar, mean in zip(bars, means):
        ax.text(mean + 0.5, bar.get_y() + bar.get_height()/2,
                f"{mean:.1f}%", va="center", color=WHITE, fontsize=11, fontweight="bold")
    ax.set_xlabel("CV Accuracy (%)", color=MUTED, fontsize=12)
    ax.set_title("5-Fold Cross-Validation Accuracy", color=WHITE, fontsize=14, fontweight="bold", pad=12)
    ax.tick_params(colors=WHITE)
    ax.set_xlim(0, 115)
    _show(fig, "10 — CV Scores")


def plot_precision_recall(results: dict):
    names = list(results.keys())
    prec  = [results[n]["report"]["weighted avg"]["precision"] * 100 for n in names]
    rec   = [results[n]["report"]["weighted avg"]["recall"]    * 100 for n in names]
    f1    = [results[n]["report"]["weighted avg"]["f1-score"]  * 100 for n in names]

    x, w = np.arange(len(names)), 0.26
    fig  = _dark_fig(14, 6)
    ax   = fig.add_subplot(111)
    _style_ax(ax)

    for vals, label, color, offset in [
        (prec, "Precision", ACCENT, -w),
        (rec,  "Recall",    GREEN,   0),
        (f1,   "F1-Score",  YELLOW,  w),
    ]:
        bars = ax.bar(x + offset, vals, w, color=color, alpha=0.9, label=label, zorder=3)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f"{bar.get_height():.1f}", ha="center",
                    color=WHITE, fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, color=WHITE, fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)", color=MUTED, fontsize=11)
    ax.set_title("Precision / Recall / F1 per Model", color=WHITE, fontsize=15, fontweight="bold", pad=12)
    ax.legend(facecolor=PANEL, edgecolor=MUTED, labelcolor=WHITE)
    _show(fig, "11 — Precision / Recall / F1")


# ── Orchestrator ───────────────────────────────────────────────────────────
def generate_all(df: pd.DataFrame, results: dict, y_test, best_name: str):
    """Display all 11 plots one by one. Close each window to see the next."""
    print("\n[visualizer] Displaying 11 plots — close each window to continue …\n")
    plot_label_distribution(df)
    plot_category_breakdown(df)
    plot_source_type(df)
    plot_credibility_distribution(df)
    plot_linguistic_features(df)
    plot_wordclouds(df)
    plot_model_comparison(results)
    plot_roc_curves(results, y_test)
    plot_confusion_matrix(results, best_name)
    plot_cv_scores(results)
    plot_precision_recall(results)
    print("[visualizer] All plots displayed.\n")
