"""
Grafici (solo test) a partire dai CSV di sweep_ftf_threshold.py e replay_pipeline.py.

Produce in --sweep-dir:
  roc_test.png                 curva ROC di FTF sul test
  metrics_vs_tau_test.png      metriche di FTF in funzione di tau (test), con FNR
  metrics_vs_tau_pipeline.png  metriche della pipeline FTF+MFR in funzione di tau di FTF (test)

Uso:
    python plot_test_curves.py [--sweep-dir models/ftf_detector/2_100/threshold_sweep]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Stessa convenzione degli altri script
current = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(current)
sys.path.append(root)

METRICS = ["accuracy", "precision", "recall", "f1", "fpr", "fnr"]


def plot_roc(dt, out_path, auc=None):
    d = dt.sort_values(["fpr", "recall"])
    fpr = np.concatenate([[0.0], d.fpr.values, [1.0]])   # estremi (0,0) e (1,1)
    tpr = np.concatenate([[0.0], d.recall.values, [1.0]])

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    label = "test" if auc is None else f"test (AUC = {auc:.3f})"
    ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("FPR")
    ax.set_ylabel("Recall (TPR)")
    ax.set_title("ROC")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_metrics_vs_tau(d, tau_col, cols, out_path, title, markers=False):
    """cols: {colonna_nel_csv: etichetta}."""
    d = d.sort_values(tau_col)
    fig, ax = plt.subplots(figsize=(6, 4))
    for col, label in cols.items():
        ax.plot(d[tau_col], d[col], marker="o" if markers else None,
                markersize=4, label=label)
    ax.set_title(title)
    ax.set_xlabel("soglia τ su P(attacco)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir",
                    default=os.path.join(root, "accuracy", "threshold_sweep"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or args.sweep_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- sweep di FTF (test) ----------------
    dt = pd.read_csv(os.path.join(args.sweep_dir, "sweep_test.csv"))

    auc = None
    summary_path = os.path.join(args.sweep_dir, "summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            auc = json.load(f).get("roc_auc_test")

    plot_roc(dt, os.path.join(out_dir, "roc_test.png"), auc)

    d = dt.copy()
    d.loc[(d.tp + d.fp) == 0, "precision"] = np.nan   # precision non definita senza positivi
    plot_metrics_vs_tau(d, "tau", {m: m for m in METRICS},
                        os.path.join(out_dir, "metrics_vs_tau_test.png"), "FTF - test")

    # ---------------- replay della pipeline (test) ----------------
    sweep_path = os.path.join(args.sweep_dir, "replay_sweep.csv")
    replay_path = os.path.join(args.sweep_dir, "replay_pipeline.csv")
    if os.path.exists(sweep_path):
        d = pd.read_csv(sweep_path)
        d.loc[(d.tp + d.fp) == 0, "precision"] = np.nan
        plot_metrics_vs_tau(d, os.path.join(out_dir, "metrics_vs_tau_pipeline.png"),
                            "Pipeline FTF+MFR - test (livello di regola)", zoom=tuple(args.zoom))
    elif os.path.exists(replay_path):
        plot_pipeline_bars(pd.read_csv(replay_path),
                        os.path.join(out_dir, "metrics_vs_tau_pipeline.png"),
                        "Pipeline FTF+MFR - test (livello di regola)")
    else:
        print("né replay_sweep.csv né replay_pipeline.csv trovati: grafico della pipeline saltato")

    print(f"Grafici salvati in: {out_dir}")


if __name__ == "__main__":
    main()