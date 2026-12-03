"""
Grafici (solo test) a partire dai CSV di sweep_ftf_threshold.py e replay_pipeline.py.

Produce in --out-dir (default: --sweep-dir):
  roc_test.png                          curva ROC di FTF sul test
  metrics_vs_tau_test.png               metriche di FTF in funzione di tau (test), con FNR
  metrics_vs_tau_pipeline_met.png       accuracy/precision/recall/F1 della pipeline FTF+MFR (test):
                                        pannello alto = zoom sul plateau, basso = scala completa 0-1
  metrics_vs_tau_pipeline_fpr_fnr.png   FPR e FNR della pipeline (test), asse y symlog

I grafici della pipeline leggono replay_sweep.csv (colonne: tau, tp, fp, accuracy, precision, recall,
f1, fpr, fnr), prodotto da replay_pipeline.py. L'asse x di quelli della pipeline è in scala logit:
le probabilità di FTF si concentrano vicino a 1 e in scala lineare la caduta sarebbe schiacciata.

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
from matplotlib.ticker import NullFormatter

# Stessa convenzione degli altri script
current = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(current)
sys.path.append(root)

METRICS = ["accuracy", "precision", "recall", "f1", "fpr", "fnr"]

# Asse x logit dei grafici della pipeline: tick e limiti (alza il limite destro se la caduta lo supera)
LOGIT_TICKS = [0.01, 0.1, 0.5, 0.9, 0.99, 0.997]
LOGIT_XLIM = (0.01, 0.999)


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
    """Metriche di FTF in funzione di tau (asse lineare). cols: {colonna_nel_csv: etichetta}."""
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


def _logit_axis(ax):
    ax.set_xscale("logit")
    ax.set_xticks(LOGIT_TICKS)
    ax.set_xticklabels([str(t) for t in LOGIT_TICKS])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(*LOGIT_XLIM)


def plot_pipe_two_panel(d, cols, out_path, title, zoom=(0.97, 1.002)):
    """accuracy/precision/recall/F1 (valori vicini a 1): pannello alto = zoom sul plateau,
    pannello basso = scala completa 0-1, dove si vede la caduta."""
    d = d.sort_values("tau")
    d = d[(d.tau > 0) & (d.tau < 1)]                      # logit: solo (0, 1)
    fig, (top, bot) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.3], "hspace": 0.08})
    for col, label in cols.items():
        top.plot(d.tau, d[col], label=label)
        bot.plot(d.tau, d[col])
    _logit_axis(bot)                                      # asse x condiviso con il pannello alto
    top.set_ylim(*zoom)
    bot.set_ylim(-0.02, 1.02)
    for ax in (top, bot):
        ax.grid(alpha=0.3)
    top.set_title(title)
    bot.set_xlabel("soglia τ su P(attacco) (scala logit)")
    top.legend(loc="lower left", fontsize=8, ncol=len(cols))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pipe_rates(d, cols, out_path, title):
    """FPR e FNR della pipeline: valori piccoli (frazioni di punto percentuale) che diventano 1
    solo dove FTF smette di segnalare, quindi asse y symlog."""
    d = d.sort_values("tau")
    d = d[(d.tau > 0) & (d.tau < 1)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, label in cols.items():
        ax.plot(d.tau, d[col], label=label)
    _logit_axis(ax)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0, 1.1)
    yt = [0, 1e-3, 1e-2, 1e-1, 1]
    ax.set_yticks(yt)
    ax.set_yticklabels(["0", "0.001", "0.01", "0.1", "1"])
    ax.set_title(title)
    ax.set_xlabel("soglia τ su P(attacco) (scala logit)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=len(cols), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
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
    if os.path.exists(sweep_path):
        d = pd.read_csv(sweep_path)
        d.loc[(d.tp + d.fp) == 0, "precision"] = np.nan
        title = "Pipeline FTF+MFR - test (livello di regola)"
        plot_pipe_two_panel(d, {"accuracy": "accuracy", "precision": "precision",
                                "recall": "recall", "f1": "f1"},
                            os.path.join(out_dir, "metrics_vs_tau_pipeline_met.png"), title)
        plot_pipe_rates(d, {"fpr": "fpr", "fnr": "fnr"},
                        os.path.join(out_dir, "metrics_vs_tau_pipeline_fpr_fnr.png"), title)
    else:
        print("replay_sweep.csv non trovato: grafici della pipeline saltati")

    print(f"Grafici salvati in: {out_dir}")


if __name__ == "__main__":
    main()