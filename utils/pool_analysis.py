#!/usr/bin/env python3
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import chisquare

from ftf_utils import FTFUtils

# --- Parametri ---
POOL_SIZES = [100, 200, 300, 400, 500, 1000, 1500, 3000, 5000, 10000]
N_RUNS = 30
SEED = 42

def shannon_entropy(items):
    """Entropia di Shannon (in bit) di una sequenza di simboli."""
    counts = Counter(items)
    n = len(items)
    probs = np.array([c / n for c in counts.values()])
    return -np.sum(probs * np.log2(probs))

def mac_to_bytes(mac_str):
    return [int(b, 16) for b in mac_str.split(":")]

def analyze_pool(pool):
    """Calcola le metriche per un singolo pool di MAC generati."""
    n = len(pool)
    unique = len(set(pool))
    overall_entropy = shannon_entropy(pool)
    max_entropy = math.log2(n)

    byte_matrix = np.array([mac_to_bytes(m) for m in pool])
    octet_entropy = [shannon_entropy(byte_matrix[:, i].tolist()) for i in range(6)]

    # Chi-quadro: uniformità di ogni ottetto su 256 valori possibili
    chi2_pvalues = []
    for i in range(6):
        obs_counts = np.bincount(byte_matrix[:, i], minlength=256)
        expected = np.full(256, n / 256)
        # chi2 richiede freq attese non troppo basse; con n piccolo il test è poco potente
        _, p = chisquare(obs_counts, expected)
        chi2_pvalues.append(p)

    return {
        "n": n,
        "unique": unique,
        "duplicate_rate": 1 - unique / n,
        "overall_entropy": overall_entropy,
        "max_entropy": max_entropy,
        "entropy_ratio": overall_entropy / max_entropy,
        "octet_entropy": octet_entropy,
        "chi2_pvalues": chi2_pvalues,
    }

# --- Generazione e raccolta risultati ---
rows = []
octet_rows = []
rng = np.random.default_rng(SEED)

for size in POOL_SIZES:
    for run in range(N_RUNS):
        pool = [FTFUtils.random_mac() for _ in range(size)]
        res = analyze_pool(pool)
        rows.append({
            "pool_size": size, "run": run,
            "unique": res["unique"], "duplicate_rate": res["duplicate_rate"],
            "overall_entropy": res["overall_entropy"],
            "max_entropy": res["max_entropy"],
            "entropy_ratio": res["entropy_ratio"],
        })
        for i, (h, p) in enumerate(zip(res["octet_entropy"], res["chi2_pvalues"])):
            octet_rows.append({"pool_size": size, "run": run, "octet": i,
                                "entropy": h, "chi2_pvalue": p})

df = pd.DataFrame(rows)
df_octet = pd.DataFrame(octet_rows)

# --- Tabella riassuntiva (da inserire in relazione) ---
summary = df.groupby("pool_size").agg(
    unique_mean=("unique", "mean"),
    duplicate_rate_mean=("duplicate_rate", "mean"),
    overall_entropy_mean=("overall_entropy", "mean"),
    overall_entropy_std=("overall_entropy", "std"),
    max_entropy=("max_entropy", "first"),
    entropy_ratio_mean=("entropy_ratio", "mean"),
).reset_index()
print(summary.to_string(index=False))
summary.to_csv("mac_pool_entropy_summary.csv", index=False)

octet_summary = df_octet.groupby(["pool_size", "octet"]).agg(
    entropy_mean=("entropy", "mean"),
    chi2_pvalue_mean=("chi2_pvalue", "mean"),
).reset_index()
octet_summary.to_csv("mac_pool_octet_entropy.csv", index=False)

# --- Grafico 1: entropia complessiva vs dimensione del pool ---
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(summary["pool_size"], summary["overall_entropy_mean"], marker="o", label="Entropia osservata")
ax.plot(summary["pool_size"], summary["max_entropy"], linestyle="--", color="gray", label=r"Entropia massima $\log_2(n)$")
ax.fill_between(summary["pool_size"],
                 summary["overall_entropy_mean"] - df.groupby("pool_size")["overall_entropy"].std().values,
                 summary["overall_entropy_mean"] + df.groupby("pool_size")["overall_entropy"].std().values,
                 alpha=0.2)
ax.set_xscale("log")
ax.set_xlabel("Dimensione del pool (numero di MAC generati)")
ax.set_ylabel("Entropia (bit)")
ax.set_title("Entropia del pool di MAC generato in stage 1 (MAC Presenting)")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("mac_pool_entropy_vs_size.pdf", bbox_inches="tight")

# --- Grafico 2: entropia per singolo ottetto ---
fig, ax = plt.subplots(figsize=(8, 5))
for size in POOL_SIZES:
    sub = octet_summary[octet_summary["pool_size"] == size]
    ax.plot(sub["octet"], sub["entropy_mean"], marker="o", label=f"n={size}")
ax.axhline(8, linestyle="--", color="gray", label="Massimo teorico (8 bit)")
ax.set_xlabel("Posizione dell'ottetto nell'indirizzo MAC")
ax.set_ylabel("Entropia media (bit)")
ax.set_xticks(range(6))
ax.set_title("Entropia per ottetto del pool di MAC")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("mac_pool_octet_entropy.pdf", bbox_inches="tight")

# --- Grafico 3: distribuzione dei valori del primo ottetto (controllo bit LAA/multicast) ---
pool_large = [FTFUtils.random_mac() for _ in range(10000)]
first_octets = [mac_to_bytes(m)[0] for m in pool_large]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(first_octets, bins=range(0, 257, 4), color="#457b9d", edgecolor="white")
ax.set_xlabel("Valore del primo ottetto (decimale)")
ax.set_ylabel("Frequenza")
ax.set_title("Distribuzione del primo ottetto su un pool di 10000 MAC")
plt.tight_layout()
plt.savefig("mac_pool_first_octet_hist.pdf", bbox_inches="tight")

plt.show()