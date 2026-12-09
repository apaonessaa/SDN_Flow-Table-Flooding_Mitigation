import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configurazione ---
FILES = {
    10:   "dataset_ftf_1793987224_2_10.csv",
    100:  "dataset_ftf_1793987224_2_100.csv",
    1000: "dataset_ftf_1793987224_2_1000.csv",
}
FEATURES = ["payload_entropy_mean", "payload_entropy_cv", "payload_size_entropy",
            "src_ip_entropy", "dst_ip_entropy", "src_mac_entropy", "dst_mac_entropy"]
LABELS = {0: "Benigno", 1: "Attacco"}
PALETTE = {"Benigno": "#2a9d8f", "Attacco": "#e63946"}
W_ORDER = [10, 100, 1000]

# --- Caricamento e unione ---
df = pd.concat(
    [pd.read_csv(f, usecols=FEATURES + ["label"]).assign(W=w) for w, f in FILES.items()],
    ignore_index=True,
)
df["Traffico"] = df["label"].map(LABELS)

# --- Figura 1: distribuzioni per W e traffico ---
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, feat in zip(axes.flat, FEATURES):
    sns.boxplot(data=df, x="W", y=feat, hue="Traffico", order=W_ORDER,
                hue_order=list(LABELS.values()), palette=PALETTE,
                showfliers=False, ax=ax)
    ax.set_title(feat)
    ax.set_xlabel(r"$W_{\mathrm{pkt-in}}$")
    ax.set_ylabel("Valore")
    ax.grid(alpha=0.3, axis="y")
    ax.get_legend().remove()
h, l = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].axis("off")
axes.flat[-1].legend(h, l, title="Traffico", loc="center", fontsize=12)
plt.tight_layout()
plt.savefig("entropy_boxplot_vs_W.pdf", bbox_inches="tight")

# --- Figura 2: media ± std al crescere di W ---
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, feat in zip(axes.flat, FEATURES):
    for name, color in PALETTE.items():
        g = (df[df["Traffico"] == name]
             .groupby("W")[feat].agg(["mean", "std"]).loc[W_ORDER])
        ax.plot(W_ORDER, g["mean"], marker="o", color=color, label=name)
        ax.fill_between(W_ORDER, g["mean"] - g["std"], g["mean"] + g["std"],
                        color=color, alpha=0.18)
    ax.set_xscale("log")
    ax.set_xticks(W_ORDER)
    ax.set_xticklabels([str(w) for w in W_ORDER])
    ax.set_title(feat)
    ax.set_xlabel(r"$W_{\mathrm{pkt-in}}$")
    ax.set_ylabel("Media ± std")
    ax.grid(alpha=0.3)
h, l = axes.flat[0].get_legend_handles_labels()
axes.flat[-1].axis("off")
axes.flat[-1].legend(h, l, title="Traffico", loc="center", fontsize=12)
plt.tight_layout()
plt.savefig("entropy_mean_vs_W.pdf", bbox_inches="tight")

plt.show()