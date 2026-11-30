#!/usr/bin/env python3
"""
analyze_sweep.py - analisi della campagna online sulle soglie tau di FTF.

Riusa analyze_run.py (fasi, lettura dei file) e compare_runs_light.py (metriche di tabella, ping,
risorse, collaterale). Aggiunge le metriche che servono a questo studio, calcolate dal report del
controller:
  - detection: primo positivo di FTF dall'inizio del flood (in secondi e in round), % di run rilevate;
  - falsi positivi in fase benigna: regole flaggate / regole osservate (confrontabile con normal_proxy_fpr);
  - costo: tempo di inferenza online di FTF e di MFR (round con una sola delle due).
Il collaterale (regole legittime rimosse, wildcard compresa) e le risorse di Ryu in fase flood e
benigna arrivano da compare_runs_light. Le run solo-benigne (FTFM e baseline) sono analizzate
anche per CPU, RAM e ping, così si confronta il costo di FTFM in assenza di attacco.

Tutte le metriche espresse come frazione sono percentuali (suffisso _pct).

Legge logs/sweep_session.json (scritto da run_tau_sweep.py). Scrive:
    logs/sweep_analysis_runs.csv       una riga per run
    logs/sweep_analysis_summary.csv    media e dev. standard per (modalità, profilo, punto)
Uso:
    python3 analyze_sweep.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

current = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(current)
sys.path.append(current)

import eviction.analyze_run as ar
import eviction.compare_runs_light as cl

NAN = float("nan")
SESSION_PATH = os.path.join(current, "logs", "sweep_session.json")
OUT_PREFIX = os.path.join(current, "logs", "sweep_analysis")
REPLAY_CSV = os.path.join(root, "models", "ftf_detector", "2_100", "threshold_sweep", "replay_pipeline.csv")
SKIP = 30.0   # scarto iniziale della fase benigna [s]

# metriche mostrate nella tabella delle run con attacco: (colonna, etichetta)
ATTACK_COLS = [
    ("detected_pct", "run con >=1 positivo FTF [%]"),
    ("t_first_ftf_pos_s", "1° positivo FTF dall'inizio flood [s]"),
    ("delay_rounds", "idem, in round"),
    ("t_first_eviction_s", "1a eviction dall'inizio flood [s]"),
    ("mal_removed", "regole malevole rimosse"),
    ("legit_removed_flood", "regole legittime rimosse (MFR + wildcard)"),
    ("collateral_wildcard_flood", "  di cui collaterale della wildcard"),
    ("occ_above80_pct_post_sat", "tempo con tabella >=80% dopo saturazione [%]"),
    ("valid_flow_survival_pct", "sopravvivenza flow valide [%]"),
    ("ping_victim_p95_ms", "ping via vittima p95 [ms]"),
    ("ping_victim_loss_pct", "ping via vittima perdita [%]"),
    ("infer_ms_ftf_only", "inferenza FTF online [ms]"),
    ("infer_ms_mfr_only", "inferenza MFR online [ms]"),
    ("ryu_cpu_cores_mean_flood", "core medi di Ryu nel flood"),
    ("ryu_cpu_cores_mean_benign", "core medi di Ryu in fase benigna"),
    ("ryu_ram_max_mb_flood", "RAM max di Ryu nel flood [MB]"),
    ("ryu_ram_max_mb_benign", "RAM max di Ryu in fase benigna [MB]"),
    ("benign_fpr_pct", "falsi positivi in fase benigna [% regole]"),
]
# metriche mostrate nella tabella delle run solo-benigne (FTFM e baseline)
BENIGN_COLS = [
    ("benign_fpr_pct", "regole flaggate / osservate [%]"),
    ("benign_ftf_pos_pct", "FTF positive / eseguite [%]"),
    ("benign_mfr_rounds", "round con MFR"),
    ("benign_flagged_rules", "regole flaggate (totale)"),
    ("benign_ftf_runs", "esecuzioni FTF"),
    ("ryu_cpu_pct_mean_benign", "CPU% media di Ryu"),
    ("ryu_cpu_cores_mean_benign", "core medi di Ryu"),
    ("ryu_ram_max_mb_benign", "RAM max di Ryu [MB]"),
    ("ping_victim_p95_ms_benign", "ping via vittima p95 [ms]"),
    ("ping_victim_loss_pct_benign", "ping via vittima perdita [%]"),
]
# metriche prese da compare_runs_light.analyze_one (assenti = NaN)
LIGHT_KEYS = [
    "occ_above80_pct_post_sat", "occ_full_pct_post_sat", "valid_flow_survival_pct",
    "ping_victim_p95_ms", "ping_victim_loss_pct", "ping_extra_p95_ms",
    "ping_victim_p95_ms_benign", "ping_victim_loss_pct_benign",
    "ryu_cpu_pct_mean_flood", "ryu_cpu_pct_mean_benign",
    "ryu_cpu_cores_mean_flood", "ryu_cpu_cores_mean_benign",
    "ryu_ram_max_mb_flood", "ryu_ram_max_mb_benign",
    "collateral_wildcard_flood", "legit_removed_flood", "mfr_active_pct_flood",
]


# ----------------------------------------------------------------------------
def _num(df):
    for c in df.columns:
        if c != "dpid":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def benign_stats(rv, t0, t1, size):
    """Falsi positivi nella fase benigna: regole flaggate da MFR / regole osservate nei round."""
    r = rv[(rv.timestamp >= t0) & (rv.timestamp < t1)]
    rules_obs = float((r.flow_table_occupancy * size).sum())   # occupancy = regole / dimensione tabella
    flagged = float(r.n_malicious_rules.sum())
    ftf_runs = float(r.ftf_run.sum())
    return {
        "benign_rounds": len(r),
        "benign_ftf_runs": ftf_runs,
        "benign_ftf_pos_pct": 100.0 * float(r.ftf_pred.sum()) / ftf_runs if ftf_runs else NAN,
        "benign_mfr_rounds": float((r.mfr_run == 1).sum()),
        "benign_flagged_rules": flagged,
        "benign_fpr_pct": 100.0 * flagged / rules_obs if rules_obs > 0 else NAN,
    }


def attack_stats(rv, ph, T):
    f0, f1 = ph["flood"]
    fl = rv[(rv.timestamp >= f0) & (rv.timestamp < f1)]
    pos = fl[fl.ftf_pred == 1]
    ev = fl[fl.n_eviction_msgs_total > 0]
    real_flagged = float(fl.n_malicious_real.sum())
    t_pos = (pos.timestamp.min() - f0) if len(pos) else NAN
    return {
        "detected_pct": 100.0 * int(len(pos) > 0),
        "t_first_ftf_pos_s": t_pos,
        "delay_rounds": t_pos / T if not math.isnan(t_pos) else NAN,
        "t_first_eviction_s": (ev.timestamp.min() - f0) if len(ev) else NAN,
        "mal_removed": float(fl.n_malicious_rules.sum()) - real_flagged,
        "lease_pct": 100.0 * float((fl.ftf_detected == 1).mean()) if len(fl) else NAN,
        "mfr_rounds_flood": float((fl.mfr_run == 1).sum()),
        "ftf_runs_flood": float(fl.ftf_run.sum()),
    }


def cost_stats(rv):
    """Tempo di inferenza per round: round con la sola FTF e round con la sola MFR."""
    ftf_only = rv[(rv.ftf_run == 1) & (rv.mfr_run == 0)]
    mfr_only = rv[(rv.mfr_run == 1) & (rv.ftf_run == 0)]
    n_rules = (mfr_only.n_malicious_rules + mfr_only.n_legit_rules) if len(mfr_only) else pd.Series(dtype=float)
    return {
        "infer_ms_ftf_only": float(ftf_only.infer_wall_s.mean() * 1000) if len(ftf_only) else NAN,
        "infer_ms_mfr_only": float(mfr_only.infer_wall_s.mean() * 1000) if len(mfr_only) else NAN,
        "mfr_only_rules_mean": float(n_rules.mean()) if len(n_rules) else NAN,
        "round_wall_p95_s": float(rv.round_wall_s.quantile(.95)) if len(rv) else NAN,
        "skipped_rounds": int(rv.skipped.sum()) if "skipped" in rv.columns else 0,
    }


def run_metrics(item, a):
    d, rid = item["dir"], str(item["rid"])
    meta, flows, lat, ev, res, rep, atk = ar.load_run(d, rid)
    size = float(meta["flow_table_size"])
    T = float(meta["idle_timeout"]) / float(meta["k_factor"])
    victim = meta.get("victim_switch") or "s2"
    vd = f"{int(victim[1:]):016x}"
    warm = meta.get("warmup")
    skip = SKIP if warm is None else max(0.0, min(SKIP, float(warm) - 25.0))
    ph, complete, rc = ar.get_phases(ev, float(flows["ts"].max()), ar.attack_stages(atk), skip)

    out = {k: item.get(k) for k in ("mode", "controller", "point", "tau", "profile", "rep")}
    out.update(run_id=rid, complete=complete, attack_rc=rc, T_round_s=T)
    warns = []
    if not complete:
        warns.append("run incompleta")
    if item.get("rc") not in (0, None):
        warns.append(f"test_online.py rc={item['rc']}")

    if item["controller"] == "ftfm":
        if rep is None:
            warns.append("manca il report del controller")
        else:
            rv = _num(rep[rep.dpid == vd].copy())
            out.update(benign_stats(rv, ph["benign"][0], ph["benign"][1], size))
            if item["mode"] == "attack":
                out.update(attack_stats(rv, ph, T))
            out.update(cost_stats(rv))
            if out["benign_ftf_runs"] == 0:
                warns.append("FTF mai eseguita in fase benigna (occupazione sotto la soglia del gate)")

    # metriche di compare_runs_light (tabella, ping, risorse, collaterale): per tutte le run, anche
    # quelle solo-benigne (la fase flood è vuota: restano le metriche della fase benigna)
    try:
        light = cl.analyze_one(d, rid, a)       # imposta anche le costanti di topologia di analyze_run
        out.update({k: light.get(k, NAN) for k in LIGHT_KEYS})
        if item["mode"] == "attack" and light.get("avvisi") not in (None, "-"):
            warns.append(light["avvisi"])
    except Exception as e:
        warns.append(f"analyze_one: {type(e).__name__}: {e}")
    out["avvisi"] = " | ".join(dict.fromkeys(warns)) if warns else "-"
    return out


# ----------------------------------------------------------------------------
def fmt(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "-"
    if len(s) == 1:
        return f"{s.iloc[0]:.3g}"
    return f"{s.mean():.3g}±{s.std():.2g}"


def summarize(df, mode, cols):
    sub = df[df["mode"] == mode].copy()
    if sub.empty:
        return None
    sub["tau_sort"] = pd.to_numeric(sub["tau"], errors="coerce").fillna(-1.0)   # baseline per prima
    rows = []
    for (prof, point), g in sub.groupby(["profile", "point"], dropna=False, sort=False):
        r = {"profilo": prof, "punto": point, "tau": g["tau_sort"].iloc[0], "n_run": len(g)}
        for c, label in cols:
            if c in g.columns:
                r[label] = fmt(g[c])
        rows.append(r)
    t = pd.DataFrame(rows).sort_values(["profilo", "tau"], na_position="first")
    return t.drop(columns=["tau"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=SESSION_PATH)
    ap.add_argument("--out", default=OUT_PREFIX)
    cli = ap.parse_args()

    a = argparse.Namespace(thr=0.8, gap=5.0, skip=SKIP, slow_ms=10.0, old_ping_ts=False, boot=1000)
    with open(cli.session) as f:
        session = [s for s in json.load(f) if s.get("rc") == 0]

    rows = []
    for item in session:
        try:
            rows.append(run_metrics(item, a))
        except Exception as e:
            print(f"[ERRORE] {item.get('point')} {item.get('rid')}: {type(e).__name__}: {e}")
    if not rows:
        raise SystemExit("Nessuna run analizzabile.")
    df = pd.DataFrame(rows)
    df.to_csv(f"{cli.out}_runs.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", None, "display.max_colwidth", 60)
    att = summarize(df, "attack", ATTACK_COLS)
    if att is not None:
        print("\n== RUN CON ATTACCO (media±dev.std per punto; 'run con >=1 positivo FTF' = % di run rilevate) ==")
        print(att.to_string(index=False))
    ben = summarize(df, "benign_only", BENIGN_COLS)
    if ben is not None:
        print("\n== RUN SOLO BENIGNE (falsi positivi e costo senza attacco; gate sull'occupazione disattivato) ==")
        print(ben.drop(columns=["profilo"]).to_string(index=False))

    # confronto online/offline per punto (il replay offline va rilanciato con gli stessi punti)
    if os.path.exists(REPLAY_CSV):
        off = pd.read_csv(REPLAY_CSV).set_index("point")
        comp = []
        for point in df.loc[df.controller == "ftfm", "point"].unique():
            on_a = df[(df.point == point) & (df["mode"] == "attack")]
            on_b = df[(df.point == point) & (df["mode"] == "benign_only")]
            o = off.loc[point] if point in off.index else None
            comp.append({
                "punto": point,
                "online: rilevata [%]": fmt(on_a["detected_pct"]) if "detected_pct" in on_a else "-",
                "online: ritardo [round]": fmt(on_a["delay_rounds"]) if "delay_rounds" in on_a else "-",
                "offline: ritardo [round]": f"{o['detection_delay_rounds_mean']:.3g}" if o is not None else "-",
                "online: FP benigno [% regole]": fmt(on_b["benign_fpr_pct"]) if "benign_fpr_pct" in on_b else "-",
                "offline: normal_proxy_fpr [%]": f"{100 * o['normal_proxy_fpr']:.3g}"
                if o is not None and "normal_proxy_fpr" in off.columns else "-",
            })
        print("\n== CONFRONTO ONLINE / OFFLINE ==")
        print(pd.DataFrame(comp).to_string(index=False))

    parts = {k: t for k, t in (("attack", att), ("benign_only", ben)) if t is not None}
    if parts:
        pd.concat(parts).to_csv(f"{cli.out}_summary.csv")
    print("\nAVVISI PER RUN")
    for _, r in df.iterrows():
        if r["avvisi"] != "-":
            print(f"  {r['mode']} {r['point']} {r['profile']} rep{r['rep']} {r['run_id']}: {r['avvisi']}")
    print(f"\nFile: {cli.out}_runs.csv  {cli.out}_summary.csv")


if __name__ == "__main__":
    main()
