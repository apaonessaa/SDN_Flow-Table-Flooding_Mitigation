#!/usr/bin/env python3
"""
compare_runs_light.py - confronto sintetico baseline vs FTFM sulle run di test_online.py.

Versione ridotta di compare_runs.py: poche metriche invece di ~45, scelte per
raccontare in modo leggibile il punto di forza principale di FTFM (detection/eviction
e Packet-In Blocker) e il suo costo (latenza, CPU, RAM), senza la copertura
esaustiva ma anche senza il rumore statistico di troppe metriche correlate.

Richiede report FTFM del controller con lease FTF -> MFR (colonne ftf_run, ftf_pred, mfr_run).
Riusa le utility di lettura/fasi di analyze_run.py.

Uso:
    python3 compare_runs_light.py --session logs/session_<id>.json
    python3 compare_runs_light.py logs/ftfm:<id> logs/baseline:<id> ...
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

import analyze_run as ar

NAN = float("nan")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _opt(d, name):
    return ar._read(os.path.join(d, name), False)


def tw_mean(iv):
    """Media pesata per durata su una lista di intervalli (s, e, valore)."""
    dur = sum(e - s for s, e, _ in iv)
    return sum((e - s) * x for s, e, x in iv) / dur if dur > 0 else NAN


def cum_diff(df, col, t0, t1):
    """Incremento di un contatore cumulativo tra t0 e t1 (interpolazione lineare)."""
    if df is None or df.empty or t1 <= t0:
        return NAN
    d = df.sort_values("ts")
    ts, v = d["ts"].values, d[col].astype(float).values
    return float(np.interp(t1, ts, v) - np.interp(t0, ts, v))


# ---------------------------------------------------------------------------
# Blocchi di metriche (solo l'essenziale)
# ---------------------------------------------------------------------------
def occupancy_metrics(flows, victim, size, ph, a, out, warns):
    """Efficacia sulla tabella + sopravvivenza delle flow valide/non valide."""
    occ = ar.occupancy(flows, victim, size)  # 'occ' = regole / dimensione tabella
    if occ.empty:
        warns.append("nessun campione di flow per lo switch vittima")
        return
    f0, f1 = ph["flood"]
    iv = ar.hold_intervals(occ, "occ", f0, f1)
    if not iv:
        warns.append("nessun campione di occupazione nel flood")
        return

    t_sat = next((s for s, e, x in iv if x >= a.thr), None)

    if t_sat is None:
        out["occ_above80_pct_post_sat"] = 0.0
        out["occ_full_pct_post_sat"] = 0.0
        warns.append("la tabella non ha mai raggiunto la soglia di saturazione nel flood")
    else:
        post = [(max(s, t_sat), e, x) for s, e, x in iv if e > t_sat]
        pdur = sum(e - s for s, e, _ in post)
        out["occ_above80_pct_post_sat"] = (100.0 * sum(e - s for s, e, x in post if x >= a.thr) / pdur
                                           if pdur else NAN)
        out["occ_full_pct_post_sat"] = (100.0 * sum(e - s for s, e, x in post if x >= 0.99) / pdur
                                        if pdur else NAN)

    d = flows[(flows["switch"] == victim) & (flows["flows_total"] >= 0)].sort_values("ts")
    val = pd.DataFrame({
        "ts": d["ts"].values,
        "v": d["flows_valid"].values.astype(float),
        "nv": (d["flows_total"].values - d["flows_valid"].values).astype(float),
    })
    ivv_pre = ar.hold_intervals(val, "v", *ph["pre"])
    ivv_fl = ar.hold_intervals(val, "v", f0, f1)
    ivn_fl = ar.hold_intervals(val, "nv", f0, f1)
    v_pre = tw_mean(ivv_pre) if ivv_pre else NAN
    v_fl = tw_mean(ivv_fl) if ivv_fl else NAN
    out["valid_flow_survival_pct"] = (100.0 * v_fl / v_pre) if v_pre and v_pre > 0 else NAN
    out["invalid_flow_mean_flood"] = tw_mean(ivn_fl) if ivn_fl else NAN

def latency_metrics(lat, ph, a, out, warns):
    if lat is None:
        warns.append("manca la latenza dei ping")
        return
    lat = lat[lat["src"] != lat["dst"]].copy()
    cache = {}

    def grp(s, d):
        if (s, d) not in cache:
            t = ar.touches_victim(s, d)
            cache[(s, d)] = None if t is None else ("victim" if t else "control")
        return cache[(s, d)]

    lat["grp"] = [grp(s, d) for s, d in zip(lat["src"], lat["dst"])]

    for phase, suf in (("flood", ""), ("benign", "_benign")):
        t0, t1 = ph[phase]
        for g in ("victim", "control"):
            sub = lat[(lat.grp == g) & (lat.ts >= t0) & (lat.ts < t1)]
            st = ar.lat_stats(sub, a.slow_ms)
            rx = pd.to_numeric(sub["rtt_ms"], errors="coerce").dropna().values
            out[f"ping_{g}_n{suf}"] = st["n"]
            out[f"ping_{g}_p95_ms{suf}"] = ar.quantile_inf(rx, .95) if len(rx) else NAN
            out[f"ping_{g}_p50_ms{suf}"] = st["p50_rx"]
            out[f"ping_{g}_loss_pct{suf}"] = st["loss"]
            out[f"ping_{g}_slow_loss_pct{suf}"] = st["slow"]
            if st["n"] < 30:
                warns.append(f"pochi ping {g} in fase {phase} (n={st['n']})")

        vp, cp = out.get(f"ping_victim_p95_ms{suf}", NAN), out.get(f"ping_control_p95_ms{suf}", NAN)
        out[f"ping_extra_p95_ms{suf}"] = (vp - cp) if not (math.isnan(vp) or math.isnan(cp)) else NAN
        vl, cl = out.get(f"ping_victim_loss_pct{suf}", NAN), out.get(f"ping_control_loss_pct{suf}", NAN)
        out[f"ping_extra_loss_pct{suf}"] = (vl - cl) if not (math.isnan(vl) or math.isnan(cl)) else NAN

def resource_metrics(res, acct, ph, out, warns):
    """CPU e RAM di Ryu nelle fasi flood e benigna."""
    if res is not None:
        ryu = _num(res[res["name"] == "ryu"].copy(), ["rss_mb"])
        for name in ("flood", "benign"):
            t0, t1 = ph[name]
            w = ryu[(ryu.ts >= t0) & (ryu.ts < t1)]
            cpu = w["cpu_pct"].dropna()
            out[f"ryu_cpu_pct_mean_{name}"] = float(cpu.mean()) if len(cpu) else NAN
            out[f"ryu_ram_max_mb_{name}"] = float(w["rss_mb"].max()) if len(w) else NAN
    else:
        warns.append("manca resources_<id>.csv")

    if acct is not None:
        d = acct[acct["name"] == "ryu"]
        for name in ("flood", "benign"):
            t0, t1 = ph[name]
            cpu_s = cum_diff(d, "user_s", t0, t1) + cum_diff(d, "sys_s", t0, t1)
            out[f"ryu_cpu_cores_mean_{name}"] = cpu_s / (t1 - t0) if t1 > t0 else NAN
    else:
        warns.append("manca cpuacct_<id>.csv")


REPORT_COLS = {"timestamp", "dpid", "ftf_detected", "ftf_run", "ftf_pred", "mfr_run",
               "n_malicious_rules", "n_malicious_real", "n_legit_rules", "n_legit_malicious",
               "n_eviction_msgs_total", "n_eviction_msgs_wildcard",
               "n_eviction_msgs_strict", "n_rules_wildcard", "n_collateral_real_wildcard"}

def detection_metrics(rep, ph, victim, out, warns):
    """Difesa FTF -> MFR nel flood e in fase benigna (per round) ed eviction nel flood.
    ftf_pred/ftf_run = FTF positiva/eseguita nel round; mfr_run = MFR eseguita nel round
    (cioe' lease attiva e switch non occupato)."""
    if rep is None or not REPORT_COLS <= set(rep.columns):
        warns.append("manca il report FTFM o ha colonne mancanti "
                     f"{sorted(REPORT_COLS - set(rep.columns)) if rep is not None else ''}")
        return
    rep = _num(rep.copy(), sorted(REPORT_COLS - {"dpid"}))
    vd = f"{int(victim[1:]):016x}"

    for name in ("benign", "flood"):
        t0, t1 = ph[name]
        r = rep[(rep.timestamp >= t0) & (rep.timestamp < t1) & (rep.dpid == vd)]
        runs = float(r.ftf_run.sum())
        out[f"mfr_active_pct_{name}"] = 100.0 * float((r.mfr_run == 1).mean()) if len(r) else NAN
        if name == "benign":
            out["mfr_flagged_rules_benign"] = float(r.n_malicious_rules.sum())
            out["ftf_fpr_benign"] = float(r.ftf_pred.sum()) / runs if runs else NAN
        else:
            pos_rate = float(r.ftf_pred.sum()) / runs if runs else NAN
            out["ftf_fnr_flood"] = (1.0 - pos_rate) if not math.isnan(pos_rate) else NAN

    fb = out.get("mfr_active_pct_benign", NAN)
    if not math.isnan(fb) and fb > 10:
        warns.append(f"difesa MFR attiva in fase benigna ({fb:.0f}% dei round): possibili falsi positivi FTF")

    t0, t1 = ph["flood"]
    r = rep[(rep.timestamp >= t0) & (rep.timestamp < t1) & (rep.dpid == vd)]
    dur = max(t1 - t0, 1e-9)
    n_wc_msgs = float(r.n_eviction_msgs_wildcard.sum())
    n_strict_msgs = float(r.n_eviction_msgs_strict.sum())
    n_wc_rules = float(r.n_rules_wildcard.sum())
    tot_m = float(r.n_malicious_rules.sum())
    tot_l = float(r.n_legit_rules.sum())
    out["mfr_fdr_flood"] = (float(r.n_malicious_real.sum()) / tot_m) if tot_m > 0 else NAN
    coll = (float(r["n_collateral_real_wildcard"].sum())
            if "n_collateral_real_wildcard" in r.columns else NAN)

    fp = float(r.n_malicious_real.sum())
    fn = float(r.n_legit_malicious.sum())
    tp = tot_m - fp
    tn = tot_l - fn
    out["mfr_fp_count_flood"] = fp
    out["mfr_fn_count_flood"] = fn
    out["mfr_fpr_flood"] = fp / (fp + tn) if (fp + tn) > 0 else NAN
    out["mfr_fnr_flood"] = fn / (fn + tp) if (fn + tp) > 0 else NAN
    out["collateral_wildcard_flood"] = coll
    out["legit_removed_flood"] = (float(r.n_malicious_real.sum()) + coll) if not math.isnan(coll) else NAN
    out["eviction_rate_per_s_flood"] = float(r.n_eviction_msgs_total.sum()) / dur
    out["evicted_rules_flood"] = n_wc_rules + n_strict_msgs
    out["evict_msgs_strict_flood"] = n_strict_msgs
    out["evict_msgs_wildcard_flood"] = n_wc_msgs
    out["rules_per_wildcard_msg_flood"] = n_wc_rules / n_wc_msgs if n_wc_msgs > 0 else NAN

def timing_metrics(rep, ph, victim, out, warns):
    """Tempo di estrazione feature (ogni round, FTF e MFR separati) e tempo di
    inferenza (solo nei round in cui e' stata effettivamente eseguita), nel flood
    e in fase benigna. Solo FTFM: il baseline non estrae feature ne' fa inferenza."""
    cols = ["prep_ftf_wall_s", "prep_mfr_wall_s", "infer_ftf_wall_s", "infer_mfr_wall_s",
            "ftf_run", "mfr_run"]
    if rep is None or not (set(cols) | {"timestamp", "dpid"}) <= set(rep.columns):
        warns.append("report senza colonne di timing ftf/mfr separate")
        return
    rep = _num(rep.copy(), cols)
    vd = f"{int(victim[1:]):016x}"
    rv = rep[rep.dpid == vd]

    for name in ("benign", "flood"):
        t0, t1 = ph[name]
        r = rv[(rv.timestamp >= t0) & (rv.timestamp < t1)]
        if r.empty:
            continue
        out[f"prep_ftf_ms_mean_{name}"] = float(r.prep_ftf_wall_s.mean()) * 1000
        out[f"prep_mfr_ms_mean_{name}"] = float(r.prep_mfr_wall_s.mean()) * 1000
        ri = r[r.ftf_run == 1]
        out[f"infer_ftf_ms_mean_{name}"] = float(ri.infer_ftf_wall_s.mean()) * 1000 if len(ri) else NAN
        rm = r[r.mfr_run == 1]
        out[f"infer_mfr_ms_mean_{name}"] = float(rm.infer_mfr_wall_s.mean()) * 1000 if len(rm) else NAN

def _delta(rep_d, col, t0, t1):
    """Incremento di un contatore cumulativo del controller tra t0 e t1."""
    d = rep_d.sort_values("timestamp")
    def at(t):
        s = d.loc[d.timestamp < t, col]
        return float(s.iloc[-1]) if len(s) else 0.0
    return at(t1) - at(t0)


def blocker_metrics(rep, ph, victim, out, warns):
    """Packet-In 'bloccati' dal blocker nel flood sullo switch vittima.
    Bloccato = nessun flow-mod e nessun apprendimento MAC, ma il pacchetto viene comunque inoltrato.
    Benigno = MAC sorgente e destinazione in REAL_MACS; malevolo = tutto il resto."""
    cols = ["n_blocked_pktin", "n_pktin_total", "n_pktin_real", "n_blocked_pktin_real",
            "n_pktin_atk", "n_blocked_pktin_atk", "n_real_pairs_seen", "n_real_pairs_blocked_cum",
            "n_blocked_pairs_real"]
    if rep is None or not (set(cols) | {"timestamp", "dpid"}) <= set(rep.columns):
        warns.append("report senza contatori del blocker")
        return
    rep = rep.copy()
    for c in cols:
        rep[c] = pd.to_numeric(rep[c], errors="coerce")
    if rep["n_pktin_real"].max() == 0:
        warns.append("n_pktin_real = 0: REAL_MACS non corrisponde ai MAC visti dal controller, "
                     "percentuali del blocker non affidabili")
        return
    vd = f"{int(victim[1:]):016x}"
    rv = rep[rep.dpid == vd]
    f0, f1 = ph["flood"]

    blk = _delta(rv, "n_blocked_pktin", f0, f1)
    blk_real = _delta(rv, "n_blocked_pktin_real", f0, f1)
    tot = _delta(rv, "n_pktin_total", f0, f1)
    tot_real = _delta(rv, "n_pktin_real", f0, f1)
    tot_mal = _delta(rv, "n_pktin_atk", f0, f1)
    blk_mal = _delta(rv, "n_blocked_pktin_atk", f0, f1)

    out["blocked_pktin_flood"] = blk
    out["benign_blocked_pct_flood"] = 100.0 * blk_real / tot_real if tot_real > 0 else NAN
    out["malicious_blocked_pct_flood"] = 100.0 * blk_mal / tot_mal if tot_mal > 0 else NAN

    rf = rv[(rv.timestamp >= f0) & (rv.timestamp < f1)]
    seen_end = float(rv.loc[rv.timestamp < f1, "n_real_pairs_seen"].max())
    new_blk = _delta(rv, "n_real_pairs_blocked_cum", f0, f1)
    out["real_pairs_blocked_pct_flood"] = 100.0 * new_blk / seen_end if seen_end > 0 else NAN
    out["real_pairs_blocked_mean_flood"] = (float(rf.n_blocked_pairs_real.mean())
                                           if len(rf) else NAN)


# ---------------------------------------------------------------------------
# Una run
# ---------------------------------------------------------------------------
def analyze_one(d, rid, a):
    meta, flows, lat, ev, res, rep, atk = ar.load_run(d, rid)
    victim = meta.get("victim_switch") or f"s{ar.VICTIM_SWITCH}"
    ar.VICTIM_SWITCH = int(victim[1:])
    if meta.get("host_switch"):
        ar.HOST_SWITCH = {h: int(s[1:]) for h, s in meta["host_switch"].items()}
    size = float(meta["flow_table_size"])
    warm = meta.get("warmup")
    skip = a.skip if warm is None else max(0.0, min(a.skip, float(warm) - 25.0))

    ph, complete, rc = ar.get_phases(ev, float(flows["ts"].max()), ar.attack_stages(atk), skip)
    ph["pre"] = (ph["benign"][0], ph["flood"][0])

    warns = []
    out = {"controller": meta.get("controller"), "run_id": rid, "complete": complete,
           "victim": victim}
    if not complete:
        warns.append("run incompleta")
    if rc not in (None, 0):
        warns.append(f"worker dell'attacco con codice {rc}")

    occupancy_metrics(flows, victim, size, ph, a, out, warns)
    latency_metrics(lat, ph, a, out, warns)

    acct = _opt(d, f"cpuacct_{rid}.csv")
    if acct is not None:
        acct = _num(acct, ["ts", "user_s", "sys_s"])
    resource_metrics(res, acct, ph, out, warns)
    if meta.get("controller") == "ftfm":          # il baseline non ha report
        detection_metrics(rep, ph, victim, out, warns)
        blocker_metrics(rep, ph, victim, out, warns)
        timing_metrics(rep, ph, victim, out, warns)

    out["avvisi"] = " | ".join(dict.fromkeys(warns)) if warns else "-"
    return out


# ---------------------------------------------------------------------------
# Le metriche: (sezione, chiave, etichetta, direzione: +1 piu'=meglio, -1 meno=meglio)
# Ordine scelto per mettere avanti i punti di forza di FTFM (detection/eviction/blocker,
# efficacia sulla tabella) e mostrare per ultimo il costo (latenza, CPU, RAM).
# Le etichette vengono troncate a 53 caratteri in render().
# ---------------------------------------------------------------------------
METRICS = [
    ("PUNTI DI FORZA - detection, eviction e blocker", None, None, None),
    ("", "mfr_active_pct_flood", "round di flood con MFR attiva [%]", +1),
    ("", "mfr_active_pct_benign", "round benigni con MFR attiva (falsi pos.) [%]", -1),
    ("", "mfr_flagged_rules_benign", "regole flaggate da MFR in fase benigna", -1),
    ("", "eviction_rate_per_s_flood", "evizioni/s nel flood (reattivita' alla saturazione)", +1),
    ("", "evicted_rules_flood", "regole evictate nel flood (totale)", 0),
    ("", "evict_msgs_strict_flood", "messaggi di eviction STRICT nel flood", 0),
    ("", "evict_msgs_wildcard_flood", "messaggi di eviction NON STRICT nel flood", 0),
    ("", "rules_per_wildcard_msg_flood", "regole per messaggio NON STRICT (media)", 0),
    ("", "collateral_wildcard_flood", "collaterale wildcard: regole legittime cancellate", -1),
    ("", "legit_removed_flood", "regole legittime rimosse (MFR + wildcard)", -1),
    ("", "blocked_pktin_flood", "Packet-In senza flow-mod (blocker) nel flood", 0),
    ("", "real_pairs_blocked_pct_flood", "% coppie MAC reali bloccate (su quelle viste)", -1),
    ("", "real_pairs_blocked_mean_flood", "coppie MAC reali bloccate in media nello stesso round", -1),
    ("", "benign_blocked_pct_flood", "% Packet-In benigni senza flow-mod (costo)", -1),
    ("", "malicious_blocked_pct_flood", "% Packet-In malevoli bloccati", +1),
    ("ERRORI DI CLASSIFICAZIONE - falsi positivi e falsi negativi", None, None, None),
    ("", "ftf_fpr_benign", "FTF: falsi positivi / esecuzioni (benigno)", -1),
    ("", "ftf_fnr_flood", "FTF: falsi negativi / esecuzioni (flood)", -1),
    ("", "mfr_fdr_flood", "MFR: regole flaggate che erano legittime [FDR] [%]", -1),
    ("", "mfr_fp_count_flood", "MFR: regole legittime flaggate per errore (conteggio)", -1),
    ("", "mfr_fn_count_flood", "MFR: regole malevole NON flaggate (conteggio)", -1),
    ("", "mfr_fpr_flood", "MFR: regole legittime flaggate per errore [FPR]", -1),
    ("", "mfr_fnr_flood", "MFR: regole malevole lasciate in tabella [FNR]", -1),
    ("EFFICACIA - stato della tabella e traffico legittimo", None, None, None),
    ("", "occ_above80_pct_post_sat", "% di tempo >=80% dopo la 1a saturazione", -1),
    ("", "occ_full_pct_post_sat", "% di tempo con tabella piena (>=99%)", -1),
    ("", "valid_flow_survival_pct", "flow valide: sopravvivenza flood/pre [%]", +1),
    ("", "invalid_flow_mean_flood", "flow non valide medie in tabella nel flood", -1),
    ("COSTO - latenza, CPU e RAM", None, None, None),
    ("", "ping_victim_n", "ping via vittima: campioni", 0),
    ("", "ping_victim_p95_ms", "ping via vittima, p95 [ms] (solo ricevuti)", -1),
    ("", "ping_victim_p50_ms", "ping via vittima, mediana [ms]", -1),
    ("", "ping_victim_loss_pct", "ping via vittima, perdita [%]", -1),
    ("", "ping_control_p95_ms", "ping via controllo, p95 [ms] (riferimento)", 0),
    ("", "ping_control_p50_ms", "ping via controllo, mediana [ms] (riferimento)", 0),
    ("", "ping_control_loss_pct", "ping via controllo, perdita [%] (riferimento)", 0),
    ("", "ryu_cpu_pct_mean_flood", "CPU% media di Ryu nel flood", -1),
    ("", "ryu_cpu_cores_mean_flood", "core medi di Ryu nel flood", -1),
    ("", "ryu_ram_max_mb_flood", "RAM massima di Ryu nel flood [MB]", -1),
    ("RIFERIMENTO - fase benigna (warmup, senza attacco)", None, None, None),
    ("", "ping_victim_n_benign", "ping via vittima: campioni (benigno)", 0),
    ("", "ping_victim_p95_ms_benign", "ping via vittima, p95 [ms] (benigno)", -1),
    ("", "ping_victim_p50_ms_benign", "ping via vittima, mediana [ms] (benigno)", -1),
    ("", "ping_victim_loss_pct_benign", "ping via vittima, perdita [%] (benigno)", -1),
    ("", "ping_control_p95_ms_benign", "ping via controllo, p95 [ms] (benigno)", -1),
    ("", "ping_control_p50_ms_benign", "ping via controllo, mediana [ms] (benigno)", -1),
    ("", "ping_control_loss_pct_benign", "ping via controllo, perdita [%] (benigno)", -1),
    ("", "ryu_cpu_pct_mean_benign", "CPU% media di Ryu (benigno)", -1),
    ("", "ryu_cpu_cores_mean_benign", "core medi di Ryu (benigno)", -1),
    ("", "ryu_ram_max_mb_benign", "RAM massima di Ryu (benigno) [MB]", -1),
    ("TEMPI - estrazione feature e inferenza (solo FTFM)", None, None, None),
    ("", "prep_ftf_ms_mean_flood", "estrazione feature FTF, media [ms] (flood)", -1),
    ("", "prep_mfr_ms_mean_flood", "estrazione feature MFR, media [ms] (flood)", -1),
    ("", "infer_ftf_ms_mean_flood", "inferenza FTF, media [ms] (solo round eseguiti)", -1),
    ("", "infer_mfr_ms_mean_flood", "inferenza MFR, media [ms] (solo round eseguiti)", -1),
    ("", "prep_ftf_ms_mean_benign", "estrazione feature FTF, media [ms] (benigno)", -1),
    ("", "prep_mfr_ms_mean_benign", "estrazione feature MFR, media [ms] (benigno)", -1),
    ("", "infer_ftf_ms_mean_benign", "inferenza FTF, media [ms] (round eseg., benigno)", -1),
    ("", "infer_mfr_ms_mean_benign", "inferenza MFR, media [ms] (round eseg., benigno)", -1),
]


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return NAN, NAN
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return float(lo), float(hi)


def f(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, (float, np.floating)) and math.isinf(x):
        return "inf"
    return f"{x:.4g}"


def summarize(df, a):
    rows, lines = [], []
    for sec, key, label, direction in METRICS:
        if key is None:
            lines.append(("H", sec))
            continue
        if key not in df.columns:
            continue
        r = {"metric": key, "label": label, "direction": direction}
        for c in ("baseline", "ftfm"):
            s = df.loc[df.controller == c, key].astype(float).dropna()
            r[f"{c}_n"] = len(s)
            r[f"{c}_median"] = s.median() if len(s) else NAN
            r[f"{c}_q1"] = s.quantile(.25) if len(s) else NAN
            r[f"{c}_q3"] = s.quantile(.75) if len(s) else NAN
        p = df.pivot_table(index="pair", columns="controller", values=key, aggfunc="first")
        r.update(pairs=0, diff_median=NAN, ci_lo=NAN, ci_hi=NAN)
        if {"ftfm", "baseline"} <= set(p.columns):
            diff = (p["ftfm"] - p["baseline"]).replace([np.inf, -np.inf], np.nan).dropna()
            r["pairs"] = len(diff)
            if len(diff):
                r["diff_median"] = float(diff.median())
                r["ci_lo"], r["ci_hi"] = boot_ci(diff.values, a.boot)
        rows.append(r)
        lines.append(("R", r))
    return pd.DataFrame(rows), lines


def render(df, lines, a):
    out = []
    n_by = df.groupby("controller").size().to_dict()
    out.append(f"RUN: {n_by}   coppie complete: {df.pair.nunique()}")
    if min(n_by.get("ftfm", 0), n_by.get("baseline", 0)) < 5:
        out.append("ATTENZIONE: meno di 5 run per controller, i numeri sono indicativi.")
    out.append("")
    hdr = (f"{'metrica':53s} {'baseline med [IQR]':>24s} {'ftfm med [IQR]':>24s} "
           f"{'Δ appaiato med [CI95]':>40s}")
    for kind, x in lines:
        if kind == "H":
            out += ["", f"== {x} ==", hdr]
            continue
        b = f"{f(x['baseline_median'])} [{f(x['baseline_q1'])}-{f(x['baseline_q3'])}]"
        t = f"{f(x['ftfm_median'])} [{f(x['ftfm_q1'])}-{f(x['ftfm_q3'])}]"
        dlt = (f"{f(x['diff_median'])} [{f(x['ci_lo'])}, {f(x['ci_hi'])}] n={x['pairs']}" if x["pairs"] else "-")
        out.append(f"{x['label'][:53]:53s} {b:>24s} {t:>24s} {dlt:>40s}")

    out += ["", "== AVVISI PER RUN =="]
    for _, r in df.sort_values(["pair", "controller"]).iterrows():
        out.append(f"  pair {r['pair']} {r['controller']:8s} {r['run_id']}: {r['avvisi']}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="<cartella>:<run_id>")
    ap.add_argument("--session", help="JSON scritto da test_online.py --pairs")
    ap.add_argument("--thr", type=float, default=0.8, help="soglia di saturazione (default 0.8)")
    ap.add_argument("--skip", type=float, default=30.0, help="scarto iniziale della fase benigna [s]")
    ap.add_argument("--slow-ms", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default="compare_light")
    a = ap.parse_args(argv)

    specs = []
    if a.session:
        with open(a.session) as fh:
            specs += json.load(fh)
    for s in a.runs:
        d, rid = s.rsplit(":", 1)
        specs.append({"dir": d, "rid": rid, "pair": None})

    rows = []
    for sp in specs:
        try:
            r = analyze_one(sp["dir"], str(sp["rid"]), a)
            r["pair"] = sp.get("pair")
            rows.append(r)
        except Exception as e:
            print(f"[ERRORE] {sp['dir']}:{sp['rid']}: {type(e).__name__}: {e}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    if df["pair"].isna().any():
        df["pair"] = df.groupby("controller").cumcount()
    df.to_csv(f"{a.out}_runs.csv", index=False)

    summ, lines = summarize(df, a)
    summ.to_csv(f"{a.out}_summary.csv", index=False)
    text = render(df, lines, a)
    with open(f"{a.out}_report.txt", "w") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\nFile: {a.out}_runs.csv  {a.out}_summary.csv  {a.out}_report.txt")


if __name__ == "__main__":
    main()