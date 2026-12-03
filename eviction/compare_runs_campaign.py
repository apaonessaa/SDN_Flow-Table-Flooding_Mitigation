#!/usr/bin/env python3
"""
compare_runs_campaign.py - analisi della campagna "attaccanti crescenti" (baseline vs FTFM).

Riusa da compare_runs_light.py (che resta invariato) i blocchi di metriche, la lista METRICS,
summarize() e render(). Cambia:
  * configurazione = (caso, profilo, A); le run A=0 (uniche, condivise) sono rilette in ogni (caso, profilo); le coppie baseline/FTFM sono appaiate per ripetizione;
  * switch bersaglio da meta["target_switches"]: caso 1 = s2, caso 2 = tutti. Le metriche per
    switch (occupazione, difesa, blocker, tempi) sono calcolate per ciascuno e poi aggregate:
    SOMMA per i conteggi (SUM_KEYS), MEDIA per percentuali e medie. Dettaglio per switch in
    <out>_perswitch.csv;
  * gruppi di ping: 'victim' = il percorso attraversa almeno uno switch bersaglio, 'control' = no.
    Topologia a stella (core = meta["core_switch"]). Nel caso 2 'control' e' vuoto: il riferimento
    e' la run A=0;
  * fasi dagli eventi: benigna = [benign_start+skip, attack_start], flood = [attack_start,
    attack_end]. Per A=0 la finestra ha la stessa durata dell'attacco (pausa).
    NB: il flood include quindi anche gli Stage 0/1, non solo lo Stage 2;
  * report: per (caso, profilo) una tabella di trend sulle metriche chiave (colonne = A,
    cella = mediana baseline / mediana FTFM), poi il dettaglio completo per ogni A.

Uso:
    python3 compare_runs_campaign.py --session logs/session_<id>.json
"""
import argparse
import json
import math
import os
import traceback
import warnings

import numpy as np
import pandas as pd

import analyze_run as ar
import compare_runs_light as L

NAN = float("nan")

SUM_KEYS = {"mfr_flagged_rules_benign", "eviction_rate_per_s_flood", "evicted_rules_flood",
            "evict_msgs_strict_flood", "evict_msgs_wildcard_flood", "collateral_wildcard_flood",
            "legit_removed_flood", "blocked_pktin_flood", "mfr_fp_count_flood",
            "mfr_fn_count_flood", "invalid_flow_mean_flood"}

KEY_METRICS = [
    ("valid_flow_survival_pct", "flow valide: sopravvivenza [%]"),
    ("invalid_flow_mean_flood", "flow non valide medie (flood)"),
    ("occ_full_pct_post_sat", "% tempo tabella piena post-sat."),
    ("occ_above80_pct_post_sat", "% tempo >=80% post-sat."),
    ("ping_victim_p95_ms", "ping via bersaglio p95 [ms]"),
    ("ping_victim_loss_pct", "ping via bersaglio, perdita [%]"),
    ("ping_extra_p95_ms", "extra p95 vs controllo [ms]"),
    ("mfr_active_pct_flood", "round flood con MFR attiva [%]"),
    ("legit_removed_flood", "regole legittime rimosse"),
    ("benign_blocked_pct_flood", "% Packet-In benigni bloccati"),
    ("ryu_cpu_cores_mean_flood", "core medi di Ryu (flood)"),
    ("ryu_ram_max_mb_flood", "RAM max di Ryu (flood) [MB]"),
]


# ---------------------------------------------------------------------------
def get_phases(d, rid, skip):
    ev = pd.read_csv(os.path.join(d, f"events_{rid}.csv"))
    marks, rc = {}, None
    for t, e in zip(ev["ts"], ev["event"]):
        e = str(e)
        if e.startswith("attack_worker_rc="):
            try:
                rc = int(e.split("=", 1)[1])
            except ValueError:
                rc = None
        else:
            marks[e] = float(t)
    if "benign_start" not in marks or "attack_start" not in marks:
        raise ValueError("eventi benign_start/attack_start mancanti")
    complete = all(k in marks for k in ("attack_end", "traffic_end"))
    b0, a0 = marks["benign_start"], marks["attack_start"]
    a1 = marks.get("attack_end", marks.get("traffic_end", a0))
    ph = {"benign": (min(b0 + skip, a0), a0), "flood": (a0, a1)}
    ph["pre"] = ph["benign"]
    return ph, complete, rc


def latency_metrics(lat, ph, a, out, warns, host_switch, core, targets):
    """Come compare_runs_light.latency_metrics, ma i gruppi victim/control seguono gli switch bersaglio."""
    if lat is None:
        warns.append("manca la latenza dei ping")
        return
    lat = lat[lat["src"] != lat["dst"]].copy()
    tset = set(targets)

    def grp(s, d):
        x, y = host_switch.get(s), host_switch.get(d)
        if x is None or y is None:
            return None
        path = {x} if x == y else {x, y, core}
        return "victim" if path & tset else "control"

    lat["grp"] = [grp(s, d) for s, d in zip(lat["src"], lat["dst"])]
    for phase, suf in (("flood", ""), ("benign", "_benign")):
        t0, t1 = ph[phase]
        for g in ("victim", "control"):
            sub = lat[(lat.grp == g) & (lat.ts >= t0) & (lat.ts < t1)]
            if sub.empty:
                out.update({f"ping_{g}_n{suf}": 0, f"ping_{g}_p95_ms{suf}": NAN,
                            f"ping_{g}_p50_ms{suf}": NAN, f"ping_{g}_loss_pct{suf}": NAN,
                            f"ping_{g}_slow_loss_pct{suf}": NAN})
                if g == "victim":
                    warns.append(f"nessun ping 'victim' in fase {phase}")
                continue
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


def aggregate(per_sw):
    keys = set().union(*[set(r) - {"switch"} for r in per_sw]) if per_sw else set()
    agg = {}
    for k in keys:
        vals = [float(r[k]) for r in per_sw if k in r and r[k] is not None and not math.isnan(float(r[k]))]
        agg[k] = (sum(vals) if k in SUM_KEYS else sum(vals) / len(vals)) if vals else NAN
    return agg


def analyze_one(d, rid, a, ref_case=None, ref_profile=None):
    """ref_case/ref_profile: per le run A=0 (condivise) -> riletta come riferimento di quel
    caso/profilo, con gli switch bersaglio di quel caso."""
    meta, flows, lat, _ev, res, rep, _atk = ar.load_run(d, rid)
    targets = meta.get("target_switches") or [meta.get("victim_switch") or "s2"]
    if ref_case is not None:
        meta = dict(meta, case=ref_case, profile=ref_profile)
        targets = ([meta.get("core_switch", "s2")] if ref_case == 1
                   else sorted(set((meta.get("host_switch") or {}).values())))
    size = float(meta["flow_table_size"])
    warm = meta.get("warmup")
    skip = a.skip if warm is None else max(0.0, min(a.skip, float(warm) - 25.0))
    ph, complete, rc = get_phases(d, rid, skip)

    warns = []
    out = {"controller": meta.get("controller"), "run_id": rid, "complete": complete,
           "case": meta.get("case"), "profile": meta.get("profile"),
           "attackers": int(meta.get("n_attackers", 0)), "att_pct": meta.get("attacker_pct", 0.0),
           "targets": ",".join(targets), "attack_duration_s": meta.get("attack_duration_s")}
    if not complete:
        warns.append("run incompleta")
    if rc not in (None, 0):
        warns.append(f"worker dell'attacco con codice {rc}")

    per_sw = []
    for sw in targets:
        o = {}
        L.occupancy_metrics(flows, sw, size, ph, a, o, warns)
        if meta.get("controller") == "ftfm":
            L.detection_metrics(rep, ph, sw, o, warns)
            L.blocker_metrics(rep, ph, sw, o, warns)
            L.timing_metrics(rep, ph, sw, o, warns)
        per_sw.append({"switch": sw, **o})
    out.update(aggregate(per_sw))

    latency_metrics(lat, ph, a, out, warns, meta.get("host_switch") or {},
                    meta.get("core_switch", "s2"), targets)
    acct = L._opt(d, f"cpuacct_{rid}.csv")
    if acct is not None:
        acct = L._num(acct, ["ts", "user_s", "sys_s"])
    L.resource_metrics(res, acct, ph, out, warns)

    out["avvisi"] = " | ".join(dict.fromkeys(warns)) if warns else "-"
    sw_rows = [{"controller": out["controller"], "run_id": rid, "case": out["case"],
                "profile": out["profile"], "attackers": out["attackers"], **r} for r in per_sw]
    return out, sw_rows


# ---------------------------------------------------------------------------
def trend_table(g):
    levels = sorted(g["attackers"].unique())
    pct = {A: float(g.loc[g.attackers == A, "att_pct"].iloc[0]) for A in levels}
    w = 22
    lines = ["cella = mediana baseline / mediana FTFM",
             f"{'metrica':36s}" + "".join(f"{'A=%d (p=%.0f%%)' % (A, pct[A]):>{w}s}" for A in levels)]
    for key, label in KEY_METRICS:
        if key not in g.columns:
            continue
        cells = []
        for A in levels:
            m = {}
            for c in ("baseline", "ftfm"):
                v = g[(g.attackers == A) & (g.controller == c)][key].astype(float).dropna()
                m[c] = v.median() if len(v) else NAN      # niente median() su serie vuote/tutte NaN
            cells.append(f"{L.f(m['baseline'])} / {L.f(m['ftfm'])}")
        lines.append(f"{label[:36]:36s}" + "".join(f"{c:>{w}s}" for c in cells))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="<cartella>:<run_id>")
    ap.add_argument("--session")
    ap.add_argument("--thr", type=float, default=0.8)
    ap.add_argument("--skip", type=float, default=30.0)
    ap.add_argument("--slow-ms", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default="compare_campaign")
    ap.add_argument("--trace-warnings", action="store_true",
                    help="mostra lo stack di ogni RuntimeWarning (e il traceback degli errori per run)")
    a = ap.parse_args(argv)
    if a.trace_warnings:
        warnings.simplefilter("always")

        def _show(message, category, filename, lineno, file=None, line=None):
            print(f"\n[WARNING] {category.__name__}: {message}")
            print("".join(traceback.format_stack(limit=8)[:-1]))
        warnings.showwarning = _show

    specs = []
    if a.session:
        with open(a.session) as fh:
            specs += json.load(fh)
    for s in a.runs:
        d, rid = s.rsplit(":", 1)
        specs.append({"dir": d, "rid": rid, "rep": None})

    configs = sorted({(sp["case"], sp["profile"]) for sp in specs if sp.get("case") and not sp.get("ref")})
    rows, sw_rows = [], []
    for sp in specs:
        # una run A=0 (ref) viene analizzata una volta per ogni (caso, profilo)
        variants = configs if sp.get("ref") else [(None, None)]
        for rc_, rp_ in variants:
            try:
                r, s = analyze_one(sp["dir"], str(sp["rid"]), a, rc_, rp_)
                r["pair"] = sp.get("rep")
                rows.append(r)
                sw_rows += s
            except Exception as e:
                print(f"[ERRORE] {sp['dir']}:{sp['rid']}: {type(e).__name__}: {e}")
                if a.trace_warnings:
                    traceback.print_exc()
    if not rows:
        return
    df = pd.DataFrame(rows)
    cfg = ["case", "profile", "attackers"]
    if df["pair"].isna().any():
        df["pair"] = df.groupby(cfg + ["controller"]).cumcount()
    df.to_csv(f"{a.out}_runs.csv", index=False)
    pd.DataFrame(sw_rows).to_csv(f"{a.out}_perswitch.csv", index=False)

    summaries, text = [], []
    for (case, prof), gcp in df.groupby(["case", "profile"]):
        text += ["", "#" * 100, f"# CASO {case} - profilo {prof}", "#" * 100, "",
                 trend_table(gcp)]
        for A, g in gcp.groupby("attackers"):
            summ, lines = L.summarize(g, a)
            summ.insert(0, "attackers", A)
            summ.insert(0, "profile", prof)
            summ.insert(0, "case", case)
            summaries.append(summ)
            text += ["", "-" * 100, f"CASO {case} | {prof} | A={A} (p={g.att_pct.iloc[0]:.0f}%) "
                     f"| switch bersaglio: {g.targets.iloc[0]}", L.render(g, lines, a)]
    pd.concat(summaries).to_csv(f"{a.out}_summary.csv", index=False)
    report = "\n".join(text)
    with open(f"{a.out}_report.txt", "w") as fh:
        fh.write(report + "\n")
    print(report)
    print(f"\nFile: {a.out}_runs.csv  {a.out}_perswitch.csv  {a.out}_summary.csv  {a.out}_report.txt")


if __name__ == "__main__":
    main()