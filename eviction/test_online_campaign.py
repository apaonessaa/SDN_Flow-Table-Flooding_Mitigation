#!/usr/bin/python
"""
Campagna online: robustezza al crescere degli attaccanti (FTFM vs baseline).

Riusa da test_online.py (invariato) gli helper: EventLog, CounterSampler, SetupProbe,
host_switch_map, resolve_real_macs, plan_cpus, affinity_masks, ...

Topologia: 5 switch (s2 centrale), 15 host benigni, attaccanti a1.. aggiunti dopo.
  Caso 1: attacco a un solo switch (s2),   A in {1, 2, 3}      -> p = 25%, 40%, 50%
  Caso 2: attacco a tutti gli switch,      A in {5, 10, 15}    -> p = 25%, 40%, 50%
  A = 0 : riferimento senza attacco, UNICO per tutti i casi e profili (la rete e' identica).
          La fase "attacco" e' una pausa di durata = max(durata dell'attacco in tutte le run
          con A>0). L'analisi riusa le stesse run A=0 in ogni (caso, profilo), con gli
          switch bersaglio del caso (s2 nel caso 1, tutti nel caso 2).

Singola run:
    sudo python3 test_online_campaign.py --controller ftfm --case 1 --attackers 2 \
         --profile stealth --isolate
Campagna completa (alterna l'ordine ftfm/baseline a ogni ripetizione):
    sudo python3 test_online_campaign.py --campaign --cases 1,2 --profiles aggressive,stealth \
         --reps 3 --isolate

Per ogni run, in logs/<controller>/ (come prima) + per attaccante ftf_<id>_<attaccante>.csv.
ftf_<id>.csv e' la copia del file del primo attaccante (compatibilita' con analyze_run.py).
La sessione e' salvata in logs/session_<id>.json (salvataggio incrementale).
"""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
from time import time, sleep

import test_online as T                      # imposta anche sys.path (utils, ...)
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.log import setLogLevel, info
from mininet.cli import CLI

from utils.sim_utils import *                # start_controller, load_metadata, replay_worker, ...
from resource_monitor import ResourceMonitor, find_ryu, find_by_name, pin_process
from network_monitor import NetworkMonitor
from test_attack.ftf_attack import FTFAttack
from topology import TestOnlineTopology, CASE_1, CASE_2, CORE, attacker_percentage

current = T.current
ATTACKER_LEVELS = {CASE_1: [1, 2, 3], CASE_2: [5, 10, 15]}
PROFILES = {                                  # stessi valori della relazione
    "aggressive": dict(npkts=375, anp=10, anm=50),
    "stealth":    dict(npkts=375, anp=2,  anm=15),
}


# ---------------------------------------------------------------------------
def path_switches(a, b, core=CORE):
    """Switch attraversati tra due host (topologia a stella centrata su s2)."""
    return {a} if a == b else {a, b, core}


def build_probe_pairs(sw_of, targets, excluded, n_per_group, prng):
    """Coppie (src, dst, gruppo) per i probe di setup. 'victim' = il percorso attraversa
    almeno uno switch bersaglio; 'control' = non ne attraversa (nel caso 2 e' vuoto)."""
    tset = set(targets)
    hosts = [h for h in sw_of if h not in excluded]
    vic, ctl = [], []
    for a in hosts:
        for b in hosts:
            if a != b:
                (vic if path_switches(sw_of[a], sw_of[b]) & tset else ctl).append((a, b))
    vic = prng.sample(vic, min(n_per_group, len(vic)))
    ctl = prng.sample(ctl, min(n_per_group, len(ctl)))
    pairs = []
    for i in range(max(len(vic), len(ctl))):
        if i < len(vic):
            pairs.append((vic[i][0], vic[i][1], "victim"))
        if i < len(ctl):
            pairs.append((ctl[i][0], ctl[i][1], "control"))
    return pairs


def parse_args():
    ap = argparse.ArgumentParser(description="Campagna online FTF: attaccanti crescenti")
    ap.add_argument("--controller", choices=sorted(T.CONTROLLER_APPS), default="ftfm")
    ap.add_argument("--case", type=int, choices=(1, 2), default=1)
    ap.add_argument("--attackers", type=int, default=0, help="A totale (0 = riferimento)")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="aggressive")
    ap.add_argument("--attack-window", type=float, default=None,
                    help="solo A=0: secondi di pausa al posto dell'attacco")
    ap.add_argument("--pcap-dir", default="scenario_016", help="cartella in pcaps/ del traffico benigno")
    ap.add_argument("--no-cli", action="store_true")
    ap.add_argument("--idle", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=60.0)
    ap.add_argument("--tail", type=float, default=30.0)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--ft-threshold", type=float, default=0.8)
    ap.add_argument("--valid-match", choices=("src", "any"), default="src")
    ap.add_argument("--probe-pairs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=69)
    ap.add_argument("--real-macs", default=None)
    ap.add_argument("--controller-cpus", default=None)
    ap.add_argument("--ovs-cpus", default=None)
    ap.add_argument("--isolate", action="store_true")
    ap.add_argument("--run-id", type=int, default=None)
    # campagna
    ap.add_argument("--campaign", action="store_true")
    ap.add_argument("--cases", default="1,2")
    ap.add_argument("--profiles", default="aggressive,stealth")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=20.0)
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Una run
# ---------------------------------------------------------------------------
def main(args):
    case, n_att = args.case, args.attackers
    pcap_prefix = f"{current}/pcaps/{args.pcap_dir}/"
    topo = TestOnlineTopology(case=case, n_attackers=n_att)
    flow_table_size, idle_timeout, hard_timeout, k_factor = 250, 5, 10, 2
    prof = PROFILES[args.profile]
    npkts, anp, anm = prof["npkts"], prof["anp"], prof["anm"]
    targets = topo.target_switches()
    attackers = dict(topo.attackers)               # {nome: switch}
    info(f"Case {case}, A={n_att}, profile={args.profile} => npkts={npkts}, ANP={anp}, ANM={anm}, "
         f"targets={targets}\n")
    if n_att == 0 and args.attack_window is None:
        info("*** ATTENZIONE: A=0 senza --attack-window, uso 120 s\n")
        args.attack_window = 120.0

    log_path = f"{current}/logs/{args.controller}"
    os.makedirs(log_path, exist_ok=True)
    log_timestamp = args.run_id or int(time())
    P = lambda name: f"{log_path}/{name}_{log_timestamp}"

    ctl_cpus, ovs_cpus = T.plan_cpus(args)
    rest_cpus = None
    if ctl_cpus or ovs_cpus:
        rest = set(os.sched_getaffinity(0)) - (ctl_cpus or set()) - (ovs_cpus or set())
        if rest:
            os.sched_setaffinity(0, rest)
            rest_cpus = rest
        else:
            ctl_cpus = ovs_cpus = None

    controller = net = mon = net_mon = sampler = probe = None
    try:
        info("*** NETWORK (build)\n")
        net = Mininet(topo=topo,
                      controller=lambda name: RemoteController(name, ip='127.0.0.1', port=6653),
                      switch=OVSSwitch, autoStaticArp=True)

        sw_of = T.host_switch_map(net)
        legit = [h for h in net.hosts if h.name not in attackers]       # solo benigni
        real_macs = T.resolve_real_macs(net, legit, args.real_macs)
        info(f"*** REAL_MACS ({len(real_macs)}): {','.join(real_macs)}\n")

        controller_envs = {
            "REPORT_PATH": f"{P('report')}.txt",
            "FLOW_TABLE_SIZE": f"{flow_table_size}",
            "IDLE_TIMEOUT": f"{idle_timeout}",
            "HARD_TIMEOUT": f"{hard_timeout}",
            "K_FACTOR": f"{k_factor}",
            "MAX_COLLATERAL_PORT": "5",
            "LOG_LEVEL": args.log_level,
            "FLOW_TABLE_THRESHOLD": f"{args.ft_threshold}",
            "REAL_MACS": ",".join(real_macs),
            "MALLOC_ARENA_MAX": "2",
        }
        info(f"*** CONTROLLER ({args.controller})\n")
        controller = start_controller(controller_envs, log_path=f"{P('controller')}.log",
                                      app=T.CONTROLLER_APPS[args.controller], verbose=False)
        if controller.poll() is not None:
            raise RuntimeError(f"Il controller e' terminato subito (rc={controller.returncode})")
        if not wait_for_controller(port=6653, timeout=20):
            raise RuntimeError("Timeout: il controller non ascolta sulla porta 6653")

        ryu_proc = find_ryu(controller)
        if ctl_cpus and rest_cpus:
            pin_process(ryu_proc, ctl_cpus)

        meta = {
            "run_id": log_timestamp, "controller": args.controller,
            "case": case, "n_attackers": n_att,
            "attacker_pct": 100.0 * attacker_percentage(case, n_att) if n_att else 0.0,
            "attackers": attackers, "attacker_dst": dict(topo.attacker_dst),
            "target_switches": targets, "core_switch": CORE,
            "victim_switch": targets[0] if len(targets) == 1 else None,
            "attack_window_requested": args.attack_window,
            "flow_table_size": flow_table_size, "idle_timeout": idle_timeout,
            "hard_timeout": hard_timeout, "k_factor": k_factor,
            "npkts": npkts, "anp": anp, "anm": anm, "profile": args.profile,
            "idle_baseline_s": max(hard_timeout, args.idle),
            "pinning_requested": {"controller": sorted(ctl_cpus or []), "ovs": sorted(ovs_cpus or []),
                                  "rest": sorted(rest_cpus or [])},
            "controller_envs": controller_envs, "real_macs": real_macs,
            "controller_app": T.CONTROLLER_APPS[args.controller],
            "controller_app_sha1": T.file_sha1(T.CONTROLLER_APPS[args.controller]),
            "ryu_pid": ryu_proc.pid, "warmup": args.warmup, "tail": args.tail,
            "valid_match": args.valid_match, "pcap_dir": args.pcap_dir,
            "args": vars(args), "env": T.env_info(), "started": time(),
        }
        meta_path = f"{log_path}/meta_{log_timestamp}.json"
        T.write_json(meta_path, meta)

        info("*** NETWORK (start)\n")
        net.start()
        run_script(T.SET_FT_SIZE_PATH, {"SWITCHES": " ".join(sw.name for sw in net.switches),
                                        "FLOW_TABLE_SIZE": f"{flow_table_size}"})

        ovs_proc = find_by_name("ovs-vswitchd")
        if ovs_cpus and rest_cpus and ovs_proc is not None:
            pin_process(ovs_proc, ovs_cpus)

        probe_pairs = build_probe_pairs(sw_of, targets, set(attackers), args.probe_pairs,
                                        random.Random(args.seed))
        valid_macs = ([f"dl_src={h.MAC()}" for h in legit] if args.valid_match == "src"
                      else [h.MAC() for h in legit])

        metadata = load_metadata(pcap_prefix)
        offsets = metadata["offsets"]
        info(f"Traffic packet count: {metadata['packet_counts']}\n")
        procs, stop_event = {}, threading.Event()

        attacks = [FTFAttack(attacker=name, probe_dst=topo.attacker_dst[name],
                             npacket=npkts, added_new_packets=anp, added_new_macs=anm,
                             n=1, t_max=hard_timeout, net=net,
                             out_file=f"{P('ftf')}_{name}.csv", local_ip=True)
                   for name in attackers]

        h_src, h_dst = net.get(*topo.conn_hosts)
        wait_for_network(h_src, h_dst)

        mon = ResourceMonitor({"ryu": ryu_proc, "ovs": ovs_proc}, f"{P('resources')}.csv")
        net_mon = NetworkMonitor(net, label=args.controller,
                                 switches=[sw.name for sw in net.switches],
                                 ping_pairs=topo.ping_pairs, host_macs=valid_macs,
                                 out_prefix=P("network"), ping_interval=5.0)
        sampler = T.CounterSampler(net, {"ryu": ryu_proc, "ovs": ovs_proc},
                                   f"{P('portstats')}.csv", f"{P('cpuacct')}.csv")
        probe = T.SetupProbe(net, probe_pairs, f"{P('setup')}.csv", period=hard_timeout + 1)

        meta.update({"host_switch": sw_of, "ping_pairs": topo.ping_pairs,
                     "probe_pairs": probe_pairs, "probe_period_s": hard_timeout + 1,
                     "affinity_actual": {"main": sorted(os.sched_getaffinity(0)),
                                         "ryu": T.affinity_masks(ryu_proc),
                                         "ovs": T.affinity_masks(ovs_proc) if ovs_proc else None}})
        T.write_json(meta_path, meta)

        events = T.EventLog(f"{P('events')}.csv")
        mark = events.mark
        net_mon.start(); mon.start(); sampler.start()
        mark("idle_start")
        sleep(max(hard_timeout, args.idle))

        launch_time = time() + 1.0
        threads = []
        for h in net.hosts:
            if h.name in attackers:
                continue
            pcap_file = f"{pcap_prefix}traffic_{h.IP().replace('.', '_')}.pcap"
            threads.append(threading.Thread(
                target=replay_worker,
                args=(h, pcap_file, launch_time, -1, offsets.get(h.IP(), 0.0), procs, stop_event)))

        t0 = time()
        mark("benign_start")
        for t in threads:
            t.start()
        probe.start()
        sleep(args.warmup)

        # --- fase di attacco (o pausa di riferimento se A=0) ---------------------------
        mark("attack_start")
        t_a0 = time()
        if attacks:
            for at in attacks:
                at.start()
            for at in attacks:
                at.join()
        else:
            info(f"*** A=0: nessun attacco, finestra di riferimento {args.attack_window:.0f} s\n")
            sleep(args.attack_window)
        attack_duration = time() - t_a0
        mark("attack_end")
        rcs = [r if isinstance(r, int) else 1 for r in (at.returncode for at in attacks)]
        mark(f"attack_worker_rc={max(rcs, default=0)}")
        if attacks:                                    # compatibilita' con analyze_run.py
            try:
                shutil.copyfile(f"{P('ftf')}_{next(iter(attackers))}.csv", f"{P('ftf')}.csv")
            except OSError:
                pass

        sleep(args.tail)
        kill_replay_traffic(procs, stop_event)
        for t in threads:
            t.join(timeout=5)
        mark("traffic_end")
        info(f"*** END TRAFFIC: durata sessione {math.ceil(time() - t0)} s\n")

        meta.update({"ended": time(), "attack_rcs": rcs,
                     "attack_duration_s": round(attack_duration, 1),
                     "affinity_end": {"ryu": T.affinity_masks(ryu_proc),
                                      "ovs": T.affinity_masks(ovs_proc) if ovs_proc else None}})
        T.write_json(meta_path, meta)

        probe.stop(); sampler.stop(); mon.stop(); net_mon.stop()
        if not args.no_cli:
            CLI(net)
    finally:
        for m in (probe, sampler, net_mon, mon):
            if m is not None:
                m.stop()
        sleep(30)
        if net is not None:
            net.stop()
        if controller is not None:
            stop_controller(controller)
        subprocess.run(['sudo', 'mn', '-c'], capture_output=True)


# ---------------------------------------------------------------------------
# Campagna
# ---------------------------------------------------------------------------
def orchestrate(args):
    session_id = int(time())
    session_path = f"{current}/logs/session_{session_id}.json"
    os.makedirs(os.path.dirname(session_path), exist_ok=True)
    pass_args = ["--no-cli", "--idle", str(args.idle), "--warmup", str(args.warmup),
                 "--tail", str(args.tail), "--log-level", args.log_level,
                 "--ft-threshold", str(args.ft_threshold), "--valid-match", args.valid_match,
                 "--probe-pairs", str(args.probe_pairs), "--seed", str(args.seed),
                 "--pcap-dir", args.pcap_dir]
    for flag, val in (("--controller-cpus", args.controller_cpus), ("--ovs-cpus", args.ovs_cpus),
                      ("--real-macs", args.real_macs)):
        if val:
            pass_args += [flag, val]
    if args.isolate:
        pass_args.append("--isolate")

    runs = []

    def run_one(ctl, case, prof, A, rep, pos, window=None):
        rid = int(time())
        info(f"\n*** CAMPAGNA: caso {case}, {prof}, A={A}, rep {rep + 1}/{args.reps}, {ctl} (id {rid})\n")
        cmd = [sys.executable, os.path.abspath(__file__), "--controller", ctl, "--run-id", str(rid),
               "--case", str(case), "--profile", prof, "--attackers", str(A)] + pass_args
        if window is not None:
            cmd += ["--attack-window", str(window)]
        rc = subprocess.run(cmd).returncode
        dur = None
        try:
            with open(f"{current}/logs/{ctl}/meta_{rid}.json") as fh:
                dur = json.load(fh).get("attack_duration_s")
        except (OSError, ValueError):
            pass
        runs.append({"controller": ctl, "dir": f"{current}/logs/{ctl}", "rid": rid, "case": case,
                     "profile": prof, "attackers": A, "rep": rep, "pos": pos, "rc": rc,
                     "ref": A == 0,
                     "attack_duration_s": dur})
        T.write_json(session_path, runs)             # salvataggio incrementale
        sleep(args.cooldown)
        return dur if rc == 0 else None

    cases = [int(c) for c in args.cases.split(",")]
    profiles = [p.strip() for p in args.profiles.split(",")]
    durations = []
    for case in cases:
        for prof in profiles:
            for A in ATTACKER_LEVELS[case]:
                for rep in range(args.reps):
                    order = ["ftfm", "baseline"] if rep % 2 == 0 else ["baseline", "ftfm"]
                    for pos, ctl in enumerate(order):
                        d = run_one(ctl, case, prof, A, rep, pos)
                        if d:
                            durations.append(d)

    # A=0: senza attacco la run e' identica per tutti i casi e profili -> una sola serie,
    # con finestra = massima durata di attacco osservata in tutta la campagna.
    # (case/profile passati al figlio sono fittizi; l'analisi la riusa per ogni configurazione.)
    window = math.ceil(max(durations)) if durations else 120
    if not durations:
        info("*** ATTENZIONE: nessuna durata di attacco disponibile, finestra A=0 = 120 s\n")
    info(f"*** Riferimento A=0 (unico): finestra {window} s\n")
    for rep in range(args.reps):
        order = ["ftfm", "baseline"] if rep % 2 == 0 else ["baseline", "ftfm"]
        for pos, ctl in enumerate(order):
            run_one(ctl, cases[0], profiles[0], 0, rep, pos, window=window)

    info(f"*** CAMPAGNA terminata. Sessione: {session_path}\n")
    try:
        import compare_runs_campaign
        compare_runs_campaign.main(["--session", session_path,
                                    "--out", f"{current}/logs/compare_{session_id}"])
    except ImportError:
        info("*** compare_runs_campaign.py non trovato: lancialo a mano con --session\n")


if __name__ == '__main__':
    setLogLevel('info')
    _args = parse_args()
    if _args.campaign:
        orchestrate(_args)
    else:
        main(_args)