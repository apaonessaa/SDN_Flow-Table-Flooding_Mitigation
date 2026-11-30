#!/usr/bin/env python3
"""
Orchestratore della campagna online sulle soglie tau di FTF.

Lancia test_online.py (una run per volta, come fa già orchestrate()) per ogni combinazione di
punto di FTF x profilo d'attacco x ripetizione, più le run di baseline e le run solo-benigne,
in ORDINE CASUALE (la deriva della VM non si accumula su un solo punto). Tutti i punti sono
trattati allo stesso modo: stessi profili, stesse ripetizioni, e una run solo-benigna per ognuno
(anche dove offline l'FPR è 0).

La sessione viene salvata dopo ogni run in logs/sweep_session.json; rilanciando lo script si
riprende da dove si era interrotto (le run già completate con rc=0 vengono saltate).

Uso (come test_online.py, serve sudo):
    sudo python3 run_tau_sweep.py
Analisi: python3 analyze_sweep.py
"""
import json
import os
import random
import subprocess
import sys
from time import sleep, time

current = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(current)

# ----------------------------------------------------------------------------
# Configurazione
# ----------------------------------------------------------------------------
TEST_ONLINE = os.path.join(current, "test_online.py")
SESSION_PATH = os.path.join(current, "logs", "sweep_session.json")
TAU_JSON = os.path.join(root, "models", "ftf_detector", "2_100", "threshold_sweep", "selected_tau.json")

POINTS = None                          # None = tutti i punti di selected_tau.json; oppure lista di nomi
EXTRA_TAUS = {"tau_0.80": 0.80}        # punti aggiuntivi non presenti in selected_tau.json
PROFILES = ["aggressive", "stealth"]
REPS = 1                               # ripetizioni per (punto, profilo)
BENIGN_ONLY_REPS = 1                   # run solo-benigne per punto (falsi positivi senza attacco)

WARMUP = 60                            # s di solo traffico benigno prima dell'attacco
TAIL = 30                              # s dopo la fine dell'attacco
BENIGN_ONLY_WARMUP = 300               # durata della run solo-benigna
COOLDOWN = 20                          # pausa tra le run
SEED = 69


# ----------------------------------------------------------------------------
def build_plan():
    with open(TAU_JSON) as f:
        taus = {k: v for k, v in json.load(f).items() if v is not None}
    taus.update(EXTRA_TAUS)
    names = list(taus) if POINTS is None else list(POINTS) + [p for p in EXTRA_TAUS if p not in POINTS]
    missing = [p for p in names if p not in taus]
    if missing:
        raise SystemExit(f"Punti non presenti in {TAU_JSON}: {missing}")

    plan = []
    for prof in PROFILES:
        for rep in range(REPS):
            plan.append(dict(mode="attack", controller="baseline", point="baseline", tau=None,
                             profile=prof, rep=rep))
            for p in names:
                plan.append(dict(mode="attack", controller="ftfm", point=p, tau=taus[p],
                                 profile=prof, rep=rep))
    for p in names:
        for rep in range(BENIGN_ONLY_REPS):
            plan.append(dict(mode="benign_only", controller="ftfm", point=p, tau=taus[p],
                             profile=None, rep=rep))
    for rep in range(BENIGN_ONLY_REPS):      # riferimento di costo (CPU, RAM, ping) senza difesa
        plan.append(dict(mode="benign_only", controller="baseline", point="baseline", tau=None,
                         profile=None, rep=rep))
    random.Random(SEED).shuffle(plan)
    return plan


def key(item):
    return (item["mode"], item["point"], item["profile"], item["rep"])


def command(item, rid):
    cmd = [sys.executable, TEST_ONLINE, "--controller", item["controller"], "--run-id", str(rid),
           "--no-cli", "--isolate", "--seed", str(SEED)]
    if item["mode"] == "attack":
        cmd += ["--warmup", str(WARMUP), "--tail", str(TAIL), "--profile", item["profile"]]
    else:  # solo benigno; FTF valutata a ogni round (gate sull'occupazione disattivato)
        cmd += ["--benign-only", "--warmup", str(BENIGN_ONLY_WARMUP), "--tail", "5",
                "--ft-threshold", "0.0"]
    if item["tau"] is not None:
        cmd += ["--ftf-tau", str(item["tau"])]
    return cmd


def main():
    os.makedirs(os.path.dirname(SESSION_PATH), exist_ok=True)
    done = []
    if os.path.exists(SESSION_PATH):
        with open(SESSION_PATH) as f:
            done = json.load(f)
    done_keys = {key(d) for d in done if d.get("rc") == 0}

    plan = [p for p in build_plan() if key(p) not in done_keys]
    n_att = sum(p["mode"] == "attack" for p in plan)
    print(f"*** {len(plan)} run da eseguire ({n_att} con attacco, {len(plan) - n_att} solo benigne); "
          f"{len(done_keys)} già completate.")

    for i, item in enumerate(plan, 1):
        rid = int(time())
        print(f"\n*** [{i}/{len(plan)}] {item['mode']} | {item['point']} | {item['profile']} | rep {item['rep']} "
              f"| id {rid}", flush=True)
        rc = subprocess.run(command(item, rid)).returncode
        done = [d for d in done if key(d) != key(item)]            # una ripetizione fallita viene sostituita
        done.append({**item, "rid": rid, "rc": rc, "dir": f"{current}/logs/{item['controller']}"})
        with open(SESSION_PATH, "w") as f:
            json.dump(done, f, indent=2)
        sleep(COOLDOWN)

    print(f"\n*** Campagna terminata. Sessione: {SESSION_PATH}")


if __name__ == "__main__":
    main()