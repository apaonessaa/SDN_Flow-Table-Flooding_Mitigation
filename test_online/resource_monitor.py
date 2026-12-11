"""
Monitor di CPU/RAM per i processi della simulazione (controller Ryu, OVS).
"""
import csv
import threading
import time
import os
import psutil

def find_ryu(popen):
    root = psutil.Process(popen.pid)
    match = None
    for p in [root] + root.children(recursive=True):
        try:
            if any("ryu-manager" in a or "ryu.cmd" in a for a in p.cmdline()):
                match = p
        except psutil.NoSuchProcess:
            pass
    return match or root

def find_by_name(name):
    for p in psutil.process_iter(["name"]):
        if p.info["name"] == name:
            return p
    return None

def pin_process(proc, cpus):
    for t in proc.threads():
        try:
            os.sched_setaffinity(t.id, cpus)
        except OSError:
            pass

class ResourceMonitor(threading.Thread):
    def __init__(self, procs, out_path, interval=0.5):
        super().__init__(daemon=True)
        self.procs = {n: p for n, p in procs.items() if p is not None}
        self.out_path = out_path
        self.interval = interval
        self._halt = threading.Event()

    def run(self):
        for p in self.procs.values():
            p.cpu_percent(None)
        psutil.cpu_percent(None)

        with open(self.out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts", "name", "cpu_pct", "rss_mb", "uss_mb", "threads"])
            nxt = time.time()
            while not self._halt.is_set():
                ts = time.time()
                for name, p in self.procs.items():
                    try:
                        m = p.memory_full_info()
                        w.writerow([ts, name, p.cpu_percent(None),
                                    round(m.rss / 2**20, 2), round(m.uss / 2**20, 2),
                                    p.num_threads()])
                    except psutil.NoSuchProcess:
                        pass
                # CPU totale della VM e RAM usata, per accorgersi di contese
                w.writerow([ts, "system", psutil.cpu_percent(None),
                            round(psutil.virtual_memory().used / 2**20, 2), "", ""])
                f.flush()
                nxt += self.interval
                self._halt.wait(max(0.0, nxt - time.time()))

    def stop(self):
        self._halt.set()
        if self.is_alive():
            self.join()
