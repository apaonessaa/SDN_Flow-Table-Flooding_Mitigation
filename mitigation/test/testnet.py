#!/usr/bin/python
import threading
import subprocess
import math
import csv
from time import time, sleep
from mininet.net import Mininet
from mininet.topo import Topo
from mininet.node import RemoteController, OVSSwitch
from mininet.log import setLogLevel, info
from mininet.cli import CLI

# Modules loader
import sys
import os
current = os.path.dirname(os.path.realpath(__file__))
parent = os.path.dirname(current)
root = os.path.dirname(parent)
sys.path.append(root)

from utils.sim_utils import *
from attack.ftf_attack import FTFAttack

import random
rng = random.Random(67)

class CustomTopo(Topo):
    "Custom Topology Network"
    def build(self):
        info("* Build Topology\n")
        # Switch
        s1 = self.addSwitch('s1', cls=OVSSwitch, protocols='OpenFlow14')
        # Hosts
        h1 = self.addHost('h1', ip='10.0.0.1/24', mac='00:00:00:00:00:01')
        h2 = self.addHost('h2', ip='10.0.0.2/24', mac='00:00:00:00:00:02')
        h3 = self.addHost('h3', ip='10.0.0.3/24', mac='00:00:00:00:00:03')
        h4 = self.addHost('h4', ip='10.0.0.4/24', mac='00:00:00:00:00:04')
        h5 = self.addHost('h5', ip='10.0.0.5/24', mac='00:00:00:00:00:05')
        self.addLink(h1, s1)
        self.addLink(h2, s1)
        self.addLink(h3, s1)
        self.addLink(h4, s1)
        self.addLink(h5, s1)

SET_FT_SIZE_PATH = root + "/config/set_ft_size.sh"

def main() -> None:
    pcap_prefix = current + "/pcaps/"
    topo = CustomTopo()
    flow_table_size = 10
    hard_timeout = 3
    idle_timeout = 4
    
    info("*** NETWORK\n")
    try:
        net = Mininet(
            topo=topo,
            controller=lambda name: RemoteController(name, ip='127.0.0.1', port=6653),
            switch=OVSSwitch,
            autoStaticArp=True
        )
        net.start()

        info("*** NETWORK CONFIG\n")
        ft_envs = {
            "SWITCHES": " ".join([sw.name for sw in net.switches]),
            "FLOW_TABLE_SIZE": f"{flow_table_size}",
        }
        run_script(SET_FT_SIZE_PATH, ft_envs)
            
        info("*** START TRAFFIC\n")
        metadata = load_metadata(pcap_prefix)
        offsets = metadata["offsets"]
        original_capture_duration = metadata["original_capture_duration"]
        packet_counts = metadata["packet_counts"]

        launch_time = time() + 1.0
        procs = {}
        stop_event = threading.Event()
        threads = []

        for h in net.hosts:
            if h.name != 'h5':
                ip = h.IP()
                pcap_file = f"{pcap_prefix}traffic_{ip.replace('.', '_')}.pcap"
                offset = offsets.get(ip, 0.0)
                t = threading.Thread(
                    target=replay_worker,
                    args=(h, pcap_file, launch_time, -1, offset, procs, stop_event),
                    daemon=True,
                )
                threads.append(t)

        attack = FTFAttack(
            attacker='h5',
            probe_dst='h1',
            npacket=300,
            added_new_packets=10,
            added_new_macs=50,
            n=10,
            t_max=30,
            net=net,
            local_ip=True,
        )

        for t in threads:
            t.start()        
        attack.start()

        attack.join()
        stop_event.set()
        kill_replay_traffic(procs, stop_event)
        for t in threads:
            t.join(timeout=5)
    finally:
        net.stop()

if __name__ == '__main__':
    setLogLevel('info')
    main()
