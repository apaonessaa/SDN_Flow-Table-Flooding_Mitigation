from mininet.topo import Topo
from mininet.node import OVSSwitch
from mininet.log import info

BENIGN_HOSTS = {
    's1': ['h1', 'h2', 'h3'],
    's2': ['h4', 'h5', 'h6'],
    's3': ['h7', 'h8', 'h9'],
    's4': ['h10', 'h11', 'h12'],
    's5': ['h13', 'h14', 'h15'],
}
SWITCHES = list(BENIGN_HOSTS.keys())
CORE = 's2'

CASE_1 = 1
CASE_2 = 2

def distribute_attackers(case, n_attackers, target=CORE):
    """Return {switch: number of attackers attached to it}."""
    if case == CASE_1:
        return {target: n_attackers}
    if case == CASE_2:
        base, rem = divmod(n_attackers, len(SWITCHES)) # rem is always eq to 0
        return {s: base for s in SWITCHES}
    raise ValueError("case must be 1 or 2")

def attacker_percentage(case, n_attackers, target=CORE):
    """p = A / (A + B), with B local to the target switch (case 1) or global (case 2)."""
    b = len(BENIGN_HOSTS[target]) if case == CASE_1 else sum(len(h) for h in BENIGN_HOSTS.values())
    return n_attackers / (n_attackers + b)

class TestOnlineTopology(Topo):
    """
    Base topology (5 switches, 15 benign hosts) plus dynamically added attackers.

    case=1: all attackers attached to `target` switch (default s2).
    case=2: attackers distributed uniformly over s1..s5.

    Attackers are added AFTER all benign hosts, so the port numbers of the
    benign hosts are identical to the base topology for every value of A.
    """
    conn_hosts = ('h1', 'h15')
    ping_pairs = [
        ("h2","h8"),("h3","h9"),("h4","h12"),("h13","h11"),
        ("h12","h13"),("h5","h6"),("h7","h8")
    ]
    """
    ping_pairs = [
        ('h2','h3'), 
        ('h15','h14'), 
        ('h5','h6'),
        ('h9','h12'),
    ]
    """

    def __init__(self, case=CASE_1, n_attackers=0, target=CORE,
                 probes_per_switch=3, **kwargs):
        self.case = case
        self.n_attackers = n_attackers
        self.target = target
        self.probes_per_switch = probes_per_switch
        # filled by build()
        self.attackers = {}     # attacker name -> switch name
        self.attacker_ips = {}  # attacker name -> ip (no mask)
        self.attacker_dst = {}  # attacker name -> benign host on same switch (Stage 0 dst-ip)
        self.host_ips = {}      # benign host name -> ip
        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    def build(self):
        info("* Build Topology (case=%d, A=%d)\n" % (self.case, self.n_attackers))

        # Switches
        for s in SWITCHES:
            self.addSwitch(s, cls=OVSSwitch, protocols='OpenFlow14')
        self.addLink('s1', 's2')
        self.addLink('s2', 's3')
        self.addLink('s2', 's4')
        self.addLink('s2', 's5')

        # Benign hosts
        n = 1
        for s in SWITCHES:
            for h in BENIGN_HOSTS[s]:
                ip = '10.0.0.%d' % n
                self.addHost(h, ip=ip + '/24', mac='00:00:00:00:00:%02x' % n)
                self.host_ips[h] = ip
                self.addLink(h, s)
                n += 1
       
        for s, count in distribute_attackers(self.case, self.n_attackers, self.target).items():
            for i in range(count):
                name = 'a%d' % n
                ip = '10.0.0.%d' % n
                self.addHost(name, ip=ip + '/24', mac='02:00:00:00:00:%02x' % n)
                self.addLink(name, s)
                self.attackers[name] = s
                self.attacker_ips[name] = ip
                self.attacker_dst[name] = BENIGN_HOSTS[s][i] # no mod n_hosts in s because there are max n_hosts attackers per s! (CASE_2)
                n += 1

    # ------------------------------------------------------------------
    def target_switches(self):
        return [self.target] if self.case == CASE_1 else list(SWITCHES)

    def valid_macs(self):
        """MACs of real benign hosts (for the valid/total flow rule count)."""
        return ['00:00:00:00:00:%02x' % i for i in range(1, 16)]
