"""Scenario, network, noise and attack parameters for PyCPS-IDS.

Every number used in the paper's tables is defined here, so the tables can be generated from this file.
"""
from dataclasses import dataclass, field, replace

WINDOW_S = 10.0            # feature window (s)
SIM_MINUTES = 90           # simulated time per run
ATTACK_FROM_MIN = 25       # first attack start (leaves >= 25 min of history for replay)


@dataclass(frozen=True)
class Scenario:
    name: str
    n_intersections: int
    n_devices: int
    n_gateways: int


SCENARIOS = {
    "small": Scenario("small", 4, 40, 1),
    "corridor": Scenario("corridor", 12, 120, 3),
    "medium": Scenario("medium", 16, 200, 4),
}


@dataclass(frozen=True)
class NetLevel:
    name: str
    link_delay_ms: tuple      # (low, high) mean one-way delay device -> gateway, drawn per link
    link_loss: float          # per-packet loss device -> gateway
    backhaul_delay_ms: tuple  # gateway -> cloud
    backhaul_loss: float
    outage_rate_per_h: float  # backhaul outages (cloud unreachable) per hour
    outage_s: tuple           # outage duration range


NET_LEVELS = {
    "mild": NetLevel("mild", (20, 40), 0.01, (30, 60), 0.005, 0.0, (0, 0)),
    "moderate": NetLevel("moderate", (40, 80), 0.04, (60, 120), 0.02, 1.0, (20, 60)),
    "severe": NetLevel("severe", (80, 120), 0.08, (100, 200), 0.08, 4.0, (30, 120)),
}


@dataclass(frozen=True)
class NoiseLevel:
    name: str
    sigma: tuple              # multiplicative Gaussian sensor noise range (per device)
    dropout: float            # probability a reading is missing (packet not sent)
    stuck_rate_per_h: float   # stuck-at episodes per device per hour
    stuck_s: tuple
    jitter_s: float           # max timestamp jitter (uniform +-)
    jitter_frac: float        # share of packets with jitter


NOISE_LEVELS = {
    "clean": NoiseLevel("clean", (0.03, 0.03), 0.0, 0.0, (0, 0), 0.0, 0.0),
    "messy": NoiseLevel("messy", (0.03, 0.07), 0.02, 0.5, (5, 15), 0.0, 0.0),   # no jitter: no feature reads timestamps
}


@dataclass(frozen=True)
class GatewayParams:
    queue_capacity: tuple = (25, 100)      # packets, drawn per gateway
    headroom: float = 2.0                  # service rate = headroom x nominal offered load
    pkt_bytes: tuple = (40, 60)


ATTACK_TYPES = ("dos", "spoof", "replay", "fdi")
INTENSITIES = ("low", "medium", "high")

ATTACK_SPECS = {   # duration (s), number of targets (per district), intensity parameters
    "dos": dict(duration=(30, 180), targets=(5, 15),
                rate_mult={"low": (2, 3), "medium": (3, 5), "high": (5, 8)}),
    # spoofing: the attacker transmits on the victim's own link, jams the victim, and continues its sequence numbers;
    # intensity sets how far the injected values depart from the victim's true reading
    "spoof": dict(duration=(45, 120), targets=(1, 3),
                  mode={"low": "copy", "medium": "bias", "high": "payload"}, bias=(0.15, 0.25)),
    # replay: intensity sets the age of the replayed readings
    "replay": dict(duration=(60, 200), targets=(10, 20),
                   offset_min={"low": (5, 10), "medium": (10, 20), "high": (20, 25)}),
    "fdi": dict(duration=(20, 90), targets=(5, 10),
                bias={"low": (0.05, 0.10), "medium": (0.15, 0.25), "high": (0.40, 0.60)}),
}
EPISODES_PER_DISTRICT = 8
MULTISTAGE_FRAC = 0.2     # share of FDI episodes followed by a replay on the same targets


@dataclass(frozen=True)
class RunConfig:
    scenario: Scenario
    seed: int
    net: NetLevel = NET_LEVELS["moderate"]
    noise: NoiseLevel = NOISE_LEVELS["clean"]
    gw: GatewayParams = field(default_factory=GatewayParams)
    sim_minutes: int = SIM_MINUTES
    attacks: bool = True

    def with_(self, **kw):
        return replace(self, **kw)
