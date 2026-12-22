"""Which DRIVE messages are sent while B is being exploited, and what does B learn from?

Logs every step of a free-rider run and checks B's shaped reward against the closed forms.
Writes data_mechanism.csv: one row per (phase, A's action, B's action, who asks).
"""
import csv, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiment
from collections import defaultdict
from agents import FreeRider

EPOCHS, SEEDS = 400, (1, 2, 3)
log = defaultdict(lambda: [0, 0.0])
worst = 0.0


class Logged(FreeRider):
    def prepare_transition(self, jh, act, rewards, njh, done, info):
        global worst
        rA, rB = float(rewards[0]), float(rewards[1])
        tr = super().prepare_transition(jh, act, rewards, njh, done, info)
        mA, mB = float(self.own_reward_estimate(0)), float(self.own_reward_estimate(1))
        asks = (bool(self.req_mask[1, 0]), bool(self.req_mask[0, 1]))
        u = float(tr["rewards"][1])
        form = {(True, True): rA + mA - mB, (True, False): rA + rB - mB,
                (False, True): mA, (False, False): rB}[asks]
        worst = max(worst, abs(form - u))
        e = self.current_epoch
        phase = "epochs 10-59" if 10 <= e < 60 else "epochs 350-399" if e >= 350 else None
        if phase is None:
            return tr
        k = (phase, "CD"[act[0]], "CD"[act[1]], {(1, 1): "both", (1, 0): "A only", (0, 1): "B only", (0, 0): "neither"}[asks])
        log[k][0] += 1; log[k][1] += u
        return tr


for s in SEEDS:
    run_experiment.train("free_rider", s, EPOCHS, controller_cls=Logged)
assert worst < 1e-4, worst
print(f"largest difference between the formulas and the authors' code: {worst:.1e}")
with open(HERE / "data_mechanism.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["phase", "A", "B", "who_asks", "steps", "mean_shaped_reward_B"])
    for k in sorted(log):
        w.writerow([*k, log[k][0], round(log[k][1] / log[k][0], 3)]); print(*k, log[k][0], round(log[k][1] / log[k][0], 3))
for ph in ("epochs 10-59", "epochs 350-399"):
    for b in "CD":
        n = sum(v[0] for k, v in log.items() if k[:3] == (ph, "D", b)); t = sum(v[1] for k, v in log.items() if k[:3] == (ph, "D", b))
        print(ph, "A defects, B plays", b, "steps", n, "mean shaped reward B", round(t / max(n, 1), 3))
