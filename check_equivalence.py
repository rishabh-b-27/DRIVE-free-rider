"""Check that the cached agents reproduce the authors' unmodified classes exactly."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from run_experiment import train
from src.controllers.drive import DRIVE
from src.controllers.actor_critic import ActorCritic

for cond, original in [("drive", DRIVE), ("naive", ActorCritic)]:
    a = np.array(train(cond, 1, 15))
    b = np.array(train(cond, 1, 15, controller_cls=original))
    assert np.allclose(a, b, atol=0), cond
    print(f"{cond}: identical to the authors' class over 15 epochs")
