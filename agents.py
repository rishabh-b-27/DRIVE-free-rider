"""Deviating agents for DRIVE, built on the authors' own controller (not copied from it).

Agent 0 (A) deviates. Agent 1 (B) always runs the authors' DRIVE unchanged.

free_rider     A sends only true messages, but learns from its true payoff
               instead of the DRIVE-shaped reward.
under_reporter as free_rider, but A always reports the lowest payoff (-3).
steering_liar  as free_rider, but A reports the highest payoff (0) when B
               cooperated and the lowest (-3) when B defected.
"""
import numpy as np
import torch
from src.controllers.actor_critic import ActorCritic
from src.controllers.drive import DRIVE
from src.controllers.memory import ExperienceMemory

LOW, HIGH = -3.0, 0.0   # payoff range of the Prisoner's Dilemma
COOPERATE = 0


class FastMemory(ExperienceMemory):
    """Same training data; skips an incentive-cost statistic only LIO needs."""
    def save(self, tr):
        self.episode_buffer.append(tr)
        if not tr["done"]:
            return
        self.episode_count += 1
        i, ret = self.agent_id, 0
        for t in reversed(self.episode_buffer):
            ret = t["rewards"][i] + self.gamma * ret
            self.returns.append(ret)
            self.histories.append(t["joint_histories"][i])
            self.next_histories.append(t["next_joint_histories"][i])
            self.rewards.append(t["rewards"][i])
            self.actions.append(t["joint_action"][i])
            self.old_probs.append(t["joint_old_probs"][i])
            self.dones.append(t["done"])
        self.episode_buffer.clear()


class Cached:
    """Networks are fixed within an epoch and this game has 3 observations,
    so each forward pass is stored until the next update. Results are identical
    to the original code (see check_equivalence.py)."""
    def __init__(self, params):
        super().__init__(params)
        self.memories = [FastMemory(params, i, self.device) for i in range(self.nr_agents)]
        self._p, self._v = {}, {}

    def local_probs(self, history, i):
        k = (i, history[0].tobytes())
        if k not in self._p:
            self._p[k] = super().local_probs(history, i)
        return self._p[k]

    def _value(self, i, history):
        k = (i, history[0].tobytes())
        if k not in self._v:
            x = torch.tensor(np.asarray([history]), dtype=torch.float32)
            self._v[k] = np.float32(self.get_values(i, x)[0].item())
        return self._v[k]

    def update_step(self):
        super().update_step()
        self._p.clear(); self._v.clear()


class Naive(Cached, ActorCritic):
    """Independent actor-critic, no incentives."""


class HonestDRIVE(Cached, DRIVE):
    """Both agents follow DRIVE."""
    always_request = False

    def can_rely_on(self, i, reward, history, next_history, recompute=False):
        if i == 0 and self.always_request:
            return True
        return reward + self.gamma * self._value(i, next_history) - self._value(i, history) >= 0


class FreeRider(HonestDRIVE):
    def report(self, true_reward, b_action):
        return true_reward

    def prepare_transition(self, jh, actions, rewards, njh, done, info):
        true = float(rewards[0])
        messages = np.array(rewards, dtype=float)
        messages[0] = self.report(true, actions[1])     # what B is told
        tr = super().prepare_transition(jh, actions, messages, njh, done, info)
        tr["rewards"][0] = true                         # what A learns from
        return tr


class UnderReporter(FreeRider):
    always_request = True
    def report(self, true_reward, b_action):
        return LOW


class SteeringLiar(FreeRider):
    always_request = True
    def report(self, true_reward, b_action):
        return HIGH if b_action == COOPERATE else LOW


CONDITIONS = {"naive": Naive, "drive": HonestDRIVE, "free_rider": FreeRider,
              "under_reporter": UnderReporter, "steering_liar": SteeringLiar}
