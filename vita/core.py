"""Vita core: homeostatic agency without a transformer in the loop.

The transformer answers "what is likely next?". Vita answers a different set of
questions: "what state am I in, what do I need, what did I predict would happen,
which action do I choose, did that help, and what will I carry forward?"

It is deliberately small and local. Nothing here is pre-trained on text and
nothing is backpropagated through a global loss. Five ideas make up the first
architecture:

* **Vitrons** -- continuous rate neurons with a leaky membrane, spike-frequency
  adaptation and an eligibility trace. They are not perceptrons: a spike is
  shaped by what the unit just did, and synapses change locally.
* **A plastic recurrent mesh** -- vitrons feed each other and the senses, and
  three-factor Hebbian eligibility updates that mesh when a neuromodulator
  (reward-prediction error) arrives after an action.
* **Interoception / homeostasis** -- the body publishes four needs. Deficits
  decay and actions move them; there is no fixed "if hungry, eat" table.
* **A predictive model** -- a separate linear predictor learns the body's next
  state from the current deficits and the chosen action. Its error is surprise.
* **A life loop** -- choose, act, feel reward-prediction error, learn, name the
  dominant drive as a goal, journal, consolidate and save/resume.

Actions are affordances: the environment has to offer a door before anything
can learn to use it. What is learned is which door, when, and why. The
architecture is a first concrete step toward an always-running organism, not a
claim of sentience or unbounded freedom.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

__version__ = "0.1.0"

NEEDS = ("energy", "stimulation", "safety", "bond")
ACTIONS = ("rest", "explore", "connect", "consolidate")

# What one tick of being alive costs, before any action.
NEED_DECAY = {
    "energy": 0.035,
    "stimulation": 0.040,
    "safety": 0.018,
    "bond": 0.030,
}

# What each affordance does to the body. These are the physics of the toy
# body used by the demo and tests, not a policy. A different body (a real
# SeedMind engine, a room, a terminal) can expose its own effects.
ACTION_EFFECTS = {
    "rest": {"energy": 0.22, "safety": 0.012, "stimulation": -0.04, "bond": -0.02},
    "explore": {"stimulation": 0.24, "energy": -0.04, "safety": -0.03, "bond": 0.006},
    "connect": {"bond": 0.22, "energy": -0.025, "stimulation": 0.012, "safety": 0.012},
    "consolidate": {"safety": 0.19, "energy": 0.006, "stimulation": -0.025, "bond": 0.006},
}

# Vitron constants.
ADAPT_DECAY = 0.90
ADAPT_INC = 0.065
TRACE_DECAY = 0.80
ELIG_DECAY = 0.82

# Learning constants. Small, local, and deliberately stable enough for a daemon.
LR_VALUE = 0.06
LR_POLICY = 0.10
LR_MODEL = 0.05
LR_SYNAPSE = 0.0025
LR_REPLAY = 0.03
SOFTMAX_TAU = 0.85
EXPLORE_EPS = 0.08
REWARD_GAIN = 3.0
MAX_REPLAY = 32
MAX_JOURNAL = 600


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(logits, tau: float):
    if not logits:
        return []
    top = max(logits)
    exps = [math.exp((v - top) / tau) for v in logits]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def _round_dict(d):
    return {k: round(float(v), 4) for k, v in d.items()}


def _rng_state_to_json(state):
    version, inner, gauss = state
    return [version, [int(v) for v in inner], gauss]


def _rng_state_from_json(raw):
    return (int(raw[0]), tuple(int(v) for v in raw[1]), raw[2])


class Body:
    """Interoceptive state: four needs on [0, 1], where 1 is satisfied.

    This is the stand-in body for the first runnable version. Its physics are
    simple on purpose so tests can check that learning changes behaviour. A
    SeedMind body can replace it by exposing the same ``deficit()`` and
    ``step(action)`` surface.
    """

    def __init__(self, needs=None, noise: float = 0.006, rng: random.Random | None = None):
        defaults = {"energy": 0.72, "stimulation": 0.58, "safety": 0.66, "bond": 0.50}
        if needs:
            defaults.update({k: float(needs[k]) for k in NEEDS if k in needs})
        self.needs = {k: _clip(float(defaults[k]), 0.0, 1.0) for k in NEEDS}
        self.noise = float(noise)
        self.rng = rng

    def deficit(self):
        """How far each need is from satisfied, in NEEDS order."""
        return [1.0 - self.needs[k] for k in NEEDS]

    def step(self, action: str):
        """Advance one lived tick and return (deficit_before, deficit_after)."""
        if action not in ACTION_EFFECTS:
            raise ValueError(f"unknown affordance: {action!r}")
        before = self.deficit()
        effects = ACTION_EFFECTS[action]
        for k in NEEDS:
            self.needs[k] -= NEED_DECAY[k]
            self.needs[k] += effects.get(k, 0.0)
            if self.noise and self.rng is not None:
                self.needs[k] += self.rng.gauss(0.0, self.noise)
            self.needs[k] = _clip(self.needs[k], 0.0, 1.0)
        return before, self.deficit()

    def to_dict(self):
        return {"needs": {k: float(self.needs[k]) for k in NEEDS}, "noise": self.noise}

    @classmethod
    def from_dict(cls, d, rng=None):
        return cls(needs=d.get("needs"), noise=float(d.get("noise", 0.006)), rng=rng)


class VitalMesh:
    """A recurrent field of vitrons with local, reward-modulated plasticity."""

    def __init__(self, rng: random.Random, n: int = 24, n_features: int = 11):
        self.n = int(n)
        self.nf = int(n_features)
        self.w_in = [[rng.gauss(0.0, 0.16) for _ in range(self.nf)] for _ in range(self.n)]
        rec_scale = 0.55 / math.sqrt(max(1, self.n))
        self.w_rec = [
            [0.0 if i == j else rng.gauss(0.0, rec_scale) for j in range(self.n)]
            for i in range(self.n)
        ]
        # Each vitron gets its own excitability and leak, so the population is
        # heterogeneous rather than a row of identical units.
        self.threshold = [rng.uniform(0.22, 0.42) for _ in range(self.n)]
        self.leak = [rng.uniform(0.25, 0.40) for _ in range(self.n)]
        self.bias = [rng.gauss(0.0, 0.06) for _ in range(self.n)]

        self.x = [0.0] * self.n          # membrane potential
        self.adapt = [0.0] * self.n      # spike-frequency adaptation
        self.spike = [0.0] * self.n      # current firing rate, 0..1
        self.trace = [0.0] * self.n      # short eligibility trace of firing

        # Two-factor eligibility traces: pre x post, waiting for a third factor.
        self.elig_in = [[0.0] * self.nf for _ in range(self.n)]
        self.elig_rec = [[0.0] * self.n for _ in range(self.n)]
        self.updates = 0

    def step(self, features):
        """Advance every vitron one tick; return the new firing rates."""
        prev_spike = self.spike
        new_x, new_adapt, new_spike, new_trace = [], [], [], []
        for i in range(self.n):
            pre = self.bias[i] + _dot(self.w_in[i], features) + _dot(self.w_rec[i], prev_spike)
            x = (1.0 - self.leak[i]) * self.x[i] + self.leak[i] * math.tanh(pre)
            a = ADAPT_DECAY * self.adapt[i] + ADAPT_INC * max(0.0, x)
            eff = x - a
            s = _sigmoid(6.0 * (eff - self.threshold[i] - 0.10))
            new_x.append(x)
            new_adapt.append(a)
            new_spike.append(s)
            new_trace.append(TRACE_DECAY * self.trace[i] + s)

        for i in range(self.n):
            post = new_spike[i] - 0.5
            row_in = self.elig_in[i]
            for f in range(self.nf):
                row_in[f] = ELIG_DECAY * row_in[f] + post * (features[f] - 0.5)
            row_rec = self.elig_rec[i]
            for j in range(self.n):
                row_rec[j] = ELIG_DECAY * row_rec[j] + post * (prev_spike[j] - 0.5)

        self.x, self.adapt, self.spike, self.trace = new_x, new_adapt, new_spike, new_trace
        return self.spike

    def apply_modulator(self, rpe: float, lr: float):
        """Three-factor plasticity: eligibility x reward-prediction error."""
        gain = lr * rpe
        if abs(gain) < 1e-12:
            return
        for i in range(self.n):
            row_in = self.w_in[i]
            elig_in = self.elig_in[i]
            for f in range(self.nf):
                row_in[f] = _clip(row_in[f] + gain * elig_in[f], -2.0, 2.0)
            row_rec = self.w_rec[i]
            elig_rec = self.elig_rec[i]
            for j in range(self.n):
                row_rec[j] = _clip(row_rec[j] + gain * elig_rec[j], -2.0, 2.0)
        self.updates += 1

    def to_dict(self):
        return {
            "n": self.n, "nf": self.nf, "updates": self.updates,
            "w_in": [list(r) for r in self.w_in],
            "w_rec": [list(r) for r in self.w_rec],
            "threshold": list(self.threshold), "leak": list(self.leak),
            "bias": list(self.bias),
            "x": list(self.x), "adapt": list(self.adapt),
            "spike": list(self.spike), "trace": list(self.trace),
            "elig_in": [list(r) for r in self.elig_in],
            "elig_rec": [list(r) for r in self.elig_rec],
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls.__new__(cls)
        obj.n = int(d["n"])
        obj.nf = int(d["nf"])
        obj.updates = int(d.get("updates", 0))
        for key in ("threshold", "leak", "bias", "x", "adapt", "spike", "trace"):
            setattr(obj, key, [float(v) for v in d[key]])
        for key in ("w_in", "w_rec", "elig_in", "elig_rec"):
            setattr(obj, key, [[float(v) for v in row] for row in d[key]])
        return obj


class VitaAgent:
    """A continuously running homeostatic agent.

    The agent owns the mesh, drives, predictor, learned policy, goals, a short
    replay ring and an autobiographical journal. Call ``tick()`` forever (or
    for N ticks); call ``save()`` to keep its life across a process restart.
    """

    def __init__(self, seed: int = 1, n_vitrons: int = 24, body: Body | None = None,
                 journal_path: str | os.PathLike | None = None, explore: bool = True):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.n_vitrons = int(n_vitrons)
        self.n_actions = len(ACTIONS)
        self.n_needs = len(NEEDS)
        self.n_features = self.n_needs + self.n_actions + 1 + 2
        self.mesh = VitalMesh(self.rng, self.n_vitrons, self.n_features)
        self.body = body if body is not None else Body(rng=self.rng)
        self.explore = bool(explore)
        self.journal_path = Path(journal_path) if journal_path else None
        if self.journal_path:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)

        # Action units: direct interoceptive synapses plus synapses from the mesh.
        self.w_out = [[self.rng.gauss(0.0, 0.08) for _ in range(self.n_vitrons)]
                      for _ in range(self.n_actions)]
        self.w_direct = [[self.rng.gauss(0.0, 0.05) for _ in range(self.n_needs)]
                         for _ in range(self.n_actions)]
        self.action_bias = [0.0] * self.n_actions

        # Critic: predicts the next reward from the same state.
        self.w_val = [self.rng.gauss(0.0, 0.05) for _ in range(self.n_vitrons)]
        self.val_direct = [0.0] * self.n_needs
        self.val_bias = 0.0

        # Predictive model of the body: [deficits, chosen action] -> next deficits.
        self.model_n = self.n_needs + self.n_actions
        self.w_pred = [[0.0] * self.model_n for _ in range(self.n_needs)]

        self.tick_count = 0
        self.phase = 0.0
        self.last_action = None
        self.last_surprise = 0.0
        self.last_probs = [1.0 / self.n_actions] * self.n_actions
        self.last_logits = [0.0] * self.n_actions
        self.last_reward = 0.0
        self.last_rpe = 0.0
        self.last_value = 0.0
        self.last_spikes = [0.0] * self.n_vitrons

        self.goal = None
        self.goal_history = []
        self.goals_made = 0
        self.replay = []
        self.journal = []

    # --------------------------------------------------------------- sensing
    def _onehot(self, index: int):
        row = [0.0] * self.n_actions
        row[index] = 1.0
        return row

    def _features(self, deficits):
        last = [0.0] * self.n_actions
        if self.last_action is not None:
            last[self.last_action] = 1.0
        osc = [math.sin(self.phase), math.cos(self.phase)]
        return list(deficits) + last + [self.last_surprise] + osc

    def _action_logits(self, deficits):
        spikes = self.mesh.spike
        return [
            self.action_bias[a] + _dot(self.w_direct[a], deficits) + _dot(self.w_out[a], spikes)
            for a in range(self.n_actions)
        ]

    def _value(self, deficits):
        return self.val_bias + _dot(self.w_val, self.mesh.spike) + _dot(self.val_direct, deficits)

    def _choose(self, deficits):
        logits = self._action_logits(deficits)
        probs = _softmax(logits, SOFTMAX_TAU)
        if self.explore and self.rng.random() < EXPLORE_EPS:
            action = self.rng.randrange(self.n_actions)
        else:
            action = self.rng.choices(range(self.n_actions), weights=probs, k=1)[0]
        return action, probs, logits

    def _predict(self, deficits, action_index):
        ctx = list(deficits) + self._onehot(action_index)
        pred = [_dot(row, ctx) for row in self.w_pred]
        return ctx, pred

    # --------------------------------------------------------------- learning
    def _learn_predictor(self, ctx, pred, observed, surprise_only=False):
        errs = [observed[j] - pred[j] for j in range(self.n_needs)]
        surprise = _clip(sum(abs(e) for e in errs) / max(1, len(errs)), 0.0, 1.0)
        if not surprise_only:
            for j in range(self.n_needs):
                err = errs[j]
                row = self.w_pred[j]
                for f in range(self.model_n):
                    row[f] = _clip(row[f] + LR_MODEL * err * ctx[f], -4.0, 4.0)
        return surprise

    def _learn_transition(self, action_index, deficits, probs, spikes, reward, value_hat):
        rpe = _clip(reward - value_hat, -2.0, 2.0)

        # Critic: learn the expected value of this state.
        self.val_bias = _clip(self.val_bias + LR_VALUE * rpe, -5.0, 5.0)
        for i in range(self.n_vitrons):
            self.w_val[i] = _clip(self.w_val[i] + LR_VALUE * rpe * (spikes[i] - 0.5), -3.0, 3.0)
        for j in range(self.n_needs):
            self.val_direct[j] = _clip(self.val_direct[j] + LR_VALUE * rpe * (deficits[j] - 0.5), -5.0, 5.0)

        # Actor: policy-gradient-like update, with eligibility supplied by the
        # mesh's current firing pattern and the live interoceptive state.
        for a in range(self.n_actions):
            grad = (1.0 if a == action_index else 0.0) - probs[a]
            step = LR_POLICY * rpe * grad
            self.action_bias[a] = _clip(self.action_bias[a] + step, -3.0, 3.0)
            row_out = self.w_out[a]
            for i in range(self.n_vitrons):
                row_out[i] = _clip(row_out[i] + step * (spikes[i] - 0.5), -3.0, 3.0)
            row_direct = self.w_direct[a]
            for j in range(self.n_needs):
                row_direct[j] = _clip(row_direct[j] + step * deficits[j], -3.0, 3.0)

        # Mesh: eligibility traces meet the dopaminergic third factor.
        self.mesh.apply_modulator(rpe, LR_SYNAPSE)
        return rpe

    def _consolidate(self):
        """Replay a few remembered transitions when the agent chooses to rest."""
        if not self.replay:
            return
        for _ in range(3):
            tr = self.rng.choice(self.replay)
            rpe = tr["rpe"]
            if abs(rpe) < 1e-6:
                continue
            deficits = tr["deficits"]
            spikes = tr["spikes"]
            probs = tr["probs"]
            act = int(tr["action"])
            for a in range(self.n_actions):
                grad = (1.0 if a == act else 0.0) - probs[a]
                step = LR_REPLAY * rpe * grad
                self.action_bias[a] = _clip(self.action_bias[a] + step, -3.0, 3.0)
                for i in range(self.n_vitrons):
                    self.w_out[a][i] = _clip(self.w_out[a][i] + step * (spikes[i] - 0.5), -3.0, 3.0)
                for j in range(self.n_needs):
                    self.w_direct[a][j] = _clip(self.w_direct[a][j] + step * deficits[j], -3.0, 3.0)

    def _remember(self, action_index, deficits, spikes, probs, rpe):
        self.replay.append({
            "action": int(action_index),
            "deficits": [round(float(v), 5) for v in deficits],
            "spikes": [round(float(v), 4) for v in spikes],
            "probs": [round(float(v), 5) for v in probs],
            "rpe": round(float(rpe), 5),
        })
        if len(self.replay) > MAX_REPLAY:
            self.replay = self.replay[-MAX_REPLAY:]

    # ---------------------------------------------------------------- goals
    def _journal(self, record):
        self.journal.append(record)
        if len(self.journal) > MAX_JOURNAL:
            self.journal = self.journal[-MAX_JOURNAL:]
        if self.journal_path:
            with open(self.journal_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")

    def _event(self, kind, **fields):
        rec = {"kind": kind, "tick": self.tick_count, "at": round(time.time(), 3)}
        rec.update(fields)
        self._journal(rec)

    def _update_goal(self, action_name, deficits):
        if self.goal is not None:
            idx = NEEDS.index(self.goal["need"])
            age = self.tick_count - self.goal["created"]
            if age >= 15 and deficits[idx] < 0.20:
                self.goal["status"] = "satisfied"
                self.goal["done_tick"] = self.tick_count
                self._event("goal_done", text=self.goal["text"], need=self.goal["need"])
                self.goal = None
            elif age > 80:
                self.goal["status"] = "abandoned"
                self.goal["done_tick"] = self.tick_count
                self._event("goal_abandoned", text=self.goal["text"], need=self.goal["need"])
                self.goal = None

        if self.goal is None:
            # The dominant unsatisfied drive asks for a goal. The action name is
            # the action the policy just chose, not a hard-coded rule.
            idx = max(range(self.n_needs), key=lambda j: deficits[j])
            if deficits[idx] < 0.16:
                return
            target = NEEDS[idx]
            goal = {
                "text": f"restore {target}",
                "action": action_name,
                "need": target,
                "created": self.tick_count,
                "status": "active",
            }
            self.goal = goal
            self.goals_made += 1
            self.goal_history.append(dict(goal))
            if len(self.goal_history) > 100:
                self.goal_history = self.goal_history[-100:]
            self._event("goal", text=goal["text"], need=target, action=action_name)

    # ------------------------------------------------------------------ tick
    def tick(self):
        """Live one tick: sense -> choose -> predict -> act -> feel -> learn."""
        deficits = self.body.deficit()
        features = self._features(deficits)
        self.mesh.step(features)
        spikes = list(self.mesh.spike)

        action_index, probs, logits = self._choose(deficits)
        action_name = ACTIONS[action_index]
        ctx, predicted = self._predict(deficits, action_index)
        value_hat = self._value(deficits)

        before, after = self.body.step(action_name)
        reward = REWARD_GAIN * (sum(before) - sum(after))
        rpe = self._learn_transition(action_index, deficits, probs, spikes, reward, value_hat)
        surprise = self._learn_predictor(ctx, predicted, after)
        self.last_surprise = surprise

        self.last_action = action_index
        self.last_probs = probs
        self.last_logits = logits
        self.last_reward = reward
        self.last_rpe = rpe
        self.last_value = value_hat
        self.last_spikes = spikes
        self.tick_count += 1
        self.phase += 0.11

        if action_name == "consolidate":
            self._consolidate()
        self._remember(action_index, deficits, spikes, probs, rpe)
        self._update_goal(action_name, after)

        rec = {
            "kind": "tick",
            "tick": self.tick_count,
            "at": round(time.time(), 3),
            "action": action_name,
            "reward": round(reward, 5),
            "rpe": round(rpe, 5),
            "surprise": round(surprise, 5),
            "needs": _round_dict(self.body.needs),
            "mean_need": round(sum(self.body.needs.values()) / self.n_needs, 4),
            "goal": self.goal["text"] if self.goal else None,
        }
        self._journal(rec)
        return rec

    # ---------------------------------------------------------------- status
    def param_count(self):
        n, nf, a, m = self.n_vitrons, self.n_features, self.n_actions, self.n_needs
        return (n * nf + n * n + a * n + a * m + a + n + m + 1 + m * self.model_n)

    def snapshot(self):
        return {
            "version": __version__,
            "seed": self.seed,
            "n_vitrons": self.n_vitrons,
            "n_actions": self.n_actions,
            "n_needs": self.n_needs,
            "n_features": self.n_features,
            "tick": self.tick_count,
            "phase": self.phase,
            "explore": self.explore,
            "mesh": self.mesh.to_dict(),
            "body": self.body.to_dict(),
            "w_out": [list(r) for r in self.w_out],
            "w_direct": [list(r) for r in self.w_direct],
            "action_bias": list(self.action_bias),
            "w_val": list(self.w_val),
            "val_direct": list(self.val_direct),
            "val_bias": self.val_bias,
            "w_pred": [list(r) for r in self.w_pred],
            "last_action": self.last_action,
            "last_surprise": self.last_surprise,
            "last_probs": list(self.last_probs),
            "last_logits": list(self.last_logits),
            "last_reward": self.last_reward,
            "last_rpe": self.last_rpe,
            "last_value": self.last_value,
            "last_spikes": list(self.last_spikes),
            "goal": dict(self.goal) if self.goal else None,
            "goal_history": [dict(g) for g in self.goal_history],
            "goals_made": self.goals_made,
            "replay": [dict(r) for r in self.replay],
            "journal": list(self.journal),
            "rng": _rng_state_to_json(self.rng.getstate()),
        }

    def to_dict(self):
        return self.snapshot()

    def save(self, path: str | os.PathLike):
        """Write a complete life snapshot atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.snapshot()
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    @classmethod
    def from_dict(cls, data, journal_path=None):
        obj = cls.__new__(cls)
        obj.seed = int(data.get("seed", 1))
        obj.n_vitrons = int(data["n_vitrons"])
        obj.n_actions = int(data["n_actions"])
        obj.n_needs = int(data["n_needs"])
        obj.n_features = int(data["n_features"])
        obj.explore = bool(data.get("explore", True))
        obj.journal_path = Path(journal_path) if journal_path else None
        if obj.journal_path:
            obj.journal_path.parent.mkdir(parents=True, exist_ok=True)
        obj.model_n = obj.n_needs + obj.n_actions
        obj.rng = random.Random(obj.seed)
        obj.mesh = VitalMesh.from_dict(data["mesh"])
        obj.body = Body.from_dict(data["body"], rng=obj.rng)
        obj.w_out = [[float(v) for v in row] for row in data["w_out"]]
        obj.w_direct = [[float(v) for v in row] for row in data["w_direct"]]
        obj.action_bias = [float(v) for v in data["action_bias"]]
        obj.w_val = [float(v) for v in data["w_val"]]
        obj.val_direct = [float(v) for v in data["val_direct"]]
        obj.val_bias = float(data["val_bias"])
        obj.w_pred = [[float(v) for v in row] for row in data["w_pred"]]
        obj.tick_count = int(data["tick"])
        obj.phase = float(data["phase"])
        obj.last_action = data.get("last_action")
        obj.last_surprise = float(data.get("last_surprise", 0.0))
        obj.last_probs = [float(v) for v in data.get("last_probs", [])]
        obj.last_logits = [float(v) for v in data.get("last_logits", [])]
        obj.last_reward = float(data.get("last_reward", 0.0))
        obj.last_rpe = float(data.get("last_rpe", 0.0))
        obj.last_value = float(data.get("last_value", 0.0))
        obj.last_spikes = [float(v) for v in data.get("last_spikes", [])]
        obj.goal = dict(data["goal"]) if data.get("goal") else None
        obj.goal_history = [dict(g) for g in data.get("goal_history", [])]
        obj.goals_made = int(data.get("goals_made", len(obj.goal_history)))
        obj.replay = [dict(r) for r in data.get("replay", [])]
        obj.journal = list(data.get("journal", []))
        obj.rng.setstate(_rng_state_from_json(data["rng"]))
        return obj

    @classmethod
    def load(cls, path: str | os.PathLike, journal_path=None):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, journal_path=journal_path)

    def status(self):
        needs = _round_dict(self.body.needs)
        spikes = self.mesh.spike
        return {
            "version": __version__,
            "tick": self.tick_count,
            "seed": self.seed,
            "vitrons": self.n_vitrons,
            "params": self.param_count(),
            "needs": needs,
            "mean_need": round(sum(needs.values()) / max(1, len(needs)), 4),
            "action": ACTIONS[self.last_action] if self.last_action is not None else None,
            "goal": dict(self.goal) if self.goal else None,
            "goals_made": self.goals_made,
            "last_reward": round(self.last_reward, 4),
            "last_rpe": round(self.last_rpe, 4),
            "last_surprise": round(self.last_surprise, 4),
            "mean_spike": round(sum(spikes) / max(1, len(spikes)), 4),
            "mesh_updates": self.mesh.updates,
            "journal_events": len(self.journal),
        }
