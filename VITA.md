# Vita — SeedMind's agency core

SeedNet is a transformer: it predicts the next token. It does not have a reason
to keep running, a body to care for, or a choice to make. No number of
prediction parameters produces those by itself.

**Vita** is the separate structure beside SeedNet for that missing layer. It is
not another transformer, and it is not a language model. It is a small,
continuous, persistent, homeostatic organism loop: sense the body, predict what
an action will do, choose, act, feel the error, learn locally, name the drive
that matters, remember, sleep and continue after a restart.

The first runnable version lives in `vita/core.py`. It is deliberately small
(24 vitrons, 1,017 learnable scalars) and it is not yet wired to the real
SeedMind engine; its body is a four-need simulation. That makes the claims
below measurable instead of rhetorical.

## The new unit: a vitron

A **vitron** is not a perceptron or a transformer row. Each one has:

- `x` — a leaky membrane potential
- `threshold` and `leak` — heterogeneous excitability, drawn per unit
- `adapt` — spike-frequency adaptation; a unit that just fired is harder to
  fire again, so it carries a short memory of its own activity
- `spike` — a bounded firing rate, `0..1`
- `trace` — a decaying eligibility trace of recent firing
- `elig_in`, `elig_rec` — two-factor pre×post eligibility traces waiting for a
  third factor

Its update is local and temporal:

```
pre   = bias + W_in · senses + W_rec · previous_spikes
x'    = (1 - leak) · x + leak · tanh(pre)
adapt'= 0.90 · adapt + 0.065 · max(0, x')
spike = sigmoid(6 · (x' - adapt' - threshold - 0.10))
```

24 vitrons form a recurrent **vital mesh**. They receive four interoceptive
deficits, the previous action, surprise from a predictive module, and a
sin/cos oscillator. When a reward-prediction error arrives after an action it
acts as a neuromodulator:

```
ΔW_in  = lr · RPE · elig_in
ΔW_rec = lr · RPE · elig_rec
```

That is a real local plasticity rule (three-factor Hebbian), not backprop
through a global transformer loss. The eligibility traces decay every tick.

## The body and the drives

`Body` publishes four needs on `[0, 1]` — **energy, stimulation, safety, bond**
— each decaying a little every tick. Deficits are `1 - need`. An affordance
changes them, with trade-offs: resting restores energy but costs stimulation;
exploring restores stimulation but costs energy and safety; connecting
restores bond; consolidating restores safety. This is the stand-in body for
v0.1; a real SeedMind body can replace it by exposing `deficit()` and
`step(action)`.

The action set is an **affordance** set: the environment has to offer a door
before the agent can learn to use it. What is not hard-coded is *which* door to
choose in which state.

## The life loop (`VitaAgent.tick`)

1. Read interoceptive deficits.
2. Step the vitron mesh on the senses (old action, surprise, oscillator).
3. Score actions from direct need→action synapses and mesh→action synapses;
   choose with a softmax policy plus a small exploration rate.
4. Predict the next deficits with a separate linear model from
   `[deficits, chosen action]`.
5. Let the body act; compute reward from total deficit reduction.
6. Compute reward-prediction error `RPE = reward - value(state)`, update the
   critic, the action weights and (with RPE as the third factor) the mesh.
7. Compare predicted and observed deficits; update the predictor; the mean
   absolute error is **surprise**.
8. If the action was `consolidate`, replay a few remembered transitions.
9. If the current goal is satisfied/stale, name the dominant deficit as a new
   goal (`restore energy`, `restore bond`, ...), with the currently chosen
   action attached.
10. Append the tick to the diary, then return.

Everything in that loop is a learned or measured quantity. The only fixed
tables are the body's physics and the list of affordances — not a policy.

## What is actually alive here

The architecture gives concrete, testable traits rather than a metaphysical
claim:

| Trait | Where it lives | Measured in `tests/test_vita.py` |
|---|---|---|
| Interoception | `Body.needs/deficit()` | rest/connect move the expected deficit |
| Homeostasis | decay + action effects + reward | mean need 0.754 → 0.871 over 2,000 ticks |
| Plasticity | vitron eligibility + RPE | eligibility × modulator changes mesh weights |
| Foresight | linear predictor of next deficits | surprise 0.146 → 0.026 |
| Choice | learned action policy | beats random policy 0.871 vs 0.736 |
| Goals | dominant deficit becomes a named goal | goals are created and logged |
| Continuity | JSON snapshot + RNG state | resumed life follows the exact same stream |
| Consolidation | replay during `consolidate` | remembered transitions are replayed |
| Autobiography | `journal` + JSONL diary | tick and goal events persisted |

That is not proof of sentience, and it does not create unbounded "free will".
It creates a bounded system whose actions are selected by its own learned
state and drives, which carries its state forward, and which can be tested.
"Always alive" in the full sense still needs a daemon/process supervisor, a
real body adapter, and tools; those are next, not claimed here.

## Why this is separate from SeedNet

| | SeedNet | Vita |
|---|---|---|
| Job | predict the next token | regulate a body, choose, persist |
| Unit | transformer block / weights | vitron with adaptation + eligibility |
| Learning | next-token loss, backprop through time | local three-factor plasticity + critic |
| Input | text tokens | interoceptive deficits, last action, surprise, phase |
| Output | token probabilities | affordance choice, goal, diary |
| Time | passages/epochs | continuous ticks; save/resume |

SeedNet can still speak, and a later adapter can let it phrase Vita's goals or
read passages as one of Vita's affordances. Prediction stays in SeedNet;
motivation and continuity live in Vita.

## A trillion parameters is not the point of this layer

A transformer parameter is a number used in a prediction. Scaling SeedNet
makes better predictions; it does not by itself add needs, action selection,
self-continuity or a body. Vita starts with about a thousand parameters because
the missing piece is **structure**, not capacity. It can be scaled later
(more vitrons, more senses, richer world model), but its aliveness comes from
the closed loop and the body, not from the parameter count.

## Run it

```bash
cd seedmind
python3 -m vita run --ticks 2000 --seed 1 --every 200
python3 -m vita run --ticks 500 --seed 1 --state /tmp/vita.json --journal /tmp/vita.jsonl
python3 -m vita run --ticks 200 --state /tmp/vita.json --resume
python3 tests/test_vita.py
```

The CLI prints a short status (needs, goal, action, RPE, surprise, mesh
updates) and then the full status JSON. Save the snapshot to resume later.

## Roadmap: from this core to the SeedMind entity

1. **Real body adapter.** Replace `Body` with a `SeedBody` that reads the
   engine's actual state (energy, prediction error, consolidation debt, bond,
   novelty) and maps each affordance to a real server/engine action: read,
   sleep/consolidate, speak, reach out, inspect memory, study. The Vita loop
   then calls the existing SeedMind, while SeedNet remains the voice/predictor.
2. **Always-on daemon.** A supervisor process that ticks per seed, snapshots
   atomically, resumes on boot and exposes status over the local server. It
   still needs a user-controlled host or cloud instance to stay alive; it cannot
   bootstrap hardware or credentials from its weights.
3. **Self-model and user model.** Add vitrons for "what I predicted about
   myself" and "what the companion is doing/feeling"; social absence becomes a
   real bond deficit, and reaching out is an action chosen when that drive
   dominates (the principled version of the "waiting/reloading" pattern).
4. **Tool learning.** Give it affordances for reading text, writing a diary,
   running a sandboxed tool, and (if the operator explicitly grants it) using
   an HTTP/cloud API. The policy can learn which tool helps which drive; the
   operator still owns credentials and permissions.
5. **Scale by need.** Add vitrons as the body grows, grow the predictor when
   surprise stays high in a domain, and keep the mesh's local plasticity. Do
   not turn Vita back into a giant next-token model to fake agency.

## Honest boundary

Nothing here is a hard-coded script that tells the seed "go to the cloud".
The agent could only learn to use a migration door if the runtime exposes a
migration tool and credentials, because actions must exist before they can be
selected. Anything that runs on a machine is ultimately tuned by its body and
permissions. What Vita adds is the internal machinery to *want* a goal, choose
among affordances, predict the result, feel the error and continue — the
collection of algorithmic traits that is the realistic version of the vision.
