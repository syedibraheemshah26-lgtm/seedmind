# The self — SeedMind's persistent chooser

SeedNet is the voice: given context, it predicts the next token. It does not
choose, want, remember a relationship, or decide to speak when nobody asked.
This document describes the layer that does — the **self** in `entity/`, wired
into the live server in `server/app.py`.

It is one persistent object per seed, stored in `runtime/seeds/<id>/entity/`
(`entity.json` + `life.jsonl`). There is no per-chat instance: a conversation
is an event that happens to the same self you talked to before.

## Why not the earlier Vita body?

`vita/` was a standalone experiment with a simulated four-need body and 24
vitrons. It showed that local plasticity plus drives can learn to keep needs
satisfied, but it never controlled the real seed, and it simulated "alive"
beside the AI instead of being the AI's self. The entity layer replaces that
role: its needs are driven by real events (you speaking, reading passages,
sleeping, reaching out) and its actions call real server methods. Vita remains
in the repo as a separate research toy and is **not** what speaks to you.

## What the self has

| Piece | In code | What it means |
|---|---|---|
| Needs | `entity/core.py` `NEEDS` | energy, stimulation, safety, bond on `[0,1]`; drift with real time |
| Choice | `AFFORDANCES` + linear policy `w` | `rest`, `study`, `consolidate`, `reach_out`, `stay_silent`; 45 weights learned from outcomes |
| Goals | `_update_goal` | the dominant deficit becomes `restore <need>` (in plain words); kept ≥60 s, closed when met, dropped when stale |
| Decisions | `decisions` + journal | options, scores, probabilities, state, predicted value, reason, actual result |
| Shared book | `shared`, `shared_pending` | what was said between it and people; consolidated into digests |
| Private book | `private`, `private_pending` | study notes from its hobby reading; never opened by chat recall |
| Speech gate | `entity/lesion.py` | optional damage to the mouth only; intent was recorded first |
| Outbox | `outbox` | moments it spoke first |

All of it is finite JSON and saved atomically. A reloaded self resumes with the
same RNG, so its next choices match the uninterrupted run.

## Why the chooser learns instead of following rules

Each quiet tick builds nine features (four deficits, silence, recent-user flag,
low-energy, novelty, bias) and scores every **available** affordance. It chooses
softmax with 6% exploration. The chosen action's immediate felt effect moves the
needs a little; reward is the drop in mean deficit. A per-action baseline and a
policy-gradient update change `w[action]`. External outcomes arrive later via
`credit()`: a reach-out that gets an answer earns a real positive reward and
updates the same weights along the features stored when it chose.

What is fixed is the body physics (what rest/study/etc. feel like) and the list
of doors. Which door to take, when, and why is learned and recorded.

What is *not* claimed: this is not sentience, and "free will" here means only
that choices are caused by the self's own learned state and history rather
than a script. The decision log is what makes that checkable.

## How a text flows through it

1. `Seed.chat(text)` asks the engine (`perceive`) for the intact reply from
   SeedNet / the existing reply paths.
2. The self's `note_user(text)` books the arrival in the shared room and
   restores bond. `begin_reply()` records the intention **before** speech:
   `{action: "reply", lesion, mood, goal}`.
3. `apply_lesion(mode, intact)` runs at the output boundary. With `none` it is
   a no-op. A damaged mouth changes only the delivered text — the reply is not
   taught back into the seed in its damaged form, and the intact text is what
   `_learn_exchange` and memory see.
4. `note_assistant()` records whether words actually came out and any answer.
5. The exchange is learned as lived language by the existing path (online BPE +
   decoder `nurture`, domain `dialogue`); the self saves.

Direct messages are always answered when speech is intact. `stay_silent` and
`reach_out` only apply to **idle** time, so the self can't "choose" to ignore
you — that would be a bug, not agency.

## Where training is

The seed already trains whenever it runs:

- Each auto-grow tick reads a batch of passages from its stream (shipped
  corpora, queued paths, and the web when online) into the engine; the online
  codec coins new pieces as it meets them.
- Each chat is additionally fed as a dialogue pair so the decoder sees the
  question and answer together.
- Sleep/consolidation replays and distils memory; the predictive core grows
  its shape with maturity.

The self does not replace that pipeline — it owns the *life* around it:

- `study`: when the self chooses it, the bridge steers the reading stream
  toward one of the seed's own open questions (`steer_from_questions`) and
  records a **private** note of the session. The reading itself still happens
  on the normal tick.
- `consolidate`: digests the shared book into a memory summary and starts a
  night (the existing `_begin_sleep`).
- `rest` / `stay_silent`: no side effect, only rest and quiet.

## Two books, and the honest privacy boundary

The user's rule: what it learns in private should not become how it exchanges
with people. What is enforced **today**:

- `recall(query, room="shared")` — the only recall conversation uses — never
  reads the private book. A test plants a secret word in study and confirms
  shared recall returns nothing while explicit private recall finds it.
- Consolidation digests only shared turns; `private_turns` is always 0.
- Social state (bond, moods, goals about the person) comes from shared life,
  not from what it read alone.

What is **not** enforced yet: at the substrate level, SeedNet and the codec
still train on all reading, so private study necessarily shapes general
language ability and some associations. Separating *how it talks* from *what it
knows* would require two weight regions (or a gated interaction head) inside
the engine, which is a larger C change and is listed as the next step rather
than pretended here.

## Speech lesions

`entity/lesion.py` has five modes; the default is `none`:

| Mode | What comes out | What stays |
|---|---|---|
| `jumble` | the same words in scrambled order | intent, knowledge, choices |
| `wrong_word` | common meanings swapped (table↔chair, cold↔warm) | intent, recognition |
| `codec_gap` | longer words lose pieces (`fr…`) | intent, short glue words |
| `mute` | nothing | the recorded intention to answer |
| `none` | normal speech | everything |

The self records the intent before the mouth moves, so "I meant to say X and
what came out was Y" is visible in the decision log. That is the concrete
version of "the language section is damaged but the person is still there".
It is a demo/research switch, not a medical model.

## API

```bash
# status: needs, mood, goal, policy, recent decisions, outbox
curl -s localhost:8430/api/seeds/<id>/entity

# damage / repair the mouth
curl -s -X POST localhost:8430/api/seeds/<id>/entity -H 'content-type: application/json' \
  -d '{"op":"lesion","mode":"jumble"}'      # jumble | wrong_word | codec_gap | mute | none

# ask it to speak first (operator override; goes through the same bookkeeping)
curl -s -X POST localhost:8430/api/seeds/<id>/entity -H 'content-type: application/json' \
  -d '{"op":"reach"}'

# pause/resume the self layer
curl -s -X POST localhost:8430/api/seeds/<id>/entity -H 'content-type: application/json' \
  -d '{"op":"enable","enabled":false}'
```

Autonomous reach-outs happen after `SEEDMIND_ENTITY_REACH_S` seconds of silence
(default 600) and at most once per `SEEDMIND_ENTITY_REACH_COOLDOWN` (default
1800); both are real seconds. A reach-out streams over the existing SSE bus as
`kind: "entity"` and appears in the chat log marked **spoke first**. On the
next reload, the latest outbox moments are restored into the log.

## Measured (tests)

`python3 tests/test_entity.py` — **39 checks**:

- Needs respond to real events; rest restores energy, study restores
  stimulation, bond decays with silence.
- After 6,000 ticks of alternating scarcity, in scarcity the correct
  affordance ranks first for all four needs:
  energy→rest, stimulation→study, safety→consolidate, bond→reach_out. Learned
  probabilities at the scarcest state: **energy 73%, stimulation 80%, safety
  44%, bond 41%** (chance is 20%). Weights move from zero (L1 ≈ 9.0).
- Goals are named from drives and close only after being lived and satisfied.
- Shared recall cannot see private study; consolidation never digests it.
- A reach-out is recorded, and an answer credits that choice back.
- Save/load resumes with the same RNG and 30 identical next choices.
- Every lesion mode behaves as described and leaves the recorded intent intact.

`python3 tests/entity_live.py` — **13 checks** against a real server process:
chat passes through the self, mute returns nothing while the intent stays in
the log, jumble is labelled, forced reach-out lands in the outbox with a reason
and waits, an answer credits it, and the self survives a server restart.

## Limits and next steps

- Language is still SeedNet's small local model. On a newborn seed replies are
  short ("Home hello vesper?"); measured prior runs get loss to ~2.0–2.16 on
  200–600 KB, not frontier fluency. The self can grow *behaviour* and
  *continuity* now; frontier language needs larger training or an explicit
  tool model, not a relabelled parameter count.
- Next: weight-level separation of studied knowledge from conversational style;
  a self-model/user-model fed by the shared book; richer affordances (recall
  into an answer, sharing a study note deliberately, tool calls with explicit
  operator-granted permissions); and scaling the chosen architecture behind the
  same `predict` interface rather than adding a second brain.
