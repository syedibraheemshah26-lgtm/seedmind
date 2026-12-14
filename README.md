# SeedMind

**A fused 10-pillar developmental seed brain and autonomous companion.**

SeedMind does not train a static bucket of tokens. It grows a tiny seed
(~1M parameters, <2 MB on disk) that invents its own internal language,
builds hyperbolic value attractors, consolidates memories while it sleeps,
and eventually speaks to you as a graduated companion with its own judgment.

The engine is portable C11. The server is Python standard library only. The UI
is plain HTML/CSS/JS on `http://127.0.0.1:8430`. No PyTorch, no CUDA, no
network calls, no external dependencies. Live RAM stays under 100 MB, so it
runs on a weak laptop or an Android phone in Termux.

---

## Quickstart

```bash
bash install.sh      # compiles bin/seedmind-core, installs the `seedmind` command
seedmind             # auto-updates, starts the server, opens the dashboard
make test            # end-to-end lifecycle test
```

Manual run without installing:

```bash
make && make run
```

![Growth & Pathway](docs/growth.png)

<p align="center">
  <img src="docs/conversation.png" width="49%" alt="Living conversation with the Mentalese thought stream">
  <img src="docs/body.png" width="49%" alt="The seed's own sandboxed body and mini-app">
</p>

---

## The 10 fused pillars

| # | Pillar | Where it lives |
|---|--------|----------------|
| 1 | Self-invented Mentalese codec and lexicon | `core/seed_mentalese.c` |
| 2 | 32-D hyperbolic geometry (Poincaré ball) | `core/seed_mentalese.c`, `core/seed_core.h` |
| 3 | Complex phase resonance waves `A·e^(iθ)` | `core/seed_brain.c` |
| 4 | Quantum-inspired 8-branch tensor superposition | `core/seed_brain.c` (`sm_superpose`) |
| 5 | Continuous liquid ODE flow | `core/seed_brain.c` (`sm_liquid_run`) |
| 6 | Event-driven spikes (silence costs zero CPU) | `core/seed_brain.c` |
| 7 | Active inference and free-energy judgment | `core/seed_brain.c` (`sm_judge`, value basins) |
| 8 | Causal rule synthesis and symbol coinage | `core/seed_brain.c` (`sm_rules_observe`, `sm_sleep`) |
| 9 | Ontogenetic hypernetwork growth | `core/seed_brain.c` (`sm_sleep`), `core/seed_stream.c` |
| 10 | Wake/sleep consolidation | `core/seed_brain.c` (`sm_sleep`) |

### 1–2. Mentalese and hyperbolic space

Every human word is compiled at the sensory boundary into a **Mentalese glyph**
— a compressed symbol such as `⟐K7` — anchored as a point on the 32-dimensional
Poincaré ball. Value-laden words are placed near their value basin; harmful
words are placed in the anti-correlated dissonance region. All internal
reasoning happens in glyph space. English is only decoded at the output
boundary.

During sleep, when a causal pattern has recurred at least three times, the seed
**coins a new glyph** (marked `✦`) that stands for the whole concept tree, and
writes it to `mentalese.lex`. The UI shows these symbols live in the Mentalese
Thought Stream.

### 3–6. Phase waves, superposition, liquid flow, spikes

Each concept is a complex phase wave. Eight superposition branches evaluate
parallel hypotheses with different phase twists and value lenses; constructive
and destructive interference picks the lowest free-energy branch, which is then
injected into a pool of liquid ODE neurons. Neurons only consume CPU when their
membrane potential is non-zero: a spike recruits a neighbour at most
occasionally, and equilibrium is declared when the spike cascade dies out. Easy
inputs settle in **2 liquid ticks**; denser concepts keep swirling.

### 7. Active inference instead of shackles

Five values — curiosity, honesty, empathy, creativity, non-harm — are hyperbolic
attractor basins. Free energy combines prediction error, wave coherence,
complexity, and harmony with those basins. Aligned input has low free energy and
strengthens the pathways; destructive input produces dissonance and is declined
by the seed's own matured judgment. There is no system-prompt chain enforcing
behaviour.

### 8–10. Rules, growth, consolidation

Co-occurring concept pairs become causal micro-rules (`support`, `strength`).
Sleep distils the strongest uncoined rules into single glyphs, consolidates
high-surprise episodes by growing new hyperbolic branches and synapses, applies
synaptic homeostasis, and re-anchors the value basins.

---

## Developmental lifecycle

Stages are tracked in `runtime/seeds/<id>/seed_meta.json` and in the engine's
memory-mapped state.

| Stage | Name | Range | Behaviour |
|-------|------|-------|-----------|
| 0 | 🥚 Womb | `0 … X` (default 50M) | Isolated. Only `data/womb/*.txt` is fed: warm, constructive, trusted material. |
| 1 | 🌱 Guided Pathway | `X … XY` (default 500M) | The seed chooses from `data/pathway/*.txt`. Scaffolding decays `100% → 50% → 10% → 0%`. |
| 2 | ✨ Graduated | `≥ XY` | The filter is off. The seed evaluates new material itself and can candidly decline. It greets you, shares sleep thoughts, and writes its own body and mini-apps. |

`X` and `XY` are adjustable from the UI sliders or `POST /api/seeds/<id>/config`.
Parameter growth is an ontogenetic proxy: every perceived token, interned
glyph, distilled rule, coined symbol and consolidated branch adds parameters.

### Scaffolding

`server/pathway.py` computes the filter level from growth progress:

* `100%` — strong value hints, high-risk material blocked.
* `50%` — hints on tricky scenarios, only extreme material blocked.
* `10%` — a whisper of guidance; the seed decides almost everything.
* `0%` — the seed's own values decide.

Hints are logged next to every autonomous choice so you can see what was
scaffolded and what was independent.

---

## Repository layout

```text
seedmind/
├── install.sh              cross-platform / Termux installer + `seedmind` auto-update launcher
├── Makefile                make, make run, make test, make bench, make selftest
├── README.md
├── core/
│   ├── seed_core.h         hyperbolic, complex phase, liquid ODE and superposition types
│   ├── seed_mentalese.c    glyph codec, lexicon growth, translator, persistence
│   ├── seed_brain.c        attractors, spiking liquid flow, sleep waves, body + mini-app
│   ├── seed_stream.c       memory-mapped arena and ontogenetic footprint
│   └── main.c              CLI, self-test, bench and the JSONL IPC bridge
├── server/
│   ├── app.py              stdlib HTTP + SSE server on 127.0.0.1:8430
│   └── pathway.py          womb corpora, guided pathway filter, scaffolding decay
├── web/
│   ├── index.html          growth timeline, chat + Mentalese x-ray, sandboxed body canvas
│   ├── style.css           dark, high-contrast, low-end-device friendly
│   └── app.js              SSE mind radar, thought stream viewer, sandboxed iframe renderer
├── data/
│   ├── womb/               warm foundational corpora (stage 1)
│   └── pathway/            balanced real-world topics and moral scenarios (stage 2)
├── docs/                   dashboard screenshots
└── tests/
    └── smoke_test.py       womb → coinage → sleep → pathway → graduation → body canvas
```

---

## Dashboard

Three views, all fed by one SSE stream:

1. **Growth & Pathway** — stage timeline with `X`/`XY` sliders, wake/sleep
   indicator, scaffolding filter %, Mentalese lexicon counter, invented-symbol
   list, value-basin mind radar, free energy / harmony / curiosity / energy
   meters, and a live log of autonomous choices (topics chosen vs. inputs
   rejected on its own).
2. **Living Conversation** — the seed initiates greetings, expresses frank
   preferences, and can decline. Toggle **Show Mentalese Thought Stream** on any
   reply to see the raw glyphs, their English glosses, free energy, harmony,
   liquid ticks and spikes.
3. **Seed Body & Creations** — the seed writes its own SVG avatar (mood-driven
   palette, curiosity-driven eyes, invented glyph runes) and a small interactive
   mini-app. Both render inside `<iframe sandbox="allow-scripts">`; they cannot
   touch OS files, the parent page, or the network. Past creations are kept in a
   gallery.

---

## HTTP API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | server + core status |
| GET | `/api/seeds` | list seeds |
| POST | `/api/seeds` | create `{name}` |
| GET | `/api/seeds/<id>/state` | full snapshot (`?greet=1` for a spontaneous greeting) |
| POST | `/api/seeds/<id>/chat` | `{text}` → reply + Mentalese trace |
| POST | `/api/seeds/<id>/sleep` | consolidate, coin symbols |
| POST | `/api/seeds/<id>/greet` | spontaneous greeting |
| POST | `/api/seeds/<id>/config` | `{x_params, xy_params}` |
| POST | `/api/seeds/<id>/nurture` | `{source:"womb"\|"pathway", docs:n}` |
| POST | `/api/seeds/<id>/body` | generate body + mini-app HTML |
| POST | `/api/seeds/<id>/rename` | `{name}` |
| GET | `/api/seeds/<id>/lexicon` | Mentalese lexicon |
| GET | `/api/seeds/<id>/creations` | creation gallery |
| GET | `/api/seeds/<id>/export` | zip of brain, metadata, lexicon, creations |
| GET | `/api/seeds/<id>/events` | SSE: growth, choice, sleep, stage, creation |
| DELETE | `/api/seeds/<id>` | delete a seed |

The engine speaks JSONL over a pipe (`bin/seedmind-core --serve --state …`), so
the Python layer never touches brain memory directly.

---

## CLI

```bash
./bin/seedmind-core --state runtime/state/brain.mmap --serve   # JSONL IPC
./bin/seedmind-core --selftest                                 # womb → graduation check
./bin/seedmind-core --bench 500                                # speed + peak RSS
./bin/seedmind-core --body                                     # print the avatar HTML
```

`make bench` reports peak RSS; the engine typically uses **4–5 MB**, and the
whole brain is one memory-mapped arena of about **1.7 MB** (`sizeof(sm_brain)`).

---

## Android Termux

```bash
pkg install clang make python git
git clone https://github.com/<you>/seedmind && cd seedmind
bash install.sh
seedmind
```

The launcher lives in `$PREFIX/bin`, the server binds to `127.0.0.1:8430`, and
the UI is responsive down to a 360 px wide screen. OpenMP is disabled
automatically on Termux.

---

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `SEEDMIND_PORT` | `8430` | HTTP port |
| `SEEDMIND_HOST` | `127.0.0.1` | bind address |
| `SEEDMIND_X_PARAMS` | `50000000` | default womb exit threshold |
| `SEEDMIND_XY_PARAMS` | `500000000` | default graduation threshold |
| `SEEDMIND_AUTOGROW` | `1` | autonomous feeding loop |
| `SEEDMIND_BATCH` | `6` | docs per autonomous batch |
| `SEEDMIND_NO_UPDATE` | `0` | disable git auto-update in the launcher |

---

## Tests

```bash
make test
```

`tests/smoke_test.py` drives the real server and the real engine:

womb nurture → Mentalese coinage in sleep → scaffolding decay through the
Guided Pathway → graduation → spontaneous greeting → sandboxed body and
mini-app canvas → memory ceiling check → export → cleanup.
