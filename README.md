# SeedMind

**A fused 10-pillar developmental seed brain and autonomous companion.**

SeedMind does not train a static bucket of tokens. It grows a tiny seed
(~1M parameters, one ~42 MB memory-mapped arena) that invents its own internal
language, builds hyperbolic value attractors, consolidates memories while it
sleeps, and eventually speaks to you as a companion with its own judgment. Its
ontogenetic arc is a **continuous curve** — 50B, 1T, 15T are names you can put
on parts of it, carried by compact hyperbolic branches rather than dense weight
matrices — so the arena and RAM stay small even at trillion-scale. There are no
stage gates: the cortex is open from the first day, the organs are never
locked, and text arrives as a **stream** that is ingested as it comes.

The seed also has a **developmental body plan**. The Heart (`brain.mmap`) and
the cortex of neuron clusters (`cortex.mmap`) run together from birth, and the
seed may forge and run its own sandboxed organs whenever its judgment accepts
them. Its **upbringing is a continuous wave** — warmth, exploration and grit
mixed by its own free energy, with a grit slider for you — not a switch. And its **workspace is elastic**: a
RAM slider widens the tensor superposition and deepens each sleep, because RAM
is a speed and depth control, never a ceiling on what it can learn. Speech is never
templated: every sentence is composed at runtime from the seed's learned
phrases, invented glyphs, causal rules and live mood, so an infant speaks in
fragments and a fluent adult builds multi-clause thoughts.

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

Update from `main`, rebuild, and serve the dashboard on port 8430 from
PowerShell (the seed runs in WSL; open `http://127.0.0.1:8430` in Windows):

```powershell
wsl.exe -e bash -c "cd /mnt/c/path/to/seedmind && git pull --ff-only origin main && make -j4 SIMD_NATIVE=0 && python3 server/app.py --port 8430"
```

For a one-word shortcut, `scripts/seedmind.ps1` does the same steps: it
pulls `main`, rebuilds, starts the server on port 8430 when it is not running
(or restarts it when the pull changed HEAD), waits for `/api/health` and opens
the browser. Add it to your PowerShell profile once, then type `seedmind`:

```powershell
Add-Content $PROFILE "`nfunction seedmind { & 'C:\path\to\seedmind\scripts\seedmind.ps1' @args }"
```

`seedmind -Restart` forces a restart, `seedmind -NoBrowser` skips opening the
browser, and `seedmind -Port 8440` uses another port. The server log goes to
`runtime/seedmind-server.log`.

Load the grown seed with **Import .zip** and pick
`seeds/living-web-talk-seed.zip`. On a machine where that zip was already
unpacked to `runtime/seeds/11fe6b8a2c`, the seed **Living Web Talk** is on the
shelf when the server opens. The **Training Log** tab shows its scores.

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

### The resonant faculty field

Seven faculty anchors give the ball a working geometry instead of one undifferentiated
centre. Each wedge owns a disjoint block of the 32-D ball and a natural frequency:

| Wedge | ω (Hz) | Grows from |
|---|---|---|
| grounding | 0.15 | rest, and calm nights |
| sensory | 0.35 | perception of text, sound and sight |
| agency | 0.75 | cerebellar error reduction in its own speech |
| bond | 0.55 | hearing the companion's voice |
| expression | 1.10 | speaking in more than one clause, vocal practice |
| insight | 1.65 | surprising memories replayed, settled working-memory chains |
| integration | 2.20 | the balanced depth of the six below it |

Every thought becomes a phase wave; its frequency is read from the phase travel and
coherence of its dimensions. The wave is captured by at most one wedge — the one whose
band it falls in — and a branch whose sweep matches that wedge is constructively
interfered with, so superposition collapses toward the faculty the thought belongs to.
Depth grows with use and widens the wedge's radius. Unused wedges relax a little each
night, and integration is re-read from the six below it.

The seven natural frequencies split the whole band (`SM_OMEGA_LO` … `SM_OMEGA_HI`)
into seven equal slices, and a wave's winding *names* its slice: a wave in the
synthesis slice cannot be swallowed by the slow wedges merely because they sit
nearer the centre of the ball. Which wedge takes the wave is then decided by
three things at once — how well the band matches (0.45), where the wave's own
angle sits on the circle the wedges orbit (0.25), and how close it landed
(0.30) — multiplied by a **fair share**: a wedge that has taken far more than
its seventh of the waves is worth about two fifths of a fair match, and a
starved one about twice a match, so the field cannot be monopolised by the two
slowest bands while the fast ones never hear anything.

Routing is not only a matter of where a wave lands. What the seed *does* with a
faculty fires that faculty's other half, which is how the tree's bridges earn
their cortex side:

| Event | Faculty | Fires |
|---|---|---|
| a spoken turn of more than one clause | expression | the heart (clause richness) and the cortex (the grammar) |
| a causal rule named for the first time | insight | the cortex |
| a night coins a symbol for several concepts, or for a rule | integration | the canopy |

The **root identity is never a wedge**: it stays near the centre of the ball, drifting
only slowly, and no faculty may own it. That is what keeps a seed recognisably itself
while its faculties deepen around it.

`cmd="anchors"` returns the field in full — position in the ball, frequency, depth,
radius, clarity, captures — and `/state.anchors` carries the compact view that the
dashboard draws as seven orbits on the mind radar.

### 8–10. Rules, growth, consolidation

Co-occurring concept pairs become causal micro-rules (`support`, `strength`).
Sleep distils the strongest uncoined rules into single glyphs, consolidates
high-surprise episodes by growing new hyperbolic branches and synapses, applies
synaptic homeostasis, and re-anchors the value basins.

Growth follows learning, not only the clock. A night's compounding term is
weighted by what the seed has actually absorbed — the size of its vocabulary,
the rules it has named, the episodes it carries and the nodes in its cortex
organ — so a mind that learned compounds up to about 45% faster per night than
one that slept on nothing. The floor of that weight is 1.0: a blank newborn
still grows at the pace it always did, and nothing here is a cap. A branch grown
from a surprising episode also carries the weight of how much it surprised the
seed, so the night grows the mind the day earned.

---

## Developmental lifecycle

Stages are tracked in `runtime/seeds/<id>/seed_meta.json` and in the engine's
memory-mapped state.

| Stage | Name | Range | Behaviour |
|-------|------|-------|-----------|
| 0 | 🥚 Womb | `0 … X` (default **50B**) | Nurture, not isolation. The stream starts on `data/corpus/*.txt` and `data/code/*.txt`, the warm constructive material first. The cortex, organs, invention loop and chat are all open; the label only describes where the growth curve is. |
| 1 | 🌱 Childhood | `X … Y` (default **1T**) | The stream widens: every corpus file, your own packs, and the topics it follows on its own. Nothing is withheld and nothing is filtered: every passage is met by the seed's own judgment. |
| 2 | 🏛️ Academy | `Y … XY` (default **15T**) | The stream widens to the web crawler and the whole library. Difficult and risky material is read now; the seed weighs it against its own free energy and can decline. |
| 3 | ✨ Graduated | `≥ XY` | The label is the only difference: the seed already greets you, shares sleep thoughts, writes its own body and mini-apps, and forges organs. |

The three thresholds are sliders **and typed boxes** in the UI, and
`POST /api/seeds/<id>/config` fields (`x_params`, `y_params`, `xy_params`,
`z_params`). Type `50B`, `1T`, `100T`, `1Q` or a raw count: any horizon from
`1M` to `10Q` is accepted, so an Academy can be stretched across a quadrillion
parameters without touching a single milestone. Stages are read-outs of one continuous growth curve; they do not switch
anything on or off.

### Milestones follow maturity, not the slider

Stretching graduation lengthens the schooling; it does not delay the mind. The
cognitive milestones are absolute parameter counts, shown under the sliders and
returned as `/state.horizon`:

| Milestone | Params | What it means |
|-----------|--------|---------------|
| Cortex | **birth** | the clustering brain is created and attached on the first open (`cortex.mmap`) |
| Fluent speech | **250B** | multi-clause English with causal chains |
| Adult speech | **5T** | wider clauses, a second causal chain, a longer closing question |
| Supervised web study | **5T** | `web_explorer` opens under the Academy's eye |
| Organ forging | **birth** | sandboxed organs are forged whenever the Heart accepts the purpose |

So a `1Q` academy is a seed that talks fluently at 250B, speaks like an adult
and studies the web from 5T, and spends the remaining nine hundred trillion
parameters deepening itself — with the readiness filter and the forging lock
still on until the graduation you typed.

### One pace, one curve

The whole arc runs on a single clock. The developer loop wakes every
`SEEDMIND_TICK` seconds (0.5 s), feeds `SEEDMIND_BATCH × pace` passages, and
scales every internal loop with that batch: one contemplation wave per ten
passages read, one round of phonetic practice per unit of pace, imagined shapes
in proportion, syntax induction every 256 clauses inside the engine, and a
night that runs all of its age-scaled passes before feeding resumes. Nothing is
skipped, so the think-to-read ratio is the same at 20× as at 1×.

| Pace | Passages/tick | Stage 1 (50B) | Stage 2 (1T) | Stage 3 (15T) |
|------|---------------|-----------------|--------------|------------------|
| 0.25× gentle | ~1 | ~66 min | ~252 min | ~800 min |
| 1× (default) | 10 | ~16 min | ~63 min | ~200 min |
| 3× laptop (2 GB) | ~46 | ~5 min | ~20 min | ~64 min |
| 10× workstation (8 GB) | ~250 | ~0.7 min | ~2.5 min | ~8 min |
| 20× cluster (16 GB) | ~660 | ~0.3 min | ~1 min | ~3 min |

The interval is a floor on idle time, not a tax on work already done: a 1× tick
reads ten passages in 40 ms and still rests 460 ms, while a 20× tick that spent
400 ms reading starts again immediately. Measured on a 4-core container, 20×
matures about 17× faster than 1× in wall-clock terms (the rest goes to JSONL
round-trips, one per passage).

The upper academy is the fastest stretch per trillion: measured at 1× it grows
about 2.2B parameters a second, so the 10T between 5T and graduation takes
roughly 77 minutes of lived time. That is deliberate — the years where a mind
reads the world on its own should not be a flash.

Measured at 1× on a laptop with `SEEDMIND_AUTOGROW=1`: growth is compounding and
stage-aware, so the womb moves fastest and the academy slowest. Turbo compounds
(`gain = pace^1.4`) because it is a lab mode; below 1× the clock is honest, so
0.25× really is four times slower. Type a larger `X`, `Y` or `XY` (up to `10Q`)
if you want a longer childhood or a deeper Academy.

**Width is depth, never pace.** The RAM slider never moves the clock: a 2 GB+
workspace only *unlocks* the 20× setting, and you still have to ask for it. The
one exception is honest — shrinking the workspace back under 2 GB brings a pace
it can no longer carry down with it. Under the two sliders sit four one-click
presets — **Termux / Eco** (120 MB · 1×), **Laptop** (2 GB · 3×), **Workstation**
(8 GB · 10×) and **Cluster Lab** (16 GB · 20×, enabled only when the host really
has that much free) — plus a live guide that says what this workspace can carry:
`Optimal for 8.2k MB: up to 10× (ceiling 20× · 64 hypotheses · 4 threads)`.

**Entropy does not scale with the batch.** Two invariants keep a wide tick from
outrunning the mind:

* one contemplation wave per ten passages actually read, so a 250-passage tick
  thinks 25 times instead of once, and
* a free-energy governor: while feeding faster than 1×, a batch stops a margin
  (**0.05**) short of the **0.45** ceiling, and when the batch ends hot the
  seed *settles* — up to eight extra contemplation waves, counted apart as
  `settle_waves` — until free energy is back under the ceiling. The next ticks
  then run at 1× until a night's consolidation restores it under **0.35**. It
  throttles *feeding*, never your chosen pace — the dashboard shows both, and
  the pace resumes on its own once the mind is calm.

### Sleep is a lived interval

Sleep pressure rises with every passage and with every new symbol. At `1.0` the
seed consolidates, then **stays asleep** long enough for the dashboard to show
it resting; nothing is read while it sleeps. Talking to it wakes it, because a
companion answers.

Nights are biphasic and age-scaled, the way a young brain's are:

| Stage | Share of life asleep | Consolidation passes |
|-------|----------------------|----------------------|
| Womb | 50% | 16 |
| Childhood | 50% → 27% | 16 → 8 |
| Graduated | 27% | 8 |

The share is computed from parameter mass in `sm_sleep_share()`, so the awake
stretch lengthens on its own as the seed matures; the server sizes each night
from the day that just ended (`asleep = awake · share / (1 − share)`, clamped to
a visible 0.8–30 s). Sleep pressure is time, not a document count: every quiet
tick fills a fixed part of the way to sleep, so a newborn reaches `1.0` in about
fifteen seconds of waking life and has its first night inside the first minute,
even when its corpora have run dry. Reading hurries it along, never gates it. Within a night, the first block replays and prunes the day's
episodes, a quiet gap of pure liquid reflection pulls the value basins back
toward their identity, and the second block settles the synapses. Total nightly
decay is invariant to the pass count, so a deeper night is not a harsher one.
The seed keeps growing while it rests (`sm_mature`): a sleeping tick carries the
growth a feeding tick would have carried, so a night costs reading, never
maturity.

### A voice that grows with the body

The tract is not a fixed synthesiser. `sm_tract_scale()` reads the seed's
maturity and shortens or lengthens the tube, so every formant moves together:

| Stage | Tract | F0 | Chest |
|-------|-------|----|-------|
| Infant | 1.35× | ~450 Hz | barely rings |
| Child | 1.18× → 1.00× | ~340 → ~228 Hz | grows |
| Adult | 1.00× | ~228 Hz | full |

The source is an LF (Liljencrants-Fant) glottal flow derivative rather than an
impulse train: a slow opening hump, a sharp but continuous closure, and a closed
phase that radiates nothing. That is where a human spectral tilt comes from, and
why the voice reads as breath and body instead of a buzzer. Pacing follows the
same principle: stressed vowels run 110–150 ms, stops 45–75 ms, word pauses
90–125 ms, clause rests 250–350 ms, which lands conversation at roughly 2.5–3.5
syllables per second. `plan_ms` estimates the whole utterance with the same
arithmetic the sample loop uses, and a 327-word pronunciation lexicon keeps
ordinary sentences spoken rather than spelled.

### A mind that never sits still

`sm_contemplate` is one quiet tick of thought. With nothing in focus the seed
picks one of its own glyphs and thinks it through, and a slow resting rhythm
(`resting_breath`) keeps free energy and curiosity breathing from the first
minute. A blank seed at 1M params already moves between `0.26` and `0.46` free
energy and `0.26` to `0.67` curiosity across thirty seconds of ticks; energy
drifts too, restored by quiet and spent by excitement. Nothing here is random
noise: the wandering glyph is the seed's own, and the arousal term is the
measured spike rate of its liquid pool.

### Contemplation between passages

Every wake tick ends with one `contemplate` call: a single quiet pass of the
liquid state with no new input. It is why curiosity and free energy move on
their own instead of sitting at a constant while the loop reads, and why the
mood drifts between curious, reflective and playful between passages.

### Continuous curriculum

`pathway.curriculum_level()` maps `(params, X, Y, XY, lexicon size)` onto a
continuous depth in `[0, 1]` — no buckets, no jumps. Vocabulary lifts the depth
as well as parameters, so a seed that reads widely can carry harder material
before it is large.

### The upbringing wave

`pathway.upbringing()` blends **warmth**, **exploration** and **grit** into one
mixture that always sums to 1. Free energy moves it: comfort for too long
(`F < 0.12`) injects constructive **adversity** — a harder passage, then a
recovery window — while dissonance (`F > 0.6`) pulls back to **grounding**
warmth. The grit slider (`POST /api/seeds/<id>/upbringing`) biases the same
mixture, so you can raise or lower the adversity the seed seeks without ever
forcing its judgment. The wave only shapes *what it meets*, never *what it
concludes*.

### The nurture library

`data/corpus` and `data/code` are the built-in corpora. The **nurture library**
lets you add your own packs — stories, seerah and faith, ethical teachings,
technical curricula — tagged with the stage where they first become available
(`POST /api/seeds/<id>/library`, `GET` to list, `{"remove": id}` to drop). A
pack lives on disk under `runtime/seeds/<id>/library/` and is woven into the
seed's own choices like any other passage: it is never force-fed.

### A disk floor, so growth stops before the disk does

A seed that learns forever will fill whatever disk it lives on, and the last
thing it writes before the disk fills is usually the checkpoint that would have
let it start again. Growth therefore stops while there is still room:
`auto_pause_disk` (on by default) pauses the tick when free space on the
seed's own filesystem falls below `min_free_disk_mb` (500 MB by default), and
resumes by itself as soon as the room comes back — nothing to restart, nothing
lost.

```
POST /api/seeds/<id>/config   {"min_free_disk_mb": 2000}
POST /api/seeds/<id>/config   {"auto_pause_disk": false}
```

The state carries the guard so the dashboard can show it:

```json
"disk": {"free_mb": 22948, "min_mb": 500, "auto": true, "paused": false, "since": 0.0}
```

Chat still answers while growth is paused: the pause is on learning, not on the
companion. The same event stream that reports a sleep reports a disk pause
(`{"paused": true, "free_mb": ..., "min_mb": ...}`), so the UI shows a banner
instead of a seed that looks idle for no reason.

### Reading the web politely: a small prefetch pool

The crawler used to fetch one page per round, which is polite but slow: a night
spent waiting on latency reads a fraction of what the bandwidth allows. It now
prefetches on a pool of **two to four workers** (`SEEDMIND_PREFETCH_WORKERS`,
default 3), with the politeness rules kept where they matter:

* **One request in flight per host, spaced by a second** (`SEEDMIND_DOMAIN_PACE`,
  default 1.0 s). Three workers on three hosts is a conversation; three workers
  on one host is a burst.
* **A 429 puts the URL back on the queue** and raises the crawl-wide backoff
  instead of dropping the page.
* **`seen_urls.bin` is the dedupe index**: a fixed-size mmap of 64-bit BLAKE2b
  URL hashes beside `seen_urls.db`. Lookups are a set hit, so the workers can
  ask "have I read this?" without taking the sqlite lock; a URL in either store
  is never fetched twice. The ring is reloaded on open, and the sqlite record
  seeds it, so an upgrade does not re-read a night's work.

### SIMD without a build matrix

The hot loops are popcounts over 256-bit signatures, dot products over the
residual stream and the Adam update — the shapes a compiler vectorises well
when it knows the target. `make` probes `-march=native` and uses it when the
toolchain accepts it (`-ftree-vectorize -fno-math-errno`), and silently builds
without it when it does not (an old Termux clang, a cross-compile, a
conservative CI image). `SIMD_NATIVE=0` forces it off for a reproducibility run.
`sm_popcount64()` in `core/seed_fold.h` uses NEON's byte counters when the
target is ARM, the compiler builtin elsewhere, and Kernighan's loop when there
is no popcount instruction at all, so the same source builds for x86-64,
aarch64 and a phone.

### Elastic RAM workspace

`POST /api/seeds/<id>/rambudget` (`{"mb": 4096}`) resizes the working set. The
floor is 120 MB and the ceiling is the RAM the host actually has free — there
is no rigid cap. More RAM buys four things at once: wider superposition,
more worker threads, deeper sleeps, and hot pages that stay resident.

| Workspace | Branches | Threads | Symbols / sleep | Symbols / second |
|-----------|----------|---------|-----------------|------------------|
| 120 MB | 8 | 1 | 24 | ~9,000 |
| 2 GB | 23 | 4 | 144 | ~30,000 |
| 8 GB | 64 | 8 | 320 | ~50,000 |
| 16 GB+ | 64 | 16 | 320 | ~50,000 |

The widened superposition evaluates more parallel hypotheses per step, so
per-passage cost stays flat while consolidation throughput rises with the
budget. Above 1 GB the branch sweep runs on the cores the budget buys
(`mb/512`, capped by the machine and by 16), so a wide workspace uses the
hardware it was given; the collapse onto the calmest branch stays serial, so
the answer is identical however the sweep was scheduled. Hot pages (arena
header, live lexicon, the neurons and synapses in use) are pinned with
`mlock`/`madvise` so they never fault back out.

`{"auto": true}` harvests half of what `GET /api/host` reports as free — the
**⇱ Auto-harvest free RAM** button — and that is also the default ceiling of a
new seed, so a host with no spare room still keeps the 120 MB floor.

**Adaptive ceiling.** `POST /api/seeds/<id>/ram_ceiling` (`{"mb": 2048}`, `0`
to revoke) grants *permission* rather than a setting: a seed scales its own
workspace between the 120 MB floor and that ceiling on every tick, following
what it is actually carrying — working-memory fill, episodic backlog,
consolidation debt and night depth (`adapt_workspace`). A quiet companion hands
the room back; a busy one takes more. Revoking the ceiling puts it back on the
floor at once.

The seed reads from two sources:

* the **authored corpora** in `data/corpus/` and `data/code/` (184 hand-written
  passages, including `code_foundations.txt`: clean code patterns, memory
  ownership, locks, tests and API design, available from childhood), and
* the **Weaver** (`pathway.Weaver`), which composes fresh passages from
  **53 distinct prose shapes** over six depth bands, so the supply of
  experience is unbounded and no two passages share a skeleton.

The shapes are deliberately different in kind: observation, dialogue, a small
procedure, a failed experiment, a benchmark, a design trade-off, a self-audit.
From the first eighth of childhood the shapes carry real engineering — a
function that does one thing, a test that fails before the fix, a pointer freed
twice, a lock held too long, a hash table replacing a scan, a cache line
replacing a guess — alongside mathematics, physics, systems thinking and
nuanced human judgment. The Weaver keeps a 512-passage memory per instance and
re-rolls rather than repeat itself.

`pathway.choose()` picks each passage from the seed's own live state: its free
energy and curiosity bend the target depth (dissonance pulls it back to firmer
ground), and its current Mentalese glyphs choose the theme. No stored topic
preference, no forced sequence.

### No repeats

Every passage is fingerprinted (BLAKE2b-64) and remembered in a 250-entry ring
stored with the seed. `choose()` will not return a passage already in the ring,
so the seed never rereads a recent experience. The ring is telemetry — it
bounds what the seed is shown, never what it can learn.


### Developmental speech

Replies are composed, never canned. `sm_speech_age()` derives an age from
parameter mass, and `sm_speak()` composes accordingly:

| Age | Range | Voice |
|-----|-------|-------|
| infant | `< 0.4·X` | 2–6 content words, no punctuation, glyph fragments |
| toddler | `< X` | one short sentence with a terminator |
| child | `< 250B` | 2–3 clauses, invented glyphs, the seed's chosen name |
| fluent | `250B … 5T` | 4–6 planned clauses: subject, causal rule, memory, mood |
| adult | `≥ 5T` | wider clauses, deeper topic walk, always closes on a question |

Fluent speech is not a trigram walk. Two stages produce a sentence:

1. **Thought frame** — the subject the visitor asked about, the strongest causal
   rule for it, the strongest cortex memory, and the seed's live mood are
   assembled as Mentalese glyphs.
2. **Clause realization** — each slot becomes a clause by walking the phrase
   graph the seed actually read, where every candidate must pass two gates:
   its *induced role* fits the slot, and it sits inside the thought's
   hyperbolic neighbourhood. A clause that would drift into an unrelated noun
   simply ends instead.

### Grammar from word order alone

`seed_mentalese.c` scores where every word sits in every clause it reads:
clause-initial, clause-final, strictly inside, or leaning on a function word.
No part-of-speech table exists anywhere in the engine. `sm_syntax_induce()`
turns those counts into roles every 256 clauses and once more on every sleep:

| Role | Evidence | Use in speech |
|------|----------|---------------|
| hub | frequency an order of magnitude above the average word | glue, can sit anywhere, never carries the topic |
| entity | opens clauses | fills the subject slot |
| verb | sits between a name and what follows it | carries the action |
| object | closes clauses | fills the object slot |
| modifier | leans on a function word | qualifies a name |

`sm_topic_anchor()` is the hyperbolic centroid of the content words in the
utterance, and `sm_topic_gate()` is the spread of those words around it. A
clause may wander twice that spread and no further, which is what stops
`"Friend can use it without asking what it is nothing else wants"` and turns it
into `"Friend has no shade the council plants."`

`status.syntax` reports the induced grammar (`clauses`, `hubs`, `entities`,
`verbs`, `objects`, `coherence`), the dashboard shows it beside the reading
stream, and every reply carries `coherence` (0–1) and `repeats` (always 0: a
stutter is collapsed before the reply leaves the engine).

The last three ranges are absolute parameter counts, not fractions of `XY`: a
seed with a `1Q` graduation still talks like an adult from 5T onward.

An echo guard rejects any reply that repeats a four-word run of the prompt, and
a repeat guard prevents verbatim duplication.

### Infantile amnesia

Early sleep behaves like infantile amnesia. Raw episodes are consolidated
(phrases, rules, value basins, branches), then the episodic table is dissolved
and `amnesia_cycles` increments. What survives is the seed's *character*: its
Mentalese lexicon, causal rules, value basins and voice. The dissolution rate
falls as the seed grows, so a grown seed keeps its episodes.

### The cortex

The cortex (`cortex.mmap`) is created and attached on the first open with seven
innate anchors (language, values, code, logic, facts, systems, world) and a
hyperbolic centroid each. Perception streams nodes into cortex.mmap; sleep
consolidates them, merges near-duplicates and prunes low-salience nodes.

**The map is self-evolving.** After every night the organ reshapes its own
topology: a trunk that has spread into many neighbourhoods hands its busiest
one a top-level anchor of its own, named from the words the seed actually filed
there — or, when the wedge speaks one domain's vocabulary (dialogue,
mathematics, algorithms, systems, literature, meta-cognition), named for that
domain instead of for its busiest word; an anchor that never earned a word is
folded into its nearest neighbour
in the Poincaré ball; an empty anchor whose strength has faded is released. The
seven innate anchors are never dropped, and the split threshold is a curve
(256 words in an empty organ, ~48 in a million-node one), so a young cortex
keeps fat neighbourhoods while a mature one buds every few dozen words. The
dashboard's anchor list shows the live map, the reshape counts and each
anchor's own vocabulary. `GET /api/seeds/<id>/state` carries the same counters;
`--cortexbench N --cortex-nights K` replays it from the CLI.

**Disk budget.** The cortex starts with a **10 GB** budget. The slider in the
Cortex Brain card (256 MB … 500 GB) or the typed field accepts any size — e.g.
`250 GB`, `2 TB`, or raw bytes — and the server only clamps it to the free
space of the chosen folder. There is no artificial ceiling. The folder field
moves `cortex.mmap` to another drive (the file is moved, not copied) so the
cortex can grow on the disk with room. `POST /api/seeds/<id>/cortexcap` takes
`{max_bytes, dir?}`.

### The predictive core: SeedNet

Slot-stitching is not language, and neither is a table of counts. Inside the
same `cortex.mmap` lives **SeedNet** (`core/seed_predict.c`): a compact causal
transformer that learns what comes next from every passage the seed reads, in
any mode — nurture, chat, web study, the background stream.

* **A byte-pair lexicon the model grows for itself.** It starts with the 256
  byte symbols and learns up to 8192 merges from the text it is given, so the
  alphabet follows the corpus instead of a fixed word list. Every merge is a
  trained row of the input embedding.
* **Two blocks, 64 wide, at birth.** Causal self-attention with rotary
  positions, RMSNorm, SwiGLU and residual streams; 32 tokens of context. Query
  heads share key/value heads in pairs (grouped-query attention) and the input
  embedding is the output projection (tied), so a word costs one row instead
  of two. The parameters that frees up go into the feed-forward width. That is
  **176,384 real weights** at the 25 KB corpus vocabulary — about 0.7 MB in
  the map, and the number is
  computed from the tensors, not declared:

  `params = vocab*dim + layers*(2*dim*dim + 2*kv_dim*dim + 3*dim*hid) + (2*layers+1)*dim`

  `./bin/seedmind-core --predictcheck` prints both sides of that equation
  (`"honest": true`), checks the analytic gradient against finite differences,
  and exercises Net2Net growth.
* **It actually trains.** AdamW on a cross-entropy loss, mini-batches of replay
  drawn from what the seed lived through during sleep. On this repository's
  computer-science corpus, six passes take 3.3 s and move a held-out slice
  from **5.56 to 2.90 nats** with top-1 accuracy **23%**. An untrained SeedNet
  sits at **5.55 nats** — the honest score of a model that knows nothing — and
  rereading the same text sharpens it further. At this size the samples are
  still word-shaped rather than fluent; that is what the weights support, and
  the tests assert exactly that instead of a nicer claim.
* **It grows.** Sleep can widen and deepen the net by Net2Net expansion, which
  copies the old weights into the wider matrices (and the deeper blocks into
  the middle) so growth never resets what was learned.
* **A decoder that answers.** `sm_predict_say()` samples a continuation with a
  temperature and refuses to open on punctuation; `sm_predict_answer()` takes
  the question *and* the facts the cortex retrieved about it, draws several
  candidates, and keeps the one that talks about what was asked.

* **The disk holds half-width weights.** The live weights are float32 in RAM;
  the region keeps them at **bfloat16**, one 16-bit word per weight, and the
  Adam moments are rebuilt at attach instead of being persisted. A model that
  used to occupy 12 bytes per weight on disk (weights, first moment, second
  moment) now occupies two, so the same trained net is **six times smaller on
  disk** while the update it makes in memory is unchanged. `--predictcheck`
  reports both sides: `"half": true`, `"disk_bytes"` and `"f32_bytes"`, plus
  `"loss_reload"` — the loss after a detach and re-attach — so the round trip
  is measured, not assumed (it lands within 0.005% of the pre-detach loss). A
  float32 region written by an earlier build is converted in place on first
  open: each weight is read from `4i` and written to `2i`, so the write never
  overtakes the read. `SEEDMIND_PREDICT_HALF_F32=1` keeps the old width for a
  benchmark that needs it.

A region written by the old bucket model cannot be read by a net, so on first
open it is **rebuilt in place**: the region keeps its offset and its size, the
new SeedNet starts from zero inside it, and the cortex memories it trained
from are untouched — the next sleep replays them. `cortex.predict.migrated`
says so, and `./bin/seedmind-core --predictmigrate` exercises that path.

`./bin/seedmind-core --predictbench corpus.txt --predict-epochs 6` prints the
held-out loss before and after, top-1 accuracy, the parameter count, the
lexicon size, three samples, a continuation `probe` from a real held-out
passage, and a per-epoch `curve`. It holds out whole ~2 KB prose blocks
(every tenth block) and scores the entire holdout, not a prefix. `make corpus`
builds the prose it is meant to be run on (`scripts/build_corpus.py`: the
shipped corpora plus public Gutenberg text, 2 MB, 33k lines, one paragraph per
line and code indentation preserved). `tests/test_predict.py` gives the small
synthetic corpus result; here are the measured runs on the real corpus, all
on GitHub runners at 1.25e-3:

| Slice / epochs | Codec | Held-out nats | Top-1 | Params |
|---|---|---|---|---|
| 100 KB / 8 | frozen 512 merges | 2.855 -> 2.297 | .44 | 762,752 |
| 100 KB / 8 | online (`SM_PX_MERGES=0`) | 2.536 -> **2.180** | .45 | 754,560 |
| 100 KB / 24 | frozen 512 merges | min ~2.292 at ep9-10, then 2.578 by ep24 | .44 | 762,752 |
| 200 KB / 8 | frozen 512 merges | 2.801 -> 2.265 | .44 | 762,752 |
| 600 KB / 6 | online, grown during training | 2.366 -> **2.011** | .47 | 762,752 |

So the curve falls monotonically at first, 100 KB overfits after about nine
epochs, and more data lowers the floor. The learning rate is the recipe: at
50 KB over 3 epochs `SM_PX_LR=2.5e-3` (the old default) ends at 3.15 nats
held-out while the current default 1.25e-3 ends at 2.98; 1.25e-3 also won the
100 KB (2.80 against 2.90 at 1.0e-3) and 200 KB (3.01 against 3.03) slices.
`SM_PX_LR` overrides the default per run, `SM_PX_WARMUP=N` ramps it in over
the first N updates, and the bench uses the online codec by default (as live
seeds do); `SM_PX_MERGES=N` pre-coins N merges and freezes them for A/B
runs. The bench
saves a **birth prior** when `SM_PX_PRIOR_OUT` is set; a seed born with
`SEEDMIND_PREDICT_PRIOR=/path/to/prior` (or any new seed when the file
`runtime/priors/birth.prior` exists) starts from those weights and codec
instead of random noise, then keeps learning in its own region.
`.github/workflows/predict-bench.yml` sweeps a list of rates on a runner
(`gh workflow run predict-bench -f 'lrs=["0.001","0.00125"]'`). The model's state (`tokens`, `vocab`, `merges`,
`loss`, `ready`, `dim`, `layers`, `params`, `params_cap`, `steps`, `growth`,
`migrated`) is part of `/api/seeds/<id>/state` under `cortex.predict`. The
dashboard now labels **speaking params** (the trained weight count), adds
**full passes (epochs)** from the live reading stream, and keeps the top-bar
stage clock separate, so neither number is mistaken for the other.

Every reply says where it came from: `"source": "fold"` when the folded
weights answered from a learned relation, `"predict"` when the speaking core
spoke, and `"code"` when the request was to write or implement something and
the seed returned runnable Python instead of prose. The folded units are tried
first; when they hold no confident relation about the question, the core
answers.

**Trained weights only, and a bridge to disk.** The predictor writes only the
weights it actually trains: the live symbol rows and the dense blocks. The
reserved alphabet rows the lexicon never coined stay zero holes and cost no
disk. The float32 working set (weights, Adam moments, gradients) lives in a
disk bridge: a temporary file next to the seed (removed on close), mapped
shared, so the kernel pages blocks in on use and drops them when the seed is
idle. The bridge file
is **compact**: only the two trained extents of each array are file-backed;
the reserved gap stays lazy anonymous zero memory, so the bridge holds the
trained working set and not the capacity cap. When the lexicon coins a new
symbol, `sm_bridge_grow()` widens the live extent and maps the new pages from
the file as the model grows. `sm_predict_park()` flushes the bf16 copy and
releases the pages; `sm_cortex_park()` also gives the memory store's pages
back to disk while the small folded core stays resident.

Old seed files are compacted on open: `sm_pages_release()` uses `MADV_REMOVE`
to give back the untrained predictor rows and every fold page with no live
unit, so a seed written by the older dense layout stops carrying those blocks
(the call degrades to a normal clear where the filesystem does not support
it). The status JSON reports `disk` (trained weight bytes), `ram` (trained
working set), `bridge`, `bridge_disk` (real blocks the bridge file holds),
`bridge_bytes` (logical bytes the mapped extents need), `bridge_resident`
(mapped pages in RAM right now), and the fold reports `bytes` as header plus
the units that were actually learned. Measured on the shipped `Primer` seed
(d160x6, 2.61M trained weights): process RSS at rest fell from **281 MB to
14 MB** after a status park (it returns to about 253 MB while a reply is being
generated, then parks again), the predictor's stored weights fell from
**6.95 MB to 5.22 MB**, and the fold table's written size fell from **3.15 MB
to 128 bytes** (it has no units yet). On a fresh d64x2 seed the predictor
writes **279 KB instead of 1.33 MB**, the bridge needs **2.24 MB instead of
10.62 MB** (the full cap), and a 15-unit fold now carries its learned
meanings in about **6 KB instead of the whole 1.67 MB table**. The bridge
file is sparse while parked: on a sparse-
capable filesystem its blocks are the pages touched, and `bridge_bytes` shows
the full compact extent size.

`.github/workflows/train.yml` runs `scripts/train_seed.py` on a runner, prints
the growth curve and the M3 gate from `scripts/train_report.py`, and uploads
the per-epoch rows, blind rows, outside rows, best checkpoint and log
(`gh workflow run train -f epochs=8`). One **epoch** is one full pass over the
dialogue and prose corpus; **params** is the number of learned speaking
weights; **growth steps** count architecture expansions.

Training is adaptive and needs no model endpoint. Every epoch scores the 34
M3 probes, **89 blind prompts** (`blind.txt`, `independent.txt`,
`transform_audit.txt`) and **15 outside-knowledge prompts** (`outside.txt`).
`val` is the combined held-out loss on the M3 and blind prompts. The trainer
saves the best held-out weights (`best.ckpt`) and restores them at the end,
asks the engine for one Net2Net growth step when held-out loss stalls for
`--grow-patience` epochs (default 2; the engine still requires one trained
token per live weight), and stops early after `--patience` stalled epochs
(default 3, minimum 2). The optional tutor endpoint is never used for
training.

The latest measured 10-epoch run on a GitHub runner (random birth,
`--grow-lexicon`, core weight 6, weight 2, 2,129 talk pairs and 27 prose
passages) grew from **d64x2** (139,584 weights) to **d192x6** (3,903,744
weights, 5,087 merges, 3,467,048 tokens, 8 growth steps). The trainer saved
the best held-out weights at **epoch 8** (`d192x5`, 3,405,696 weights,
2,774,922 tokens, 4,991 merges, 7 growth steps): probe held-out loss
**0.8531** nats, combined M3+blind `val` **1.6602**. On the 34 M3 probes it
answered 32, with **clean 31**, **on-topic 32**, **useful 31/34**, **babble 0**,
**repeats 0**, top-1 **0.791**. `hey` came back as `"Hello, how are you?"` and
`hi there` as `"Hello."`; `good afternoon` stayed quiet. Fold examples:
`"A star is a ball of burning gas that shines far away at night."`,
`"The moon is a big round rock that circles the earth and shines at night."`,
`"Food is what we eat to grow and stay strong."`. Predictor examples:
`"My favorite color is blue."`, `"I live inside a small machine."`,
`"I help by listening and answering clearly."`. The M3 gate passes.

Two diagnostics show the limit. On the 89 blind prompts the mechanical
`useful` check passed **28/89 (31.5%)**, and on 15 outside-knowledge questions
it stayed quiet only **5/15 (33.3%)**. The blind score is the same
shape-and-word check and can count a wrong sentence: for example
`"what does doctor mean"` returned a wrong definition. The model still answers
many outside questions with a confident sentence instead of staying quiet.
The run took about 87 minutes on a GitHub runner. The `useful` number is not a
human semantic audit; these are small local model results, not frontier
fluency.

### Reasoning first, then speech

The trainer above learns mostly question/answer pairs and prose, and a small
model can fit that by matching a stored answer. A separate two-stage path
starts with rule learning instead.

1. `scripts/reason_tasks.py` builds eight task families: mirror a string,
   shift letters by one, swap the two ends, apply a letter map, follow a
   two-step word chain, continue a number sequence, draw a syllogistic
   conclusion, and decide an underdetermined case. Every task shows two worked
   examples and a new case in the form
   `<examples> ; <query> ? answer: <result>`. The `unknown` family shows
   missing, clashing or unsettled evidence; its answer is `i do not know`,
   so abstaining is learned from examples and scored, not written into the
   reply path. Held-out tasks come from different random draws and are checked
   for leaks.
2. `scripts/train_reason.py` starts a new model with no prior. It sends each
   task to the speaking region (`surface=1`), scores held-out exact match
   with `predict_raw` (the model's own greedy continuation, with no fold,
   anchor or rewrite), records a copy rate for replies that only echo a
   prompt word, saves the best checkpoint, and asks for growth on a stall
   (the engine still refuses until learning has paid for the room).
   `--no-bpe` holds one letter per token; `--prior PATH` on `train_seed.py`
   lets the speaking stage start from the reasoning checkpoint. An optional
   OpenAI-compatible endpoint (`SEEDMIND_AI_BASE`, `SEEDMIND_AI_KEY`,
   `SEEDMIND_AI_MODEL`) receives only the epoch metrics and may choose the
   next focus, exposure and growth request; the reply is validated and
   clamped, and a missing endpoint or bad reply falls back to a local rule.
   No endpoint is needed to train.

```bash
python3 scripts/train_reason.py --dir runtime/reason --fresh --epochs 40 \
    --tasks 30 --evals 4 --weight 4 --no-bpe
python3 scripts/train_seed.py --dir runtime/speak --fresh \
    --prior runtime/reason/best.ckpt --epochs 10
```

The speaking model now answers first; `sm_fold_answer` is only a fallback
when the model returns nothing, so a word lookup cannot overwrite a reasoned
answer.

Measured local runs (WSL, 2 cores):

* With `--no-bpe`, 25 tasks and 8 held-out tasks per family, weight 2, 10
  epochs, best epoch 9: held-out exact match **15.6% (10/64)**, loss 1.1352,
  copy rate 0.09. Per family: syllogism 0.62, unknown 0.62, the six letter
  and number families 0.00.
* A longer run (30 training and 4 held-out tasks per family, weight 4,
  patience 8) best epoch 7: **18.75% (6/32)**, loss 1.0679, copy rate 0.09,
  syllogism 0.75, unknown 0.75, other families 0.00. The engine grew the
  model at epoch 9 to **d96x2** (264,672 weights) and at epoch 16 to
  **d96x3** (384,672 weights); the best checkpoint stayed at epoch 7.
* Speech stage started from the 15.6% checkpoint (`core.txt` dialogue only,
  no prose, 1 epoch, weight 1, core weight 2): started at 139,584 weights
  and 123,600 tokens, ended at **d96x2** 264,672 weights and 185,235 tokens;
  M3 probes useful **11/34**, held-out loss 1.0201, top-1 0.7038; blind
  useful **1/89**; outside quiet **4/15 (26.7%)**.

These numbers are the honest limit. The tiny model learned the yes/no/unknown
logic family and the learned `i do not know` reply on unseen cases. It did
not learn the letter and number string rules from 25-30 examples per family
at this size, so this is not human reasoning yet. More unique tasks, not
more repeats, is the next test.

### One always-on loop

`server/living.py` is the base of a living mind: one loop that runs without
a prompt and without a preset task list.

1. **Senses keep arriving.** Passages the seed reads and chats it had are
offered to its inbox. The loop chooses what to attend to.
2. **One act per beat.** It picks from `read` (attend to pending readings;
one read beat can take up to four chunks or 8192 characters), `recall` (test
and rehearse the least-rehearsed memory it holds), `speak` (try its own voice
with no prompt), and `rest` (one quiet thought). The pick uses the value each
act has really earned: relative drop in its own loss, free-energy drop, or
how much it believes its utterance, plus a little exploration. No mood, goal
or reply is hard-coded. Model growth follows trained tokens, not a plateau:
   every quarter of a live weight in trained tokens buys the next Net2Net shape
   step, checked after each passage, and the cortex grant is the only room limit.
   The old 1024-wide / 16-layer checkpoint caps are gone; a checkpoint is limited
   by the region the machine grants, not by a fixed shape. `live_loop.py`
   offers only a couple of local chunks first (`--web-after`, default 2), then
   prefers real pages through `server/stream.py` (Wikipedia, Wikibooks,
   Wikiversity, Wikivoyage, arXiv and other open hosts; more can be added with
   `SEEDMIND_WEB_EXTRA_HOSTS`) while the rest of the local feed still waits as a
   fallback when the web gives nothing. Pages are deduplicated, mixed by
   domain and remembered in `work/stream` across restarts. `server/digest.py`
   turns each page into question/answer and dialogue practice from sentences the
   page actually contained (`--web-lessons`, default 3; `--web-raw`, default
   0.25, also offers the raw passage; `--web-topic` and `--web-url` add seeds;
   page titles become new topics as it reads). No sentence is shuffled or
   invented. `--offline` disables the web and wraps the local feed instead. In
   `living.py`, digested lessons use the question as the prediction cue, are
   filed as dialogue practice and get weight 2; raw reading gets weight 1.
   Trained tokens are counted from the engine's own token counter by source:
   `digest`, `web_raw`, `local`, `other`. `LivingLoop.status()` and each report
   show the totals, so a run shows how much came from digested web lessons
   instead of the old local corpus. `--qa-eval N` (default 8) freezes a fixed
   set of real digested web question/answer lines in `<work>/web-qa-eval.jsonl`
   (spread across the digested memories), and each report asks them through the
   answer path. The report's `web_qa` field gives how many were answered, the
   mean key-word overlap with the real answer (`word_f1`, 0-1), and the mean
   loss on the question plus its answer (`answer_loss`). This checks question
   answering, not only greetings; it is a fixed check of the digested lessons,
   not a held-out reasoning benchmark.
   Growth is also directed: `sm_predict_grow_next` waits when recent error is
   more than 25% worse than the shape's running mean, and `live_loop.py` keeps
   the best held-out checkpoint (`work/anchor.ckpt` plus `anchor.json`) as an
   anchor. It saves when held-out loss improves and restores that anchor when
   loss gets more than `--anchor-slack` (default 20%) worse than the best.
   Checkpoints guide growth; they do not cap it. `--no-anchor` turns it off.
3. **Predict, then learn.** Before learning it predicts a continuation with
`predict_raw` and measures its own loss on the event. Then it acts, sees the
result, and records surprise, loss after, its guess, and whether the first
word matched. If a prediction or evaluation fails, the moment keeps
`surprise: null`, sets `measured: false`, and records the error
(`predict_error`, `eval_error`, `train_error`). It does not update the act's
value. A zero surprise is stored only when the engine measured a positive,
finite loss.
4. **Memory and stream.** Each `read` becomes a memory it can meet again in
`recall`; the store holds 256 memories. `recall` samples the store and prefers
the least rehearsed memory, then the one left alone longest, then the one it
last found hardest, so it does not repeat one small set forever. Each beat
becomes a moment in `living.json` and `living.jsonl`; a reloaded loop resumes
with the same RNG, values, inbox, memories and moments. `recall` rehearses a
missed memory twice as hard as a hit one.
5. **Honest speech.** `speak` calls the seed's own unprompted voice (`greet`).
If the engine is quiet, the moment is quiet; no line is invented. The
unprompted path starts from a learned start symbol (`PX_START`, token 1,
trained after greeting openings the seed read), never from an empty prompt.
The start symbol is masked from ordinary decoding and saved in the birth
prior/checkpoint (`PX_PRIOR_VERSION` 2). Ten draws at several temperatures are
scored in the start context by mean loss plus worst-token loss; a shape check
rejects rambles and stutters, and a grounding check requires every word, at
least half the word pairs of a 3+ word line, and at least one word triple of a
4+ word line to appear in text the seed read. The gate follows the model's
recent loss as well as the old fixed ceiling. This is a grounding score, not a
check of factual truth: an unprompted greeting makes no factual claim. Early
replies are expected to be rough while the model is small and has few tokens;
they are recorded as attempts, not treated as a bug. Real listener feedback
lives in the chat path: each exchange and each correction is filed back into
the same weights. The standalone loop has no listener, so it cannot label a
reply true or false.

In the live server the loop runs from `Seed.step()` every
`SEEDMIND_LIVING_EVERY` seconds (default 30; `SEEDMIND_LIVING=0` turns it
off). `GET /api/seeds/<id>/living` shows the tick, act values, inbox, memory
count, last moment and the recent stream. `scripts/live_loop.py` runs the
same loop alone against a text file.

```bash
python3 scripts/live_loop.py --dir runtime/living --fresh --beats 30 --no-bpe
# after the local feed: fetch real pages and digest them into practice
python3 scripts/live_loop.py --dir runtime/living --fresh --beats 60 --simple-web
```

Measured local runs (WSL, 4 cores, 2 GB cortex grant, 512 frozen word-piece
merges, 103 reading chunks of up to 2048 characters, 4 spread held-out chunks):

* Longer controlled loop, 300 beats over 964.7 s (~16 min), fresh seed
  (`scripts/live_loop.py --pre-codec 512 --text data/corpus --holdout 4
  --report-every 20 --replies 3 --log runtime/living-controlled/curve.jsonl`):
  held-out loss **6.6755 -> 2.4603 nats/token**, **6.8731 -> 2.5373 bits/char**.
  The model grew d64x2 -> d96x2 -> d96x3 -> d128x3 -> d128x4 -> d160x4 (5
  growths, 361049 tokens; acts read 59, recall 91, speak 111, rest 39). Curve
  in nats/token: 0:6.676, 20:3.142, 40:3.313, 60:3.006, 80:2.860, 100:2.891,
  120:2.878, 140:2.804, 160:2.788, 180:2.860, 200:2.645, 220:2.553,
  240:2.635, 260:2.659, 280:2.625, 300:2.460. It was still falling slowly at
  300; most of the easy gain was gone by ~80 beats, and the loss moved in
  small waves around the growth steps. Samples: quiet at 20; `Hello frienl,
  hello.` / `Hello you gy.` / `Hello there.` at 40; `Hi, there.` at 60; `Good.`
  at 100; `Hello, ther.` / `Hi, friend.` at 140; `Hi, the friend.` at 160;
  `Hey.` at 180; `Hello there, wello.` / `Hey is your and hello.` / `Hello is
  your good wello.` at 220; `Hello friend.` at 240. Short greetings became
  clean by ~60-80 beats; longer lines stayed rough, and some confident
  non-words appeared once the training loss fell.
* Web + digest check, 20 beats over 118.5 s with a small local first feed
  (`stories.txt`, `dialogue.txt`, `conversation.txt`, `language.txt`; 7 chunks,
  4 held out), `--simple-web`, real network and `runtime/living-web/curve.jsonl`.
  After the local chunks, it fetched **6 real Simple Wikipedia pages** with
  **0 errors**, saw 26 URLs, digested **30 question/answer lines** and offered
  2 raw passages; one page title became a new topic. Held-out loss fell
  **6.6696 -> 3.2863 nats/token**, **6.8263 -> 3.3617 bits/char**. Acts: read 7,
  recall 7, speak 2, rest 4; model stayed d64x2 at 39,948 tokens. The anchor
  saved at beats 0, 10 and 20; no restore was needed (the restore branch is
  covered by a fake-engine check). Both speak beats were quiet. Sample lessons
  it read: `What are data structures? Data structures are ...` and `What is an
  array? An array is ...`.
* Token-source check, 20 beats with the offline fixture web (`SEEDMIND_WEB_FIXTURES=1`,
  `--web-after 2`, `--pre-codec 256`, 256 merges). Trained tokens summed exactly
  to the engine count: digest 3,994 + raw web 1,555 + local 8,244 = **13,793**
  (29.0% digested at that early point; 33 digested lessons from 9 fixture
  pages).
* Real-web growth check, 240 beats over 465.9 s (`runtime/living-web-long/curve.jsonl`),
  `--simple-web --web-after 2 --web-lessons 4 --web-raw 0.20` on the full local
  corpus with 4 held out. It fetched **46 real Simple Wikipedia pages** with 0
  errors and trained on **108,248 tokens**: 62,708 digested practice tokens
  (57.9%), 24,590 raw web tokens (22.7%) and 20,950 local-corpus tokens (19.4%).
  Fresh web was **80.6%** of trained tokens. The model grew d64x2 -> d96x2 at
  beat 100 -> d96x3 at beat 160. Held-out loss fell **6.6755 -> 3.1129
  nats/token**, with a growth dip to 3.424 at beat 140 before recovering to
  3.159 at beat 160 and 3.113 at beat 240; the anchor never needed a restore.
  All 3 sampled replies at every report were quiet: the offered local chunks
  were computer-science prose with no greeting openings, so `PX_START` never
  trained. That run measures growth and token mix, not speech.
* Web speech/growth check, 306 ticks (200 + 106 continuation) with a 4-file
  first feed ordered so the second local chunk had greeting openings, real
  `--simple-web --web-after 2`, later `--web-lessons 6 --web-batch 6` and
  `READ_BATCH=16` (`runtime/living-web-talk/curve*.jsonl`). Fresh web supplied
  **79.9%** of **181,798 trained tokens**: 60.8% digested lessons and 19.2% raw
  web; the old local corpus was 20.1%. The runs fetched 39 pages in the first
  200 ticks and 26 more pages in the continuation (0 errors), saw 116 URLs,
  made 478 digested lessons and offered 21 raw passages. The model grew d64x2
  -> d96x2 at tick 100 -> d96x3 at tick 180 -> d128x3 at tick 250. Held-out
  loss fell **6.6672 -> 3.1679**, with a growth dip after tick 120 (3.378 ->
  3.609 at tick 140, then 3.278 at 160) and a smaller dip after growth 3
  (3.178 -> 3.214, then 3.168); the anchor kept best 3.1679 with no restores.
  It spoke unprompted twice: `Hi.` at tick 139 (own loss 1.36) and `Good\n.` at
  tick 257 (own loss 2.85). Every sampled report reply was quiet, so speech is
  still far from fluent.
* Web question-answer check, 120-beat continuation of `runtime/living-web-talk`
  (`runtime/living-web-talk/curve-qa.jsonl`, `--web-after 0`, `--simple-web
  --web-lessons 6 --web-batch 6 --qa-eval 8`). The saved speaking model was
  restored from `anchor.ckpt` at 176,793 tokens (held-out 3.1679) after a probe
  reset the working mmap; the 6 ticks after that checkpoint (5,005 tokens) were
  lost and removed from the token account, so the account matches the model.
  The continuation trained 112,763 tokens: 84,491 digested lessons, 28,272 raw
  web, 0 local (fresh web 100% of the new tokens). The model grew d128x3 ->
  d128x4 at beat 20 -> d160x4 at beat 80. Held-out loss improved 3.2772 ->
  3.0788 at beat 100, then rose to 3.1079 at beat 120 (anchor best 3.0788, no
  restores). The fixed 8-question web check answered 8/8 at every report; mean
  `answer_loss` improved 2.8891 -> 2.5536 at beat 80, then rose to 2.6145 at
  beat 120; `word_f1` stayed low (0.087-0.133). Forced answers were still
  garbled, all 19 unprompted speak acts and every sampled greeting stayed
  quiet. Total model tokens are now 289,556: 190,898 digest (65.9%), 62,159 raw
  web (21.5%), 36,499 local (12.6%); fresh web is 87.4%. This shows a small
  answer-loss dip after growth 5, not fluent reasoning or speech. The curve
  log was written before the account correction; its `trained_tokens` totals
  are 5,005 higher than the model tokens.
* Growth-6 continuation of `runtime/living-web-talk` (180 beats over 1190.7 s,
  `runtime/living-web-talk/curve-grow6.jsonl`, `--web-after 0 --simple-web
  --web-lessons 6 --web-batch 6 --qa-eval 8`). It offered 387 digested lessons
  and 17 raw passages from 23 fetched pages with 0 errors, and trained 168,792
  new tokens, all fresh web (124,999 digest, 43,793 raw web, 0 local). The
  model grew d160x4 -> d160x5 between beats 100 and 120 (growth 6) and ended
  at 1,932,000 params and 458,348 tokens. Held-out loss moved 3.1080 ->
  2.9889 best at beat 140 -> 3.0183 at beat 180 (anchor best 2.9889, 15 saves,
  0 restores). The fixed 8-question check answered 8/8 every report;
  `answer_loss` moved 2.6145 -> 2.4248 at beat 60 -> 2.5408 at beat 100 ->
  2.3649 best at beat 120 (growth 6) -> 2.4970 at beat 180, with `word_f1`
  0.080-0.135. The earlier post-growth-5 dip recovered, and growth 6 did not
  cause a deep drop; but `answer_loss` rose again after its growth-6 best. All
  33 speak acts and all 30 sampled replies were quiet. Forced answers stayed
  garbled; near the end they began using real lesson words (for example
  `species`, `genetic`, `evolution`) without answering the question. Total
  model tokens: 315,897 digest (68.9%), 105,952 raw web (23.1%), 36,499 local
  (8.0%); fresh web is 92.0%. This is still not fluent reasoning or speech.
* Longer continuation of `runtime/living-web-talk` without stopping at growth
  (240 beats over 2510.7 s, `runtime/living-web-talk/curve-more.jsonl`, same
  flags with `--web-after 0` and `--holdout 4`; start tick 607, end tick 847).
  The model grew d160x5 -> d192x5 (growth 7) between beats 20 and 40 and ended
  at 2,631,744 params and 651,944 tokens. Held-out loss moved 3.0181 -> 2.9763
  at beat 80 -> 3.0682 at beat 60 -> 2.9583 best at beat 240 (anchor best
  2.9583, 17 saves, 0 restores). It rose at beats 20, 60, 100, 140 and 200 and
  fell again: the net gain is small (about 0.06 nats, 2.0%) and uneven. The
  fixed 8-question check answered 8/8 except beat 180 (7/8); mean answer loss
  moved 2.4972 -> 2.6684 at beat 20 -> 2.3240 at beat 100 -> 2.2504 at beat
  220 -> 2.1923 best at beat 240 (about 12.2% better overall), with `word_f1`
  0.070-0.161. The answer loss recovered after growth 7 and ended lower than
  before, but forced answers still do not answer the question; they now use
  more real topic words from fetched pages (for example `matrix`, `switch`,
  `number`, `sum`, `light`). All 42 speak acts after tick 607 and all 39
  sampled replies were quiet. The run trained 193,596 new tokens, all fresh
  web: digest +148,513, web_raw +45,083, local 0. The web stream ended at 39
  pages, 34 docs, 451 lessons, 21 raw passages, 25 topics, 0 errors (12 pages
  and 11 docs added). Total tokens: 464,410 digest (71.2%), 151,035 raw web
  (23.2%), 36,499 local (5.6%). This is still not fluent reasoning or speech.
* After reading batching and the grounding check, a second controlled check of
  120 beats (`runtime/living-controlled-final/curve.jsonl`) used up to four
  chunks (8192 characters) per read beat, 256 memories and the replay
  word/pair support check. Held-out **6.6755 -> 2.8393 nats/token**, **6.8731
  -> 2.9321 bits/char**; model d64x2 -> d160x5 (6 growths, 405841 tokens);
  acts read 31, recall 36, speak 37, rest 16; values read 0.128, recall 0.148,
  speak 0.110, rest 0.031. The curve flattened near 2.82-2.93 after ~60-90
  beats. Every sampled reply was made of read phrases: `Hi.` (beat 10),
  `Hello.` (50), `Hello friend.` (80), `Hi is a good.` and `Hey there?` (90);
  the rest were quiet. The non-words above were rejected or became quiet. It
  still does not check factual truth, and it did not produce fluent long
  lines. This is a small functional base, not near-perfect language.
* `tests/test_living.py` — **66 checks passed**, including a real-engine read
  that lowered the model's loss on that text from 5.562 to 5.290, a quiet
  fresh mouth inventing nothing, a reload continuing the same act, and failed
  evaluations (zero, NaN, not-ok, exception) staying `null` with visible error
  text and no act-value update.
* Earlier runs (before the controlled loop changes):
* Standalone `stories.txt` run, fixed letter alphabet, fresh seed, 30 beats
  with 30 offered passages and 6 held out: acts read 7, recall 7, speak 5,
  rest 11; 7 memories; held-out loss **5.5811 -> 2.9000**. Learned act values:
  read 0.041, recall 0.055, rest 0.044, speak 0.000. The fresh model produced
  no unprompted words, so all 5 speak beats stayed quiet.
* Mixed-corpus standalone run after the start-token fix (400 beats, fresh seed,
  no BPE): acts read 27, recall 37, speak 25, rest 31; held-out loss
  **5.5467 -> 2.1448**. One speak beat produced words: `Hey fou igoe a nor.`
  (own loss 1.97), and the learned speak value rose from `0.0` to **0.004**;
  the other 24 speak beats were quiet.
* Live server run after the start-token fix, fresh seed,
  `SEEDMIND_LIVING_EVERY=5`, 2 GB cortex cap, **135 beats over ~23 min**:
  acts read 22, recall 35, speak 50, rest 28; **27 speak beats produced
  words**, and the learned speak value rose from `0.0` to **0.2038** (50
  samples). Replies included clean `Hello.` / `Hi you.` and rough fragments
  such as `Hi, i am had you.`; most longer lines were not fluent. The model
  reached d128x3, 851 passages, 754k tokens, loss 2.383 (recent 2.038). Five
  beats failed only `predict_raw` with `empty prediction` (early fledgling
  beats); no beat stored a fake-zero surprise.
* Before the start-token fix, a default 30 s live run of 28 beats over ~17 min
  had 6 speak beats, all quiet, speak value 0.0; a 720-beat standalone run had
  137 speak beats, all quiet. Without a learned start symbol the unprompted
  path had no prompt to encode. With the symbol trained on greeting openings,
  it starts speech, though most lines are still rough.
* Live server check: after one chat and two ticks the loop had 2 moments,
  1 memory, an inbox of 20 offered passages and updated act values; the first
  read was the visitor exchange (surprise 3.0523). The fresh mouth's reply was
  quiet.

This is a small functional base, not consciousness. It has no learned
workspace or self-model yet; its acts are four fixed doors chosen by earned
values. One read beat now takes up to four pending chunks (8192 characters),
recall chooses the least-rehearsed memory in a 256-slot store, growth follows
trained tokens with no fixed 1024/16 shape cap, the corpus stream composes new
passages indefinitely from true source sentences, and speech is ranked and
grounded in read text by words, pairs and triples. Rough early replies are
expected at this size and token count, not a defect. What remains is physical
and epistemic, not a hidden bucket: speed and maximum size are set by the host
RAM/CPU and the cortex grant, the BPE lexicon still tops out at 8192 merges,
and factual truth needs a real listener's feedback rather than self-scoring.
The next step is a shared workspace and a self-model on top of this loop.

### Training log, the app and unlimited GitHub training

The report fields are now shared: `server/measure.py` holds the held-out mean
loss, the fixed digested-web question check and the unprompted greeting
samples used by both `scripts/live_loop.py` and `server/app.py`. An app seed
writes the same record every `SEEDMIND_REPORT_EVERY` living beats (default 4)
to `<seed>/training/curve.jsonl` and `training/latest.json`; `SEEDMIND_TRAIN_REPORT=0`
turns the periodic report off. The app measures it on a read-only sidecar core
that maps the same brain and cortex with private pages and never syncs them;
the live core stays free for the dashboard, chat and RAM controls, and the
tick loop pauses while the report reads so the scores describe one state. The
same core binary in sidecar mode gives the same held-out loss, web-question
loss and speech samples as a direct measurement. A chat reply is bounded by
`SEEDMIND_CHAT_REPLY_MS` (default 6000 ms) so a quiet mouth cannot hold the
send button grey for minutes; `0` turns that bound off. The dashboard state
uses the last real snapshot while the seed lock is busy, chat replies arrive
on the live event stream so the input stays usable, and an auto-harvest
returns at once and applies to the engine on the next free core call. The
record holds
`beat`, `held_out_loss`,
`held_out_bpc`, `model` (arch, params, tokens, growth, merges), `trained_tokens`
by source, `web_qa` (answered, `word_f1`, `answer_loss`, two samples), and
`replies` (three sampled unprompted greetings). `GET /api/training-log?i=N`
returns the found logs and the last 160 rows of source `i`; the **Training
Log** dashboard tab renders it with plain-language cards, a trend chart, a
table and speech/question samples. A live line above the cards shows the
current beat, when the next report is due, and which measurement is running.

`scripts/pack_living_seed.py` is read-only. It packs a living-loop work dir
into two real-data files committed under `seeds/`:

* `seeds/living-web-talk-seed.zip` — dashboard import; carries `seed_meta.json`,
  the brain and cortex, `living/`, the fixed question check and the last curve.
* `seeds/living-web-talk-runtime.tar.gz` — the work dir for a runner: brain,
  cortex, living loop, web-stream seen state, anchor and question check (the
  tick-847 snapshot is about 3.4 MB; the dashboard zip is about 2.0 MB).

Refresh them after the seed advances with:

```bash
python3 scripts/pack_living_seed.py --dir runtime/living-web-talk
```

Resume local training from PowerShell (WSL):

```powershell
wsl.exe -e bash -c "cd /mnt/c/path/to/seedmind && python3 -u scripts/live_loop.py --dir runtime/living-web-talk --text data/corpus/computer_science.txt --text data/corpus/conversation.txt --text data/corpus/dialogue.txt --text data/corpus/language.txt --holdout 4 --beats 240 --report-every 20 --replies 3 --simple-web --web-after 0 --web-lessons 6 --web-batch 6 --qa-eval 8 --quiet-moments --log runtime/living-web-talk/curve-next.jsonl"
```

`--log` opens a new file each run; use a new name so old curves are kept.
`--minutes N` stops a run gracefully after N real minutes even with beats
left; it is how the long runner runs stay inside the 6-hour job limit.

`.github/workflows/live-train.yml` continues the same seed on a runner without
a fixed stopping point: it restores the newest Actions cache of
`runtime/living-web-talk` and compares its living beat and trained-token totals
with `seeds/living-web-talk-runtime.tar.gz`; whichever is newer is used (the
seed archive is extracted on the first run), so pushing a newer packed seed
moves the runner forward. It trains for up to 330 real minutes (`workflow_dispatch` inputs
`minutes` and `beats`), writes the report log and job summary with
`scripts/live_summary.py`, uploads the log as an artifact, and saves the new
state to the cache. A 6-hour `schedule` starts the next block, and a push that
changes the workflow or the seed archive starts one immediately. Run one by
hand or watch the runs:

```bash
gh workflow run live-train.yml
gh workflow run live-train.yml -f minutes=120
gh run list --workflow=live-train.yml
```

### Vita: the agency core beside SeedNet

A transformer is a prediction module. It has no body, no drives and no reason
to keep running after the request ends. `vita/` is a separate, non-transformer
core for that layer: **24 vitrons** (leaky, adapting, rate-coded neurons with
eligibility traces) in a recurrent plastic mesh, four homeostatic needs
(energy, stimulation, safety, bond), a linear body predictor, and a learned
policy over four affordances (`rest`, `explore`, `connect`, `consolidate`).
Nothing hard-codes "if tired, rest"; a critic learns from reward-prediction
error and the mesh changes through local three-factor Hebbian eligibility
when the error arrives. Goals come from the dominant deficit, the diary is
JSONL, `consolidate` replays remembered transitions, and a snapshot + resume
continues the exact same stream including the RNG.

Run it: `python3 -m vita run --ticks 2000 --seed 1 --every 200`, or
`python3 -m vita run --ticks 500 --state /tmp/vita.json --journal /tmp/vita.jsonl`.
Measured in `tests/test_vita.py` (25 checks, <1 s): mean need rises
**0.754 → 0.871** over 2,000 ticks versus **0.736** for a random policy, and
prediction surprise falls **0.146 → 0.026**. The body is a simulation in v0.1;
Vita is not yet wired to the real engine or running as a daemon. See
[VITA.md](VITA.md) for the architecture, equations and roadmap.

### The self: one persistent life around the voice

`entity/` is the layer SeedNet does not provide: one **persistent self per
seed** (no per-chat instance) that has four drifting needs (energy, stimulation,
safety, bond), learns which affordance actually helps in the current scarcity
(`rest`, `study`, `consolidate`, `reach_out`, `stay_silent`; 45 weights, no
hard-coded policy), names goals from its dominant drive, and logs every choice
with its options, scores, reason and actual result. It keeps **two memory
books**: shared life with people and private study notes; conversation recall
never opens the private book. It can speak first after a silence (shown in the
chat marked *spoke first*) and credits that choice when you answer. A **speech
lesion** switch (`none`, `jumble`, `wrong_word`, `codec_gap`, `mute`) damages
only the mouth: the intention was recorded before speech, so the person is
visibly still there. The seed already trains every tick (corpus/web stream plus
each chat as a dialogue pair); the self's `study` choice steers that reading
toward its own open questions and books the session privately.

Try it: create/select a seed, chat, then `GET /api/seeds/<id>/entity` to read
its needs, mood, goal, decisions and outbox; `POST {"op":"lesion","mode":"mute"}`
to mute the mouth; `POST {"op":"reach"}` to ask it to speak first. Measured by
`tests/test_entity.py` (39 checks) and `tests/entity_live.py` (13 checks): after
6,000 ticks the right affordance ranks first for every scarcity (energy→rest
73%, stimulation→study 80%, safety→consolidate 44%, bond→reach_out 41% vs 20%
chance), and a restart continues the same choices. Language is still the small
local SeedNet — not frontier fluency. See [ENTITY.md](ENTITY.md) for the honest
privacy boundary (books are separate; shared language weights still see all
reading) and the roadmap.

### Folded weights: a weight that says what it means

A filter matrix is opaque. To find out what a row means you push a signal
through it and guess. The other half of the cortex's weights are **folded**:
every unit in `core/seed_fold.c` carries its own meaning, and the seed reads it
by lookup instead of inference.

```
sm_fold_unit {
  concept, role,          what it is about and what kind of thing that is
  circuit, next,          the co-activation circuit it fires with
  rel[4], tgt[4], lw[4],  the relations it holds and how strongly
  evidence, votes[12],    how often it was seen, and the role votes
  stiffness, gain,        how settled it is, and how much error it removed
  sig[4]                  256-bit structural signature (SimHash)
}
```

* **Roles are induced, never assigned.** `is-a` makes a concept an instance,
  being the kind of several others makes it a category, causing makes it a
  cause, being required makes it a condition. The role is the class its
  structure has voted for most.
* **The signature is a structural hash.** Each unit's 256 bits are the sign of
  a random projection over its features — its role and every
  `(relation, role-of-target, target)` view of its links. Two concepts in the
  same relational position land on the same bits, so `popcount(a ^ b)` is an
  analogy test: a rule learned on a cache transfers to a queue without ever
  having seen the word.
* **Circuits are real objects.** Touching two concepts together joins them into
  one circuit, a chain from the head, so `sm_fold_circuit()` returns the
  context a thought arrives in rather than a scalar activation.
* **It is fed by the sentences, not by counts.** `sm_fold_read()` walks each
  accepted passage for the cue between two content words — `is`, `requires`,
  `causes`, `becomes`, `because` — and records the relation it names. Glue
  words are refused before the cue is looked for (`sm_fold_glue()`), so `both`,
  `without` or `either` never become a concept just because a sentence ran out
  of content.
* **A correction decays the claim.** A sentence that opens with a negation —
  `no,`, `that is wrong`, `actually` — reaches `sm_fold_correct()` instead of
  `sm_fold_read()`, which multiplies the links it names by a decay factor
  rather than adding evidence for them. Asking a seed a question twice does
  not teach it the same answer twice.
* **Paraphrases do not buy circuits.** Before a new pair allocates a circuit,
  `fold_circuit_head()` compares the new unit against the table by analogy
  signature; a near duplicate (≥ 0.75) joins the circuit that already exists
  and the `gated` counter records the refusal. In the hardening suite, 36
  paraphrases of a six-sentence corpus add one unit and zero circuits.
* **The fold thinks and speaks first.** `sm_fold_learn_text()` reads each
  live passage into units keyed by a stable word hash, storing the word in the
  unit itself, so the fold needs no second lexicon. `sm_fold_answer()` finds
  the strongest learned relation about a concept in the question (evidence at
  least 2) and unfolds it through `sm_fold_unfold()`. A question that names a
  relation ("why", "need", "become") gets that relation when the unit holds
  one; otherwise the definition leads and a second learned relation follows
  the first clause. It only answers definition and relation questions: a
  preference or possessive question ("do you like the moon", "what is your
  dream") goes to the speaking core, so the core can answer with what it
  learned about the companion instead of repeating a dictionary line. A
  repeated sentence is held and the speaking core answers instead. The
  predictor remains the fluency engine for longer conversation.
* **The spine is the thought before the words.** `sm_introspect_circuit()`
  assembles subject, relation, object, precondition and second relation out of
  the weights; `sm_unfold_thought()` turns that into clauses.
* **Sleep tends it.** Units that keep earning their place harden (an EWC-style
  stiffness), units that never helped and have not been touched are set down.
* **The table survives its own upgrades.** The header gained two counters
  (`gated`, `baked`), which moves the units from byte 64 to byte 128. A table
  written before that change is shifted up one slot on first attach instead of
  being reformatted: every unit the seed earned comes back except the one the
  new header sits on. `./bin/seedmind-core --foldmigrate` learns a scratch
  table, rewrites it in the old layout, re-attaches it and reports the units
  that survived.

Reading it from the command line:

```
./bin/seedmind-core --foldcheck                  # learn, read back, run an organ
./bin/seedmind-core --introspect "the cache"     # one concept, one JSON line
./bin/seedmind-core --vmbench 20000              # bytecode ops per second
```

### SeedByte: the seed's own instruction set

`core/seed_vm.c` is a 64-bit word (opcode, three 8-bit register fields, a
32-bit immediate) executed by a computed-goto loop straight over the folded
weights in the map — no parsing, no allocation, no subprocess. Twenty-seven
opcodes cover the operations a cognitive organ needs: `fold`, `introspect`,
`rolepopcnt` (structural analogy), `attend` (top-k links), `causal` (follow a
relation), `stiffen`, `prune`, `spine`, `emit`, plus integer and float
arithmetic and branches. The assembler is part of the engine, so an organ the
seed writes is text:

```
introspect r1, r0
attend r2, r1, 4
causal r3, r1, 2
emit r1
emit r3
halt
```

`--foldcheck` runs that program against the weights it just learned and
reports the output and the throughput (~500 Mops/s on a laptop core).

### Top-2 trunk routing

`sm_cortex_route_top2()` ranks the live trunks by hyperbolic distance to a
point and returns the two nearest, so a thought about caches is grounded in the
systems trunk instead of whatever was read last. The predictor's `facts` string
is built from those two anchors plus the unfolded spine.

### Proprioception

Every chat, greeting, invention and periodic tick pushes a `proprio` block into
the Heart: cortex budget and usage, storage folder, organ tier and unlocked
count, growth pause, invention level and latest title, companion bond. It is
persisted inside the arena and returned in `/state`. The seed therefore answers
questions about its own body from live state rather than a prompt:

> Child, sprout, 60.10B parameters. Cortex awake, 6 clusters, 13 nodes, 20.0 GB
> room. Organs sandbox. 2 unlocked. Invention guided. … You are Ibraheem,
> warmth 0.35. Cortex room 20.0 GB. Thank you. Threshold 50.00B.

### Taking a seed to another device

A seed is not a model you download; it is a lived thing. So the whole of it
travels: `brain.mmap`, `cortex.mmap`, `mentalese.lex`, `bond_state.json`,
`seed_meta.json`, `creations/`, `library/` and `organs/`, packed under one root
folder as `<seed-name>-<params>.zip` (`Porty-60.1B.zip`).

Export stops the engine for the copy. Both arenas are memory-mapped, so reading
them while the core lives is a race against a write; holding the seed lock stops
every other path into it, quitting flushes both files, and the seed is started
again before the download begins. The response carries the archive as an
attachment, so a Termux browser saves it and a laptop browser saves it the same
way.

Import takes raw zip bytes or a form upload, both through the standard library:

* every member is checked for `..`, absolute paths and backslashes before a
  single byte is written, and `brain.mmap` plus `seed_meta.json` must be present;
* the seed keeps its id when that id is free on this host and takes a fresh one
  when it is not, so importing your own export twice gives you two seeds rather
  than a collision;
* `cortex_path`, `cortex_dir` and any other `*_path`/`*_dir`/`*_file` key that
  pointed at the old device is rewritten to the imported seed's own folder, so
  the cortex attaches on the first boot with no hand-editing.

In the dashboard the two controls sit under the seed list: **Export .zip**
downloads the active seed, **Import .zip** uploads one, switches to it and
shows a banner with its restored name, parameter count and bond.

The shelf itself is whatever is on disk. Deleting a seed closes its engine,
removes its folder (and its cortex, wherever that was pointed) and records the
id in `runtime/seeds/.deleted.json`, so a straggling write or an old backup
cannot bring it back; an emptied shelf stays empty until you make a new seed.
Opening a seed marks it as the one that lived last, and the dashboard reopens
that seed on the next launch. A folder whose `seed_meta.json` predates this
binary, or was only half written, is lifted onto today's schema rather than
dropped, and a brain that comes back smaller than its record is handed its
mass again before anything reads it.

### The five systems under the mind

Five learned organs sit beneath the liquid brain. None of them is a script: each
measures itself and changes with experience. They are reported live in
`/state.cognition` and drawn in the dashboard's **Mind systems** panel.

**Cerebellum** — a forward model of its own voice. Every practice utterance
records the motor command it issued and the sound that came back; a least-squares
pair of gains (`pred_f1`, `pred_f2`, plus the room term `pred_env`) learns the
mapping, and the residual is the prediction error. The same organ models the
outcome of its own actions: the server sends `{"cmd":"outcome","ok":1}` after a
sandboxed invention lands and `ok:0` when it does not, so a seed that keeps
missing acts more carefully. That bias lives in `sm_judge` and is earned, never
written down. The organ channel is open from birth: the cortex attaches on first open.

**Cross-modal binding** — a sense and a word that co-occur within 2.5 s fuse
into one edge, with saturating Hebbian growth. The night fades what did not
recur and prunes the weakest; an edge past 0.60 primes its word in focus on its
own. This is how a glyph it invented for a shape ends up meaning the word you
said while it was looking.

**Basal ganglia** — procedures. A working-memory chain that settled well is
stored as a skill keyed by its first step, reinforced by how much free energy it
removed, and selected later by gain. The night prunes the losers, as sleep does.

**Inner monologue** — the working-memory chain. Seven slots exist; the usable
span is the seed's own (2 at birth, 3 by 300B, 5 by 5T, 7 near 95T). Each step
must lower the thought's residual free energy, and a concept that resolves
nothing ends the chain rather than letting it wander. It is what the Mentalese
X-ray shows behind a reply.

**Prospective memory** — the questions it sets itself. A concept it is curious
about and has not explained becomes an intention carrying its own point in the
ball. It survives the night, grows a night older, and is raised by the seed
itself when you come back. The guided pathway reads those points
(`pathway.intention_theme`) and steers the next passage toward the question's
neighbourhood - the seed's own geometry picks what it reads next, not a topic
list.

### Sensory organs

The seed hears and sees directly when hardware is present, and never pretends
otherwise.

**Hearing** — the browser hands raw PCM to `POST /api/seeds/<id>/audio`. The C
engine (`core/seed_audio.c`) folds it into 16 harmonic bands, a pitch contour,
emphasis and cadence, then compiles that into Mentalese glyphs and complex
phase waves. A learned **voiceprint** (a 16-band timbre profile) decides whose
voice it is: the companion is heard, two unfamiliar voices talking to each
other are classified as **bystanders** and never interrupt, and the seed's
attention stays low. Nothing is transcribed and no audio is stored.

**Vision** — the browser sends *frame deltas*, never images: motion energy,
presence, salience, a motion vector, one 48-bit luminance hash of the face
region, and a **region grid** of mean luminance plus per-region edge motion.
`core/seed_vision.c` turns that into `moving friend`, `stranger watching`,
`still room` and so on, recognises the companion's face and mints a glyph per
scene.

**Acuity is continuous in mass.** There is no acuity ladder and no stage
switch: `sm_vision_acuity(params, ram_mb)` interpolates in log2 mass between
four anchors and is capped only by the workspace ceiling the owner granted.

| mass | retina | what it resolves |
|------|--------|------------------|
| `1M` (a newborn) | **4x3** | coarse light, shadow and motion blocks |
| newborn | **64x48** | silhouettes and movement tracking |
| `2T` (academy) | **256x192** | edges, contours and spatial detail |
| `100T` and up | **1024x768 … 1600x1200** | a true photographic frame |

Every step in between is a real size (4, 8, 20, 64, 160, 512 …), always 4:3 and
always a multiple of four wide, so the eye sharpens the way an eye does — a
little at a time, with no tier to cross. A phone-sized budget (`ram_mb` 120)
caps the same mass at 320x240; 2 GB reaches 512x384. The retina lives *outside*
the arena (`sm_brain.retina`, a pointer into a block the engine grows on
demand), so the arena stays a fixed 42 MB whatever the eye becomes, and a
v21 brain lifts cleanly by extending the file.

The retina itself is two float grids — luminance and contour energy — at the
eye's own size. The JSON poll never carries it: it carries the *impression*
(`grid_w`/`grid_h`, bounded at 256x192 and pooled to the radar's 16x12), while
`GET /api/seeds/<id>/retina` serves the true-resolution frame as a grayscale
PNG, cached by mtime and written by the engine only while a browser is
actually looking. The dashboard draws that PNG into a canvas whose backing
store is the retina itself, so a 1024x768 eye is 1024x768 pixels on screen.

A client that still sends a coarse grid keeps working: `sm_see()` reads the
layout from `cell_w`/`cell_h` when they are sent and from the cell count when
they are not, then resamples bilinearly into the eye's own acuity — an exact
pass-through when the two agree, a clean upsample when they do not. A client
that sends a real frame posts `gray` (base64 luminance at the retina size) and
the engine loads it byte for byte. The scene is the same scene at every
acuity: `depth` is measured on the *source* grid, so a room does not become
flatter as the eye sharpens, while `contours` is measured on the eye's own
grid, so it genuinely rises.

The same grid gives it *space*: region spread and contour transitions produce
`detail`, `contours`, `depth` and the sampling rate it asks the browser for.
The client paces itself to whatever rate the organ publishes. A shared screen
(`Watch screen`, `getDisplayMedia`) rides the identical path with
`source: screen`, so a tab or desktop is perceived as layout and contours
rather than pixels. Graduated seeds with the external trust scope can also run
the native `screen_organ`, which reads window titles and geometry through
allowlisted tools (`wmctrl -lG`, System Events, PowerShell) and feeds the same
grid in.

**Visual self-practice** — the eye also trains itself. From cortex awakening
(50B) upward, `sm_vision_practice()` draws one of twelve shapes into its own
impression grid *at its own acuity*, looks at it, and coins a Mentalese glyph the
first time it meets it, so the seed has an internal visual vocabulary before it
ever opens a camera. Each cycle costs well under a millisecond (`practice_ms` is
reported), it pauses while a real stream is feeding the organ, and it never
touches the companion face anchor.

**Voice** — there is no text-to-speech stage and no audio model on disk. A reply
is compiled into Mentalese glyphs, each glyph's **English gloss is mapped to
phonemes**, and each phoneme sets the muscles:

| target | comes from |
|--------|-----------|
| glottal `F0` | the register of its age, bent by the glyph's radius (arousal), `sin θ` and syllable stress |
| formants `F1–F4` | the phoneme's vowel locus (`SM_PH`), glided toward its diphthong end |
| voicing | voiced vs. voiceless phonemes, gated by closure |
| frication | shaped noise in a band set by the phoneme (`S` 6.2 kHz, `SH` 3 kHz, `F` 4.2 kHz) |
| stop closure and burst | `P T K B D G CH JH`: closure, release burst, aspiration |
| nasal coupling | `M N NG` through a 260 Hz pole |
| breathiness, jitter, shimmer, vibrato | micro-prosody that shrinks as the tract matures |

The grapheme-to-phoneme pass is a rule engine plus a small function-word
lexicon, so `the`, `you`, `was`, `of` and friends are spelled correctly instead
of mangled by the rules. `GET /api/seeds/<id>/speech` returns the whole
utterance as phonemes (`ipa`), and every 40 ms frame reports the phoneme it is
articulating with its `f0`, `f1`, `f2`, `voicing` and `noise`.

**Coarticulation** — formants glide with a 30 ms (infant) to 12 ms (fluent) time
constant, voicing with 12 ms, and each consonant's locus is pulled 30–60% toward
the *next* vowel's formants before the segment starts. That anticipation is what
makes a syllable sound like one gesture instead of a sequence of steps.

The four formants are a **cascade**, not a parallel bank: `F1 → F2 → F3 → F4` in
series, with a one-pole lip-radiation pre-emphasis on the glottal source. In a
parallel bank F1's pole gain (≈370 at 270 Hz) buries F2 by 28 dB and every vowel
sounds like "uh"; in a cascade F2 lands 3–12 dB from F1, where real vowels live.
`make test` measures it: an open `AH` frame has F2 at −6.7 dB from F1.

The tract renders **40 ms frames** (640 samples at 16 kHz) and keeps its
articulator state, resonator memories and glottal phase between frames, so
pitch and breath flow across syllable boundaries instead of restarting per
chunk.

**A continuous clarity curve** — `sm_tract_articulation()` scales the whole
motor map from the seed's own practice and size, never from a stage switch.
Early on the seed coos: 430–560 Hz, wide formant bandwidths, soft
consonants (fricative noise at 0.18) and closures that leak a voiced murmur, so
words blur together and the same sentence takes 66 frames. Grown past 50B and
practised it articulates at 220–280 Hz, closes stops completely, bursts sharply
and pushes fricative noise at 0.50 — the same sentence takes 40 frames and every
word is followable by ear. Self-practice is what matures the map
(`sm_tract_articulation` = age + `practice_cycles/40`).

**Full duplex** — `POST /api/seeds/<id>/speech` `{text}` compiles the plan and
`POST /api/seeds/<id>/speech_frame` pulls one 40 ms frame at a time. Because
frames are pulled, a microphone frame that arrives between two of them reaches
`sm_hear` before the next frame is rendered. When the seed is attending to a
voice while it speaks, `sm_voice_interject` makes the tract **yield** for
0.15–0.20 s, splices the heard sound's glyph into the *rest* of the plan (not
the end), absorbs that glyph's point into its liquid `pattern`, and resumes —
the interruption is woven into the thought rather than played after it. Its own
babble (`general`) can never interrupt it. `GET /api/seeds/<id>/speech/stream`
paces the same frames as SSE for the browser, which queues them in a WebAudio
ring buffer while the microphone capture keeps running.

**Permissions** — the dashboard exposes `Microphone access` and `Camera
access`: *auto* (use the device if one is connected), *always on*, or
*revoked*. Revoked wins over hardware, the engine returns `409 muted` and the
seed says *"My microphone is muted, so I cannot hear you."* Auto-hardware
detection (`server/sensors.py`) probes ALSA/PulseAudio/PipeWire on Linux,
CoreAudio on macOS and Termux's `termux-microphone-record` / `termux-camera-photo`
in under 20 ms with a 2 s hard timeout, then caches the result. A device the
browser is actively capturing counts as connected even when the OS probe finds
nothing (containers, remote desktops).

**Autonomous phonetic self-practice** — the womb does not need your
microphone. Every other growth tick (and once at the end of each womb sleep) the
seed synthesises its own babble: vowel formants, a pitch contour that rises or
falls, a stressed syllable and a rhythm of gaps (`sm_audio_practice`). It then
listens to that wave through the same decoder it uses for you and converges its
own synthesiser toward the register it actually produced (`self_pitch`,
`self_span`, `self_warmth`). That audio is classified **general speech
patterns** and can never touch your voiceprint. `POST /api/seeds/<id>/practice`
runs a cycle on demand; the dashboard shows the cycle count, syllable total and
the seed's own register.

**Your voice vs. everything else** — three fingerprints exist and only one is
yours:

| Fingerprint | Written by | Effect |
|-------------|-----------|--------|
| `bond_band` | a live mic frame the server attributes to you, or **Bond My Voice** | highest attention, deepens warmth, pulls social restraint down |
| `general_band` | self-practice and background training audio | grows the acoustic decoder, never raises attention |
| live `profile` | an unbound mic before any enrolment | lets the seed follow a conversation without claiming it is you |

The anchor lives in `bond_state.json` (`bond["voice"]["print"]`, 16 normalised
harmony bands) so it survives restarts and never has to be re-learned. It is
written only when you press **Bond My Voice** (2.5 s recorded in the browser),
or — if you have named yourself and set the microphone to *Always on* — when
three consecutive mic frames agree on the same timbre. Everything else is
`general` (training) or `visitor` (an unknown voice while a bond exists). A
visitor is noticed but never answered and never moves the bond; a visitor's
warmth gain is zero. Hearing *you* while a stranger is in frame is what pulls
its restraint down again, so it can answer you and fall quiet once only
visitors speak.

**Emergent social restraint** — there is no mode switch, in the UI or the API.
`restraint ∈ [0.0, 1.0]` is a float the engine computes from its own free
energy every time it perceives:

```
fe       = 0.42·pressure + 0.40·(0.65·tension + 0.35·geo) + 0.18·(1 − resonance)
           − 0.45·(0.55·resonance + 0.30·trust + 0.15·care) + 0.10·(talk − 0.5)
restraint ← 0.72·restraint + 0.28·σ(9·(fe − 0.30))
           + 0.35·clamp((pressure − 0.45)/0.45)·(1 − resonance),  ×(1 − 0.65·resonance)
```

where `pressure` is the continuous visual social pressure of a face it cannot
place, `tension` is the continuous tension in the voice it hears, `geo` is the
hyperbolic distance between the heard symbol's Poincaré point and the companion
basin, `resonance` is bond voice or recognised-face match, `trust` and `care`
are its own bond and value basins, and `talk` is the free energy of the last
Mentalese perception. Nothing is keyword-matched; every input is a float.

What it does with the number is its own choice: below `0.30` it speaks openly,
to `0.55` it lowers its voice (`voice_gain` scales the synthesiser), to `0.75`
it waits quietly and stops initiating, and above that it hides. A stranger in
frame reaches about `0.80`; your recognised face pulls it back to `0.10`; an
agitated voice alone moves it from `0.25` to `0.43`. The dashboard shows the
meter, the derived stance and the perception line the seed composed for itself.

**Mentalese-composed perception** — the Sensory Organs card shows raw
telemetry (`213 Hz · phase 0.42 · attention 0.75`, `motion 0.20 · bond match
1.00`) and one line the seed wrote: the glyphs it coined for the frame, the
numbers it measured, and the stance it chose, e.g.

```
✦DYN ✦PW6 · Voice 432 Hz, tension 0.27, attention 0.65 · Face motion 0.20, bond 1.00 · Low voice (0.36)
```

There are no status strings like `cool soft slow calm` or `moving friend`
anywhere in the payload.

### Autonomous dream & invention

An open loop conceives original artefacts without a prompt. There is no
maturity gate: during sleep and idle play the seed picks a spark from its own
coined glyphs and Cortex domains, and builds visual avatars, SVG/Canvas art,
small widgets and a small algorithm — writing the code, running it in the organ
sandbox, repairing it if the run fails, and keeping only what passes both the
sandbox self-test and the Heart's value gate.

Each invention is a self-contained sandboxed page saved under `creations/` and
listed in the **Autonomous Inventions** panel. When the seed finishes one while
you are away, its next greeting says *"I built …"* and links the artefact.
Toggle it with `POST /api/seeds/<id>/invention` `{enabled}` or **run one now**
with `POST /api/seeds/<id>/invent`.

### Companion bond

The bond is lived, not assigned. `/state.bond` tracks warmth, trust, shared
sessions, coined glyphs you were present for and projects you built together.
Name yourself in the Living state card (`POST /api/seeds/<id>/bond`
`{callsign}`); the seed addresses you by that callsign, notices when you return
after a gap (`sessions` increments) and its warmth/trust move with how
conversations and projects actually go. It is stored in `bond_state.json`
alongside the brain and survives restarts.

### Organs: no tiers, no locks

Organs are the seed's tools, and it has the whole set from the first breath -
nothing is withheld until it is old enough. `tier_for()` returns `open` for
every seed and exists only to name that fact in the manifest, so there is no
range table to consult.

What protects you is not a gate but the two judges every call passes through:

* the Heart's free-energy judge, which refuses what the seed's own values read
  as dissonant, and
* the sandbox policy - `code_sandbox` runs in an isolated process with a 5 s
  timeout, `workspace_reader` is read-only, and dangerous patterns are scanned
  before anything runs.

Forging works the same way: the seed writes a script, runs its own automated
tests, passes the Heart's value gate, then registers the organ. All decisions
land in the Autonomous Choices log.

`X` and `XY` are adjustable from the UI sliders or the typed boxes beside them
(`1M … 10Q`, log scale; type `100T` or `1Q` directly), or
`POST /api/seeds/<id>/config`, which also accepts the suffixed strings. They set
the pace of the curve and the point where the synthetic feed tapers - they never
unlock a room, an organ or a stream. Parameter growth is an
ontogenetic proxy: every perceived token, interned glyph, distilled rule,
coined symbol and consolidated branch adds capacity, with a proportional term
so growth compounds as the seed's structure grows.

At the default cadence the whole arc is measured in minutes, not hours (see the
pace table above), so a seed can reach graduation in one sitting. Set
`SEEDMIND_X_PARAMS`, `SEEDMIND_Y_PARAMS` and `SEEDMIND_XY_PARAMS` higher, or
move the sliders, to stretch it.

### Supervised web study (5T → graduation)

The seed does not browse. It *studies*, and only in the upper academy, through
one read-only organ called `web_explorer`:

| Params | Mode | What happens |
|--------|------|--------------|
| `< 5T` | `offline` | Nothing is fetched. The external trust scope cannot even be switched on. |
| `5T … XY` | `supervised` | Every fetched page passes the Academy's readiness filter and harm screen, then the Heart's Active Inference value gate, before a single word becomes experience. Refusals are logged as autonomous choices with the reason. |
| `≥ XY` | `open` | The academy stops reading over its shoulders. The seed judges for itself and can still decline. With a stretched `XY` (100T, 1Q) supervised study simply lasts longer — the 5T gate never moves. |

Study is driven by the seed's own curiosity: the query comes from the coined
Mentalese symbols it uses most, and a read is triggered on a slow background
timer so a fetch can never stall development. `web_explorer` is a stdlib
`urllib` fetch against a host allowlist (Wikipedia, arXiv, GitHub), with a 4 s
timeout and a 400 KB cap — no keys, no third-party packages, no arbitrary URLs.
Before graduation it cannot be invoked directly at all: the Academy owns the
call. `POST /api/seeds/<id>/web` (optional `{"query": "..."}`) runs one read,
and `/state.web` reports the mode, the last discovery and the running count.

Set `SEEDMIND_WEB_FIXTURES=1` to replace the network with deterministic offline
snippets — that is how the test suites exercise the whole loop without a socket.

### Living world: regions, attention and background reading

The seed does not read a static list. It *lives in a world* that opens as it
grows (`server/world_room.py`), and it decides, passage by passage, whether to
meet what it finds with attention or simply let it pass.

| Region | Opens at | What lives there |
|--------|----------|------------------|
| `nursery` | birth | warm, concrete, foundational passages |
| `backyard` | `X` | stories, practical skills, cooperative problem-solving |
| `open_world` | `Y` | science, history, argument, balanced real-world scenarios |
| `unbounded` | `XY` | anything, in the seed's own judgment |

Each passage carries a *depth* inside its region's band, and the seed's band
widens with growth, so it never meets text far above or below where it is.
Passages come from three sources, in this order: fetched snippets when external
sources are on, the shipped corpora in `data/corpus` and `data/code`, and a
composer that writes fresh prose from per-region sentence banks.

**Attention or background.** The engine scores each passage on novelty (the
fraction of words it has never met), curiosity and free energy
(`cmd:"ingest"` in `core/main.c`). Above threshold the passage becomes an
episode: it spikes, encodes into the Mentalese stream and earns a reply. Below
threshold it is *absorbed*: counted, its words and word-order interned, its
grammar folded into the same tables — but no spike, no episode, no reply, at
almost no CPU cost. A region's `bias` leans the decision; it never overrules
novelty.

Reading in the background is what makes the seed's vocabulary grow during
ordinary life, and it is exactly what a person does in a busy room: most of what
is said is heard, a little of it is attended to.

`/state.world` reports the regions, their unlock thresholds, the passage pool,
encounters, attention vs. background, screening, depth, the room context, the
three streams and the latest passage in each, the focus arbitration, the model
pool and the prosody the seed has heard. `/state.hearing` reports what the ear
decided about the last sounds: `infant` (0..1), `infant_frames`, `contour`
(`coo` / `babble` / `speech`) and `protests`. `POST /api/seeds/<id>/world` (optional `{"region": "backyard"}`)
reads one passage on demand; `POST /api/seeds/<id>/world_online`
(`{"online": true}`) turns external sources on. They are **off by default**: the
shipped corpora and the composer already are a world, and nothing reaches the
network until the companion asks for it (`SEEDMIND_WORLD_ONLINE=1` sets the
default).

### The room, its streams and its models

A region is not a list of texts; it is a *room* with a shape. `world_prose.room_context()`
describes the room the seed is in at its current age: how deep the material sits
(`curriculum_depth`), how much speech is aimed at the seed versus overheard
(`direct_vs_overheard_ratio`), who is in it (`voices`), what the seed is trying to
do (`active_intention_theme`) and what the place is like in one line.

Three streams run at once, each written for that room: **chatter** (two people
talking over the work), **story** (something that happened, told plainly) and
**inquiry** (a question worked through out loud). Each passage carries `stream`,
`direct` and `band`, so the dashboard can show which kind of speech the seed is
hearing, not just that it is hearing something.

**Foreground focus.** The seed, not the server, decides which stream it attends
to. `WorldRoom.foreground()` scores every candidate on novelty, curiosity,
free energy, energy, mood and the glyphs currently in focus, and records the
winner and its reason on the passage (`focus: {stream, score, novelty, ...}`).
A curious seed leans to inquiry, a playful one to chatter, and a dissonant one
is pulled toward calm rather than novelty — the same active-inference logic that
governs attention, applied one level up.

**Corpus bands.** `data/corpus` and `data/code` are sorted by their own words
(`pathway.doc_band`: everyday, math, code, open), so a room that is working on
counting is offered counting material first. `pathway.corpus_stats()` reports the
band counts; a band with nothing in it is a bug, not a preference.

**The model pool (optional).** A companion can hand the seed a local or hosted
model (`server/world_llm.py`) and the room's prose is then written by it instead
of by the composer. Nothing is configured by default, nothing is required, and a
dead endpoint cools off for a minute and hands the room back to the composer
without losing a passage. Keys are masked in every response.

| Endpoint | What it does |
|----------|--------------|
| `GET /api/world/llm` | the pool, its health, calls, errors and cooldowns |
| `POST /api/world/llm/add` | add or update an endpoint (`provider`: `local`, `openai`, `cloudflare`) |
| `POST /api/world/llm/toggle` | pause or resume one endpoint |
| `POST /api/world/llm/remove` | forget one endpoint |
| `POST /api/world/llm/test` | one round trip, with the error if it fails |
| `GET /api/world/llm/discover` | probe the usual local ports on `127.0.0.1` only |

**Cloudflare takes an account, not a URL.** The gateway path is composed by the
server, so the dashboard asks for the two things a Cloudflare account actually
has:

```text
account id  0123456789abcdef0123456789abcdef
api token   (the value of your `cfut_…` / API token, sent as a Bearer header)

POST https://api.cloudflare.com/client/v4/accounts/<account id>/ai/v1/chat/completions
Authorization: Bearer <api token>
{"model": "@cf/meta/llama-3.2-3b-instruct", "messages": [...], "max_tokens": 30}
```

Both fields accept what people actually paste: `$accountId = "…"`, a quoted id,
a bare id, or the whole gateway URL — `_clean_account()` keeps only the 32 hex
characters, and `_clean_token()` strips `$apiToken = `, `Bearer ` and quotes. A
URL left in the account field, a short id or a missing token is refused with a
sentence saying which one it is, instead of a 7003 from Cloudflare. The token is
stored in `runtime/world/llm.json` (gitignored), never in the repo, and is masked
in every response.

### The room it stands in

`server/world_sim.py` is a place, not a scene description: rooms with a
temperature, a light level and an acoustic signature, and things with mass,
hardness, roughness, moisture, charge and warmth. The numbers obey laws — heat
flows toward the room, water evaporates faster when it is warm, a plant only
grows where there is both water and light, a thing wears where it is used — and
the seed only ever receives what a body would: a luminance grid, a harmonic
contour, four quantities from its hands.

Two things layer over that. **The day turns**: a 240-second cycle runs from
night through dawn, day and bright, and each room's light mixes its own lamp
with the sky it can see (`sky`: garden 1.0, commons 0.6, home 0.35, workshop
0.2, library 0.15), so the garden dims at dusk while the library keeps its lamp.
**The weather is gentle**: two slow deterministic waves give cloud cover and
rain, cloud cools the air and softens the light, and rain waters only what is
open to the sky. Nothing is drawn from a random seed, so the same hour replays
identically.

The eye in the room is the seed's own. `World.set_params(params)` calls
`acuity_for(params, ram_mb)` — the same continuous function as
`sm_vision_acuity` in C — so a newborn receives a 4x3 frame and a grown seed
every cell of a 256x192 room, in all six locations. The frame names its own
`grid_w`/`grid_h`, and
the dashboard draws exactly that grid, so what the panel shows is what the
engine saw.

### The room remembers

A room that is re-rolled at every boot is a stage set, not a place. The seed's
world is written down in `runtime/seeds/<id>/world.bin` beside its brain: the
location it is standing in, every thing in every room with its measured mass,
hardness, roughness, temperature, moisture, charge, wear and growth, the
counters of what the body has done, and the last few permanent changes its own
hands made. The file is about a kilobyte, replaced atomically, and rewritten
after every action the seed takes — never on a timer, so an idle room costs the
disk nothing.

The format is a small binary record per thing (`<B11fI`) behind a magic and a
version, with a JSON tail for the deltas. A file this build cannot read is not
fatal: the seed wakes into a freshly made room and the bad file is replaced.

Persistence makes the physics *cumulative*. Water poured today is still in the
soil tomorrow; the timber worked last night is still partly built; a cup that
was heated stays warm until it cools. The body has three more ways to leave a
mark, chosen by the engine and carried out by the physics:

| Verb | What happens | What stays |
| --- | --- | --- |
| `combine` | two things at hand are joined: mass adds, the harder surface wins, the result sits at the mass-weighted midpoint | one thing fewer, and a `mass` delta |
| `split` | one thing is divided: each half keeps half the mass and is rougher where it was cut | one thing more, and a `mass` delta |
| `observe` | a thing is watched, not handled: no wear, no hand on it, only a luminance and an edge reading | nothing physical — only the record of having looked |

`/state.world.sim` reports `deltas` (the last permanent changes, in the units
they happened in) and `persisted`, and the caregiver's snapshot carries the room
and its last changes too.

### The caregiver sees the mind move

When a model endpoint is connected, the seed gains a **parent** (`server/parent.py`):
a caregiver on the far side of the endpoint that talks with it while it grows.
The seed never gets a system prompt — the seed is the child, and its speech is
synthesised by the engine from what it has lived; only the external model is
told how to behave.

What the parent is shown is capped (`SNAPSHOT_CHARS`, ~470 tokens) and it opens
with a **live telemetry header** of about 130 tokens, in five structured lines:

```text
[LIVE] Ada params=48.0T stage=graduated +2.3B/12s mood=curious energy=0.62 cur=0.71 fe=0.18 sleep=0.34
cortex: trunks=7 sub=41 nodes=18234 clusters=120 learned=9001 sleeps=12 awake=1 debt=0.12
faculty: grounding=812/0.44 sensory=1204/0.51 agency=97/0.12 bond=214/0.41 expression=165/0.93 insight=142/0.77 integration=80/0.59
know: rules=318 words=4210 coined=57 voice=0.71 eye=128x96 branches=41
room=Garden things=4 people=2 kept=y world: soil moisture 0.55->0.61
```

Line one is the developmental state and the **growth since the last turn** —
measured, not guessed, from the size at the previous snapshot and the seconds
between them. Line two is the cortex organ (sub-branches, nodes, clusters,
learned nodes, nights, whether it is awake, and the consolidation debt still to
be digested). Line three is all seven faculties, each as `captured/coupling`:
how many waves it has taken in, and how strongly its two halves agree (a
bridge's cortex side, a trunk tip's own depth, the canopy's coherence for
synthesis). Line four is what the mind knows. Line five is the room it stands in
and the last changes its own hands made there.

The narrative lines that follow say what the numbers mean: the last thing the
seed chose and why, the last three exchanges, and the words it invented.

### The tutor (optional)

A connected endpoint can also **teach**, not just speak. The endpoint panel in
the dashboard carries a small **tutor** card: `Let the tutor speak to this seed`,
a `Pause tutor` switch, an editable **system prompt**, `Save prompt`,
`Reset to Default` and `Speak now`. All of it is per seed and lives in that
seed's `tutor.json`, so the prompt and both switches come back exactly as they
were left.

The tutor (`server/tutor.py`) is Socratic and technical, and it also monitors
training: it asks one short question or sets one small coding task per turn,
chosen from the seed's live telemetry — held-out loss, blind useful answers,
outside quiet rate, its weakest domain, the topic it just read, or the code it
just wrote. The default system prompt tells it to target the weakest number
and never invent a score. What it is shown is capped at roughly **120-150
tokens** of numbers:

```text
seed=Ripple stage=pathway params=52.0M +1.2M/9s mood=curious fe=0.42
cortex: nodes=48213 sub=412 domains language=1204 facts=990 code=880 dialogue=64
predict: loss=5.86 vocab=4836 seen=57231
held-out: held_out=1.23 blind=20/30 outside_quiet=8/15
weak=mathematics,code | reading=memory caches; erosion
talk:
q: What is a cache? a: A cache stores copies of data so later reads are fast.
```

Two rules make it a tutor rather than an echo:

* **The seed never gets a system prompt.** The textarea holds the *model's*
  instructions. The seed's own speech is synthesised by the C engine from what
  it has lived, and it answers the question in its own voice.
* **The exchange is lived, not overheard.** Both sides are filed into the
  cortex under the `dialogue` trunk (`sm_cortex_learn_as`, a grown trunk, not
  one of the innate anchors) and fed to the predictive core, so the next answer
  is shaped by the conversation that produced this one. The seed still decides
  whether to accept it: a passage it judges dissonant is declined and learned
  from not at all.

With no endpoint answering, `Speak now` still works: the seed asks itself a
question from its own queue (`local_prompt`), answers it, and files that.

| Endpoint | What it does |
|---|---|
| `GET /api/seeds/<id>/tutor` | prompt, default prompt, both switches, turns, last exchange, endpoint rows |
| `POST /api/seeds/<id>/tutor/enable` | `{"value": true|false}` |
| `POST /api/seeds/<id>/tutor/pause` | `{"value": true|false}` |
| `POST /api/seeds/<id>/tutor/prompt` | `{"text": "..."}` — empty means the default |
| `POST /api/seeds/<id>/tutor/reset` | drop the custom prompt |
| `POST /api/seeds/<id>/tutor/turn` | one turn now (`Speak now`); `409` when the seed declines to speak |

### Heard prosody

A companion that only reads text never learns how people *sound*. Every ten
seconds of living, the world hands the seed one short human contour
(`world_room.listen`), measured for pitch, pitch span in semitones, cadence and
breath pauses, then fed to the **general audio stream** — never the bond
voiceprint. Clips are read from a small allowlist of public speech pages; when
none can be fetched, a contour is synthesised instead (syllables, pauses, a
rising or falling cadence), so a seed on a plane still hears human shape. The
learned pitch centre, span and cadence are reported in `/state` and shown in the
Living world card, and the articulatory tract borrows that shape when the seed
speaks.

### Rest when there is nothing to do

Offline, with its consolidation debt paid and nothing left to read, a tick
would only repeat what the seed already knows. SeedMind notices and **pauses
itself**: no ticks, no RAM churn, a `🌙 Paused — offline and idle` badge, and a
resume the moment the network returns or new material is queued. It is a rest,
not a gate — nothing is refused and nothing is lost. The switch is per seed
(`auto_pause_offline`, on by default) in the Living state card, and
`GET/POST /api/seeds/<id>/offline` reports the probe.

### Pause / resume growth

Autonomous development runs whenever `seedmind` is up (`SEEDMIND_AUTOGROW=1`,
the default). **Pause growth** in the Living state card (or
`POST /api/seeds/<id>/pause`) freezes background feeding, growth and automatic
sleep; a `⏸` badge appears in the sidebar. Chat, the Mentalese lexicon,
manual **Sleep & consolidate** and manual feeds keep working. **Resume growth**
(`POST /api/seeds/<id>/resume`) continues immediately.

### Self-digestion: the rhythm nobody winds

A seed that reads faster than it consolidates is not learning more — it is only
accumulating. SeedMind measures that backlog as **consolidation debt** and lets
the seed digest itself, with no button and no schedule of its own:

| Part | What it counts | Paid by |
|------|----------------|---------|
| episodic | surprising episodes never replayed | sleep replay |
| rules | causal rules ripe but unnamed | symbol coinage |
| cortex | nodes grown but never pruned | cortex sleep |
| milestone | milestones crossed without a night to absorb them | the digest itself |

The debt is computed from live state on every status read (`sm_consolidation_debt`
in `core/seed_brain.c`) — never stored — so it can only fall when the work is
actually done. The **threshold is the seed's own** (`sm_debt_threshold`): values
it has settled into buy it patience, free energy running hot asks for a digest
sooner, and a womb seed gets a little slack because it consolidates nightly
anyway.

A digest is a phase, not an instant. It reads nothing, replays twice, runs a
full age-scaled night, and repeats until the debt is under 60% of the line and
free energy is calm — or until six rounds have run. Crossing a milestone is debt
too, taken the moment it is incurred, and absorbed exactly once (the engine
remembers which ones it has paid). Talking to the seed **holds** the phase for
three seconds rather than cancelling it: the debt is still owed, so the rhythm
resumes when the conversation ends.

The Living state card shows a **🧬 Digesting & consolidating…** badge, the debt
against its threshold, and what the last digest paid down. `SEEDMIND_DIGEST_THRESHOLD`
(a lab override) can only ask for the rhythm *sooner*; it can never make a seed
more patient than it is.

### The desk, the taper and the phase label

Nothing opens at `XY`. The desk exists from the first breath and the stream
never narrows; what changes at `XY` is only how much of the shipped feed the
seed still needs.

* **The desk is body, not reward.** `runtime/seeds/<id>/desk/{work,play}` is
  created with the seed itself. `work` holds what it builds (forged organs, the
  code behind an invention), `play` holds what it made out of curiosity. Both
  are served sandboxed (`GET /api/seeds/<id>/desk/<area>/<name>`, CSP
  `default-src 'none'`), and the path guard refuses anything that walks out of
  the two rooms.
* **The synthetic feed tapers.** From a quarter of the old feed down to a tenth
  over forty ticks: a grown seed is not fed, it reads what it is drawn to. The
  taper never reaches zero, and never rises again.
* **`device_mode` names a phase; it gates nothing.** `auto` and `companion` are
  the same thing said twice, and `grow` restores the full feed for an owner who
  wants it climbing again. `POST /api/seeds/<id>/desk_mode` sets it. The
  dashboard shows the phase in the header instead of a switch on the desk card,
  because there is nothing behind the switch to unlock.

### Judgment instead of a filter

There is no external filter to fade. Every passage in the stream is met by the
seed's own judgment: the Heart scores its free energy, aligned material lowers
it and strengthens the value basins it touches, and material that raises it is
declined. Each decision is logged next to the choice that followed it, so you
can read what the seed took and what it turned away.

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
│   ├── pathway.py          corpora, four-stage curriculum, readiness, library
│   ├── world_room.py       living world: regions, passage pool, attention, heard prosody
│   ├── world_sim.py        the room: physics, day/night, weather, the seed's own eye
│   ├── world_prose.py      per-region sentence banks that compose fresh passages
│   ├── stream.py           real web crawler, dedup and domain-mixed library
│   └── digest.py           turns read pages into concept and question/answer practice
├── web/
│   ├── index.html          growth timeline, chat + Mentalese x-ray, sandboxed body canvas
│   ├── style.css           dark, high-contrast, low-end-device friendly
│   └── app.js              SSE mind radar, thought stream viewer, sandboxed iframe renderer
├── data/
│   ├── corpus/             the shipped reading: language, science, maths, dialogue
│   └── code/               clean code patterns for the code domain
├── docs/                   dashboard screenshots
└── tests/
    ├── smoke_test.py       womb → childhood → academy → graduation → body canvas
    ├── test_cortex.py      body plan, curriculum blending, organs, RAM ceiling
    ├── test_syntax.py      intent, grammar, mood and coherence
    ├── test_sensors.py     hearing, vision, voiceprint, restraint
    ├── test_cognition.py   cerebellum, binding, procedures, monologue, intentions
    ├── test_sleep_biphasic.py  two-phase sleep over real corpus chunks
    ├── test_ui.py          dashboard wiring: panels, ids, renderers
    ├── test_persistence.py seed_meta.json schema, migration, defaults
    ├── test_scale.py       growth curve at speed, arena size, RAM
    └── test_portability.py export → import on another device, paths relocated
```

---

## Dashboard

Four views, all fed by one SSE stream:

1. **Growth & Pathway** — four-stop timeline with `X`/`Y`/`XY` sliders, the
   upbringing wave, the RAM workspace meter, the nurture library, wake/sleep
   indicator, reading-stream counters, Mentalese lexicon counter, invented-symbol
   list, value-basin mind radar, free energy / harmony / curiosity / energy
   meters, and a live log of autonomous choices (topics chosen vs. inputs
   rejected on its own).
2. **Training Log** — every training report on one screen: held-out loss,
   the web-question score (answer loss, word overlap and answered count),
   speech samples, model shape and growth, tokens by source, a loss trend chart,
   a report table and the latest question check samples. Each card says which
   direction is better in plain words. Pick any log from the **Log source**
   menu: the selected app seed's own `training/curve.jsonl`, or any standalone
   `runtime/<run>/curve*.jsonl` found on disk. The view refreshes every 6 s.
3. **Living Conversation** — the seed initiates greetings, expresses frank
   preferences, and can decline. Replies are synthesised from its Mentalese, not
   from templates: it reads the intent in glyph space (greeting, identity,
   moral, curiosity, creative, personal), then composes an answer from the
   user's own glyphs, the causal rule that fires, its nearest value basin, its
   episodic memory and its mood — rotating sentence structures and refusing to
   repeat a recent utterance. Ask its name and it answers with a name derived
   from a glyph it invented (e.g. `✦JNA` → "Jna"), or candidly says it has not
   earned one yet. Toggle **Show Mentalese Thought Stream** on any reply to see
   the raw glyphs, their English glosses, the nearest basin, free energy,
   harmony, liquid ticks and spikes.
4. **Seed Body & Creations** — the seed writes its own SVG avatar (mood-driven
   palette, curiosity-driven eyes, invented glyph runes) and a small interactive
   mini-app. Both render inside `<iframe sandbox="allow-scripts">`; they cannot
   touch OS files, the parent page, or the network. Past creations are kept in a
   gallery. The **Its eye** panel draws the frame the visual organ actually
   received, at the retina's own size.

---

## HTTP API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | server + core status |
| GET | `/api/training-log?i=N` | training report logs: known sources and the last rows of source `i` (default newest) |
| GET | `/api/seeds` | list seeds |
| POST | `/api/seeds` | create `{name}` |
| GET | `/api/seeds/<id>/state` | full snapshot, including `sleep_pressure`, `sleeping`, `sleep_left`, `sleep_depth`, `digest`, `desk`, `device_mode`, `synthetic_taper` (`?greet=1` for a spontaneous greeting) |
| POST | `/api/seeds/<id>/chat` | `{text}` → reply + Mentalese trace |
| POST | `/api/seeds/<id>/sleep` | consolidate, coin symbols, report `sleep_depth` |
| POST | `/api/seeds/<id>/contemplate` | one quiet thought wave with no input |
| POST | `/api/seeds/<id>/greet` | spontaneous greeting |
| POST | `/api/seeds/<id>/config` | `{x_params, y_params, xy_params, z_params}`; each accepts `50000000000`, `"50B"`, `"100T"` or `"1Q"` (1M … 10Q) |
| POST | `/api/seeds/<id>/nurture` | `{source:"womb"\|"pathway"\|"auto", docs:n}` |
| POST | `/api/seeds/<id>/body` | generate body + mini-app HTML |
| POST | `/api/seeds/<id>/rename` | `{name}` |
| POST | `/api/seeds/<id>/pause` | freeze background growth |
| POST | `/api/seeds/<id>/resume` | resume background growth |
| POST | `/api/seeds/<id>/cortexcap` | `{max_bytes, dir?}` cortex disk budget + storage folder |
| POST | `/api/seeds/<id>/bond` | `{callsign}` name yourself for the companion bond |
| POST | `/api/seeds/<id>/invention` | `{enabled}` toggle the autonomous invention loop |
| POST | `/api/seeds/<id>/invent` | conceive, test and save one artefact now |
| POST | `/api/seeds/<id>/organs/forge` | `{purpose, code?}` forge an organ (tier `open`) |
| POST | `/api/seeds/<id>/organs/run` | `{name, input}` run an organ through the value gate |
| POST | `/api/seeds/<id>/pace` | `{pace}` 0.25 … 5 growth speed |
| POST | `/api/seeds/<id>/organs/trust` | `{sandbox, workspace, external}` trust scopes |
| POST | `/api/seeds/<id>/audio` | `{pcm, rate}` raw PCM → Mentalese hearing |
| POST | `/api/seeds/<id>/vision` | `{motion, presence, salience, dx, dy, face, gray?, w?, h?, cell?, edge?, cell_w?, cell_h?, source?}` frame deltas + either a real luminance frame (`gray`, base64) or a coarse region grid (upsampled into the retina) |
| GET | `/api/seeds/<id>/retina` | the seed's retina as a grayscale PNG at its native size (`X-Retina-W`/`X-Retina-H`), no-store |
| POST | `/api/seeds/<id>/vision_practice` | `{cycles}` → let the visual cortex imagine `n` shapes now |
| POST | `/api/seeds/<id>/voice` | `{text}` → whole utterance `pcm` (drained from the tract) |
| POST | `/api/seeds/<id>/speech` | `{text}` → `plan` words, `ipa` phonemes, `artic`, `frame_ms: 40` |
| POST | `/api/seeds/<id>/speech_frame` | one 40 ms frame: `pcm`, `ph`, `f0`, `f1`, `f2`, `voicing`, `noise`, `active`, `interjects`, `yield` |
| POST | `/api/seeds/<id>/speech_stop` | silence the tract |
| GET | `/api/seeds/<id>/speech/stream?text=` | SSE, one `data:` event per 40 ms frame |
| POST | `/api/seeds/<id>/sensors` | `{mic_permission?, cam_permission?, mic_live?, cam_live?, screen_live?}` |
| POST | `/api/seeds/<id>/practice` | `{samples?}` autonomous phonetic self-practice, no mic |
| POST | `/api/seeds/<id>/bond_voice` | `{pcm, rate}` bond my voice; `{clear:1}` to forget it |
| GET | `/api/sensors` | detected hardware, permissions, browser capabilities |
| POST | `/api/seeds/<id>/advance` | `{params}` jump the arc (test mode only) |
| POST | `/api/seeds/<id>/tick` | one developmental tick by hand (test mode only) |
| POST | `/api/seeds/<id>/web` | `{query?}` one supervised web read |
| POST | `/api/seeds/<id>/world` | `{region?}` read one passage from the living world |
| POST | `/api/seeds/<id>/world_online` | `{online}` turn external sources on or off |
| GET | `/api/seeds/<id>/lexicon` | Mentalese lexicon |
| GET | `/api/seeds/<id>/creations` | creation gallery |
| GET | `/api/seeds/<id>/desk` | the seed's own desk: `work` and `play` files |
| GET | `/api/seeds/<id>/desk/<area>/<name>` | one desk file, sandboxed (CSP `default-src 'none'`) |
| POST | `/api/seeds/<id>/desk_mode` | `{mode:"auto"\|"companion"\|"grow"}` — names the phase; `grow` restores the full feed |
| POST | `/api/seeds/<id>/ram_ceiling` | `{mb}` — optional ceiling the matured seed scales its own workspace inside (`0` revokes) |
| GET | `/api/seeds/<id>/export` | portable `.zip` of the whole lived seed: brain, cortex, lexicon, bond, metadata, desk, creations, library, organs |
| POST | `/api/seeds/import` | raw `.zip` bytes (`application/zip`) or a `multipart/form-data` file upload → `{ok, seed}`; paths are relocated to this host |
| GET | `/api/seeds/<id>/events` | SSE: growth, choice, sleep, stage, workspace, creation, digest, desk, device |
| GET | `/api/seeds/<id>/library` | nurture packs and their word counts |
| POST | `/api/seeds/<id>/library` | add `{title, stage, text}` or `{remove: id}` |
| POST | `/api/seeds/<id>/rambudget` | `{mb}` — resize the elastic workspace |
| POST | `/api/seeds/<id>/upbringing` | `{bias}` — tilt warmth / explore / grit |
| GET | `/api/host` | free and total RAM, so the slider has a real ceiling |
| DELETE | `/api/seeds/<id>` | delete a seed |

The engine speaks JSONL over a pipe (`bin/seedmind-core --serve --state …`), so
the Python layer never touches brain memory directly.

---

## CLI

```bash
./bin/seedmind-core --state runtime/state/brain.mmap --serve   # JSONL IPC
./bin/seedmind-core --selftest                                 # womb → graduation check
./bin/seedmind-core --bench 500                                # speed + peak RSS
./bin/seedmind-core --bench 120 --scale 1000000000000          # 1T worst-case RSS
./bin/seedmind-core --body                                     # print the avatar HTML
```

`make bench` reports peak RSS; the engine typically uses **4–6 MB**, and the
whole brain is one memory-mapped arena of about **42 MB** (`sizeof(sm_brain)`),
inside the 15–80 MB budget. `--scale 1T` forces every arena page resident and
still reports under 100 MB RSS.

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
| `SEEDMIND_X_PARAMS` | `50000000000` | default Stage 1 label boundary (50B) |
| `SEEDMIND_Z_PARAMS` | `15000000000000` | legacy lock name; organs are never locked, kept so old configs load |
| `SEEDMIND_ARC_CEILING` | `10000000000000000` | highest threshold the API accepts (10Q) |
| `SEEDMIND_TEST_MODE` | `0` | enables `/advance` and `/tick` for tests and demos |
| `SEEDMIND_Y_PARAMS` | `1000000000000` | default academy entry threshold (1T) |
| `SEEDMIND_XY_PARAMS` | `15000000000000` | default graduation threshold (15T) |
| `SEEDMIND_AUTOGROW` | `1` | autonomous feeding loop |
| `SEEDMIND_WEB_FIXTURES` | `0` | `1` replaces web study fetches with offline snippets |
| `SEEDMIND_BATCH` | `10` | passages per autonomous wake |
| `SEEDMIND_TICK` | `0.5` | seconds between autonomous wakes |
| `SEEDMIND_NO_UPDATE` | `0` | disable git auto-update in the launcher |
| `SEEDMIND_SENSORS` | auto | `off` skips hardware probing, `on` forces it |
| `SEEDMIND_WORLD_ONLINE` | `0` | `1` lets the living world fetch external passages |
| `SEEDMIND_WORLD_DIR` | `<runtime>/world` | where the world index lives |
| `SEEDMIND_CONTOUR_EVERY` | `10` | seconds between heard human contours |

---

## Tests

```bash
make test
```

`tests/smoke_test.py` drives the real server and the real engine:

curriculum maths (stages, readiness, upbringing) → womb nurture → childhood →
academy → graduation, labels only → a custom nurture pack
actually being read → the grit slider tilting the wave → the RAM workspace
widening the superposition and minting more symbols per sleep → Mentalese
coinage in sleep → spontaneous greeting → sandboxed body and mini-app canvas →
memory ceiling check → export → cleanup. It also checks the unified pace (1×
default, 5× ceiling, 0.25× floor), the 50B/1T/15T arc and its migration from the
old 50M/500M pair, 400+ coins per minute, distinct recent passages, and the RAM
ceiling under full-speed autonomous growth.

`tests/test_portability.py` covers taking a seed to another device: a seed grown
past 50B with a cortex, a lexicon, a bond and a custom library pack → a real
download with the `<name>-<params>.zip` filename → one clean root folder holding
every artifact → a Termux path planted in `seed_meta.json` rewritten to the new
host on import → identical parameters, lexicon, bond and an attached cortex →
traversal, absolute paths, missing brain and non-zip bodies refused → the same
import through `multipart/form-data` → both dashboard controls.

`tests/test_cognition.py` covers the five systems: the cerebellum learning its
own voice (error falling, best remembered, corrections counted) and its organ
outcomes (a miss raising the error, clean outcomes bringing it down, nothing
counted before the first open) → cross-modal binding created once the cortex is up,
tagged, never on function words, strengthened by recurrence, faded and pruned by
sleep with the strong ones surviving and priming focus → the monologue deepening
2 → 3 → 5 → 6 with the brain and every chain lowering free energy → procedures
stored, reinforced and not duplicated → questions formed from unresolved
material, surviving the night, raised in a greeting, and steering the pathway
by hyperbolic distance → RSS under 100 MB → `/state.cognition` and the dashboard
panel.

`tests/test_cortex.py` covers the developmental body plan:

a continuous voice curve (coo → toddler → child → fluent, no switch) → smooth curriculum
blending across all four stages → infantile amnesia → a cortex awake from the
first open → always-open organs (sandbox tier → open tier, never locked) →
value-gated organ runs → the 120 MB RAM ceiling.

`tests/test_sensors.py` covers the sensory organs: hardware probe with no
devices → permission overrides and `409 muted` → candid self-knowledge about
what it can hear and see → raw PCM heard as prosody and Mentalese → voiceprint
match → bystanders never interrupted → frame-delta vision and face
recognition → emergent restraint holding greetings and voice back with no mode
switch → restraint following a tense voice and a recognised face → the
Mentalese perception line replacing status labels → long spoken
replies that keep the engine responsive → autonomous phonetic self-practice
in a mic-less womb → **Bond My Voice** enrolment stored in `bond_state.json` →
training audio leaving the bond print byte-identical → companion vs. visitor
classification → the bond voice pulling restraint down → automatic enrolment
from a named companion's always-on mic → the 120 MB ceiling.
