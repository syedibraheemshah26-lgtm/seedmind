# AGENTS.md — SeedMind repository memory

SeedMind is a fused 10-pillar "developmental seed brain": a C11 engine, a
Python-stdlib server, and a vanilla-JS dashboard on 127.0.0.1:8430.

## Build and test

```bash
make                 # -O3 -Wall -Wextra -std=c11, no external deps
make test            # smoke + cortex + sensors (349 checks, real server + engine)
make selftest        # C-level womb -> coinage -> graduation check
make bench           # speed + peak RSS
bash install.sh      # builds, installs the global `seedmind` launcher
```

The build must stay **warning-free**. CI-like check: `make -B 2>&1 | grep warning`.
Peak RSS must stay **under 120 MB** (currently ~23 MB at the 1T bench).

## Architecture invariants

* `core/seed_core.h` defines one `sm_brain` struct that is memory-mapped
  directly (`core/seed_stream.c`). It must stay under `SM_ARENA_MAX` (64 MB)
  and currently weighs ~21 MB, inside the 15-80 MB budget that carries the
  50B -> 1T virtual arc. There is a compile-time size assert; bump `SM_VERSION`
  whenever the struct layout changes so stale arenas are reinitialised.
* Fresh arenas are never memset (ftruncate zero-fills them); only version
  mismatches pay the full clear. This keeps startup RSS in the kilobytes.
* All brain state lives in that struct. Do not add heap pointers to it.
* The server never touches brain memory: it speaks JSONL to
  `bin/seedmind-core --serve --state <mmap>`. One core process per seed.
* Mentalese is the only internal representation. Human text is compiled at the
  boundary (`sm_mentalese_encode`) and decoded only for output (`sm_reply`).
* Growth has **no ceiling and no stall**. `sm_growth_rate()` is stage-aware
  (0.0040 womb / 0.0004 pathway / 0.00012 graduated per passage) and always
  positive; the server feeds `SEEDMIND_BATCH * pace` passages every
  `SEEDMIND_TICK` seconds with no per-stage throttle. Pace is 0.25x - 5x.
* Capacity caps must **recycle, never refuse**. Lexicon, rules, phrases and
  cortex clusters evict the weakest entry and keep learning; returning -1 when
  full is a bug (it stops the seed forever).
* The curriculum is one continuous function, `pathway.curriculum_level()`.
  Never reintroduce buckets, fixed doc lists or forced ordering.
* Every experience is fingerprinted into a 250-entry ring in
  `seed_meta["feed_window"]`; `pathway.choose()` must never return a passage
  already in the ring. Pass a *varying* `rng_seed` per call - a fixed seed
  replays the same candidate sequence and defeats the ring.
* `data/*.txt` are authored corpora; `pathway.Weaver` composes the unbounded
  remainder. Both are fed through the same value filter.
* Values are hyperbolic attractor basins. Judgment is free energy, not prompt
  rules. Harmful input must produce low harmony / high free energy and be
  declined by the seed itself.
* Speech is synthesised, never templated. `sm_speech_age()` derives
  infant/toddler/child/fluent from parameter mass; `sm_speak()` composes from
  the learned phrase-trigram graph, Mentalese glyphs, causal rules, value
  basins and mood; `sm_reply` re-rolls against `history[]` / `last_variant[]`
  and `sm_echoes()` rejects any reply that repeats a four-word run of the
  prompt. Adding a canned sentence back is a regression.
* Infantile amnesia: in the womb `sm_sleep` consolidates, then zeroes the
  episode table and bumps `amnesia_cycles`. Lexicon, rules, basins and branches
  must survive. After womb exit episodes persist.
* Curriculum blending is smooth, not a jump: `pathway.blend_plan()` returns
  100% womb, then 80/20 womb+gentle-pathway late in the womb, then a single
  pathway stream whose doc complexity ramps 0.2 -> 1.0. `feed_auto()` consumes
  it; do not reintroduce a hard switch.
* The cortex (`core/seed_cortex.c`, `cortex.mmap`) stays dormant below
  `x_params`: the file is only created when the stage reaches PATHWAY. Six
  domain clusters (code/language/social/world/self/abstract) learn nodes from
  perception and consolidate/prune on sleep. Cap the file with
  `sm_cortex_set_max`; never let it grow unbounded.
* Organs (`server/organs.py`) are maturity-gated: locked below `X`, sandbox +
  read-only workspace between `X` and `Z`, forging only at `Z`. Every run goes
  through the Heart's `judge` command and a sandbox policy; forging writes a
  script, runs its self-test, then registers it in `organs_manifest.json`.
* Growth pacing lives in `SM_GROWTH_PER_TOKEN` and `SM_GROWTH_RATE`
  (perceive) plus the sleep-branch term. Defaults give ~45 min to 50B and
  ~15 more to 1T at 6 docs / 2.5 s; do not make it instant again.
* Stage thresholds live in `seed_meta.json` (`x_params` = 50B, `xy_params` = 1T,
  `z_params` = 1T by default) and are mirrored into the engine via `config`.
  `server/pathway.py` owns scaffolding decay (1.0 -> 0.5 -> 0.1 -> 0.0).
  `SEEDMIND_TEST_MODE=1` enables `/advance` so tests can jump the arc.
* `meta["paused"]` stops `auto_step` only. Chat, sleep, nurture and inspection
  must keep working while paused; `/pause` and `/resume` toggle it and emit an
  SSE event.
* Body and mini-app HTML are generated by the engine and rendered inside
  `<iframe sandbox="allow-scripts">`. Never remove the sandbox.
* Senses are candid, never faked. `sensors.resolve(permission, hardware,
  browser_live)` decides whether a sense is active; `mic_active`/`cam_active`
  gate the audio/vision IPC (`409 muted` / `409 disabled`). The seed's
  self-description must state what it actually has, so do not invent hearing
  or sight in `sm_compose_self` or the greeting.
* `core/seed_audio.c` and `core/seed_vision.c` own perception. Audio is raw
  PCM -> harmonic bands/pitch/emphasis/cadence -> Mentalese glyph + phase;
  a 16-band voiceprint decides who is speaking and two unfamiliar voices are
  `bystander` (never `heard`). Vision consumes frame deltas only: motion,
  presence, salience, dx/dy and one 48-bit face hash. Never send or store
  frames or audio.
* Social behaviour is one continuous float, `proprio.restraint`, computed by
  `sm_social_update()` from visual `pressure`, vocal `tension`, the hyperbolic
  `geo` distance between the heard symbol and the companion basin, bond
  `resonance`, `bond_trust`, the empathy/non-harm basins and the last Mentalese
  free energy. It is smoothed (0.72/0.28), so it drifts and never snaps. There
  is no mode flag anywhere: do not add one back, and do not branch on chat
  keywords — the old `DISCRETION_HINTS` parser is gone for that reason.
* `sm_hold_back()` = `restraint >= 0.75` unless the bond voice was heard in the
  last 8 audio frames (`bond_heard_frame`). `sm_wait_quiet()` = `>= 0.55` (it
  still answers you, it stops initiating). `sm_voice_gain()` scales the
  synthesiser from 1.0 down to 0.45, so a cautious seed lowers its voice
  instead of falling silent.
* `sm_social_update()` must run after every live perception: end of
  `sm_vision_ingest`, `sm_audio_ingest_src` (except `SM_SRC_GENERAL`, so the
  seed never grows wary of its own babble), `sm_proprio_apply` and
  `sm_bond_apply`. Skipping one leaves restraint stale in that direction.
* `snapshot()` must pass the live `st["senses"]` into `social_view()`; reading
  `meta["senses"]` shows whatever the last `sync_from` wrote and goes stale
  after audio-only frames.
* The vocal tract is the only synthesiser. `sm_audio_synthesize()` is a batch
  wrapper that begins a plan and drains frames; nothing else may generate
  speech, and the tract must never receive text — it reads `sm_lexeme.pos` and
  `.phase` only. If you need new articulation, add a target in `tract_targets()`.
* Frames are `SM_VOICE_FRAME_SAMPLES` (640 = 40 ms). Articulator state,
  resonator memories (`y1/y2`), glottal phase and the plan cursor must persist
  across frames; resetting any of them per frame reintroduces the chunk-boundary
  clicks the tract exists to remove. `make test` asserts boundary deltas match
  interior deltas.
* `SM_PH[]` in `seed_audio.c` is the single source of articulation. Its order
  must match the `PH_*` enum; a new sound is a new row plus a new enum entry, and
  `sm_ph_name()` (used by the UI and tests) reads it. Vowel rows carry both a
  locus (`f1..f4`) and a diphthong end (`g1,g2`).
* The grapheme-to-phoneme pass (`g2p_word` + `SM_SMALL`) runs once per glyph, in
  `compile_gloss()`, when the phoneme queue empties. The sample loop must never
  look at text: it only reads `t->kind`, `t->t_f*`, `t->t_voicing`, `t->t_noise`.
* Coarticulation is two things and both must stay: the per-sample glide
  (`glide`, `vglide`) and the locus anticipation in `phon_targets()`. Removing
  either turns syllables back into beeps.
* The formant bank is a **cascade** (`v = R(v, f2); v = R(v, f3); ...`). Do not
  turn it back into a parallel sum: F1's pole gain is ~370 at 270 Hz and would
  bury F2 by ~28 dB. `make test` guards this ("the formant cascade keeps F2
  audible"); the lip-radiation pre-emphasis (`src - 0.92*src_prev`) must stay
  too or the voice goes dark.
* Clarity is age-gated through `t->artic`: closure leak, burst amplitude,
  fricative noise and formant bandwidths all scale with it. If you add a
  consonant, wire its noise/closure through `artic` too or the womb will sound
  like an adult.
* `sm_voice_interject()` splices the heard glyph at `plan[at]`, ahead of what is
  left, and sets `yield` so the tract pauses first. Appending at `n_plan` would
  turn a mid-thought interruption into a postscript.
* Interjection throttling uses the speech clock (`tract.clock - last_yield_at >
  0.60`), not the audio frame counter: the counter is tiny early in an utterance
  and would swallow the first interruption.
* `sm_tract_articulation()` is recomputed in `sm_voice_begin()`. Caching it in
  the tract makes a seed that just grew keep cooing.
* Adding fields to `sm_brain` (like `sm_tract`) changes the mmap arena layout:
  bump `SM_VERSION`, or a stale `brain.mmap` is read with the wrong offsets.
* `sm_reflect_senses()` writes the perception line: coined glyphs, measured
  numbers, then the stance it chose. It must never emit a fixed status string
  ("cool soft slow calm", "moving friend"). `sensors.telemetry()` only names
  the stance number; it never derives behaviour.
* Audio sources are gated: `SM_SRC_BOND` is the only live source that may
  write `audio.bond_band`, `SM_SRC_GENERAL` (self-practice, background) only
  writes `audio.general_band`, `SM_SRC_VISITOR` writes neither and is never
  "heard", and `SM_SRC_MIC` is the pre-enrolment live voice that learns the
  temporary `profile`. The server classifies each frame with
  `sensors.voiceprint()`/`classify()`; do not let a mic frame default to
  `bond` or training audio will eventually become "you".
* The personal anchor is `bond["voice"]["print"]` in `bond_state.json`, pushed
  to the engine with `cmd=bond_voice` on start-up and on enrolment. It is
  written only by **Bond My Voice** or by a named companion's always-on mic
  agreeing on the same timbre three frames running. Practice and background
  audio must leave it byte-identical (there is a test).
* `sm_audio_practice()` synthesises formants, contour, stress and rhythm,
  feeds the result back through `SM_SRC_GENERAL`, and updates `self_pitch` /
  `self_span` / `self_warmth`, which bias `sm_audio_synthesize()`. It runs on
  alternate growth ticks while the stage is below 2 and the mic is idle, and
  once per womb sleep. It must never set `heard`, `attention` or the bond.
* `json_get_str` stops copying at `cap - 8`, so short buffers silently
  truncate values ("visitor" -> "visi"). Give command strings at least 32
  bytes.
* The IPC line buffer is 512 KB because a voice reply carries base64 PCM
  (~107 KB). Shrinking it truncates the line, drops the newline and hangs
  `Core.call` forever. Spoken text is capped at 40000 samples.

## Gotchas

* `_DEFAULT_SOURCE` is required for `ftruncate`/`mmap` under `-std=c11`.
* The Makefile needs real tabs; do not rewrite it with spaces.
* JSON input parsing in `core/main.c` is intentionally tiny (key lookup +
  `\uXXXX` decoding). Keep the protocol one JSON object per line.
* `sm_tokenize` returns words positionally aligned with `sm_mentalese_encode`
  ids; negation handling in `sm_perceive` depends on that alignment.
* RSS is read from `/proc/self/status`; on non-Linux it reports 0.
* Tests use `SEEDMIND_RUNTIME=runtime/test-*`, `SEEDMIND_AUTOGROW=0` and
  `SEEDMIND_TEST_MODE=1` so they never touch real seeds or wait for growth.
* Forged organs and the cortex are per-seed files (`organs/`, `cortex.mmap`);
  they must be included in export and removed on delete.

## Style

* C11, 4-space indent, 100-col soft limit, no external libraries.
* Python 3.9+ standard library only; no pip installs.
* Comments explain non-obvious invariants, not the diff.
