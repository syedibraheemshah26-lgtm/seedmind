# AGENTS.md — SeedMind repository memory

SeedMind is a fused 10-pillar "developmental seed brain": a C11 engine, a
Python-stdlib server, and a vanilla-JS dashboard on 127.0.0.1:8430.

## Build and test

```bash
make                 # -O3 -Wall -Wextra -std=c11, no external deps
make test            # every suite: smoke, cortex, syntax, sensors, voice,
                     # sleep_biphasic, ui, cognition, persistence, portability,
                     # scale, predict, organs, tutor, evolution, hardening
make selftest        # C-level womb -> coinage -> graduation check
make bench           # speed + peak RSS
bash install.sh      # builds, installs the global `seedmind` launcher
```

The build must stay **warning-free**. CI-like check: `make -B 2>&1 | grep warning`.
Peak RSS must stay **under 120 MB** (currently ~23 MB at the 1T bench).

## Architecture invariants

* `core/seed_core.h` defines one `sm_brain` struct that is memory-mapped
  directly (`core/seed_stream.c`). It must stay under `SM_ARENA_MAX` (64 MB)
  and currently weighs ~42 MB, inside the 15-80 MB budget that carries the
  50B -> 1T -> 15T virtual arc. There is a compile-time size assert; bump `SM_VERSION`
  whenever the struct layout changes so stale arenas are reinitialised.
* The phrase and lexicon lookups are served by derived indexes living in the
  arena (`phrase_index`, `pair_index`, `head0`/`head1` buckets, `lex_index`).
  They are caches, never truth: rebuild them from the tables (`sm_phrase_index_rebuild`,
  `sm_lex_index_sync`) instead of trusting them, and bound every probe loop so a
  full table can never spin. Speech used to scan all phrases and all lexemes per
  word, which is what stalled the arc at ~35B parameters.
* Fresh arenas are never memset (ftruncate zero-fills them); only version
  mismatches pay the full clear. This keeps startup RSS in the kilobytes.
* All brain state lives in that struct. Do not add heap pointers to it.
* The server never touches brain memory: it speaks JSONL to
  `bin/seedmind-core --serve --state <mmap>`. One core process per seed.
* Mentalese is the only internal representation. Human text is compiled at the
  boundary (`sm_mentalese_encode`) and decoded only for output (`sm_reply`).
* Growth has **no ceiling and no stall**. `sm_growth_rate()` is stage-aware
  (`SM_STAGE_WOMB/CHILD/ACADEMY/GRADUATED`) and always positive; the server
  feeds `SEEDMIND_BATCH * pace` passages every `SEEDMIND_TICK` seconds with no
  per-stage throttle. Pace is 0.25x - 5x. Measured at 1x: 50B in ~1.6 min,
  1T in ~4 min, 5T in ~7 min - minutes, not hours.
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
  remainder. Both are fed through the same value filter. The Weaver has 53
  distinct shapes over six bands; keep every new frame structurally different
  and keep engineering (functions, tests, memory ownership, locks, API design)
  in the childhood bands, not only the academy ones. Avoid `RISK_MARKERS`
  words in frames (a `shame` in a template silently blocks it in the womb).
* Values are hyperbolic attractor basins. Judgment is free energy, not prompt
  rules. Harmful input must produce low harmony / high free energy and be
  declined by the seed itself.
* Five learned systems sit on top of the liquid mind, and none of them may be
  scripted:
  * **Cerebellum** (`sm_cerebellum_*`) is a forward model of its own voice
    (`pred_f1`/`pred_f2`/`pred_env`, learned from each practice utterance) and
    of the result of its own actions (`sm_cerebellum_note_organ`, fed by the
    `outcome` IPC command). Its organ error biases `sm_judge`, so a seed that
    keeps missing acts more carefully - that bias is *earned*, never written.
    The organ channel opens at 50B, the voice channel with the cortex.
  * **Cross-modal binding** (`b->bind`, `sm_bind_note`/`sm_bind_note_word`):
    a sense firing within `SM_BIND_WINDOW` (2.5 s) of a word fuses them with
    saturating Hebbian growth; sleep fades what did not recur (`*0.94`) and
    prunes below `SM_BIND_FLOOR`. Edges at `SM_BIND_STRONG_F` (0.60) prime
    their word in focus on their own. Function words never bind.
  * **Procedural skills** (`sm_cortex_skill_*`): a working-memory chain that
    settled well is stored as a procedure keyed by its first step and
    reinforced by how much free energy it removes. The basal ganglia select
    procedures by gain (`sm_cortex_skill_best`); the night prunes the losers.
  * **Inner monologue** (`sm_wm_run`): 7 slots, but the usable span is the
    seed's own (`sm_wm_capacity`, 2 at birth → 7 at 95T). Each step must lower
    the thought's residual free energy; a concept that resolves nothing ends
    the chain. The chain is what the Mentalese X-ray shows.
  * **Prospective memory** (`b->intentions`): an unresolved concept it is
    curious about becomes a question with its own place in the ball, survives
    the night, and is raised by the seed itself in a greeting. The guided
    pathway reads those points (`pathway.intention_theme`) to steer the next
    passage - the seed's geometry picks its own topics.
* A seed archive is the seed. `Seed.export_archive()` stops the engine for the
  copy (both arenas are mmapped; a live read races a write), packs
  `brain.mmap`, `cortex.mmap`, `mentalese.lex`, `bond_state.json`,
  `seed_meta.json`, `creations/`, `library/`, `organs/`, `desk/`, `living/`
  and `training/` under one root folder, then starts the seed again. The
  cortex is always written as `cortex.mmap` whatever its on-disk name, so the
  archive is device-neutral.
* `import_archive()` is the only writer of a seed it did not create: validate
  every member (`..`, absolute, backslash) *before* extracting, require
  `brain.mmap` and `seed_meta.json`, and never trust a member path to resolve
  inside the new seed dir. `relocate_seed_paths()` rewrites `cortex_path`,
  `cortex_dir` and every `*_path`/`*_dir`/`*_file` key that names another
  device; an absolute path with no matching file in the archive is cleared
  rather than left dangling.
* Never time anything with `float` seconds since boot: at 2^31 s a float32
  second count has a 128 s resolution and every window check silently breaks
  (this is why `sm_now_s` returns `double`).
* Speech is synthesised, never templated. `sm_speech_age()` derives
  infant/toddler/child/fluent/adult from absolute parameter counts
  (`SM_SPEECH_CHILD_PARAMS` 250B, `SM_SPEECH_ADULT_PARAMS` 5T). Never scale
  these by `xy_params`: stretching graduation must not delay speech. The
  cortex gate is likewise `SM_CORTEX_AWAKE_PARAMS` (50B) or womb exit,
  whichever comes first; `sm_reply` re-rolls against `history[]` /
  `last_variant[]` and `sm_echoes()` rejects any reply that repeats a
  four-word run of the prompt. Adding a canned sentence back is a regression.
* A reply is **one thought said once: one or two sentences, never three**.
  Every block in `sm_say_thought` is gated by `sm_say_room(sb, limit)`, and
  `sm_marks_so_far` counts a run of marks ("...") as one sentence. The adult
  keeps one statement sentence and spends the second on the question it asks
  back; a greeting is a hello plus one warm line. Do not add an ungated
  emitter: a block that appends a clause without asking for room is what
  turned replies into trigram soup.
* A direct question opens on **its own subject** (`sm_subject_word`): the
  candidate nearest the thought's anchor, minus the verb penalty, so asking
  about a wall is answered about a wall. Keep the subject clause first for
  `direct` questions; a mood clause ahead of it buries the subject.

## The autonomic rhythm and the desk

* Debt is **measured, never stored**: `sm_consolidation_debt()` (episodic +
  rules + cortex + milestone) is computed from live state in
  `core/seed_brain.c` and emitted in every `status`. Do not add a debt counter
  to `sm_meta`: a stored number drifts from the work it is supposed to track.
* The threshold is the seed's own (`sm_debt_threshold`: value stability buys
  patience, free energy spends it). `SEEDMIND_DIGEST_THRESHOLD` may only
  *lower* it; `min(own, cap)` in `Seed.debt_view()` is the whole rule.
* Milestone bits live in `sm_meta.flags`: `0x1F` pending, `0x1F << 8` already
  absorbed. `sm_debt_mark_milestones()` ORs only unabsorbed bits, and
  `sm_digest_ack()` moves paid bits to the absorbed half - otherwise the next
  `sm_update_stage` re-charges a milestone that was already digested.
* `Seed.digest_tick()` returns True when the tick read nothing. `step()` must
  still run `world_step`/`_web_step_async` on such a tick: only feeding stops.
* A conversation holds the phase (`wake_for_companion` sets
  `_digest_resume_at`); it never cancels it. `DIGEST_COOLDOWN` (8 s) applies to
  ordinary backlog only - a pending milestone bypasses it.
* `auto_graduated_mode()` (params >= xy and `device_mode != "grow"`) names a
  phase on screen and nothing else. Do not hang a capability off it: the desk,
  the organs, the cortex and the stream are all open from the first breath.
  `graduation_step()` runs from `step()` and from `advance`; all it does is
  keep the desk open.
* The desk (`runtime/seeds/<id>/desk/{work,play}`) is the seed's room and it is
  created with the seed, not at graduation. The server creates the two
  directories and nothing else - no README, no starter files, no templates.
  `desk_file()` rejects `/`, `..` and dotfiles, and the handler serves
  `.html`/`.svg` with `default-src 'none'`.
* `max_ram_mb` is permission, not a setting: a new seed gets half of the RAM
  the host reports free (`auto_ram_ceiling`), and 0 keeps the floor forever.
  Revoking it calls `set_ram(RAM_FLOOR_MB)` immediately. `adapt_workspace` has
  no stage gate: what the mind carries sets the desk at any age.

## The living world (regions, attention, heard prosody)

* Passages come from three sources in this order: fetched snippets (only when
  `world.online`), the shipped corpora in `data/womb` + `data/pathway`
  (`_corpus_docs`, cached, cursor per region), then `world_prose.compose()`.
  The corpora are what keep the vocabulary rich; the composer keeps it moving.
  Dropping the corpora makes vocabulary saturate and growth stall.
* `world.online` is **off by default** (`SEEDMIND_WORLD_ONLINE=0`); fixtures no
  longer force it off, so the toggle stays honest. `WEB.fetch` still returns
  deterministic fixtures when `SEEDMIND_WEB_FIXTURES` is set.
* `take()` calls `refresh()` so the pool tops up in the background while the
  seed reads; a passage in the caller's `window` is never handed back. The pool
  is kept deeper than the 250-entry dedup window (`TARGET_POOL`).
* Attention is the engine's decision (`cmd:"ingest"` in `core/main.c`): novelty
  (`sm_novelty`, fraction of unseen words and bigrams) + curiosity + inverse
  free energy + a region `bias` that leans but never overrules. Above the
  threshold it is an episode (spike, encode, reply); below it is *absorbed*
  (`sm_absorb`: interns words and word-order, counts `absorbed_docs` /
  `absorbed_tokens`, no spike, no reply). Background reading is what grows the
  lexicon during ordinary life, so do not route world passages through
  `sm_perceive` unconditionally.
* `world_prose.room_context(region, params, x, y, xy, intention)` is the single
  description of a room: depth, direct/overheard ratio, voices, theme. Streams
  are `world_prose.STREAMS` (`chatter`, `story`, `inquiry`); `compose_stream()`
  writes one passage of one stream and always returns `stream`/`direct`/`band`.
  `_with_detail()` weaves one concrete sentence from `_DETAIL_BANK` into half the
  passages: composed prose reuses its banks, and without a wide vocabulary the
  seed stops interning new words. Feeding must therefore keep the corpora in the
  mix (`feed_auto` gives every third passage to `pathway.choose`) - dropping them
  drops the interning rate by an order of magnitude.
* `WorldRoom.foreground()` is the focus arbiter: it scores candidates on
  novelty, curiosity, free energy, energy, mood and focus glyphs, and writes the
  decision into the passage's `focus` block. Mood is a real input; do not
  replace it with a fixed stream preference.
* `pathway.doc_band()` classifies a doc by its own words (not its title), and
  `pathway.corpus_for(stage, room, band)` orders the library for the room.
  `corpus_stats()` is what the dashboard shows; every band needs material.
* `server/world_llm.py` is an optional pool of OpenAI-compatible endpoints.
  It is empty by default, fails over fast (`_cool`), never blocks a passage
  (the composer is the floor) and masks keys in every response. Only
  `discover()` touches the network, only `127.0.0.1`, only `/v1/models`.
* `server/tutor.py` is the optional Socratic tutor. Its prompt is the
  *model's*; the seed never gets one. `tutor.telemetry()` is capped at
  ~120-150 tokens on purpose. `Tutor.apply()` handles `enable|pause|prompt|reset`
  and persists to the seed's `tutor.json` (`tutor_prompt`, `tutor_enabled`,
  `tutor_paused`). A turn goes through `SeedMind.tutor_turn()` (core cmd
  `perceive`) and is then *lived*: `_learn_dialogue()` files both sides with
  `cmd="nurture", domain="dialogue"`, which reaches
  `sm_cortex_learn_as()` and lands under a grown `dialogue` trunk. Keep that
  path: a tutor exchange must change the mind that had it.
* `world_view()` in `server/app.py` enriches `/state.world` with `llm`,
  `streams`, `latest` and `focus_arbitration`; `/state.hearing` carries the
  audio contour (`infant`, `infant_frames`, `contour`, `protests`), which the
  core emits both at the top level of `status` and inside `senses.audio`.
* Heard prosody: `sketch_pcm()` synthesises a contour (syllables, pauses,
  rising/falling cadence) when no clip can be fetched, and `analyse_prosody()`
  measures pitch, span in semitones and cadence. Contours go to the **general**
  audio stream (`cmd:"audio"` with `source:"general"`), never the bond
  voiceprint, at most one every `SEEDMIND_CONTOUR_EVERY` (10 s) seconds, off the
  tick path. `_pitch` is coarse-to-fine on purpose: a full autocorrelation over
  every frame costs seconds in pure Python.
* `sm_state_word()` prefers generic descriptors ("good") when harmony is high,
  so a feeling question also emits the mood concept (`wonder`, `quiet`, ...).
  The syntax test depends on it; do not remove that clause.

### The room is a place that persists

* Written **after every action, never on a timer**, atomically (tmp + replace),
  about a kilobyte. A file this build cannot read is replaced, not fatal: the
  seed wakes into a fresh room. A world that has never been written writes
  itself at construction, so the room does not re-roll on every boot.
* `deltas` are permanent changes only (`_delta()`), in the units they happened
  in; `/state.world.sim` and the caregiver's `room=` line both read them.
  `combine`/`split`/`observe` (actions 6/7/8) are the verbs that reshape things;
  `observe` touches nothing physical and must stay that way.
* Two brains never share a `cortex.mmap`: the dormant stratum lives in the
  organ, so a shared map means one seed's archive is another's. Tests that
  assert archive contents need their own directory and `setparams` past 50B
  (the stratum does not exist in a womb seed).

## The resonant faculty field (seven anchors)

* `core/seed_core.h` holds `sm_faculty_anchor` and `sm_anchor_field` inside
  `sm_brain`. Seven wedges, in enum order: grounding, sensory, agency, bond,
  expression, insight, integration (`sm_anchor_name`).
* Each wedge owns a **disjoint block** of the 32-D ball (it fills one 4-D block
  with non-zero values and zeroes the rest), so no two share a direction. Radii
  climb with the band (0.20 -> 0.30). Every wedge sits well away from the centre.
* **The root identity is never a wedge.** `field.identity` stays near the centre
  (norm 0.1), drifts only at 2% per use, and `sm_anchor_couple` never lets a
  capture replace it. Integration is a wedge; identity is not.
* Frequency comes from the wave itself (`sm_anchor_wave_omega`): phase travel
  across the dimensions plus dimension coherence. The seven natural frequencies
  split `SM_OMEGA_LO`..`SM_OMEGA_HI` into **seven equal slices**, and the wave's
  winding names its slice (`sm_anchor_wedge_for`), so a synthesis wave cannot be
  swallowed by a slow wedge merely because it sits nearer the centre.
* Routing is `band 0.45 + angle 0.25 + distance 0.30`, multiplied by a **parity
  fair share** `1/(1 + 0.85 * captured/mean)`. Without it the two slowest wedges
  took nearly every wave and agency/insight/integration starved by geometry, not
  by experience; with it a wedge at 2x its seventh is worth ~0.4 of a match and a
  starved one ~2x. `tests/test_cognition.py` (9b) asserts every one of the seven
  receives captures and that synthesis routes to integration - keep that true.
* What the seed *does* with a faculty fires its other half, which is how the
  tree's bridges earn their cortex side: a spoken turn of more than one clause
  fires expression (heart + cortex), a causal rule named for the first time
  fires insight's cortex, and a night coining a symbol for several concepts or
  for a rule fires the integration canopy. Coining must route where the night
  reports it, or `captured` and the dream disagree.
* A wave is captured by **at most one** wedge (best resonance over the capture
  threshold). `sm_superpose` then biases the branch whose sweep matches that
  wedge, so the collapse lands in the faculty the thought belongs to.
* Plasticity is use-dependent and lives where the use happens: perception
  (sensory), clause count (expression), cerebellar error reduction (agency),
  bond voice (bond), rest (grounding), replayed surprise and settled WM chains
  (insight). `sm_anchor_integrate` re-reads integration from the six below it.
  Do not add topic rules - every hook must be a measurement of what happened.
* `sm_mature()` ties a night's compounding to what was actually absorbed
  (`docs`, plus a vigour weight from vocabulary, named rules, episodes and
  cortex nodes, floor 1.0, no cap). Growth must stay earned: a blank newborn
  still grows at its old pace, and a mind that learned compounds faster
  (`tests/test_cognition.py` 9c).

## The syntactic planner (fluent and adult)

* Grammar is **induced, never declared**. `sm_syntax_observe()` runs on every
  accepted passage and scores each token's position (clause-initial,
  clause-final, strictly inside, `prev_hub`, `next_hub`) into
  `b->syntax.lex[id]`. `sm_syntax_induce()` converts the counts into roles
  (`hub`, `entity`, `verb`, `object`, `modifier`) every 256 clauses and at the
  top of every `sm_sleep()`. There is no part-of-speech table in the tree; if
  you add one, the induction tests in `tests/test_syntax.py` stop meaning
  anything. A hub is defined only as a frequency far above the average word
  (`10 * tokens / lex_count`, floor 16).
* `sm_say_thought()` is the fluent/adult generator and it is two-stage: build
  the frame (asked-about entity, strongest `sm_best_rule`, strongest cortex
  node, live mood), then realize each slot with `sm_say_clause()`. Every step
  of a walk must pass `sm_pick_next()`, which refuses an off-topic content
  word, a used word, a coined glyph and a role that does not fit the slot.
* Topic control is hyperbolic: `sm_topic_anchor()` (centroid of the content
  words, hubs excluded) and `sm_topic_gate()` (1.1 + 2.1 × mean spread). If you
  widen the gate the seed drifts back into mid-clause nonsense; if you narrow
  it the clauses collapse to one word. Tune with `status.syntax.coherence`,
  which the reply also carries.
* Candidate words from the visitor always lead (`from_cand` bonus), because the
  reply must be about what was asked. Do not "fix" a wrong-looking opener by
  re-ranking candidates ahead of the topics — that is what produced
  `"World: ..."` style label dumps before.
* `sm_dedupe_words()` is the last line of defence against stutters and runs on
  every reply of every age. `sm_say_clause()` also refuses a surface repeat
  inside a clause. Both must stay.
* Observables contract: `status.syntax` (`clauses`, `tokens`, `induced`,
  `hub_uses`, `hubs`, `content`, `entities`, `verbs`, `objects`,
  `modifiers`, `topic_pull`, `coherence`), per-lexeme `role`/`role_conf` in
  `lexicon`, and `coherence`/`repeats` on every perception result. The
  dashboard reads `seed_name` and `syntax` from `/api/seeds/<id>/state`; both
  are passed through `Seed.snapshot()` and must not be dropped.
* `tests/test_syntax.py` drives the real binary over the JSONL bridge and the
  real server over HTTP. It asserts no stutters, no `label:` dumps, ≥3
  sentences, coherence ≥ 0.5, topic words in the reply, the age arc, and
  <100 MB RSS. Keep it green when touching speech.
* Infantile amnesia: in the womb `sm_sleep` consolidates, then zeroes the
  episode table and bumps `amnesia_cycles`. Lexicon, rules, basins and branches
  must survive. After womb exit episodes persist.
* There is one feeding stream, not a blend: `pathway.choose()` picks the next
  passage from the whole corpus + weaver + library at the seed's current
  `curriculum_level()`, shifted by curiosity and free energy. `feed_auto()`
  consumes it. Do not reintroduce a hard womb/pathway switch.
* The cortex (`core/seed_cortex.c`, `cortex.mmap`) stays dormant below
  `x_params`: the file is only created when the stage reaches PATHWAY. Six
  domain clusters (code/language/social/world/self/abstract) learn nodes from
  perception and consolidate/prune on sleep. Cap the file with
  `sm_cortex_set_max`; never let it grow unbounded.
* Organs (`server/organs.py`) are not tiered: `tier_for()` returns `open` for
  every seed, so forging works from the first breath and `z_params` survives
  only so old `seed_meta.json` files still load (the Maturity lock Z control
  was removed from the dashboard). Every run goes through the Heart's `judge`
  command and a sandbox policy; forging writes a script, runs its self-test,
  then registers it in `organs_manifest.json`.
* `web_explorer` is the only external-scope organ. Its trust scope opens at the
  upper academy (`UPPER_ACADEMY = 5T`), *before* forging, because supervised
  study is the Academy's job: between 5T and graduation the server runs it
  (`Seed.web_study`) behind the readiness filter, a harm screen and the value
  gate, and `organs.run()` refuses direct calls with "supervised only". At `Z`
  it becomes a normal organ. Fetches are stdlib `urllib` against
  `WEB_ALLOWED_HOSTS` only; `SEEDMIND_WEB_FIXTURES=1` swaps in offline snippets
  so tests never touch a socket. Never call `web_study` on the tick path - use
  `_web_step_async`, or a slow DNS lookup stalls development.
* Growth pacing lives in `SM_GROWTH_PER_TOKEN` and `SM_GROWTH_RATE`
  (perceive) plus the sleep-branch term. The pace table in README.md is
  measured, not estimated; re-measure before changing either constant.
* Stage thresholds live in `seed_meta.json` (`x_params` = 50B, `y_params` = 1T,
  `xy_params` = 15T, `z_params` = 15T by default) and are mirrored into the engine
  via `config`. Any of them may be set up to `ARC_CEILING` (10Q); `/config`
  accepts `"1Q"`/`"100T"` strings via `parse_count()`, and `repair_thresholds()`
  forces `z_params >= xy_params` so forging stays locked for the whole academy. There are **four** stages - womb, child, academy, graduated -
  and they are read-outs of one continuous curve, never switches.
  `migrate_defaults()` only lifts untouched defaults (the old 50M/500M pair and
  the old 1T and 5T graduations) so a user's chosen thresholds are never
  overwritten.
  `SEEDMIND_TEST_MODE=1` enables `/advance` (jump the arc) and `/tick` (one
  `Seed.step()` by hand). `auto_step()` is only the flag check around `step()`,
  so a test can drive a tick even with `SEEDMIND_AUTOGROW=0`.
* `pathway.scaffolding_level(params, X, Y, XY)` decays continuously across
  child + academy (1.0 at X, 0.5 at Y, 0.0 at XY) and is then scaled by
  `SANITY_CEILING` (0.12). Never reintroduce the old step ladder.
* The external gate is a sanity check, not a censor. `pathway.sanitize()`
  refuses only what is not language (empty, control bytes, one token repeated);
  `filter_doc()` adds a value *hint* to risky material and lets the seed weigh
  it. A gate that decides what an experience is worth starves the mind it is
  meant to protect - judgment is the seed's, measured as free energy.
* `pathway.readiness(params, Y, XY, free_energy)` gates the academy: it caps
  the complexity `filter_doc()` will admit (`held`, not `blocked`) and caps the
  level `choose()` may reach. A human handing over a corpus (`feed()` with a
  named source) is not gated; autonomous feeding is.
* `pathway.upbringing()` is the one upbringing wave: warmth/explore/grit always
  sum to 1, free energy injects `adversity` (F < 0.12) or `grounding`
  (F > 0.6), and `grit_bias` tilts the mixture. It shapes *what the seed meets*,
  never *what it concludes* - do not let it gate judgment.
* The nurture library (`pathway.Library`, `runtime/seeds/<id>/library/*.txt`)
  holds user packs tagged 0/1/2. `choose()` offers them first (45%) and
  `filter_doc(custom=True)` still applies. Packs are experience, not commands:
  never force-feed them.
* RAM is a **speed and depth control, never a cap**. `cmd=rambudget` sets
  `sm_set_ram_budget` -> elastic superposition width (`sm_super_k`, 8..64),
  sleep coin/grow budgets (`sm_sleep_coins`, `sm_sleep_grow`), worker width
  (`sm_ram_threads`) and hot-set pinning (`sm_cortex_pin`, `mlock`/`madvise`).
  Floor 120 MB; the ceiling is the host's free RAM reported by
  `GET /api/host`. Measured coinage throughput: ~9k symbols/s at 120 MB,
  ~50k at 8 GB.
* **Width is depth, never pace.** Moving the RAM slider must not move the
  clock: `set_ram()` never touches `meta["pace"]`. A 2 GB+ workspace only
  *raises the ceiling* (`pace_ceiling()` 5 -> 20) and the user has to ask for
  the faster clock. The one exception is honest: shrinking back under 2 GB
  pulls a pace the workspace can no longer carry down with it
  (`pace_clamped` in the response).
* **Presets are the only place both rails move together.** `POST
  /api/seeds/<id>/preset {"ram_mb": 8192, "pace": 10}` calls `set_preset()`:
  workspace first, then the pace, so the pace is clamped against the new
  ceiling. `recommended_pace(mb)` (`PACE_LADDER`: 2 GB -> 3x, 8 GB -> 10x,
  16 GB -> 20x) is advice for the UI guide, never a clamp; the dashboard shows
  it as `Optimal for 8.2k MB: up to 10x`. Cluster Lab is disabled unless
  `GET /api/host` reports 16 GB free.
* **Cores scale with the workspace.** `ram_threads_for(mb)` = `mb/512` capped
  by `_SC_NPROCESSORS_ONLN` and 16, and it is 1 below 1 GB. The branch sweep
  runs under `#pragma omp parallel for ... if (threads_for(b) > 1 &&
  n_branches >= 16)` - the `if` clause, never an `if` statement before the
  pragma: a pragma binds to the loop, so an outer `if` turns the whole sweep
  into dead code when it is false. The collapse (`best_fe`/`best`) stays
  serial so the winner is identical however the sweep was scheduled; branch
  indices are private to the body. `make` probes `-fopenmp` (`OPENMP=auto`)
  and install.sh skips it on Termux.
* **The clock scales 1:1, never skips a frame.** Everything that used to ride
  along on a tick now scales with the batch, tested in 7c/7d of the smoke
  suite: contemplation runs one wave per `REFLECT_EVERY` (10) passages
  actually read; `practice()` takes `reps = round(pace)` so the engine does
  one round of babble per unit of clock (`cmd=practice` loops internally -
  the C side caps `samples` at 16000, so multiplying samples silently
  saturates); vision practice scales its cycles; `sm_syntax_induce` fires
  every 256 clauses inside the engine; a night runs all `sm_sleep_passes`
  (16 in the womb, 8 grown) with the invariant `SM_NIGHT_DECAY` (0.9972) and
  is retried (max 3 tries) rather than skipped if the engine returns short.
* **Entropy stays bounded at any pace.** While feeding faster than 1x, a
  batch stops `FE_GOVERNOR_MARGIN` (0.05) short of `FE_GOVERNOR_HIGH` (0.45)
  and arms the governor; the guard lifts at `< 0.35` (a night restores ~0.26).
  The margin exists because free energy only reveals itself *after* a passage:
  waiting for the crossing always overshoots it by one passage. A single hard
  passage can still jump 0.15+, so `settle()` runs up to 8 extra contemplation
  waves (each ~5% off free energy, counted as `settle_waves`, *not*
  `reflections`) whenever a tick ends armed. Do not fold them into
  `reflections`: the 1-in-10 think-to-read ratio is what 7d asserts. The
  governor cuts only while unarmed, so once armed it feeds a full 1x batch and
  turbo is never *worse* than 1x. It never writes `meta["pace"]` -
  `feeding_pace()` is the effective rate, `pace()` is the user's. A newborn
  starts at F=0.5, so turbo begins throttled until the first night settles it;
  the same is true of a seed forced to 16T with `advance`, which is why 7d
  nurtures it first.
* `Core` sends the engine's stderr to a temp file, never a pipe: an undrained
  pipe fills at 64 KB and wedges the engine mid-command.
* `feed_auto` writes `meta` **once per batch** (`sync_from(..., save=False)` in
  the loop). Saving per passage cost 374 of the 588 ms a 165-passage batch
  took - more than the engine itself.
* `developer_loop` sleeps `max(0, GROW_TICK_SECONDS - elapsed)`: the interval
  is a floor on idle time, not a tax on work already done. A fixed pre-sleep
  caps a 20x tick at 1x-plus-a-bit however fast the machine is.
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
  clicks the tract exists to remove. `make test` judges each frame boundary
  against the waveform beside it (the tract's breath noise is as loud as any
  seam), not against the global median, which drifts run to run.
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
* The formant table in `SM_PH` holds **adult** loci; `phon_targets()` multiplies
  every F1-F4 and glide by `t->scale` from `sm_tract_scale()`. Never bake age
  into the table, and never scale only some of them, or a young seed's voice
  splits into a child's vowel over an adult's consonant.
* The source is an LF glottal flow derivative (`lf_source()`), continuous in
  value with a closed phase that radiates nothing. Do not replace it with an
  impulse or a naive saw: `tests/test_voice.py` checks that the harmonics roll
  off monotonically and that the largest sample-to-sample step stays under 60%
  of the peak.
* Pacing lives in three places that must stay consistent: `SM_PH[].dur` (adult
  segment lengths), the stress multiplier in `phon_targets()`, and
  `word_gap`/`clause_gap` set in `sm_voice_begin()`. `tract_estimate()` repeats
  the sample loop's arithmetic on a copy to report `plan_ms`; if you change one
  side, change the other or the estimate drifts from the render.
* Punctuation never reaches the phoneme pass. `tract_punctuation()` fills
  `tract.punct[]` per plan glyph, and the gap after a word's last phoneme reads
  it. A mismatch between the word count and the plan zeroes the array, so a
  partially encoded utterance degrades to plain word gaps.
* Sleep is **biphasic and age-scaled**: `sm_sleep_share()` (0.50 in the womb,
  0.27 graduated) and `sm_sleep_passes()` (16 -> 8) drive
  `sleep_replay_pass()` (block 1), `sleep_contemplation_gap()` (the quiet gap,
  value re-anchoring with no input) and the settle loop (block 2). Total nightly
  synaptic decay is normalised by the pass count (`powf(0.997, 1/passes)`), so
  raising the pass count must never stiffen the night — the language tests
  catch it if it does.
* Sleep pressure is **time, not a document count** (`sleep_gain()`,
  `SM_SLEEP_QUIET`, `SM_SLEEP_READ`). Every `sm_contemplate` tick advances it,
  every `sm_perceive` adds a fraction, and the rate carries `sm_sleep_share()`
  so a seed that rests half its life also tires twice as fast. Never let
  pressure depend on a corpus being unread: that is exactly how a live seed
  stalled at 0.40 with no night and no coinage. `tests/test_sleep_biphasic.py`
  section 5 pins it (two nights inside thirty simulated seconds, from 1M).
* Free energy, curiosity and energy must breathe from birth: a wandering glyph
  when `n_focus == 0`, `liquid_arousal()` (measured spikes per neuron) and
  `resting_breath()` (slow endogenous rhythm) are what keep them moving before
  the seed owns a word. Removing any of the three pins the numbers to a
  constant target and the dashboard goes dead.
* A night still grows the seed. `sm_mature(docs)` is called once per asleep
  tick by `step()` and carries the growth a feeding tick would have carried
  (`SM_PASSAGE_TOKENS`), so sleeping costs reading, never maturity. Without it
  the womb takes twice as long in wall-clock time and the growth-pace check in
  `smoke_test.py` fails at ~55 min to 50B.
* `Seed.night_seconds()` is the only place a night's length is computed:
  `asleep = awake * share / (1 - share)`, nudged by depth and clamped to
  `NIGHT_MIN..NIGHT_MAX`. Keep the share as the driver, or the rest fraction
  stops matching `sm_sleep_share()`.
* `_begin_sleep()` sizes the server-side interval from the awake stretch
  (`asleep = awake * share / (1 - share)`, clamped 0.8-8 s) and returns the
  consolidation payload plus the night shape. The manual sleep action uses it
  too, so the dashboard always shows a real night. `wake_for_companion()` ends
  it early when the user speaks.
* The chat log appends (`chatMessageNode` + `chatRendered`) instead of
  rebuilding, and only follows the newest message when `chatStuck()` says the
  reader is at the bottom. Rebuilding `innerHTML` resets scrollTop and is what
  made the log snap; `tests/test_ui.py` guards both the geometry and the shape
  of `renderChat`.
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

## Ontogeny: pacing, sleep and speech

* Growth is compounding and proportional: `sm_grow_params()` receives
  `n * SM_GROWTH_PER_TOKEN (12) + params * sm_growth_rate() + new_lexemes *
  (64 + params/200000)`. `sm_growth_rate()` is the only knob that sets the arc:
  womb `0.00050`, child `0.000068`, academy `0.000024`, graduated `0.0000050`
  per passage. Measured at 1x: 50B in ~16 min, 1T in ~63 min, 5T in ~123 min,
  15T in ~200 min (the upper academy runs ~2.2B params/s).
  If a test needs a stage crossing, use `POST /api/seeds/<id>/advance`
  (test mode) - never raise the growth rate to make a test finish.
* `SEEDMIND_PACE` scales passages per tick; `Seed.pace_gain()` compounds above
  1x (`pace ** 1.4`) so turbo stays a lab mode, and is honest below 1x.
* Sleep pressure rises `0.0018 + 0.0060 * free_energy` per passage; at `1.0`
  the server consolidates and then holds the seed asleep for
  `0.8 + 2.4 * sleep_depth` seconds. `sleep_depth` is the mean surprise of the
  consolidated episodes (returned by `sm_sleep`, surfaced in state as
  `sleeping`, `sleep_left`, `sleep_depth`).
* `sm_contemplate()` runs one liquid wave between passages so curiosity and
  free energy breathe on their own. It is wired to `POST .../contemplate` and
  called from every `auto_step`.
* Composite coinage walks the learned phrase graph from a cursor derived from
  `coined_count`; it only names pairs the seed has actually heard together
  (`sm_linked`). Do not go back to random pair sampling: it re-picks named
  pairs and gives up early, and unlinked pairs produce meaningless glosses.
* Speech never prints Mentalese notation: `sm_speak_gloss()` cuts a coined
  gloss at the first `·` or `→`. Clause chains are restarted from the word
  they died on, and top-up words must be linked to the clause subject.
* `sm_utf8_sanitize()` plus the validating escape in `core/main.c` keep a
  byte-capped buffer from ever emitting a broken sequence; the server also
  opens the core pipe with `errors="replace"`.
* A newborn has no body and no toy: `sm_body_html()` emits a bare pulse until
  the first symbol is coined, and features (eyes at 6 words, mouth at the first
  rule) appear only as the experience behind them exists.

## The visual organ

* `core/seed_vision.c` holds two layers: `sm_vision_ingest()` (one frame of
  motion/presence/salience/face, the original scene naming) and `sm_see()`
  (the adaptive organ: region grid → `detail`, `contours`, `depth`, `rate`,
  Mentalese glyph). `sm_vision` is the old scene state; `sm_seen` (`b->seen`)
  is the new organ. Practice state lives in `b->seen`, not `b->vision`.
* The browser reduces the video itself and sends either a coarse grid of mean
  luminance plus per-region edge motion, or a real frame as `gray` (base64,
  one byte per pixel, `w`/`h` at the retina size). Never send a JPEG/PNG: the
  engine has no codec and `sm_retina_load_file()` reads raw bytes only.
* **Acuity is continuous in mass, never a tier** (`sm_vision_acuity`):
  anchors are 1M -> 4, 50B -> 64, 2T -> 256, 25T -> 512, 100T -> 1024,
  1P -> 1600, interpolated in log2 between them, width a multiple of four so
  every eye is exactly 4:3. The only cap is the workspace ceiling
  (`sm_acuity_cap(ram_mb)`: 320 at the 120 MB floor, 512 at 256 MB, ... 1600
  at 4 GB). Do not reintroduce stage switches, `if (params > X)` ladders or a
  UI slider: growth must read as the eye opening a little at a time. Keep
  `acuity.for_ram()` and `sm_vision_acuity()` in lockstep — a test
  asserts the same numbers on both sides.
* **The retina lives outside the arena.** `sm_brain.retina` is a pointer
  (`sm_retina`, appended last so a v21 file lifts by extending the file:
  `SM_V21_SIZE == offsetof(sm_brain, retina)`). It is grown on demand by
  `sm_retina_ensure()` and freed by `sm_retina_free()`; the arena never holds
  pixels, so a seed that is not looking costs nothing and the file stays
  ~42 MB. A 1600x1200 eye is 15 MB of heap (RSS measured 29 MB with it live).
* `sm_seen` (`b->seen`) is the bounded *impression* the arena keeps
  (`SM_SEEN_MAX` 49152 = 256x192). `sm_retina_remember()` pools the live
  retina into it (mean luminance, max contour per block), so sleep replays a
  scene that still has its edges. Every frame is resampled into the eye's own
  grid by `sample_grid()` (bilinear, exact pass-through when the shapes
  agree). The JSON poll carries the impression, pooled to 16x12 above 192
  cells (`pool_w`/`pool_h`) while still reporting `grid_w`/`grid_h` and the
  true `retina_w`/`retina_h`.
* **The dashboard draws the retina, not the pool.** `GET
  /api/seeds/<id>/retina` serves a grayscale PNG at native size
  (`server/retina.py`, stdlib `zlib`/`struct`, cached by mtime and size). The
  engine writes `retina.bin` only while a browser is watching
  (`Seed._watching_retina()`, 20 s window) or when `retina_dump` is asked
  directly; `retina_png()` asks on demand so a first look is never empty. The
  canvas backing store is set to the retina size and the PNG is blitted 1:1 —
  never `image-rendering: pixelated`, which would throw the detail away.
* `depth` is measured on the *source* grid, so a scene reads equally deep at
  every acuity; `contours` is measured on the eye's own grid, so it rises with
  acuity. Do not move `depth` back onto the resampled grid.
* `detail`/`rate` are still continuous read-outs (`log2` of params vs the 50B
  cortex awakening). Do not add a stage gate or a ceiling to `detail`, `depth`,
  `contours` or `rate`.
* `core/seed_scene.c` rasterises the physical room (luminance + contours from
  the world's own lamps, daylight and geometry) into a grid of any size; the
  camera path feeds it through `cmd="scene"` and the radar gets a 64x48
  preview from the imagined scene the engine reports. Keep it independent of
  acuity: the same room must read the same at 4x3 and at 1600x1200.
* `depth` is `sqrt(var) * 1.9 + 0.28 * edge_mean`, deliberately not clipped
  for ordinary layouts; a 2.6 scale saturated every busy frame at 1.0.
* `sm_vision_practice()` needs `params >= SM_CORTEX_AWAKE_PARAMS` and an awake
  cortex. It imagines at the eye's own acuity, coins one glyph per new form
  (12 forms), and must never call `sm_vision_ingest()` with a face: the companion anchor
  (`b->vision.known`) is not its business. The server tick practises every 5th
  tick only while `cam_active` is false, mirroring the mic gate.
* Screen sharing is the same sense: `source: "screen"` sets `SM_SEEN_SCREEN`,
  counts `screen_frames`, and answers to the camera permission
  (`screen_live`/`screen_active` in `server/sensors.py`). `screen_organ` is a
  builtin with `scope: external`, so it only runs for graduated seeds with the
  external trust scope on, and its layout is fed back through `seed.see()`.
* Face hashes cross the JSON bridge as doubles: keep them to 48 bits (the
  browser's `frameStats` does) or the low bits are rounded away.

## The cortex organ (`core/seed_cortex.c`, format v5)

* The organ has **no fixed shape**. The cluster table is sized at open from the
  granted budget (8192..65536 slots, `cx_cluster_slot` probes by hash and never
  rehashes), and the node table starts at `SM_CX_NODE_SEED` slots and doubles
  into a **new region laid after the current one** (`cx_grow_nodes`). Regions
  never overlap, so a rehash reads the old table while writing the new one; the
  old blocks are `fallocate(PUNCH_HOLE)`d so disk tracks what is held.
* The file is mapped **sparsely to what it needs**, not to the whole grant:
  `cx_initial_bytes` covers the index plus the first node region. A 10 GB grant
  therefore costs 8 MB of index on disk, not 10 GB. An older file that reserved
  the whole grant is trimmed to its live region at open.
* Header fields that must stay in step: `node_off`, `node_span`, `node_cap`
  (slots in the current region) and `node_cap_max` (the grant). `cx_bind`
  derives `cx->node_cap` from the header; anything that remaps must call it.
* Nodes are filed in 32 KB shards (`SM_CX_SHARD`): the hash picks a shard and
  the probe stays inside it, so a write lands next to the words it belongs
  with instead of scattering pages across a sparse map.
* Seven domain seeds specialise in parallel (`CX_DOMAINS`), and sub-cluster
  counts come from the parent slot a child carries, never from a fixed grid.
* **The shape is self-evolving.** `sm_cortex_evolve()` runs after every sleep:
  a trunk that has spread into many neighbourhoods (`CX_SPAWN_SUBTREE` words,
  `CX_SPAWN_BRANCHES` sub-clusters) hands its busiest neighbourhood its own
  top-level anchor, named from the words the seed actually filed there
  (`cx_child_name`) — or from the domain whose vocabulary the wedge actually
  speaks (`CX_DOMAIN_LEX`: dialogue, mathematics, algorithms, systems,
  literature, meta-cognition; it must be ≥8 words and ≥1/6 of the wedge, or the
  busiest word wins); an anchor that never earned a branch or a word is folded
  into its nearest neighbour in hyperbolic space, and an empty anchor whose
  strength has faded is released. The seven innate anchors are never dropped.
  Every reshape is counted in the header (`spawned`, `merged`, `pruned_roots`,
  `reshapes`) and drawn in the dashboard's anchor list.
* The split threshold is a **curve, not a constant** (`cx_split_at`): 256 words
  in an empty organ, ~48 in a million-node one, raised again when the cluster
  index is nearly exhausted. A night that grows or folds anchors is visible in
  `sm_cortex_stats` (`split_at`, `trunk_map[].words/subtree`).
* `CX_VERSION` is 5; a v4 file is migrated in place by `cx4_*` (recreate each
  cluster by label, carry its nodes and beliefs), so an old organ opens word
  for word. Evolve-only header fields were appended after the v5 block, so an
  older cortex reads them as zeros and needs no migration.
* Measure both promises with `--cortexbench N [--cortex-nights K]
  [--cortex-max BYTES]` and `tests/test_scale.py` + `tests/test_evolution.py`.
  The bench feeds topic-shaped passages (a topic vocabulary plus a few markers
  per passage) so wedges can genuinely densify; a 1.2M-passage run indexes
  ~3.4M words at ~77k passages/s inside the 10 GB grant.

## The predictive core (`core/seed_predict.c`, in the cortex map)

* The cortex files words; the predictive core learns what comes next. It lives
  in the **same `cortex.mmap`**, in a region appended after the node regions
  (`sm_cx_header.predict_off/bytes`, laid out in `cx_layout`). `sm_predict_attach()`
  is idempotent and is called from `sm_cortex_open`; `sm_cortex_learn` calls
  `sm_predict_learn` on every filed passage, so every mode (nurture, chat,
  study, stream) trains it.
* **It is a real transformer, not a table of counts.** `SeedNet` is
  pre-RMSNorm blocks with rotary positions, SwiGLU, residual streams and a tied
  output projection. `px_choose_layout` gives **64-d x 2 layers x 4 heads** at
  the small grant, **96-d x 3** as it grows, and stops at **128-d x 3**: a seed
  that speaks well at a million weights does not need a hundred million.
* **Grouped-query attention, group size 2.** `kv_heads = heads / 2`, so
  `kv_dim = heads/kv_heads * head_dim`. Sharing four query heads onto one kv
  head was measured on `tests/test_predict.py`'s corpus and cost 0.4 nats of
  held-out loss at 64-d; the group stays at two. The parameters that frees go
  into the feed-forward width (`px_hid_for` = 10/3 dim, rounded to 64).
* **The parameter count is the tensors, never a declaration.**
  `params = vocab*dim + layers*(2*dim*dim + 2*kv_dim*dim + 3*dim*hid) + (2*layers+1)*dim`
  (`2*dim*dim` because q and o are full width, and the embedding is tied so it
  is counted once). `--predictcheck` prints both sides (`"honest": true`) and
  finite-difference-checks the analytic gradient; if you change the layout,
  change `px_params_for`, `sm_predict_params` and `tests/test_predict.py`'s
  formula together.
* **Word ids are 1-based** (`0` means unknown). `px_word_id(px, text, len, 1)`
  is lookup-only and **must not write**: a half-made slot with a zero count
  would later be taken by another word and the id it handed out would silently
  point at the wrong token.
* **AdamW on cross-entropy**, mini-batches of replay drawn from what the seed
  lived through during sleep. Net2Net expansion copies the old weights into the
  wider matrices so growth never resets what was learned (`px_lbs`/`px_layer_off`
  recompute the layout; copy before you zero).
* A region written by the old bucket model cannot be read by a net, so it is
  **rebuilt in place** (same offset, same size, trained from the cortex memories
  the next sleep replays). `cortex.predict.migrated` says so.
* **The region stores bfloat16 weights** (`PX_FLAG_HALF`): `px->hw` is the
  16-bit copy inside the map, `px->w/m/v` are float32 and live on the heap.
  `px_w_alloc(px, load)` is the only place those buffers are (re)allocated;
  call it with `load=0` before writing and `1` to read the region back.
  `sm_predict_flush()` writes `w` into `hw` — after birth, after growth, on
  detach, and every 8 passages. A float32 region is converted in place by
  `px_halfify` (read `4i`, write `2i`, so the write never overtakes the read);
  `SEEDMIND_PREDICT_HALF_F32=1` keeps the old width. `--predictcheck` reports
  `half`, `disk_bytes`, `f32_bytes` and `loss_reload`; the disk side must stay
  `wcap*2` against `wcap*12` for float32 + Adam.
* `sm_predict_answer(px, question, facts, ...)` conditions the decode on the
  question *and* on what the seed retrieved (`sm_predict_facts` in
  `seed_brain.c`: top-2 trunk labels + focus glosses + the unfolded spine).
* `sm_reply` tries, in order: code (when the request is for code), the
  decoder, the composer, then the folded spine as a last resort, and records
  `sm_last_reply_source()` → `"source":"predict"|"spine"|"compose"|"code"`.
* Measure with `--predictbench FILE [--predict-epochs N]`: it cuts the file
  into ~2 KB blocks, holds out every tenth **block** (whole prose, never
  single lines), trains on shuffled blocks, reports untrained and trained
  whole-text held-out loss, top-1 accuracy, three samples, a continuation
  `probe` from a real held-out passage, and a per-epoch `curve` (loss, top-1,
  params, dim, layers, secs). It grows the net between epochs (d64x2 ->
  d96x3 -> d128x3) and evaluates the whole holdout, not a 2048-byte prefix.
  `make corpus` (`scripts/build_corpus.py`) writes the 2 MB corpus: one
  paragraph per line (no 160-column hard wrap) and code files kept verbatim so
  indentation survives; `paragraphs()` and `code_lines()` + `rstrip()` are the
  rules to keep.
* **Codec: online (grown during training) by default.** This is what live
  seeds do: the lexicon starts as bytes and coins merges as it reads
  (`px_bpe_night`). Measured on the real corpus at lr 1.25e-3, online beat a
  pre-coined frozen codec at every size tried:
  * 100 KB / 8 ep: online 2.536 -> **2.180** nats, top-1 .45; frozen 512
    merges 2.855 -> 2.297, top-1 .44.
  * 200 KB / 8 ep: online 2.641 -> **2.160**, top-1 .44; frozen 2.801 ->
    2.265, top-1 .44.
  * 600 KB / 6 ep: online 2.366 -> **2.011**, top-1 .47, 762,752 params.
  `SM_PX_MERGES=N` (N > 0) pre-coins N merges (`sm_predict_codec_learn`,
  up to 128 blocks strided across the slice) and freezes them
  (`sm_predict_freeze_lexicon`) for A/B runs. `tests/test_predict.py` passes
  (56/56) under the online default.
* **`PX_LR` is a measured default, not a guess.** On 50 KB / 3 epochs held-out
  loss was 3.1185 at 5e-4, 3.0140 at 7.5e-4, 2.9892 at 1e-3, 2.9849 at
  1.25e-3, 2.9894 at 1.5e-3 and 3.1461 at the old 2.5e-3; 1.25e-3 also won
  100 KB (2.7950 vs 2.8984/2.9286/2.9569) and 200 KB (3.0124 vs 3.0250/3.0328/
  3.1662), so the default is 1.25e-3. The bench is deterministic for a given
  slice, so reruns reproduce a row exactly. `SM_PX_LR` overrides it at birth
  (`px_birth`); `SM_PX_WARMUP=N` ramps the rate in linearly over the first N
  updates and then follows the usual decay (off when unset).
  `.github/workflows/predict-bench.yml` takes a JSON array of rates (`lrs`),
  `slice_bytes`, `epochs`, and optional `extra_env` (KEY=VALUE lines, e.g.
  `SM_PX_MERGES=0` or `SM_PX_PRIOR_OUT=runtime/bench/prior.bin`); each bench
  JSON is uploaded as an artifact. Runs go on GitHub runners, not the VM.
* **100 KB overfits after ~9 epochs.** 24-epoch run at lr 1.25e-3: ep1 2.855,
  ep8 2.297, minimum ep9-10 ~2.292, then rising to 2.578 by ep24 with top-1
  stuck at .44-.45. Early stopping around 8-10 epochs on a 100 KB slice is the
  measured choice; more data, not more repeats, is what lowers the floor.
* **Validation-driven training (`scripts/train_seed.py`).** Each epoch scores
  the 34 M3 probes, the 89 blind prompts (`blind.txt`, `independent.txt`,
  `transform_audit.txt`) and 15 outside-knowledge prompts (`outside.txt`).
  `val_loss` is combined M3+blind held-out loss. The trainer saves the best
  weights with `predict_export` and restores them with `predict_import`
  (`sm_predict_checkpoint_save/load`), asks for one Net2Net step with
  `predict_grow` (`sm_predict_grow_next`) when `val_loss` stalls for
  `grow-patience` epochs, and stops early after `patience` stalled epochs.
  `sm_predict_grow_next` still refuses until `tokens >= wactive`, so growth is
  paid for by learning. No model endpoint is used; the blind/outside files must
  stay absent from the corpus and `make_corpus.py` checks every
  `data/probes/*.txt`. The optional tutor reads the same held-out numbers from
  `meta["unseen"][-1]` and its default prompt tells it to monitor them.
* **Reasoning first, then speech (`scripts/reason_tasks.py`,
  `scripts/train_reason.py`, `train_seed.py --prior`).** `reason_tasks.py`
  makes eight families in the form `<examples> ; <query> ? answer: <result>`:
  mirror, shift, ends, sub, chain, sequence, syllogism, and `unknown`
  (underdetermined evidence; answer `i do not know`). Train and held-out draws
  are disjoint. `train_reason.py` starts with no prior, sends full task text
  through `nurture ... surface=1` (plain passage loss; an answer-only loss
  experiment made held-out accuracy worse and was removed), evaluates with
  `predict_raw` (`sm_predict_raw`: raw greedy continuation, no fold/anchor/
  rewrite), records a copy rate, saves the best checkpoint and asks for
  growth on a stall. `--no-bpe` holds one letter per token, which learned
  faster than a moving lexicon. `train_seed.py --prior PATH` starts the
  speaking stage from a saved checkpoint. The optional coach in
  `train_reason.py` uses `SEEDMIND_AI_BASE`/`SEEDMIND_AI_KEY`/
  `SEEDMIND_AI_MODEL`, sends only epoch metrics, validates and clamps its
  JSON plan, and falls back to a local rule; no endpoint is needed. Measured
  locally: 18.75% (6/32) best held-out exact match on the long run (syllogism
  0.75, unknown 0.75, six letter/number families 0.00), growth d64x2 ->
  d96x2 -> d96x3; speech started from the 15.6% checkpoint and reached
  useful 11/34, outside quiet 4/15. Report those limits honestly; this is
  not human reasoning yet.
* **The always-on living loop (`server/living.py`, `scripts/live_loop.py`).**
  One persistent loop per seed (`<seed>/living/living.json` + `living.jsonl`).
  Events arrive through `offer()` (read passages from `train()`, chat exchanges
  from `chat()`); each `tick(call, ...)` picks one of `read`, `recall`,
  `speak`, `rest` from running act values (relative loss drop / free-energy
  drop / believed-utterance value, optimistic prior 0.15, tau 0.08, 12%
  exploration). `read` pops up to four oldest offered events (`READ_BATCH`,
  `MAX_READ_TEXT` 8192 chars, joined with newlines), predicts with
  `predict_raw`, measures loss with `predict_eval`, learns with
  `nurture ... surface=1`, measures the after loss and stores a memory;
  `recall` picks the least-rehearsed, then oldest, then hardest memory from a
  sample (`_pick_memory`, 256-slot store) and rehearses weight 2 on a miss,
  1 on a hit;
  `speak` calls `greet` and invents no words when it is quiet; `rest` calls
  `contemplate` and scores the free-energy drop. Every beat appends a moment,
  saves state, and keeps the RNG so a reload chooses the same next acts.
  A failed prediction or evaluation never becomes a real zero: `living.py`
  stores `surprise`/`after`/`gain` as `null`, `measured: false` and error text
  (`predict_error`, `eval_error`, `train_error`, `speak_error`, `rest_error`),
  skips the act-value update, and the server logs the failed beat.
  `sm_predict_eval_ex`/`sm_cortex_predict_eval_ex` give an explicit ok flag;
  `cmd_predict_eval` returns `ok:false, loss:null` for no cortex, no predictor,
  empty text or unmeasurable loss, and `cmd_predict_raw` names its failure.
  `Seed.start()` fits a new cortex budget to half the free disk, so a fresh
  seed actually opens its cortex before the first beat instead of running one
  beat without a predictor. `Seed.step()` calls `_living_tick(st)` every
  `SEEDMIND_LIVING_EVERY` seconds (default 30; `SEEDMIND_LIVING=0` disables).
  `GET /api/seeds/<id>/living` returns the stream. `sm_predict_raw` greedy
  decode starts at token 2; token 0 is the null slot and token 1 is the learned
  start symbol. Tests: `tests/test_living.py` (66 checks, includes real-engine
  read and failed-evaluation cases). Measured: 30-beat standalone run held-out
  loss 5.5811 -> 2.9000, acts 7/7/5/11, speak quiet on a fresh model; before the
  start symbol, a 28-beat live run over ~17 min grew the model to d128x3 (729
  passages, 661k tokens) with all 6 speak beats quiet, and a 720-beat standalone
  run had 137 speak beats all quiet. After adding the start symbol, a 400-beat
  mixed standalone run had 25 speak beats, 1 spoken and speak value 0.004; a
  135-beat live run (~23 min, 5 s cadence, 2 GB cap) had 50 speak beats, 27
  spoken, speak value 0.2038, model d128x3 (851 passages, 754k tokens, loss
  2.383, recent 2.038). Five early beats failed only `predict_raw` with empty
  prediction. Replies are still mostly rough fragments; do not claim this loop
  is conscious, fluent or has a self-model yet. After the controlled-loop
  changes, a 300-beat run (~16 min, frozen 512 merges, 2 GB grant, spread
  holdout) took held-out loss 6.6755 -> 2.4603 nats/token (6.8731 -> 2.5373
  bits/char), model d64x2 -> d160x4, with clean short greetings by ~60-80 beats
  and rough/non-word longer lines. A 120-beat check with batched reads and the
  replay word/pair support check reached 2.8393 nats/token (2.9321 bits/char),
  model d160x5, and kept every spoken sample to read phrases. Growth no longer
  waits for a loss plateau: `sm_predict_grow_next` needs a quarter of a live
  weight in trained tokens. `live_loop.py --report-every N --replies K --log`
  records held-out loss (nats/token and bits/char), shape, tokens, acts,
  web stats and sampled replies; `--pre-codec N` coins and freezes a
  word-piece alphabet. `live_loop.py` offers only `--web-after` local chunks
  first (default 2), then prefers real web reading (`WebFeed` around
  `server/stream.py`) while the rest of the local feed stays as a fallback when
  the web yields nothing: `poll_web(1)` fetches real pages from the expanded
  open-host crawler (Wikipedia, Wikibooks, Wikiversity, Wikivoyage, arXiv and
  more; `SEEDMIND_WEB_EXTRA_HOSTS` adds hosts), the persistent seen-set stops
  repeats, and `Stream.take` mixes domains. Each fetched passage is digested
  with `server/digest.py` (`digest_lessons`: `self_questions`, dialogue pairs,
  `digest_line`) into question/answer and dialogue practice, with `--web-raw`
  (default 0.25) also offering raw text; page titles are added as future
  topics. No synthetic passage is generated: the removed `evolving_corpus.py`
  shuffled the same sentences and is gone. `--offline` wraps the local feed
  instead. In `living.py`, `split_cue` splits question/answer lines at `? `,
  digested kinds train as `domain="dialogue"` with weight 2, and raw reading
  uses weight 1. Inbox items carry `origin` (`digest`, `web_raw`, `local`),
  reads only batch items with the same origin, and `LivingLoop` counts the
  engine's `cortex.predict.tokens` delta after each nurture into
  `token_account` (`digest`, `web_raw`, `local`, `other`); this is saved,
  exposed in `status()` and reports (`tok_digest`, `tok_web_raw`, `tok_local`,
  `tok_other`), and matches the engine total.   Digested tokens include the
  weight-2 practice count. `READ_BATCH=16` lets short same-origin digested
  lines pack one read; local chunks are still bounded by `MAX_READ_TEXT=8192`.
  `live_loop.py --qa-eval N` (default 8) freezes a fixed set of real digested
  web question/answer lines in `<work>/web-qa-eval.jsonl` (spread across
  digested memories) and each report asks them through `predict_say(answer=1)`.
  The `web_qa` record has answered count, mean key-word overlap with the real
  answer (`word_f1`) and mean `predict_eval` loss on question plus answer
  (`answer_loss`). This checks question answering, not only greetings; it is a
  fixed comprehension check on digested lessons, not a held-out reasoning
  benchmark.

  A 20-beat fixture check matched exactly: 3,994 digest + 1,555 raw web + 8,244
  local = 13,793 engine tokens. A 20-beat real-network check with `--simple-web`
  and runtime/living-web/curve.jsonl fetched 6 pages, read 30 digested lessons
  plus 2 raw passages, added 1 topic, had 0 fetch errors, and reached held-out
  6.6696 -> 3.2863 nats/token (6.8263 -> 3.3617 bits/char). A longer same-seed
  check (306 ticks, runtime/living-web-talk/curve*.jsonl, greeting openings
  included) trained 181,798 tokens: 60.8% digested lessons, 19.2% raw web,
  20.1% old local corpus (fresh web 79.9%). It grew d64x2 -> d96x2 -> d96x3 ->
  d128x3 and fell 6.6672 -> 3.1679 held-out with growth dips at tick 140 and
  after growth 3. Unprompted speech appeared twice (`Hi.` at tick 139,
  `Good\n.` at tick 257); sampled replies were otherwise quiet, so this is
  early rough speech, not fluency. A 120-beat continuation
  (`runtime/living-web-talk/curve-qa.jsonl`, `--web-after 0 --qa-eval 8`)
  restored the speaking model from `anchor.ckpt` at 176,793 tokens (a probe
  had reset the working mmap; 5,005 tokens from 6 post-checkpoint ticks were
  lost and subtracted from the token account). It trained 112,763 new tokens
  (84,491 digest, 28,272 raw web, 0 local), grew d128x3 -> d128x4 at beat 20
  -> d160x4 at beat 80, and moved held-out loss 3.2772 -> 3.0788 at beat 100
  -> 3.1079 at beat 120 (anchor best 3.0788, no restores). The fixed 8-question
  web check answered 8/8 every report; `answer_loss` improved 2.8891 -> 2.5536
  at beat 80 then rose to 2.6145 at beat 120, while `word_f1` stayed low
  (0.087-0.133). Forced answers were still garbled, all 19 speak acts and
  sampled greetings were quiet. Total model tokens: 289,556 (190,898 digest,
  62,159 raw web, 36,499 local; fresh web 87.4%). This is a small dip after
  growth 5, not fluent reasoning or speech. A 180-beat growth-6 continuation
  (`runtime/living-web-talk/curve-grow6.jsonl`, 1190.7 s) offered 387 digested
  lessons and 17 raw passages from 23 pages (0 errors) and trained 168,792 new
  fresh-web tokens (124,999 digest, 43,793 raw web, 0 local). It grew d160x4 ->
  d160x5 (growth 6, 1,932,000 params, 458,348 tokens), held-out 3.1080 ->
  2.9889 best at beat 140 -> 3.0183 at beat 180 (0 restores), and the fixed
  8-question `answer_loss` 2.6145 -> 2.3649 best at beat 120 -> 2.4970 at beat
  180 (`word_f1` 0.080-0.135). The post-growth-5 dip recovered and growth 6 did
  not cause a deep drop, though answer loss rose again after its best. All 33
  speak acts and 30 sampled replies were quiet; forced answers stayed garbled
  and late samples used real lesson words without answering. Total model
  tokens: 315,897 digest (68.9%), 105,952 raw web (23.1%), 36,499 local (8.0%);
  fresh web 92.0%. This is still not fluent reasoning or speech. Checkpoint and prior readers no longer reject shapes above width
  1024 or depth 16 (`px_shape_sane` only stops integer overflow); region bytes
  are the limit. Speech grounding checks words, adjacent pairs and (for 4+ word
  lines) at least one adjacent triple in replay (`sm_predict_grounding`). Rough
  early replies are expected at small size/low tokens; do not present that as
  a defect or claim factual truth from self-scoring. Chat exchanges and
  corrections are learned back into the same weights, the real listener path.
  Growth is directed, not unchecked: `sm_predict_grow_next` refuses while
  recent loss (`loss_hold`) is more than 25% + 0.10 above the shape's running
  mean. `live_loop.py` keeps `Anchor` (`work/anchor.ckpt` + `anchor.json`): at
  each report it exports when held-out loss improves over the best and imports
  that anchor when loss is more than `--anchor-slack` (default 0.20) worse
  than the best plus 0.05; restored reports re-evaluate loss. `--no-anchor`
  disables it. That web run saved the anchor at beats 0/10/20; the restore
  branch is covered by a fake-engine check because the run only improved.
* **The unprompted voice starts from a learned symbol.** `PX_START` (token 1,
  byte SOH, never present in readable text) is trained only on greeting
  openings: `px_learn_text` scans lines, labels a line that starts with a
  greeting word (training label, not a reply), and trains `[PX_START] + line`.
  This sets `PX_FLAG_START`. `sm_predict_start`/`sm_cortex_predict_start`
  decode from that symbol, with token 0 and 1 masked from generation. The
  unprompted `sm_greet` path tries several cool draws from the symbol and keeps
  only a clean greeting; it never passes an empty prompt or `.`/`?` fallback.
  The flag is saved in the birth prior/checkpoint (`PX_PRIOR_VERSION` 2). Do
  not turn the label into a canned reply: the words still come from the
  decoder's weights after whatever greeting opens the seed actually read.
* **The speaking model answers before the fold.** `sm_probe_say` and
  `sm_reply` try `sm_predictive_reply` first and use `sm_fold_answer` only
  when the model produced nothing. Putting the fold first reintroduces the
  keyword-paste path: a word lookup beats the model's own answer.
  `sm_probe_say` keeps `sm_in_conversation = 0`: a probe is read-only and must
  not fire the first-conversation prior feed, which trains the model and took
  minutes per probe once the model was asked before the fold.
* **BPE grows from real reading.** `px_learn_text` folds text to lowercase,
  merges only inside a word (`px_chunk_len`; `PX_BOUNDARY` marks the edge), and
  calls `px_bpe_night` every 24 passages. The night encodes the replay ring
  with the merges it already owns before counting pairs, so it coins new
  symbols instead of re-finding old ones. `PX_LEXICON_MAX` is 8192; that is the
  current lexicon ceiling, separate from the parameter-count growth that is
  bounded only by the cortex region.
* **The birth prior ("the birth image").** `sm_predict_prior_save(px, path)`
  writes the model's shape, BPE merges, float32 weights, start-symbol flag and
  experience counters to a standalone file (magic `SPR1`, version 2); the bench does this when
  `SM_PX_PRIOR_OUT` is set, and the workflow uploads `runtime/bench/*.bin`.
  `sm_predict_attach` loads the file named by `SEEDMIND_PREDICT_PRIOR` only
  when the region holds no model yet (fresh or migrated), falling back to
  random birth on a missing/damaged/incompatible file, and never consults the
  prior again once a model exists. The server passes
  `SEEDMIND_PREDICT_PRIOR` to every core process, defaulting to
  `runtime/priors/birth.prior` when present, so placing a prior there makes
  every newly created seed born from it. `px_w_alloc` must reallocate when
  `px->w/m/v` are NULL, not only when `w_cap` changes: `px_layout` clears
  those pointers on every re-layout (that was the prior-load NULL crash).
  Verified locally: a newborn with a 24 KB prior starts at the prior's
  trained loss (3.3098) instead of random (6.6566) and falls further with
  training; `tests/test_predict.py` section 8 covers save, prior birth,
  continued learning, and both fallbacks.
* **The first conversation teaches the priors.** `sm_predict_prior` feeds
  `PX_PRIORS` (dialogue and small functions) once, on the first real chat
  turn (`sm_in_conversation`, set only for `domain == "dialogue"`), never while
  reading or on a seed that has already read more than 120 passages. They are
  training text, not reply templates.
* **The decoder speaks first**, and its reply is judged by its own loss
  (`sm_predict_eval` over `said + reply`), not by the corpus mean. A greeting is
  answered from the greeting; a question the seed cannot answer falls through
  to the composer. The adult appends one courtesy question so a turn closes
  with `?`; it is never allowed to make a third sentence.

## The self inside the seed (`entity/`, `server/app.py` `_entity_*`)

* `entity/` is the persistent chooser wired into the live seed. It replaces
  Vita's role (Vita stays as a standalone simulated-body experiment, not what
  speaks). One `Entity` per seed, stored at `runtime/seeds/<id>/entity/`
  (`entity.json` atomic snapshot with RNG + `life.jsonl`).
* Needs (`energy, stimulation, safety, bond`) drift by real elapsed minutes and
  move on real events: `note_user` (chat arrival, restores bond),
  `note_assistant`, `note_study`, `consolidate`. Affordances:
  `rest, study, consolidate, reach_out, stay_silent`. The chooser is a linear
  softmax policy over directly available options (9 features × 5 actions);
  reward = drop in mean deficit, updated by policy gradient with per-action
  baseline; external outcomes (`credit(action, reward)`) update the same weights
  along the stored `features`. Don't add an "if lonely then reach" rule: the
  learned weights are the point. Retune constants only with `tests/test_entity.py`
  re-measured (currently 39 checks).
* **Never gate a direct chat reply.** `chat()` always replies; `stay_silent` and
  `reach_out` only exist for idle ticks in `_entity_tick`. The lesion switch
  (`apply_lesion`, modes `none/jumble/wrong_word/codec_gap/mute`) applies only
  to output. `_learn_exchange`, `_remember_talk` and the decision actual must
  use the **intact** reply, never the lesioned output.
* Decision order in chat: `note_user` → `begin_reply` (intent logged before
  speech) → `apply_lesion` to the intact text → `_learn_exchange(intact)` →
  `sync_from` → `note_assistant(delivered=…)`. For idle choices `Entity.step`
  logs the decision before the bridge executes it; `_entity_tick` does only
  real effects: `steer_from_questions` + private `note_study` for study,
  `consolidate` + `_begin_sleep` for consolidation, `_entity_reach_out` (speaks
  via core `greet`, applies lesion, writes outbox, emits SSE `kind:"entity"`)
  for reach_out. Direct messages are never passed through it.
* Two books: `recall(..., room="shared")` is the only room chat may read;
  consolidation digests shared turns only and never copies private notes. The
  substrate still trains on all reading — weight-level separation is not done,
  don't claim it is. See `ENTITY.md`.
* API: `GET /api/seeds/<id>/entity`, `POST /api/seeds/<id>/entity`
  `{op: lesion|reach|enable|tick|status}`. Real-time reach-out arrives over SSE
  `kind:"entity"`; web chat shows a "spoke first" tag / lesion tag. Reload
  restores last outbox lines. Time constants: `SEEDMIND_ENTITY_REACH_S`
  (default 600), `SEEDMIND_ENTITY_REACH_COOLDOWN` (1800).
* Tests: `tests/test_entity.py` (unit, no binary) and `tests/entity_live.py`
  (server + core, ~15 s), both in `make test`. Live test uses
  `SEEDMIND_AUTOGROW=0` and throwaway runtime. `entity_live.py` checks clean
  shutdown via terminate().

## Vita: the separate agency core (`vita/`)

* SeedNet predicts; Vita wants, chooses and persists. It is Python, non-
  transformer, and currently standalone (its `Body` is a four-need
  simulation), so do not describe it as controlling the live seed yet.
* A **vitron** has leaky `x`, heterogeneous `threshold`/`leak`, `adapt`,
  `spike` in `0..1`, `trace` and `elig_in`/`elig_rec`. `VitalMesh.step()`
  updates the population and eligibility; `apply_modulator(rpe, lr)` changes
  `w_in`/`w_rec` through three-factor Hebbian plasticity. Keep thresholds as
  they are: lowering them raised baseline spike rates and destabilised
  learning in the 2,000-tick test.
* `VitaAgent.tick()` is the whole loop: sense → mesh → choose (softmax over
  direct need→action and mesh→action weights) → predict → act → reward =
  `3 * (deficit_before - deficit_after)` → RPE → critic/actor/mesh updates →
  predictor update → goal/diary. `consolidate` replays 3 remembered
  transitions. `goal` is `restore <dominant need>`; it lasts at least 15
  ticks and is abandoned after 80.
* Measured by `tests/test_vita.py` (added to `make test`): 24 vitrons, 1,017
  learnable scalars, mean need **0.754 → 0.871** first/last 300 ticks over
  2,000 (random policy **0.736**) and surprise **0.146 → 0.026**. Snapshot
  includes RNG state, so a resumed life matches the original stream exactly.
  Don't change the body constants (`NEED_DECAY`, `ACTION_EFFECTS`) without
  re-measuring those numbers.
* Next integration point is a `SeedBody` adapter mapping Vita's affordances to
  real server/engine actions; until it exists, the simulated body must stay
  labelled simulated. See `VITA.md`.

## Folded weights and SeedByte (`core/seed_fold.c`, `core/seed_vm.c`)

* The other half of the cortex weights is **folded**: `sm_fold_unit` carries its
  own meaning (concept, role, circuit, up to four `rel/tgt/lw` links, evidence,
  role votes, stiffness, gain, a 256-bit signature). Reading a weight is a
  lookup, not an inference, so the seed can say what it knows.
* The table lives in the cortex map too (`sm_cx_header.fold_off/fold_len`,
  `FOLD_LAYOUT` 3, `FOLD_MAX_UNITS` 65536). Bump the layout constant when
  `sm_fold_unit` changes; `sm_fold_attach` re-formats a mismatched region.
  `sm_fold_attach` returns one handle per region (a small pool keyed by base
  pointer) — do not make it a single static again, two cortices can be open.
* **Roles are induced from structure** (`is-a` -> instance/kind, `causes` ->
  cause, `requires` -> action/condition), never from a part-of-speech table.
* **The signature is the analogy test**: sign-random-projection over role and
  every `(relation, role-of-target, target)` view of the links; `popcount(a^b)`
  is similarity. One view per link is too coarse — sets of 2-3 features collide
  and every pair scores 1.0. Keep four views per link.
* **The spine is the thought before the words**: `sm_fold_spine` prefers the
  `is-a` link (a definition reads better than a list of effects), adds the
  `requires` link as a precondition, and `sm_fold_unfold` renders the clauses.
  Co-occurrence `causes` links from the rule table are *not* spoken as facts.
* `sm_fold_read` (called from `sm_perceive`) is what gives the table structure:
  it walks each accepted passage for the cue between two content words (`is`,
  `requires`, `causes`, `becomes`, `because`) and records the relation it names.
  The rule table alone only ever produces `causes`.
* `sm_fold_touch` joins a co-activation circuit (`head/next` chain, cycle
  guarded), and sleep hardens what recurs (`sm_fold_harden`, EWC-style
  stiffness) and sets down what never helped (`sm_fold_prune`).
* **Glue words never become concepts** (`sm_fold_glue`, `sm_fold_category`):
  a link that lands on `both`, `without`, `kind` or `sort` records the shape of
  a sentence, not a fact, so `sm_fold_read`, `sm_rules_fold` and the code path
  all refuse it.
* **A correction decays a claim.** `sm_is_correction`/`sm_apply_correction`
  route `no, ...`, `that is wrong`, `actually ...` to `sm_fold_correct`, which
  drops the named links and halves the rule strengths that carried them. Do not
  send a correction down `sm_fold_read`; it would teach the wrong claim twice.
* **The surprise gate** (`fold_circuit_head`, `FOLD_GATE_SIM` 0.75): a new pair
  whose unit is a near duplicate of one already in the table joins that
  circuit, and `h->gated` counts the refusal. Paraphrases grow units, not
  circuits.
* **The spine answers once.** `sm_spine_best` only accepts a thought whose
  `subject` is the concept asked about, and `sm_reply` holds a spine sentence
  that repeats (`sm_reply_holds`, `sm_said_recently`). A seed with one fact
  must not become a one-sentence machine.
* **`FOLD_VERSION` is 2** (`gated`, `baked` appended; units moved from byte 64
  to 128). `fold_migrate_v1` shifts a v1 table up one slot instead of
  reformatting it; `--foldmigrate` (`sm_fold_migrate_selftest`) proves it. Bump
  `FOLD_VERSION` again if `sm_fold_unit` or the header changes.
* **Code requests are answered with code** (`sm_code_request`/`sm_code_reply`,
  reply source 3 = `code`): the request's own verbs and code nouns are skipped
  when choosing the subject, `sm_fold_ident` makes a Python-safe name, and the
  stub is grounded in the strongest folded link so it runs in the sandbox.
* `core/seed_vm.c` is a 64-bit-word VM (computed goto) over those units: 27
  opcodes (`fold`, `introspect`, `rolepopcnt`, `attend`, `causal`, `spine`,
  `emit`, arithmetic, branches). `sm_vm_asm` assembles the organs the seed
  writes; `--vmbench` and `--foldcheck` measure it (~500 Mops/s).
* CLI: `--foldcheck`, `--introspect "text"`, `--foldmigrate`, `--vmbench N`.
  `tests/test_fold.py` is the regression suite (analogy, hardening, VM, role
  induction, spine, GQA/tied reporting).

## Disk floor, prefetch pool and the build

* **Growth stops before the disk does.** `Seed.disk_low()` compares free space
  on `SEEDS_DIR` with `meta.min_free_disk_mb` (default 500, `auto_pause_disk`
  on). `auto_step` returns early and emits a `disk` event on the edge. The
  state snapshot reports the *live condition*, not the last tick's flag, so
  the UI badge is truthful even when no tick has run.
* **The crawler prefetches politely.** `PREFETCH_WORKERS` (2-4,
  `SEEDMIND_PREFETCH_WORKERS`), one request in flight per host spaced by
  `PER_DOMAIN_SECONDS` (`SEEDMIND_DOMAIN_PACE`), 429 requeues, and `SeenRing`
  (`seen_urls.bin`, mmap of blake2b-64 hashes) answers "already read?" without
  the sqlite lock. A URL in either store is never fetched twice.
* **`make` probes `-march=native`** (`SIMD_NATIVE=auto`); `SIMD_NATIVE=0`
  disables. Never hard-code it: Termux clang and cross builds must still work.

## Pausing when there is nothing to do

* `Seed.offline_idle()` is the seed's own rest: no network (`online_now()`,
  cached for 15 s, forceable with `SEEDMIND_OFFLINE=1`/`SEEDMIND_ONLINE=1`), no
  consolidation owed (`sleep_pending`/`digesting`/`sleep_until` clear), an empty
  stream queue and no unread local material (`stream.drain_paths`, probed at
  most every 6 s while paused). `auto_step()` then skips the tick instead of
  burning RAM and CPU; the pause flips back the moment the network returns or
  new material is queued. It is a rest, not a gate: nothing is refused and no
  learning is lost, and the UI shows `🌙 Paused — offline and idle`.
* `auto_pause_offline` is per seed (default on) and settable from the dashboard
  or `POST /api/seeds/<id>/config`; `GET/POST .../offline` reports `idle`,
  `online`, `queue` and the digest debt.

## The body grows itself while it sleeps

* `server/organogenesis.py` decides whether an organ is due: one every
  `NIGHTS_PER_ORGAN` completed nights (`meta["organogenesis_nights"]`, bumped
  only when a night finishes), capped at `MAX_ORGANS`. `Seed.grow_organ()`
  synthesises the code, judges it with the Heart and keeps it only if it passes
  its own sandboxed tests; `POST .../grow_organ` forces one attempt, which
  returns `{"ok": false, "waiting": true}` until the next night when the last
  attempt already happened.

## No external gate on what the seed may learn

* `pathway.filter_doc` refuses only what is not language (`sanitize`). There is
  no readiness gate, no held shelf and no risk block: risky material carries a
  value *hint* that the seed weighs against its own free energy, and the
  decision to take it in is the seed's.
* A reply that is nothing but Mentalese symbols is never answered with a canned
  "Hmm."; a one-word greeting carries the night's thought behind it.
* The world does not simulate toy physics: a thing keeps its temperature,
  moisture and wear until the seed's own hand changes it.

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

## The stream is the mind's only input

* There are no stage gates. The cortex (`cortex.mmap`) attaches on the first
  open, organs forge whenever the Heart accepts the purpose, and the invention
  loop runs from birth (`invention.level()` always returns studio).
* `server/stream.py` is the single ingestion pipeline: shipped corpora
  (`data/corpus`, `data/code`), owner packs, followed topics and URLs, and
  pasted text. Everything reaches the engine as passages in order; the Heart
  judges each one and the refusal is logged as a choice, not filtered upstream.
* One control surface: `POST /api/seeds/<id>/stream` with
  `{"do": "topic"|"url"|"drop_topic"|"path"|"drop_path"|"online"|"paste",
  "value": ...}`. `/state.stream` (`seed.stream_view()`) carries `docs_in`,
  `queue_total`, `mix`, `online`, `declined_total`, `topics`, `urls`.
* The dashboard has no scaffolding bar, no world/region explorer and no parent
  panel. The sources card (`#web-card`) writes to the stream; the "Its eye"
  card (`#sim-card`) draws `/api/seeds/<id>/retina` at the retina's native size.

## The dashboard

* `scripts/seedmind.ps1` is the Windows shortcut: pull `main`, rebuild, start
  or restart the server on port 8430 when needed, wait for `/api/health` and
  open the browser. `-Restart`, `-NoBrowser` and `-Port` are available; the
  server log is `runtime/seedmind-server.log`.
* `web/style.css` is one system: matte surfaces (#0b0d10 canvas, #12151b panels,
  #181c24 controls), 1px #232833 hairlines, 3px on controls, 4px on cards, 2px
  on meters. No blur, no gradients as decoration, no pill shapes.
* Telemetry (params, free energy, Mentalese glyphs) is `--font-mono` with
  `font-variant-numeric: tabular-nums` so numbers do not shift between ticks.
* Below 768px the sidebar is a slide-down drawer (`#controls-btn`), the four
  views live in a fixed bottom bar (`#tabs`), and the chat composer is the last
  flex item of `.chat-wrap`. Every element id in `web/index.html` is a hook for
  `web/app.js`; add markup, never rename.
* The **Training Log** view (`#view-train`) reads `GET /api/training-log?i=N`,
  which lists discovered report logs and returns the last 160 rows of one.
  Cards show held-out loss, web-question answer loss/word F1, speech samples,
  model shape/growth and tokens by source; the chart, table and sample lists
  use those same rows. Do not invent a value or a placeholder in this view.
* Anything that can hold a long string needs `min-width: 0` (or
  `overflow-wrap: anywhere`) so a 360px phone never scrolls sideways.

## Shipping

* The maintainer wants work pushed straight to `main`: commit on the working
  branch, then `git push origin HEAD:main` (a fast-forward, never a force).
  No pull request is needed for this repository.

## Style

* C11, 4-space indent, 100-col soft limit, no external libraries.
* Python 3.9+ standard library only; no pip installs.
* Comments explain non-obvious invariants, not the diff.

## Two-region cortex, digest gate, saturation growth

* `sm_cortex` now binds two SeedNet regions: `predict` (base/speaking) and
  `study` (raw reading, `sm_predict_study_bytes`: half the base region, 8-24 MB).
  `sm_cortex_learn_as` routes `domain=="dialogue"` to base and everything else
  to study; `sm_cortex_digest_learn` (cmd `digest`) files a concept line under
  the "concepts" trunk and trains base only. There is no say/eval/recall wrapper
  for study, so chat cannot reach it. `sm_cortex_stats` reports both.
* `server/digest.py` (`DigestGate`) is a rule-based compressor, not a model:
  `Seed.train` queues received docs after ingest, `_digest_tick` sends a
  bounded slice of extracted concept lines to cmd `digest`. Progress = bytes
  processed (digested + dropped) / received; dropped covers queue overflow
  and restart loss. Snapshot field is `gate`; UI is `#gate-progress` in the
  Reading stream card (distinct from the sleep-debt `digest` phase).
* Growth: `px_bucket_full()` gates `sm_predict_autogrow` on recent loss
  catching up with the shape's mean (or <=1.5), after 300 steps; `PX_GROW_TOKENS`
  is 24000 and the check cadence is `passages & 63`. Growth resets loss/steps.
* Bench honesty: online BPE adds merges mid-run, so a held-out loss evaluated
  right after a codec expansion spikes (tokenization changed); with
  `SM_PX_NO_BPE=1` the 2-epoch held-out loss is monotonic (2.22 -> 2.10 -> 1.96).
* Measured 2026-12: 34 KB corpus, 2 epochs, `SIMD_NATIVE=0`, 2 cores:
  OpenMP/RoPE reorder cut 57.5 s -> 48.3 s (loss 2.770 -> 2.774, top1 0.29).
* Run `tests/test_gate.py` for extraction, gate accounting, engine routing and
  dashboard checks. Never run `test_cortex.py` without cleaning `runtime/`
  afterwards: its mmap files filled the workspace storage limit once.
* Speaking-region first lesson (2026-12): `px_feed_priors` puts PX_CODE,
  then PX_LITERACY, then PX_TALK LAST (order matters: conversation learned
  first and literacy/code last gets overwritten into code salad). The codec
  is coined from all three arrays (room n/16+64, 4x64 rounds), then locked
  with flag 4u before training. Reps default 64 (talk) / 6..12 (literacy) /
  6..14 (code); `SM_PX_PRIOR_REPS` overrides.
* Speaking-region diet: `sm_predict_rehearse` trains one PX_TALK line after
  every concept/dialogue line learned by the base region, so digested
  concepts cannot bury small talk. measured bench: on_topic 14 -> 16
  of 20 with rehearsal, base stays d64x2.
* Paid growth: `sm_predict_autogrow` now also needs tokens >=
  PX_GROW_TOKENS_PER_PARAM (2) * wactive; without this the bench grew to
  d96x3/409k on 89k tokens and forgot how to talk. Shapes ladder extended to
  d1024x12 (region size decides what fits).
* Region sizes: `sm_predict_bytes` = max_bytes/8 (floor 12 MB, no ceiling,
  `SEEDMIND_PREDICT_BYTES` override); `sm_predict_study_bytes` = half of that
  (floor 8 MB, no ceiling, `SEEDMIND_STUDY_BYTES` override). SM_PX_MAX_BYTES
  is gone.
* Decoder stop: `px_generate_once` stops when the picked piece contains
  `.?!` anywhere (full stop can be merged into the word), not just at [0].
* Compose fallback for GREET/FEELING is a last resort only (neural reply is
  tried first); "how are you" must map to FEELING before YESNO in
  `sm_detect_intent` or it gets the old yes/no composer ("You are energy?").
  (Not yet done as of this note.)
* Conversation bench: `python3 tests/bench_chat.py --json out.json`
  (default reps 64, ~49 s on 2 cores). Never run `test_cortex.py` without
  moving RUNTIME out of the project tree first.
* Chat purity: the companion shows only what the speaking region generated
  (`source` in `predict`/`code`). Everything else (compose frame, folded spine
  fact, greeting fallback) is blanked, flagged `quiet=True`,
  `withheld_source=<orig>`, `source="quiet"`, and never taught back or
  remembered. `cmd_greet` now emits `source`; `Seed.greet` and
  `_entity_reach_out` use the same filter and no longer append dream text or a
  canned "still here" line.
* Babble is shown as babble, never learned: `speech_like(reply, question,
  vocab)` requires >=75% of reply words to be in the words the seed has read
  (`Seed._vocab`, corpus + trained docs) or the question. `Seed.chat` sets
  `babble=true` (UI tag "babble · not learned back"); `_learn_exchange` skips
  the teach-back and counts `meta["babble_skipped"]`.
* Staged diet ("talk first"): dialogue docs are detected by
  `digest.extract_dialogue` (labeled Q:/A: pairs, or transcripts where >=80%
  of lines are short `prompt. answer` lines) and fed pair-by-pair to the
  speaking region (`domain="dialogue"`, weight 2, max 64 pairs/doc) instead of
  going through ingest/concepts. Prose still goes to study + gate. The gate
  holds concept digestion until `Seed.talk_ready()` (talk_pairs >= 24 or
  predict tokens >= 80k or persisted flag); state exposes
  `diet: {stage, talk_ready, talk_pairs, talk_pairs_ready}`.
* First-lesson calls use `PRIOR_TIMEOUT` (max(CORE_TIMEOUT,180s)) via
  `Core.call(timeout=...)`; preview runtime was wiped and rebuilt with the new
  binary (fresh seed tested: talk stage crossed at 346 pairs, gate reached
  100%, state survived restart).
* Unseen scoreboard (Stage 1 of the learning-speed work): `data/probes/unseen.txt`
  holds 34 short prompts about things outside every corpus; `data/probes` is
  never a stream path. Engine commands `probe` (speaks through the same
  `sm_predictive_reply` path as chat via `sm_probe_say`, learns nothing) and
  `predict_eval` (read-only loss/top-1). `server/probes.py` scores replies
  mechanically: useful = sentence + on_topic + not babble + no stutter;
  also answered, clean, babble, held_out_loss, top1_acc. `Seed.evaluate_unseen`
  stores the last 32 summaries in `meta["unseen"]`, auto-runs from `step()` via
  `_unseen_tick()` every `PROBE_EVERY` (env `SEEDMIND_PROBE_EVERY`, default
  1800 s) once `talk_ready()`, and is callable from the stream endpoint
  (`{"do":"probe"}`) and the dashboard "Unseen scoreboard" box with a "Probe
  now" button. The automatic run uses its own read-only sidecar core on a
  worker thread (`_unseen_worker`, one thread) so the 138 decodes never hold
  the seed lock or stop the dashboard; the manual endpoint stays synchronous.
  `bench_chat.py` reports
  the UNSEEN line (probes run before the taught prompts). Headline is "useful",
  not "clean": a tiny model can emit one memorised clean sentence for every
  question and score high on clean alone.
* Stage 2a simple-English beginner feed: `Crawler.simple` (proxied as
  `Stream.simple`) makes `_search_url` query simple.wikipedia.org only.
  `Seed.beginner_feed()` = predict tokens < `SIMPLE_FEED_TOKENS` (1,000,000),
  set in `train_auto` before crawling; state `diet.simple_feed`.
* Stage 2b self-questioning: `digest.self_questions(text, limit=4)` turns
  definition-shaped declarative sentences into "What is X? <the sentence>"
  pairs (answer is never invented; gerunds, generic determiners, labels,
  questions skipped). `Seed.train` feeds them to the speaking region
  (`domain="dialogue"`, weight `SELF_QA_WEIGHT`=1, max `SELF_QA_PER_DOC`=4 per
  doc), counting `meta["self_qa"]` and `talk_pairs`. They are lessons, never
  replies. `speech_like` and the babble ratio now live in `server/probes.py`
  (app.py aliases them).
* Measured after this change (bench reps=8, fresh seed): UNSEEN useful 0/34,
  clean 22/34, on_topic 1/34, babble 0/34, held_out_loss 2.60, top1 0.47 —
  18/34 answered with the same memorised sentence, which is exactly the mode
  collapse the scoreboard is for. Live fresh seed at ~25 s: unseen 0/34 useful,
  answered 3, held_out_loss 4.42; self_qa 64 -> 251, simple.wikipedia.org
  fetches confirmed in seen_urls.db.
* Chocolate-drip belief layer (`server/drip.py`, `DripLayer`, persisted in
  `meta["drip"]`): lessons, clean spoken replies (w=0.5) and user corrections
  (w=1.8, `CORRECTION_RE` against `meta["last_exchange"]`) drip onto it. First
  drip is soft (0.22), confirmations coat/harden (0.80+), a contrary answer
  softens (x0.45 -> reopened) and a strong enough challenger reflows the entry
  (old answer kept in `superseded`; can reflow back). `same_claim` requires
  normalised equality or content-word Jaccard >= 0.8 so arithmetic answers never
  collide. It never speaks: `PURE_REPLY_SOURCES` is still ("predict","code").
  Dashboard shows it in the `#drip-box` ("Never speaks").
* Mentalese is NOT a translation layer for speech: speaking weights learn raw
  text. Dialogue lessons now pass `surface=1` (`nurture` -> `cmd_surface` ->
  `sm_cortex_learn_as(..., ids=NULL)`), skipping mentalese/lexicon growth; ordinary
  perceive is unchanged.
* `params` is the developmental counter pacing stages, not neural weights. State
  now reports `weights`, `weights_speaking`, `weights_study` from the cortex;
  dashboard top bar shows "N dev · M speak" and the meter is labelled "development".
* `px_block_repeats` in `px_generate_once` blocks tokens that would recreate a
  bigram already in the reply (within-reply loop guard only).
* Paid growth: `PX_GROW_TOKENS_PER_PARAM` 2 -> 8 (tokens >= 8*wactive).
* `PX_NUMBERS` (counting + small sums as dialogue pairs, fed at lit_reps) and 6
  arithmetic PX_TALK lines (one plus one ... ten minus three) in the first lesson.
  Fresh seed reps=64: "ten minus three" -> "ten minus three is seven." correct;
  "two plus two" still echoes "one plus one is two."; loss(good)-loss(bad) =
  -0.197, -0.570, -1.951 on three sums. Not compositional yet.
* `tests/test_drip.py` 36 checks (drip unit, purity/pair, UI, engine surface +
  numbers), `SM_PX_PRIOR_REPS=4 tests/test_gate.py` 65/65. Bench reps=8: UNSEEN
  useful 1/34 clean 24/34 answered 27/34 held 2.5064 top1 0.4468; taught 17/20
  sentence, 13/20 on_topic, no_stutter 20/20. Live Sprout 890k tok: useful 3/34,
  held 3.51 — train loss ~0.7 vs held-out ~3.2-3.5 = memorisation regime.
* Speaking region learns to read (talk first, then reading): `sm_cortex_learn_as`
  trains both study and predict when the caller flags reading `speak=1`
  (global `sm_cortex_speak_reading`, parsed from `speak` in ingest/absorb/
  nurture). App passes `speak=1` on ingest/non-dialogue nurture only once
  `talk_ready()`; before that reading trains study only. Reason: predict used
  to see only drilled Q/A pairs + concepts -> memorised them (train loss 0.67,
  held-out 3.5), never reached 8 tokens/param to grow, and babbled on unseen
  prompts. With speak reading, predict tokens climb with the stream and the
  8-tokens/param growth rule can fire.
* UI honesty: the header no longer shows the developmental (`params`) counter;
  it shows real learned weights ("730k speak · 1.53M study"), seed rows show
  speaking weights, and the meter is "stage clock <stage> <pct>%" with the dev
  counter only in the tooltip. `params` grows exponentially by design (stage
  pacing), so it was being misread as model size. `/api/seeds` now returns
  `weights_speaking`/`weights_study`.
* Bench reps=8 after speak reading: predict 51,112 tokens (was 34,920), loss
  2.472 (2.471), unseen answered 30/34 (27), clean 25/34 (24), useful 1/34,
  held 2.5256 (2.5064); taught sentence 18/20, on_topic 12/20; 51 s (was 13.7).
  test_gate 66/66 (new check: ingest speak=1 trains both regions), test_drip 36/36.
* Live unseen scoreboard after the reading fix (seed 6900786919, actual stream,
  not bench): birth (104k tok, d64x2) useful 1/34, clean 1, answered 2, held
  4.70; 1.02M tok useful 6/34, clean 16, answered 21, held 3.16; 1.73M tok
  d96x3 useful 4/34, clean 24, answered 32, held 2.66; 2.13M tok d96x3 useful
  5/34, clean 25, answered 29, on_topic 7, held 2.554, top1 0.514. Caveat:
  "useful" = keyword overlap; of the 5 hits at 2.13M, 4 are topically related
  and 1 ("like") is an accidental overlap; 13/34 replies still repeat one
  memorised line, so speech is still weak.
* Study region is a silent mirror (stats+sleep only, never reads for replies/
  concepts). With `speak=1` reading now goes ONLY to the speaking region, not
  to study too, halving ingest cost and raising speaking data rate (~55k ->
  ~94k tok/min measured). Before talk_ready reading still trains study only.
* Growth thresholds with the 8-tokens/param rule: d96x3 speaking 409,248
  weights needs 3,273,984 tokens for d128x3 (729,984); study frozen at
  433,824 once speech reads for itself. Stage remains womb (stage clock is a
  pace label, not capability). Mentalese is out of the speech path but still
  the perceive/episode/values/lexicon organ.
* Composer stripped from chat for real: `sm_reply` (core/seed_brain.c) now
  speaks only via `sm_code_reply` or `sm_predictive_reply`; the composer loop,
  `sm_spine_reply` and the stock greeting state line are no longer called
  (`sm_compose_age`/`sm_spine_reply` kept `__attribute__((unused))`). Source
  label for a silent turn is "none" (was "compose") in main.c/seed_brain.c and
  `withheld_source` in app.py. `tests/test_drip.py` 45 checks incl. engine
  silence on an unanswered probe at reps=4.
* Runtime persistence: the cloud preview runtime under /tmp is wiped whenever
  the sandbox instance is recycled (seed 6900786919 lost at ~15:21 and a fresh
  043a1e032a born). Honest demo: fresh seed grew by itself d64x2 155,968 ->
  d96x3 409,248 at 1.25M speaking tokens (8 tok/param rule) and kept feeding
  ~130k tok/min; study froze at 151,872.
* Mentalese verdict: not required for speech/comprehension (hidden states do
  that; speech path is mentalese-free). It remains the organ for mood/free
  energy/episodes/values/lexicon; stripping it from ingest is a separate large
  change that would also remove those traits.
* GOALS.md (new, repo root of seedmind/) is the non-negotiable target: one
  mouth (no composer/spine/templates/retrieval in replies), honest displays,
  paid growth, no symbolic mentalese, <1s chat, audited unseen scoreboard
  gates for M0-M4.
* Chat latency had two causes: (1) `px_generate_once`/`px_generate_code` used
  to re-run the full context window and recompute logits for every position
  for every token; now a KV-cache incremental decoder (`px_dec_start/step/
  free`, `px_rope_at`, `px_mv` in core/seed_predict.c) keeps identical maths
  and cost per new token is one row. (2) `Seed.train()` held `self.lock` for
  the whole tick (`TICK_SECONDS=6`), so a chat waited up to 6s; the lock is
  now taken per document. `chat()` response carries `timing_ms`
  {wait, reply, learn}.
* Header now shows only speaking weights (`N speak`); the frozen study mirror
  is no longer displayed.
* Speaking diet: TARGET_MIX is dialogue 0.34 / language 0.28 / science 0.16 /
  code 0.12 / math 0.10; `pathway.classify` now recognises unlabeled
  "prompt. answer" lines as dialogue (data/corpus/conversation.txt used to be
  filed as math); SELF_QA_PER_DOC 8, SELF_QA_WEIGHT 2 so grounded Q/A from
  fresh reading is a large share of the speaking region's practice.
* px_grounded (sentence retrieval inside sm_predict_answer) is still in the
  reply path; GOALS M1 removes it and re-baselines the unseen scoreboard.

## Training reports, the app and long runner runs

* `server/measure.py` is the one source for held-out loss, the fixed digested
  web question check and greeting samples. `scripts/live_loop.py` keeps thin
  wrappers with its old names; `server/app.py` calls the same functions. Change
  a measurement there once, never copy it into a second file.
* Core processes default `OMP_NUM_THREADS` to the real core count
  (`physical_cores()`, capped at 4, `OMP_WAIT_POLICY=PASSIVE`); measurement
  sidecars use fewer threads (report leaves one core for training, unseen uses
  one) so a 2-core laptop is not oversubscribed. `Seed.start()` removes stale
  `seedmind-bridge-*` files and `training/report-*` dirs left by killed cores
  (each can hold tens of MB). Step/Train/Living run core calls outside the
  seed lock; only short state sections take `Seed.lock`, and `snapshot()`
  serves the cached copy while `_train_busy`/`_living_busy`/`_chat_busy` is
  set. `entity_view()` is non-blocking and falls back to its cache; the
  dashboard's first load no longer waits for a greeting decode.
* An app seed writes a report every `TRAIN_REPORT_EVERY` living beats (env
  `SEEDMIND_REPORT_EVERY`, default 4) from `Seed._maybe_training_report()`:
  held-out loss on 4 fixed chunks from the same 4 corpus files as `live_loop.py`,
  the fixed 8-question web check from `<seed>/training/web-qa-eval.jsonl`,
  three greeting samples, model stats and the loop token account. It appends
  to `<seed>/training/curve.jsonl` and rewrites `training/latest.json`.
  `SEEDMIND_TRAIN_REPORT=0` turns it off. The report runs on a worker thread
  and a read-only sidecar core (`SEEDMIND_CORE_SIDECAR=1`, MAP_PRIVATE maps,
  no sync/migration/ftruncate). The sidecar loads its own float copy at
  attach, so it measures a still snapshot; the live tick loop does NOT pause
  during the report, and the seed lock is never held during measurement, so
  `/state`, chat and RAM controls stay live. The report rests
  `TRAIN_REPORT_EVERY` living beats after it finishes (`_report_next_beat`),
  so on a slow machine reports never run back-to-back and starve training.
  Report records also carry `held_out_bpb` and a `growth` block
  (`tokens_per_param`, estimated `compute_flops`, `compression_vs_bytes`);
  bits per byte is the tokenizer-independent score to compare with another
  model at the same parameter count. Sidecar mode returns the same held-out,
  web-question and speech scores as the main core. `predict_eval` measures
  loss, worst token, bpc and top-1 in one forward pass
  (`sm_predict_eval_report`); it used to run the whole text twice. Report
  progress phases (`held_out`, `questions`, `speech`) publish on SSE kind
  `report`; the Training Log shows the live beat, next report and running
  phase.
  `Seed.snapshot()` acquires the seed lock non-blocking and returns a cached
  snapshot plus live report/RAM fields when any long read or chat holds it;
  `Seed._chat_busy` also uses that path. Chat passes `reply_ms`
  (`SEEDMIND_CHAT_REPLY_MS`, default 6000) into `perceive`;
  `px_generate_seeded` honours that monotonic deadline, so a quiet mouth
  returns quiet instead of blocking for minutes. Measurements never set a
  deadline. The dashboard sends a `rid` with `/chat`; the handler answers
  `{pending: true}` at once, runs the turn on a daemon thread and emits the
  result as SSE kind `chat` (a request without `rid` stays synchronous for
  tests). `set_ram()` updates the metadata immediately and only calls the
  engine if the lock is free; otherwise `_ram_pending` is applied by the next
  `status()` or `step()`.
* `training_log_view()` in `server/app.py` discovers
  `runtime/seeds/*/training/curve.jsonl` and `runtime/*/curve*.jsonl`, sorts by
  mtime, trims rows to the UI fields and caps at the last 160. A report log
  written while training runs is append-only JSONL; tolerate a partial line.
* `scripts/pack_living_seed.py` only copies real files. `seeds/living-web-talk-*.tar.gz`
  and `*.zip` are a snapshot of the seed grown so far (tick 847: about 3.4 MB
  and 2.0 MB); the tar goes to `runtime/living-web-talk` on a runner, the zip
  imports in the dashboard. Refresh both after the seed advances.
* `.github/workflows/live-train.yml` keeps state in the Actions cache with key
  `living-web-talk-<run_id>` and `restore-keys: living-web-talk-`. After
  restoring, it compares `(living tick_count, sum(token_account))` of the
  cache with `seeds/living-web-talk-runtime.tar.gz` and uses the larger one,
  so a pushed newer seed snapshot is not hidden by an older cache. The job is
  serialised by `concurrency: live-train`; it trains for up to `minutes`
  (default 330) with `--beats 100000` and `live_loop.py --minutes`, writes a
  new `training/curve-<run_id>.jsonl`, appends `scripts/live_summary.py` to
  `GITHUB_STEP_SUMMARY`, uploads the log and saves the cache. Schedule every
  6 hours plus a push trigger on the workflow or seed archive keeps it going
  without a fixed end. Never commit runner runtime files; only the two packed
  seed files in `seeds/` are tracked.
