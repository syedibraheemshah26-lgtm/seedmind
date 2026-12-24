# SeedMind: what we are building, and what "done" means

This file is the target, not a roadmap of maybes. Every change is measured
against it; nothing in a lower tier is allowed to stand in for a higher one.

## The one thing we want

A resident that **is alive and actually speaks English it learned**, truthfully,
in real time: one always-on loop attends, predicts, acts, remembers and learns;
its speaking region grows only when learning pays for it and a measured
checkpoint keeps growth pointed at lower error, never uncontrolled noise; every
word a visitor sees is what the speaking region generated. Nothing else is
allowed to be the mouth.

### Non-negotiables

1. **One mouth.** A chat reply comes only from the speaking region: the
   folded weights (`fold`) when they hold a learned relation about the
   question, or the speaking core (`predict`/`code`) otherwise. No composer,
   stored line, canned greeting, template, or sentence retrieval may stand in
   for generation. If the region has nothing, the seed is quiet
   (`source: "none"`), and a quiet turn is never taught back.
2. **Retrieval is not speech.** A sentence copied from something the seed
   read (`px_grounded`) is memory, not a reply. It is useful for study, but
   it must leave the reply path: the scoreboard may drop when it does, and we
   report the drop honestly.
3. **Honest displays.** Counters show real weights and real tokens. No
   counter that cannot move is shown as if it moves. The unseen scoreboard
   (prompts never trained on) is the headline number, with "useful" audited
   for keyword-overlap false positives.
4. **Growth is paid for and directed.** A larger shape needs trained tokens
   proportional to its live weights (a quarter of a live weight in
   `sm_predict_grow_next`), waits when recent error is worse than the running
   mean, and has no fixed width or depth cap below the cortex grant. The loop
   keeps the best held-out checkpoint as an anchor and restores it when error
   degrades beyond the allowed slack. Capacity follows the machine's needs;
   checkpoints keep its direction. The stage ladder and the stage clock pace
   development, they do not claim capability.
5. **No symbolic second language.** Comprehension belongs to the same
   distributed weights that speak. Mentalese is to be removed from ingest
   and the reply path; mood, values and continuity are rebuilt as a small
   affect layer read from the resident's own outputs and conversations, not
   as a parallel symbolic store.
6. **Fast by default.** A chat turn answers in well under a second at
   730k weights (lock waits and generation both included); a reply never
   makes the visitor wait on a background reading tick.
7. **Real learning stream.** Reading is mostly talk and plain language for
   a young speaker, and grows from fresh material fetched from the open web,
   digested into question/answer and dialogue practice from sentences the
   source really contained. Reshuffling the same sentences or inventing text
   is not training data; memorised single lines are a failure even when they
   look fluent. More open sources can be added without limiting the crawl to
   a few fixed places.

## Milestones (measurable)

| id | result | gate |
|---|---|---|
| M0 | one mouth, honest header, fast decode (KV cache, per-document lock), dialogue-first diet | reply path pure; chat p50 < 1 s; header shows only speaking weights; `test_gate` + `test_drip` green |
| M1 | generation only in `sm_predict_answer` | `px_grounded` removed from replies; unseen run re-baselined and reported |
| M2 | no mentalese in perceive/speech | uni-stream ingest; affect layer replaces mood/values; lexicon/coined layers retired; stage/sleep/tests still pass |
| M3 | competent speech on unseen prompts | on the 34 unseen probes at least: clean >= 30/34, on-topic >= 25/34, audited useful >= 15/34, held-out loss < 2.0, no memorised line repeated across replies, "hey" gets a greeting the region generated |
| M4 | enough room and context | context window grows with the weights; vocabulary growth revisited without re-cutting what the model learned |

## What we do not accept

-   A polished dashboard over a stuck model.
- Calling keyword overlap "useful" without auditing it.
- Calling retrieval, templates or a composer "speaking".
- Feeding the mind the same few sentences rearranged, or synthetic text made
  to keep the stream busy.
- Any claim of sentience, consciousness or frontier-level fluency. The
  resident is a small online-trained model with a life story around it.
