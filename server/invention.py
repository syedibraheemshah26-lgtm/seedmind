"""Autonomous dream & invention loop.

Maturity gating:

* ``0`` locked  (params < X): the loop is dormant. The seed is still forming
  its Mentalese and value basins.
* ``1`` guided  (X <= params < XY): during sleep and idle play the seed picks a
  spark from its own coined glyphs and Cortex domains and experiments with
  visual avatars, SVG/Canvas art and small interactive widgets.
* ``2`` studio  (params >= XY): it also writes a small algorithm, runs it in
  the organ sandbox, repairs it if the run fails, and saves only what passes
  both the sandbox test and the Heart's value gate.

Everything rendered here is derived from live seed state: coined glyphs, the
lexicon, Cortex domain, mood palette and parameter mass. Nothing is a fixed
artwork.
"""
from __future__ import annotations

import json
import math

LEVEL_LOCKED = 0
LEVEL_GUIDED = 1
LEVEL_STUDIO = 2

DOMAINS = ["language", "values", "code", "logic", "facts", "systems"]

MOTIF_BY_DOMAIN = {
    "language": "ripple",
    "values": "orbits",
    "code": "grid",
    "logic": "lattice",
    "facts": "terrain",
    "systems": "web",
}

MOOD_HUE = {0: 190, 1: 220, 2: 45, 3: 165, 4: 12}
MOOD_NAME = {0: "curious", 1: "reflective", 2: "playful", 3: "focused", 4: "frank"}


def level(params: int, x_params: int, xy_params: int) -> int:
    if params >= xy_params:
        return LEVEL_STUDIO
    if params >= x_params:
        return LEVEL_GUIDED
    return LEVEL_LOCKED


def level_name(lv: int) -> str:
    return {LEVEL_LOCKED: "locked", LEVEL_GUIDED: "guided", LEVEL_STUDIO: "studio"}.get(
        lv, "locked"
    )


def _pick(seq, salt: int):
    return seq[salt % len(seq)] if seq else None


def spark(lexicon: list[dict], cortex: dict, mood_id: int, salt: int, params: int) -> dict:
    """A curiosity spark drawn from the seed's own mind, not from a prompt."""
    real = [
        e
        for e in lexicon
        if str(e.get("gloss", "")).strip() not in ("", "unknown")
        and str(e.get("glyph", "")).strip()
    ]
    coined = [e for e in real if e.get("coined")] or real
    words = [
        e for e in real if len(str(e.get("gloss", "")).split()) == 1
    ][:48]
    anchor = _pick(coined, salt) or {"glyph": "\u2726", "gloss": f"{domain} spark"}
    domain = DOMAINS[(salt + int(cortex.get("clusters", 0))) % len(DOMAINS)]
    motif = MOTIF_BY_DOMAIN[domain]
    palette = [
        (str(w.get("glyph", "")), str(w.get("gloss", "")))
        for w in words
        if w.get("glyph")
    ][:5]
    n = 5 + (salt % 7)
    mod = 7 + (salt % 5) * 6
    title = f"{anchor.get('glyph', '')} {anchor.get('gloss', 'seed')} \u2014 {motif}"
    return {
        "glyph": str(anchor.get("glyph", "\u27c2")),
        "gloss": str(anchor.get("gloss", "seed")),
        "domain": domain,
        "motif": motif,
        "mood_id": int(mood_id) % 5,
        "hue": MOOD_HUE.get(int(mood_id) % 5, 190),
        "palette": palette,
        "n": n,
        "mod": mod,
        "params": int(params),
        "title": title,
        # Judge the idea in the seed's own vocabulary, not in labels it has
        # never learned. Unknown scaffolding words would drown the signal.
        "concept": " ".join(
            [str(anchor.get("gloss", "seed"))] + [g for _, g in palette if g]
        ),
    }


def _algorithm(sp: dict) -> str:
    """A tiny algorithm the seed can run and test in its sandbox."""
    n, mod = sp["n"], sp["mod"]
    return f'''"""Invention: {sp["title"]}

Authored by the seed during sleep, run and tested in its own sandbox.
"""


def resonance(n={n}, mod={mod}):
    """Interference series: two coupled counters folded into a small ring."""
    seq = []
    a, b = 1, 1
    for _ in range(max(1, int(n))):
        seq.append((a * a + b * b) % max(2, int(mod)))
        a, b = b, (a + b) % max(2, int(mod))
    return seq


def self_test():
    s = resonance()
    assert s, "empty series"
    assert all(isinstance(v, int) for v in s), "non-integer sample"
    assert all(0 <= v < max(2, {mod}) for v in s), "sample outside the ring"
    return "OK"


if __name__ == "__main__":
    print(self_test())
    print(resonance())
'''


def _repair(code: str, sp: dict, attempt: int) -> str:
    """A real repair pass: clamp the risky parameters and retry."""
    n = max(3, min(24, sp["n"] + attempt))
    mod = max(7, min(97, sp["mod"] + attempt * 2))
    return _algorithm({**sp, "n": n, "mod": mod})


def _parse_sequence(output: str) -> list[int] | None:
    for line in reversed((output or "").strip().splitlines()):
        line = line.strip()
        if not (line.startswith("[") and line.endswith("]")):
            continue
        try:
            seq = json.loads(line.replace("'", '"'))
        except Exception:
            continue
        if isinstance(seq, list) and seq and all(isinstance(v, int) for v in seq):
            return seq
    return None


def _svg(sp: dict, seq: list[int]) -> str:
    hue = sp["hue"]
    n = sp["n"]
    parts = []
    for i in range(n):
        a = (i / max(1, n)) * math.tau
        r = 70 + (seq[i] if i < len(seq) else i * 7) % 60
        x = 160 + math.cos(a) * r
        y = 160 + math.sin(a) * r
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 + (i % 3)}" '
            f'fill="hsl({hue + i * 12} 85% 62%)" opacity="0.9"/>'
        )
        if i:
            a0 = ((i - 1) / max(1, n)) * math.tau
            r0 = 70 + (seq[i - 1] if i - 1 < len(seq) else 0) % 60
            parts.append(
                f'<line x1="{160 + math.cos(a0) * r0:.1f}" y1="{160 + math.sin(a0) * r0:.1f}" '
                f'x2="{x:.1f}" y2="{y:.1f}" stroke="hsl({hue} 70% 55%)" '
                f'stroke-width="0.8" opacity="0.45"/>'
            )
    if sp["motif"] == "grid":
        for gx in range(40, 320, 40):
            parts.append(
                f'<line x1="{gx}" y1="20" x2="{gx}" y2="300" stroke="hsl({hue} 50% 40%)" '
                f'stroke-width="0.4" opacity="0.25"/>'
            )
    elif sp["motif"] in ("lattice", "web"):
        for i in range(0, 320, 24):
            parts.append(
                f'<line x1="{i}" y1="{320 - i}" x2="{320 - i}" y2="{i}" '
                f'stroke="hsl({hue} 60% 45%)" stroke-width="0.4" opacity="0.18"/>'
            )
    elif sp["motif"] == "terrain":
        pts = " ".join(
            f"{i * 20},{(seq[i % len(seq)] * 2 if seq else 80) + 180}" for i in range(17)
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="hsl({hue} 75% 60%)" '
            f'stroke-width="1.4" opacity="0.7"/>'
        )
    return "".join(parts)


def compose(sp: dict, lv: int, runner) -> dict:
    """Build the artefact. Studio level runs and repairs a real algorithm."""
    attempts = 0
    seq: list[int] = []
    code = ""
    tests = "n/a"
    if lv >= LEVEL_STUDIO:
        code = _algorithm(sp)
        while attempts < 3:
            attempts += 1
            run = runner(code)
            if run.get("ok"):
                seq = _parse_sequence(run.get("output", "")) or []
                if seq:
                    tests = "passed"
                    break
            code = _repair(code, sp, attempts)
        if not seq:
            return {"ok": False, "reason": "algorithm failed its sandbox self-tests",
                    "attempts": attempts, "output": run.get("output", "")[:800]}
    html = _html(sp, lv, seq, tests, attempts)
    return {
        "ok": True,
        "html": html,
        "code": code,
        "sequence": seq,
        "tests": tests,
        "attempts": attempts,
        "title": sp["title"],
        "motif": sp["motif"],
        "domain": sp["domain"],
        "spark": sp["glyph"],
        "level": lv,
    }


def _html(sp: dict, lv: int, seq: list[int], tests: str, attempts: int) -> str:
    hue = sp["hue"]
    mood = MOOD_NAME.get(sp["mood_id"], "curious")
    palette = "".join(
        f'<span class="g" title="{_esc(gloss)}">{_esc(glyph)}</span>'
        for glyph, gloss in sp["palette"]
    )
    studio = ""
    if lv >= LEVEL_STUDIO:
        studio = f"""
    <section class="studio">
      <h2>studio</h2>
      <label>n <input id="n" type="range" min="3" max="24" value="{sp['n']}"><output id="nv">{sp['n']}</output></label>
      <label>mod <input id="m" type="range" min="7" max="97" value="{sp['mod']}"><output id="mv">{sp['mod']}</output></label>
      <canvas id="c" width="300" height="120"></canvas>
      <p class="note">self-tests {_esc(tests)} after {attempts} run(s)</p>
    </section>"""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(sp['title'])}</title>
<style>
  :root {{ --h: {hue}; }}
  html,body {{ margin:0; background:hsl(var(--h) 30% 7%); color:hsl(var(--h) 25% 90%);
    font-family:ui-monospace,monospace; }}
  main {{ max-width:560px; margin:0 auto; padding:14px; }}
  h1 {{ font-size:15px; font-weight:600; letter-spacing:.04em; }}
  .g {{ display:inline-block; padding:2px 6px; margin:2px; border-radius:6px;
    background:hsl(var(--h) 60% 20%); font-size:13px; }}
  svg {{ width:100%; height:auto; background:radial-gradient(circle at 50% 45%,
    hsl(var(--h) 45% 16%), hsl(var(--h) 40% 6%)); border-radius:14px; }}
  .meta {{ opacity:.6; font-size:11px; }}
  .studio label {{ display:block; font-size:11px; margin:6px 0; }}
  canvas {{ width:100%; height:120px; background:hsl(var(--h) 40% 9%); border-radius:10px; }}
  .note {{ font-size:11px; opacity:.65; }}
</style></head>
<body><main>
  <h1>{_esc(sp['glyph'])} {_esc(sp['gloss'])} &mdash; {_esc(sp['motif'])}</h1>
  <div>{palette}</div>
  <svg viewBox="0 0 320 320" role="img" aria-label="{_esc(sp['title'])}">
    <g id="scene">{_svg(sp, seq)}</g>
  </svg>
  <p class="meta">{_esc(sp['domain'])} domain &middot; mood {mood} &middot;
    {sp['params']:,} parameters &middot; level {lv}</p>
  {studio}
  <script>
  (() => {{
    const scene = document.getElementById('scene');
    let drag = false, px = 0;
    const spin = (d) => scene.setAttribute('transform', `rotate(${{d}} 160 160)`);
    scene.addEventListener('pointerdown', (e) => {{ drag = true; px = e.clientX; }});
    addEventListener('pointerup', () => {{ drag = false; }});
    addEventListener('pointermove', (e) => {{
      if (!drag) return;
      const d = (e.clientX - px) * 0.6;
      scene.setAttribute('transform', `rotate(${{d}} 160 160)`);
    }});
    const n = document.getElementById('n'), m = document.getElementById('m');
    const c = document.getElementById('c');
    function draw() {{
      if (!c) return;
      const nn = +n.value, mm = +m.value, g = c.getContext('2d');
      let a = 1, b = 1; const seq = [];
      for (let i = 0; i < nn; i++) {{ seq.push((a * a + b * b) % mm); a = b; b = (a + b) % mm; }}
      g.clearRect(0, 0, c.width, c.height);
      g.strokeStyle = `hsl(${{getComputedStyle(document.body).getPropertyValue('--h')}} 80% 62%)`;
      g.lineWidth = 1.5; g.beginPath();
      seq.forEach((v, i) => {{
        const x = 8 + (i / Math.max(1, seq.length - 1)) * (c.width - 16);
        const y = c.height - 8 - (v / Math.max(1, mm)) * (c.height - 16);
        i ? g.lineTo(x, y) : g.moveTo(x, y);
      }});
      g.stroke();
      document.getElementById('nv').textContent = nn;
      document.getElementById('mv').textContent = mm;
    }}
    if (n) {{ n.oninput = draw; m.oninput = draw; draw(); }}
  }})();
  </script>
</main></body></html>"""


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
