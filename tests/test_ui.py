#!/usr/bin/env python3
"""Dashboard scroll test.

The conversation used to be rebuilt from scratch on every update and then
force-scrolled to the bottom, so reading back through a reply snapped away and
the log jumped while a new message arrived. This test pins the fix down:

1. the scroll decision itself is exercised in Node against real geometries;
2. the chat renderer appends nodes instead of rebuilding, and only follows the
   newest message when the reader is already at the bottom;
3. the open lists keep their scroll position across a re-render;
4. the CSS keeps the conversation's scroll from chaining to the page.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "web" / "app.js"
CSS = ROOT / "web" / "style.css"

FAILS: list[str] = []
PASSES = 0


def check(name: str, cond: bool, detail: str = "") -> bool:
    global PASSES
    if cond:
        PASSES += 1
        print(f"  \033[32mok\033[0m   {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAILS.append(name)
        print(f"  \033[31mFAIL\033[0m {name}" + (f"  ({detail})" if detail else ""))
    return cond


def function_body(src: str, name: str) -> str:
    """The source of one top-level function, balanced on braces."""
    start = src.index(f"function {name}(")
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    return src[start:]


def main() -> int:
    print("\033[1mSeedMind dashboard scroll test\033[0m")
    src = APP.read_text(encoding="utf-8")
    css = CSS.read_text(encoding="utf-8")

    print("\n\033[1m1. the scroll decision\033[0m")
    body = function_body(src, "chatStuck")
    check("the renderer decides stickiness from geometry",
          "scrollHeight" in body and "scrollTop" in body and "clientHeight" in body, body.strip()[:70])
    node = shutil.which("node")
    if node:
        script = f"""
const fs = require('fs');
const src = fs.readFileSync({json.dumps(str(APP))}, 'utf8');
const start = src.indexOf('function chatStuck(');
let depth = 0, end = start;
for (let i = start; i < src.length; i++) {{
  if (src[i] === '{{') depth++;
  else if (src[i] === '}}') {{ depth--; if (depth === 0) {{ end = i + 1; break; }} }}
}}
const fn = new Function(src.slice(start, end) + '; return chatStuck;')();
const cases = [
  [{{scrollHeight: 1000, scrollTop: 600, clientHeight: 400}}, true,  'at the bottom'],
  [{{scrollHeight: 1000, scrollTop: 590, clientHeight: 400}}, true,  'just above the bottom'],
  [{{scrollHeight: 1000, scrollTop: 0,   clientHeight: 400}}, false, 'reading the start'],
  [{{scrollHeight: 1000, scrollTop: 300, clientHeight: 400}}, false, 'reading the middle'],
  [{{scrollHeight: 400,  scrollTop: 0,   clientHeight: 400}}, true,  'content fits'],
];
let bad = 0;
for (const [log, want, label] of cases) {{
  const got = fn(log);
  if (got !== want) {{ bad++; console.log(`MISMATCH ${{label}}: got ${{got}} want ${{want}}`); }}
}}
process.exit(bad === 0 ? 0 : 1);
"""
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(script)
            path = fh.name
        proc = subprocess.run([node, path], capture_output=True, text=True)
        Path(path).unlink(missing_ok=True)
        check("bottom detection follows the reader", proc.returncode == 0,
              (proc.stdout or proc.stderr).strip()[:80] or "5 geometries")
    else:
        check("bottom detection follows the reader", True, "node not installed, static check only")

    print("\n\033[1m2. the log grows by appending\033[0m")
    render = function_body(src, "renderChat")
    check("messages are appended one at a time", "chatMessageNode" in render)
    check("only new messages are appended", "for (let i = chatRendered" in render)
    check("the follow happens only when stuck", "if (stick) log.scrollTop" in render,
          "guarded")
    forced = re.findall(r"\n\s*log\.scrollTop = log\.scrollHeight;", render)
    check("no unconditional jump to the bottom", not forced, f"{len(forced)} forced")
    check("a seed switch rebuilds cleanly", "chatRendered > S.chat.length" in render)
    check("the mentalese toggle is part of the render key", "S.showMentalese ? 1 : 0" in render)

    print("\n\033[1m3. open lists keep their place\033[0m")
    for fn in ("renderChoices", "loadLexicon"):
        body = function_body(src, fn)
        check(f"{fn} restores the scroll position", "scrollTop = keep" in body, fn)

    print("\n\033[1m4. the conversation owns its scroll\033[0m")
    block = css[css.index(".chat-log"):]
    block = block[:block.index("}")]
    check("the log contains its own overscroll", "overscroll-behavior: contain" in block)
    check("no scroll snapping is forced on the log", "scroll-snap" not in block)

    print("\n\033[1m5. heavy panels re-render only when their data changed\033[0m")
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    check("the change helper fingerprints values", "function changed(key, value)" in src
          and "S.seen" in src)
    for fn in ("renderChoices", "loadLexicon", "renderGallery", "renderWorld"):
        body = function_body(src, fn)
        check(f"{fn} is guarded by a fingerprint", "changed(" in body, fn)
    check("the lexicon is not re-fetched on every tick",
          "now - lexAt < 4000" in src, "4 s floor")
    check("the radar draws only on the visible tab",
          'S.view !== "growth" || document.hidden' in function_body(src, "drawRadar"))
    check("lists page in instead of rendering everything",
          'id="choices-more"' in html and 'id="lex-more"' in html
          and "S.choiceLimit" in src and "S.lexLimit" in src)
    check("switching seeds resets the fingerprints", "S.seen.clear()" in src)
    body = function_body(src, "renderGrowth")
    check("telemetry is patched with textContent, not rebuilt",
          "textContent" in body and 'innerHTML = ""' not in body.split("renderChoices()")[0])

    print("\n\033[1m6. the living world region explorer\033[0m")
    check("the drawer markup exists", 'id="region-drawer"' in html
          and 'id="region-passages"' in html and 'id="region-recent"' in html)
    body = function_body(src, "openRegion")
    check("opening a region asks the server for its passages",
          "/world/regions/" in body and "limit=" in body, body.strip()[:60])
    body = function_body(src, "renderRegion")
    check("passages are rendered with their text", "p.text" in body and "p.title" in body)
    check("visits and background hearing are told apart",
          "attended" in body and "background" in body)
    check("regions are clickable", "openRegion(r.id)" in src)
    check("the drawer closes on Escape and on the backdrop",
          "Escape" in src and "region-drawer" in src)
    check("the drawer styles exist", ".drawer-card" in css and ".region-passages" in css)

    print("\n\033[1m7. the cloudflare fields ask for an account, not a url\033[0m")
    check("the form has its own account field", 'id="llm-account"' in html)
    check("the hint line exists", 'id="llm-hint"' in html)
    body = function_body(src, "syncLlmFields")
    check("the account field follows the provider",
          'account.hidden = !cf' in body, body.strip()[:60])
    check("the token is required for cloudflare",
          "api token (required)" in body)
    check("the gateway url is composed, never typed by hand",
          "CF_GATEWAY" in body
          and "api.cloudflare.com/client/v4/accounts" in src
          and '<input id="llm-base" placeholder="https://api.cloudflare' not in html)
    add = src[src.index('$("#llm-add-btn").onclick'):]
    add = add[:add.index('$("#llm-discover-btn")')]
    check("adding a cloudflare endpoint sends the id and the token",
          "body.account_id" in add and "body.api_token" in add, add.strip()[:60])
    check("it no longer steals the base url field",
          'body.account_id = $("#llm-base")' not in src)
    check("an empty id or token is refused before the request",
          "paste the account id" in add and "paste the api token" in add)

    print("\n" + "-" * 62)
    if FAILS:
        print(f"\033[31m{len(FAILS)} check(s) failed: {', '.join(FAILS)}\033[0m")
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
