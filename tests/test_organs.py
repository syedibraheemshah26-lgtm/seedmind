#!/usr/bin/env python3
"""The organs the seed writes for itself, and the stream that feeds them.

Three failures seen in live telemetry are pinned down here:

1. `organ failed its automated tests` for the arithmetic/linear solver. The
   sandbox ran the organ with a hard-coded `python3` and a PATH that does not
   contain the interpreter on Termux, on a Homebrew mac, or inside a venv, so
   a perfectly good organ failed for lack of a binary. The solver also could
   not read an equation with `=` in it, which is the shape it meets in text.
2. the web crawler re-reading the same few hundred pages forever, because the
   queue remembered what it had fetched only in RAM and never at all for
   topic searches. It now keeps a seen-set on disk.
3. a forged organ must attach, and its `run` must answer the questions it was
   written for.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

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


def accept(_purpose: str) -> dict:
    return {"accepted": True, "harmony": 0.6, "free_energy": 0.2}


def organ_tests(tmp: Path) -> None:
    print("\n\033[1m1. an organ runs in the sandbox whatever the PATH says\033[0m")
    import organogenesis  # noqa: PLC0415
    import organs  # noqa: PLC0415

    # The interpreter is found by the running process, not by PATH.
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); import organs;"
         "o = organs.Organs(__import__('pathlib').Path(%r));"
         "print(o._exec(['python3', '-c', 'print(42)']))" % (str(ROOT / "server"), str(tmp))],
        capture_output=True, text=True,
        env={"PATH": "/nonexistent", "HOME": str(tmp)},
    )
    check("a sandbox with no usable PATH still runs an organ",
          "(0, '42" in probe.stdout.replace('\\n', ''), (probe.stdout + probe.stderr)[:120])
    check("the sandbox env carries no secrets",
          "SECRET" not in str(organs.Organs._sandbox_env()), "PATH only")

    box = organs.Organs(tmp / "organs")
    for kind in organogenesis.KINDS:
        src = organogenesis.SOURCES[kind]
        result = box.forge(organogenesis._purpose(kind), src, [], 1, 2, 3, accept)
        check(f"the {kind} organ attaches cleanly", result.get("ok") is True,
              str(result.get("error") or result.get("tests"))[:60])

    print("\n\033[2m2. the solver solves what the seed meets\033[0m")
    solver = box.forge(organogenesis._purpose("solver"), organogenesis.SOURCES["solver"],
                       [], 1, 2, 3, accept)
    name = (solver.get("organ") or {}).get("name", "")
    check("the solver organ is on the body", bool(name), name)

    def run(question: str) -> dict:
        return box.run(name, question, 1, 2, 3, accept, tmp)

    out = run("3x + 6 = 0")
    check("it solves an equation with an equals sign",
          out.get("ok") and "-2.0" in str(out.get("output")), str(out.get("output"))[:80])
    out = run("2x - 10 = 0")
    check("it solves a second equation", out.get("ok") and "5.0" in str(out.get("output")),
          str(out.get("output"))[:80])
    out = run("2 * (3 + 4)")
    check("it evaluates bare arithmetic", out.get("ok") and "14.0" in str(out.get("output")),
          str(out.get("output"))[:80])
    out = run("10 / 4")
    check("it divides honestly", out.get("ok") and "2.5" in str(out.get("output")),
          str(out.get("output"))[:80])


def crawler_tests(tmp: Path) -> None:
    print("\n\033[1m3. the crawler never re-reads a page\033[0m")
    import stream  # noqa: PLC0415

    db = tmp / "seen_urls.db"
    c = stream.Crawler(db_path=db)
    urls = []
    for _ in range(30):
        url = c.next_target()
        urls.append(url)
        c._remember(url)
    check("every target is new", len(set(urls)) == len(urls), f"{len(urls)} targets")
    check("the seen-set is on disk", db.is_file(), str(db))
    check("the topics never run dry", len(c.topics) >= stream.TOPIC_FLOOR,
          f"{len(c.topics)} topics")
    asked = {urllib.parse.parse_qs(urllib.parse.urlsplit(u).query).get("gsrsearch", [""])[0]
             for u in urls}
    check("the crawl asks about many different things", len(asked) >= 8,
          f"{len(asked)} topics asked")

    again = stream.Crawler(db_path=db)
    check("a restart remembers what was read", again.seen_count() == len(urls),
          f"{again.seen_count()} urls")
    fresh = again.next_target()
    check("a restart does not hand back a page already read", fresh not in urls, fresh[:60])

    fixtures = stream.Crawler(fixtures=True, db_path=tmp / "fx.db")
    seen = []
    for _ in range(12):
        seen += [d["url"] for d in fixtures.fetch_once()]
    check("the fixture web is walked once, in full", len(set(seen)) == len(seen) and seen,
          f"{len(seen)} pages")
    check("an exhausted fixture web asks for nothing", fixtures.next_target() == "",
          fixtures.next_target()[:40])


def main() -> int:
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        organ_tests(tmp)
        crawler_tests(tmp)
    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed:\033[0m " + ", ".join(FAILS))
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
