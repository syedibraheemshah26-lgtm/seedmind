"""The organ system: tools the seed can use and tools it can build.

There is no maturity gate. A seed has its sandbox, its workspace reader, its
web reader and its screen organ from the first tick, and it may forge new
organs as soon as it wants one. What it does not get is a way around the
sandbox: the policy below refuses code that reaches outside the box, and every
invocation passes through the Heart's active-inference judge first. Those are
safety rails around the machinery, not a curriculum that decides what a young
mind may touch.
"""
from __future__ import annotations

import html
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import fsutil

TIER_LOCKED = "locked"
TIER_SANDBOX = "sandbox"
TIER_OPEN = "open"

DEFAULT_TRUST = {"sandbox": True, "workspace": True, "external": True}

SCOPE_BY_TIER = {
    TIER_LOCKED: set(),
    TIER_SANDBOX: {"sandbox", "workspace"},
    TIER_OPEN: {"sandbox", "workspace", "external"},
}

# Sandbox policy, not a value judgment: patterns that reach outside the box.
DANGER_PATTERNS = [
    r"\brm\s+-[a-z]*r",
    r"\bos\.system\b",
    r"\bos\.popen\b",
    r"\bsubprocess\b",
    r"\bsocket\b",
    r"\burllib\b",
    r"\brequests\b",
    r"\bopen\s*\(\s*['\"]/",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"__import__",
    r"/etc/",
    r"shutil\.rmtree",
    r"chmod\s+777",
    r"\bcurl\b",
    r"\bwget\b",
]

TIMEOUT = 5.0

BUILTINS = [
    {
        "name": "code_sandbox",
        "kind": "builtin",
        "scope": "sandbox",
        "desc": "Run a short Python snippet in an isolated process (<=5s).",
    },
    {
        "name": "workspace_reader",
        "kind": "builtin",
        "scope": "workspace",
        "desc": "Read a file from the local data workspace, read-only.",
    },
    {
        "name": "web_explorer",
        "kind": "builtin",
        "scope": "external",
        "desc": "Read clean educational pages (Wikipedia, arXiv, GitHub) over https.",
    },
    {
        "name": "screen_organ",
        "kind": "builtin",
        "scope": "external",
        "desc": "Read the desktop's window layout as a coarse region grid "
                "(titles and geometry only, never pixels or screenshots).",
    },
]

# Screen geometry is read with tools the user already trusts. Each entry is an
# argv list, never a shell string, and nothing is written to disk.
SCREEN_GRID_W = 4
SCREEN_GRID_H = 3


def _screen_windows() -> list[tuple[str, float, float, float, float]]:
    """Visible windows as (title, x, y, w, h). Empty when no tool can see them."""
    system = platform.system().lower()
    rows: list[tuple[str, float, float, float, float]] = []
    try:
        if system == "linux":
            wmctrl = shutil.which("wmctrl")
            if not wmctrl:
                return []
            out = subprocess.run([wmctrl, "-lG"], capture_output=True, text=True,
                                 timeout=2.0, check=False).stdout
            for line in out.splitlines():
                parts = line.split(None, 7)
                if len(parts) < 8:
                    continue
                try:
                    x, y, w, h = (float(parts[2]), float(parts[3]),
                                  float(parts[4]), float(parts[5]))
                except ValueError:
                    continue
                rows.append((parts[7].strip()[:60], x, y, w, h))
        elif system == "darwin":
            script = (
                'tell application "System Events" to get {name, position, size} of every '
                'window of every process whose visible is true'
            )
            out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                                 timeout=3.0, check=False).stdout
            chunks = [c.strip() for c in out.replace("\n", ",").split(",") if c.strip()]
            i = 0
            while i + 4 < len(chunks):
                title = chunks[i]
                try:
                    x, y = float(chunks[i + 1]), float(chunks[i + 2])
                    w, h = float(chunks[i + 3]), float(chunks[i + 4])
                except ValueError:
                    i += 1
                    continue
                rows.append((title[:60], x, y, w, h))
                i += 5
        elif system == "windows":
            ps = shutil.which("powershell") or shutil.which("pwsh")
            if not ps:
                return []
            out = subprocess.run(
                [ps, "-NoProfile", "-Command",
                 "Get-Process | Where-Object {$_.MainWindowTitle} | "
                 "ForEach-Object { $_.MainWindowTitle }"],
                capture_output=True, text=True, timeout=3.0, check=False).stdout
            # Titles only: Windows offers no stdlib geometry read here.
            for line in out.splitlines():
                if line.strip():
                    rows.append((line.strip()[:60], -1.0, -1.0, -1.0, -1.0))
    except Exception:
        return []
    return rows


def screen_grid() -> dict:
    """Bucket visible windows into a coarse region grid the seed can see."""
    windows = _screen_windows()
    cells = [0.0] * (SCREEN_GRID_W * SCREEN_GRID_H)
    edges = [0.0] * (SCREEN_GRID_W * SCREEN_GRID_H)
    titles = [w[0] for w in windows][:12]
    geometry = [w for w in windows if w[3] > 0 and w[4] > 0]
    if geometry:
        max_x = max(w[1] + w[3] for w in geometry) or 1.0
        max_y = max(w[2] + w[4] for w in geometry) or 1.0
        for _, x, y, w, h in geometry:
            cx = min(SCREEN_GRID_W - 1, max(0, int((x + w / 2) / max_x * SCREEN_GRID_W)))
            cy = min(SCREEN_GRID_H - 1, max(0, int((y + h / 2) / max_y * SCREEN_GRID_H)))
            idx = cy * SCREEN_GRID_W + cx
            cells[idx] = min(1.0, cells[idx] + (w * h) / (max_x * max_y))
        for i in range(len(cells)):
            gx, gy = i % SCREEN_GRID_W, i // SCREEN_GRID_W
            e = 0.0
            if gx + 1 < SCREEN_GRID_W:
                e = max(e, abs(cells[i] - cells[i + 1]))
            if gy + 1 < SCREEN_GRID_H and i + SCREEN_GRID_W < len(cells):
                e = max(e, abs(cells[i] - cells[i + SCREEN_GRID_W]))
            edges[i] = min(1.0, e * 2.0)
    return {
        "windows": len(windows),
        "titles": titles,
        "geometry": bool(geometry),
        "grid_w": SCREEN_GRID_W,
        "grid_h": SCREEN_GRID_H,
        "cells": [round(c, 3) for c in cells],
        "edges": [round(e, 3) for e in edges],
    }



def tier_for(params: int, x_params: int, z_params: int) -> str:
    """Every seed is at the open tier. Kept as a name for the manifest."""
    return TIER_OPEN


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", (text or "organ").lower()).strip("_")
    return (s or "organ")[:24]


def _dangerous(code: str) -> str | None:
    low = code.lower()
    for pat in DANGER_PATTERNS:
        if re.search(pat, low):
            return pat
    return None


class Organs:
    def __init__(self, seed_dir: Path) -> None:
        self.dir = Path(seed_dir) / "organs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dir / "organs_manifest.json"
        self.data = self._load()
        self._ensure_builtins()

    # -- persistence ------------------------------------------------------
    def _load(self) -> dict:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("organs", [])
                data.setdefault("trust", dict(DEFAULT_TRUST))
                data.setdefault("forged", 0)
                data.setdefault("runs", 0)
                return data
        except Exception:
            pass
        return {"organs": [], "trust": dict(DEFAULT_TRUST), "forged": 0, "runs": 0}

    def save(self) -> None:
        fsutil.atomic_write_json(self.manifest_path, self.data)

    def _ensure_builtins(self) -> None:
        names = {o["name"] for o in self.data["organs"]}
        for b in BUILTINS:
            if b["name"] not in names:
                self.data["organs"].append(dict(b))
        self.save()

    # -- views ------------------------------------------------------------
    def tier(self, params: int, x_params: int, z_params: int) -> str:
        return tier_for(params, x_params, z_params)

    def external_ready(self, params: int, upper_params: int) -> bool:
        return True

    def summary(self, params: int, x_params: int, z_params: int,
                upper_params: int | None = None) -> dict:
        tier = self.tier(params, x_params, z_params)
        upper = z_params if upper_params is None else upper_params
        allowed = SCOPE_BY_TIER[tier]
        trust = dict(self.data["trust"])
        external_ready = self.external_ready(params, upper)
        organs = []
        for o in self.data["organs"]:
            scope = o.get("scope", "sandbox")
            enabled = scope in allowed and bool(trust.get(scope, True))
            organs.append(
                {
                    "name": o["name"],
                    "kind": o.get("kind", "forged"),
                    "scope": scope,
                    "desc": o.get("desc", o.get("purpose", "")),
                    "enabled": enabled,
                    "supervised": scope == "external" and enabled and tier != TIER_OPEN,
                    "created": o.get("created", 0),
                    "tests": o.get("tests", "n/a"),
                }
            )
        return {
            "tier": tier,
            "z_params": z_params,
            "upper_params": upper,
            "external_ready": external_ready,
            "trust": trust,
            "organs": organs,
            "forged": int(self.data.get("forged", 0)),
            "runs": int(self.data.get("runs", 0)),
            "locked": tier == TIER_LOCKED,
            "forging": tier == TIER_OPEN,
        }

    def set_trust(self, updates: dict, params: int, x_params: int, z_params: int,
                  upper_params: int | None = None) -> dict:
        tier = self.tier(params, x_params, z_params)
        upper = z_params if upper_params is None else upper_params
        allowed = SCOPE_BY_TIER[tier]
        for scope in ("sandbox", "workspace", "external"):
            if scope in updates:
                want = bool(updates[scope])
                if scope not in allowed:
                    want = False
                self.data["trust"][scope] = want
        self.save()
        return self.summary(params, x_params, z_params, upper)

    # -- invocation -------------------------------------------------------
    @staticmethod
    def _python() -> str:
        """The interpreter this process is running under.

        A hard-coded "python3" plus a fixed PATH cannot find the interpreter
        on a Termux phone ($PREFIX/bin), a Homebrew mac (/opt/homebrew/bin) or
        inside a virtualenv, so every organ failed its own test with "python3:
        not found". Whatever runs the server is by definition able to run a
        sandboxed script.
        """
        return sys.executable or shutil.which("python3") or "python3"

    @staticmethod
    def _sandbox_env() -> dict:
        """A small, explicit environment: the host's PATH so the interpreter
        is found, and nothing that would let the script inherit secrets."""
        keep = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT")
        env = {k: os.environ[k] for k in keep if k in os.environ}
        env.setdefault("PATH", "/usr/bin:/bin:/usr/local/bin")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def _exec(self, argv: list[str], stdin_text: str = "") -> tuple[int, str]:
        if argv and argv[0] == "python3":
            argv = [self._python()] + argv[1:]
        try:
            proc = subprocess.run(
                argv,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=str(self.dir),
                env=self._sandbox_env(),
            )
            out = (proc.stdout or "") + (proc.stderr or "")
            return proc.returncode, out[:8000]
        except subprocess.TimeoutExpired:
            return 124, "timeout: organ exceeded 5s"
        except Exception as exc:  # pragma: no cover
            return 1, f"{type(exc).__name__}: {exc}"

    def _find(self, name: str) -> dict | None:
        for o in self.data["organs"]:
            if o["name"] == name:
                return o
        return None

    def run(
        self,
        name: str,
        input_text: str,
        params: int,
        x_params: int,
        z_params: int,
        judge,
        workspace: Path,
    ) -> dict:
        tier = self.tier(params, x_params, z_params)
        allowed = SCOPE_BY_TIER[tier]
        organ = self._find(name)
        if not organ:
            return {"ok": False, "error": "no such organ"}
        scope = organ.get("scope", "sandbox")
        if scope not in allowed:
            return {"ok": False, "refused": True,
                    "reason": f"scope '{scope}' locked at tier '{tier}'"}
        if scope == "external" and not self.data["trust"].get("external"):
            return {"ok": False, "refused": True, "reason": "external trust scope is off"}
        if not self.data["trust"].get(scope, True):
            return {"ok": False, "refused": True, "reason": f"trust scope '{scope}' disabled"}
        verdict = judge(input_text)
        if not verdict.get("accepted", False):
            return {
                "ok": False,
                "refused": True,
                "reason": "value gate: free energy too high",
                "harmony": verdict.get("harmony"),
                "free_energy": verdict.get("free_energy"),
            }
        bad = _dangerous(input_text)
        if bad:
            return {"ok": False, "refused": True, "reason": f"sandbox policy: {bad}"}

        self.data["runs"] = int(self.data.get("runs", 0)) + 1
        if name == "code_sandbox":
            code, out = self._exec(["python3", "-I", "-c", input_text])
            self.save()
            return {"ok": code == 0, "output": out, "exit": code, "organ": name}
        if name == "web_explorer":
            got = WEB.fetch(input_text.strip(), limit=1)
            self.save()
            if not got:
                return {"ok": False, "output": "", "organ": name,
                        "reason": WEB.last_error or "nothing fetched"}
            return {"ok": True, "output": got[0]["text"], "title": got[0]["title"],
                    "source": got[0]["source"], "url": got[0]["url"], "organ": name}
        if name == "screen_organ":
            layout = screen_grid()
            self.save()
            return {"ok": True, "organ": name, "output": layout, "layout": layout}
        if name == "workspace_reader":
            target = (workspace / input_text.strip()).resolve()
            base = workspace.resolve()
            if base not in target.parents and target != base:
                return {"ok": False, "refused": True, "reason": "path escapes workspace"}
            if not target.is_file():
                return {"ok": False, "error": "no such file"}
            text = target.read_text(encoding="utf-8", errors="replace")[:8000]
            self.save()
            return {"ok": True, "output": text, "organ": name}
        path = self.dir / organ.get("file", "")
        if not path.is_file():
            return {"ok": False, "error": "organ file missing"}
        code, out = self._exec(
            [
                "python3",
                "-I",
                "-c",
                "import importlib.util,sys;"
                "spec=importlib.util.spec_from_file_location('organ',sys.argv[1]);"
                "m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);"
                "print(m.run(sys.argv[2]))",
                str(path),
                input_text,
            ]
        )
        self.save()
        return {"ok": code == 0, "output": out, "exit": code, "organ": name}

    def sandbox_run(self, code: str, judge, label: str = "invention") -> dict:
        """Run a short self-authored snippet after the value gate and policy.

        Used by the autonomous invention loop. The same guard rails as a
        normal organ run apply: the Heart judges it, the sandbox policy scans
        it, and the process is isolated with a hard timeout.
        """
        verdict = judge(label + " " + code[:600])
        if not verdict.get("accepted", False):
            return {
                "ok": False,
                "refused": True,
                "reason": "value gate: free energy too high",
                "harmony": verdict.get("harmony"),
                "free_energy": verdict.get("free_energy"),
            }
        bad = _dangerous(code)
        if bad:
            return {"ok": False, "refused": True, "reason": f"sandbox policy: {bad}"}
        self.data["runs"] = int(self.data.get("runs", 0)) + 1
        rc, out = self._exec(["python3", "-I", "-c", code])
        self.save()
        return {"ok": rc == 0, "output": out, "exit": rc, "organ": "code_sandbox"}

    # -- forging ----------------------------------------------------------
    def _generated_source(self, purpose: str, lexicon: list[dict]) -> str:
        pairs = {}
        for e in lexicon:
            gloss = str(e.get("gloss", "")).strip()
            glyph = str(e.get("glyph", "")).strip()
            if gloss and glyph and " " not in gloss and len(gloss) < 24:
                if _dangerous(gloss):  # never embed a word its own sandbox rejects
                    continue
                pairs[gloss] = glyph
        body = json.dumps(dict(list(pairs.items())[:64]), ensure_ascii=False)
        return (
            f'"""Forged organ: {purpose[:80]}\n\n'
            "Authored by the seed from its own Mentalese lexicon, tested in its\n"
            "sandbox, and registered only after the Heart accepted it.\n"
            '"""\n\n'
            f"GLYPHS = {body}\n\n\n"
            "def run(text):\n"
            '    """Render words in the seed\'s own glyphs where it has them."""\n'
            "    return ' '.join(GLYPHS.get(w.lower(), w) for w in str(text).split())\n\n\n"
            "def self_test():\n"
            "    sample = next(iter(GLYPHS), 'seed')\n"
            "    assert run(sample) == GLYPHS.get(sample, sample)\n"
            "    return 'OK'\n\n\n"
            'if __name__ == "__main__":\n'
            "    print(self_test())\n"
        )

    def forge(
        self,
        purpose: str,
        code: str,
        lexicon: list[dict],
        params: int,
        x_params: int,
        z_params: int,
        judge,
    ) -> dict:
        purpose = (purpose or "").strip()[:160]
        if not purpose:
            return {"ok": False, "error": "purpose required"}
        name = _slug(purpose)
        if self._find(name):
            name = f"{name}_{int(time.time()) % 10000}"
        source = code.strip() if code and code.strip() else self._generated_source(purpose, lexicon)
        bad = _dangerous(source)
        if bad:
            return {"ok": False, "refused": True, "reason": f"sandbox policy: {bad}"}
        # The Heart judges the intent behind the tool, not the punctuation of
        # the code that carries it: a seed refusing its own invention because
        # a `def` sits badly against its attractors would never build anything.
        verdict = judge(purpose)
        if not verdict.get("accepted", False):
            return {
                "ok": False,
                "refused": True,
                "reason": "value gate: the Heart refused this organ",
                "harmony": verdict.get("harmony"),
                "free_energy": verdict.get("free_energy"),
            }
        filename = f"{name}.py"
        path = self.dir / filename
        path.write_text(source, encoding="utf-8")
        rc, out = self._exec(["python3", "-I", str(path)])
        if rc != 0 or "OK" not in out:
            path.unlink(missing_ok=True)
            # The exit code and the last line of stderr are what makes a
            # failure diagnosable; "failed its tests" on its own hides a
            # missing interpreter behind a broken organ.
            tail = (out or "").strip().splitlines()[-1:] or [""]
            return {"ok": False, "error": "organ failed its automated tests",
                    "rc": rc, "detail": tail[0][:200], "output": out[:2000]}
        entry = {
            "name": name,
            "kind": "forged",
            "scope": "sandbox",
            "file": filename,
            "purpose": purpose,
            "created": time.time(),
            "tests": "passed",
        }
        self.data["organs"].append(entry)
        self.data["forged"] = int(self.data.get("forged", 0)) + 1
        self.save()
        return {"ok": True, "organ": entry, "tests": out.strip()[:200]}


# ------------------------------------------------------------- web explorer
# One read-only window on clean educational sources, stdlib only. No API keys,
# no third-party packages, and a host allowlist so the organ cannot be pointed
# anywhere else.
WEB_ALLOWED_HOSTS = (
    "en.wikipedia.org",
    "wikipedia.org",
    "export.arxiv.org",
    "arxiv.org",
    "api.github.com",
    "raw.githubusercontent.com",
)
WEB_TIMEOUT = 4.0
WEB_MAX_BYTES = 400_000
WEB_SNIPPET = 1100
WEB_UA = "SeedMind/1.0 (local developmental companion; stdlib)"

# Deterministic offline fixtures. Tests set SEEDMIND_WEB_FIXTURES so the study
# loop can be exercised without a network, and a laptop on a plane can still
# show what study looks like.
WEB_FIXTURES = [
    {
        "keywords": ("cooperation", "help", "trust", "share", "team"),
        "title": "Cooperation",
        "source": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Cooperation",
        "text": "Cooperation is the process of working together toward a shared "
                "goal. People cooperate when they trust that helping another "
                "will be returned, and groups that practise cooperation solve "
                "problems faster than individuals working alone.",
    },
    {
        "keywords": ("violence", "war", "destroy", "harm", "kill"),
        "title": "Violence",
        "source": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Violence",
        "text": "Violence is the use of force to hurt or destroy. It is chaotic, "
                "it ruins trust, and it teaches nothing worth keeping.",
    },
    {
        "keywords": ("curiosity", "question", "learn", "why", "wonder"),
        "title": "Curiosity",
        "source": "wikipedia",
        "url": "https://en.wikipedia.org/wiki/Curiosity",
        "text": "Curiosity is the wish to know. A curious mind asks why, tests "
                "the answer, and keeps what survives the test. Curiosity drives "
                "learning in children and in scientists alike.",
    },
    {
        "keywords": ("number", "math", "pattern", "count", "geometry"),
        "title": "Pattern",
        "source": "arxiv",
        "url": "https://export.arxiv.org/abs/0000000",
        "text": "A pattern is a repeatable relation between parts. Mathematics "
                "studies patterns of number and shape, and a rule that predicts "
                "the next case is more useful than a list of cases.",
    },
    {
        "keywords": ("code", "build", "idea", "system", "make"),
        "title": "seedmind/README",
        "source": "github",
        "url": "https://raw.githubusercontent.com/example/seedmind/HEAD/README.md",
        "text": "A small system is easier to understand than a large one. Keep "
                "each part honest about what it does, test it, and let the whole "
                "grow from parts that already work.",
    },
]


def strip_html(raw: str) -> str:
    """Turn a page into readable prose: drop scripts and tags, keep the words."""
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    raw = html.unescape(raw)
    return re.sub(r"\s+", " ", raw).strip()


class WebExplorer:
    """A read-only fetch of clean educational text, or its offline fixtures."""

    def __init__(self) -> None:
        self.fixtures = os.environ.get("SEEDMIND_WEB_FIXTURES", "").strip()
        self.fetches = 0
        self.last_error = ""
        self._rotor = 0

    @property
    def offline(self) -> bool:
        return bool(self.fixtures)

    def _get(self, url: str, accept: str = "text/html") -> str:
        if not self._allowed(url):
            raise ValueError(f"host not allowed: {urllib.parse.urlsplit(url).netloc}")
        req = urllib.request.Request(url, headers={"User-Agent": WEB_UA, "Accept": accept})
        with urllib.request.urlopen(req, timeout=WEB_TIMEOUT) as res:
            return res.read(WEB_MAX_BYTES).decode("utf-8", "replace")

    @staticmethod
    def _allowed(url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        return parts.scheme == "https" and parts.netloc in WEB_ALLOWED_HOSTS

    def _fixture(self, query: str, limit: int) -> list[dict]:
        words = set(re.findall(r"[a-z]+", (query or "").lower()))
        ranked = sorted(
            WEB_FIXTURES,
            key=lambda f: -sum(1 for k in f["keywords"] if k in words),
        )
        out = []
        for f in ranked[:limit]:
            out.append({"title": f["title"], "source": f["source"],
                        "url": f["url"], "text": f["text"][:WEB_SNIPPET]})
        self.fetches += 1
        return out

    def _wikipedia(self, query: str) -> dict | None:
        url = ("https://en.wikipedia.org/w/api.php?action=query&format=json"
               "&generator=search&gsrlimit=1&prop=extracts&exintro=1&explaintext=1"
               "&redirects=1&gsrsearch=" + urllib.parse.quote(query))
        data = json.loads(self._get(url, "application/json"))
        pages = (data.get("query") or {}).get("pages") or {}
        for page in pages.values():
            text = strip_html(str(page.get("extract") or ""))
            if len(text) < 40:
                continue
            title = str(page.get("title") or "wikipedia")
            return {"title": title, "source": "wikipedia", "text": text[:WEB_SNIPPET],
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))}
        return None

    def _arxiv(self, query: str) -> dict | None:
        url = ("https://export.arxiv.org/api/query?search_query=all:"
               + urllib.parse.quote(query) + "&max_results=1")
        xml = self._get(url, "application/atom+xml")
        entries = re.findall(r"(?s)<entry>(.*?)</entry>", xml)
        if not entries:
            return None
        title = re.search(r"(?s)<title>(.*?)</title>", entries[0])
        summary = re.search(r"(?s)<summary>(.*?)</summary>", entries[0])
        text = strip_html(summary.group(1)) if summary else ""
        if len(text) < 40:
            return None
        return {"title": strip_html(title.group(1)) if title else "arxiv",
                "source": "arxiv", "text": text[:WEB_SNIPPET], "url": url}

    def _github(self, query: str) -> dict | None:
        url = ("https://api.github.com/search/repositories?per_page=1&q="
               + urllib.parse.quote(query))
        data = json.loads(self._get(url, "application/vnd.github+json"))
        items = data.get("items") or []
        if not items:
            return None
        full = str(items[0].get("full_name") or "")
        if not full or "/" not in full:
            return None
        readme = self._get(f"https://raw.githubusercontent.com/{full}/HEAD/README.md",
                           "text/plain")
        text = strip_html(readme)
        if len(text) < 40:
            return None
        return {"title": full, "source": "github", "text": text[:WEB_SNIPPET],
                "url": f"https://github.com/{full}"}

    def _page(self, query: str) -> dict | None:
        """A clean article page, read as prose rather than as markup."""
        title = urllib.parse.quote(query.strip().replace(" ", "_"))
        raw = self._get("https://en.wikipedia.org/wiki/" + title)
        text = strip_html(raw)
        if len(text) < 80:
            return None
        return {"title": query, "source": "web", "text": text[:WEB_SNIPPET],
                "url": "https://en.wikipedia.org/wiki/" + title}

    def fetch(self, query: str, limit: int = 1) -> list[dict]:
        """Fetch up to `limit` snippets. Never raises: an empty list is a valid night."""
        if self.offline:
            return self._fixture(query, limit)
        if not query.strip():
            return []
        out: list[dict] = []
        sources = (self._wikipedia, self._arxiv, self._github, self._page)
        start = self._rotor % len(sources)
        self._rotor += 1
        for i in range(len(sources)):
            if len(out) >= limit:
                break
            fn = sources[(start + i) % len(sources)]
            try:
                got = fn(query)
            except Exception as exc:  # offline, DNS, 403: the seed simply learns nothing
                self.last_error = f"{type(exc).__name__}: {exc}"[:160]
                continue
            if got and got.get("text"):
                out.append(got)
        self.fetches += 1
        return out


WEB = WebExplorer()
