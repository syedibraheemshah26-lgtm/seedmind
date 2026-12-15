"""Maturity-gated organ system.

A seed does not get powerful self-modifying tools before it can judge them.

* Womb (params < X): every external organ is locked. Pure nurture.
* Childhood and Academy (X <= params < Z): read-only sandbox organs only - a
  Python sandbox with a hard timeout and a read-only workspace reader. Forging
  new organs is strictly disabled.
* Graduated (params >= Z): the seed may author, test, value-gate and register
  new organs in its own manifest.

Every invocation passes through the Heart's active-inference judge first, and
every decision is written to the seed's Autonomous Choices log.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

TIER_LOCKED = "locked"
TIER_SANDBOX = "sandbox"
TIER_OPEN = "open"

DEFAULT_TRUST = {"sandbox": True, "workspace": True, "external": False}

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
]


def tier_for(params: int, x_params: int, z_params: int) -> str:
    if params >= z_params:
        return TIER_OPEN
    if params >= x_params:
        return TIER_SANDBOX
    return TIER_LOCKED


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
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def _ensure_builtins(self) -> None:
        names = {o["name"] for o in self.data["organs"]}
        for b in BUILTINS:
            if b["name"] not in names:
                self.data["organs"].append(dict(b))
        self.save()

    # -- views ------------------------------------------------------------
    def tier(self, params: int, x_params: int, z_params: int) -> str:
        return tier_for(params, x_params, z_params)

    def summary(self, params: int, x_params: int, z_params: int) -> dict:
        tier = self.tier(params, x_params, z_params)
        allowed = SCOPE_BY_TIER[tier]
        trust = dict(self.data["trust"])
        organs = []
        for o in self.data["organs"]:
            organs.append(
                {
                    "name": o["name"],
                    "kind": o.get("kind", "forged"),
                    "scope": o.get("scope", "sandbox"),
                    "desc": o.get("desc", o.get("purpose", "")),
                    "enabled": o.get("scope", "sandbox") in allowed
                    and (o.get("scope") != "external" or trust.get("external", False)),
                    "created": o.get("created", 0),
                    "tests": o.get("tests", "n/a"),
                }
            )
        return {
            "tier": tier,
            "z_params": z_params,
            "trust": trust,
            "organs": organs,
            "forged": int(self.data.get("forged", 0)),
            "runs": int(self.data.get("runs", 0)),
            "locked": tier == TIER_LOCKED,
            "forging": tier == TIER_OPEN,
        }

    def set_trust(self, updates: dict, params: int, x_params: int, z_params: int) -> dict:
        tier = self.tier(params, x_params, z_params)
        allowed = SCOPE_BY_TIER[tier]
        for scope in ("sandbox", "workspace", "external"):
            if scope in updates:
                want = bool(updates[scope])
                if scope not in allowed:
                    want = False
                self.data["trust"][scope] = want
        self.save()
        return self.summary(params, x_params, z_params)

    # -- invocation -------------------------------------------------------
    def _exec(self, argv: list[str], stdin_text: str = "") -> tuple[int, str]:
        try:
            proc = subprocess.run(
                argv,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=TIMEOUT,
                cwd=str(self.dir),
                env={"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONIOENCODING": "utf-8"},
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
        tier = self.tier(params, x_params, z_params)
        if tier != TIER_OPEN:
            return {
                "ok": False,
                "locked": True,
                "reason": f"organ forging unlocks at Z ({z_params} params); tier is '{tier}'",
            }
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
        verdict = judge(purpose + " " + source)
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
            return {"ok": False, "error": "organ failed its automated tests", "output": out[:2000]}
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
