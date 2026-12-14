#!/usr/bin/env python3
"""SeedMind local server: zero-dependency HTTP + SSE on 127.0.0.1:8430.

The Python layer owns seeds, corpora, the developmental schedule and the UI.
All brain work happens in bin/seedmind-core over a JSONL pipe.
"""
from __future__ import annotations

import io
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import organs  # noqa: E402
import pathway  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))
SEEDS_DIR = RUNTIME / "seeds"
CORE = ROOT / "bin" / "seedmind-core"
HOST = os.environ.get("SEEDMIND_HOST", "127.0.0.1")
PORT = int(os.environ.get("SEEDMIND_PORT", "8430"))
# Developmental arc: 1M seed -> 50B womb exit -> 1T graduation.
DEFAULT_X = int(os.environ.get("SEEDMIND_X_PARAMS", "50000000000"))
DEFAULT_XY = int(os.environ.get("SEEDMIND_XY_PARAMS", "1000000000000"))
DEFAULT_Z = int(os.environ.get("SEEDMIND_Z_PARAMS", "1000000000000"))
TEST_MODE = os.environ.get("SEEDMIND_TEST_MODE", "0") == "1"
AUTO_GROW = os.environ.get("SEEDMIND_AUTOGROW", "1") == "1"
BATCH = int(os.environ.get("SEEDMIND_BATCH", "6"))

STAGE_META = {
    0: ("womb", "\U0001f95a", "Protected nurture"),
    1: ("pathway", "\U0001f331", "Guided Pathway"),
    2: ("graduated", "\u2728", "Graduated companion"),
}

MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".mmap": "application/octet-stream",
    ".zip": "application/zip",
}


def now() -> float:
    return time.time()


def log(msg: str) -> None:
    print(f"[seedmind] {msg}", flush=True)


# --------------------------------------------------------------- event bus
class Bus:
    def __init__(self) -> None:
        self._subs: dict[str, list[queue.Queue]] = {}
        self._lock = threading.Lock()

    def subscribe(self, sid: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.setdefault(sid, []).append(q)
        return q

    def unsubscribe(self, sid: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subs.get(sid, [])
            if q in subs:
                subs.remove(q)
            if not subs:
                self._subs.pop(sid, None)

    def emit(self, sid: str, kind: str, data: dict) -> None:
        item = {"kind": kind, "data": data, "t": now()}
        with self._lock:
            subs = list(self._subs.get(sid, []))
        for q in subs:
            try:
                q.put_nowait(item)
            except queue.Full:
                pass


BUS = Bus()


# ------------------------------------------------------------- core client
class CoreError(RuntimeError):
    pass


class Core:
    """One seedmind-core process speaking JSONL over stdin/stdout."""

    def __init__(self, state_path: Path, seed: int) -> None:
        self.state_path = state_path
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(state_path), "--seed", str(seed), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lock = threading.RLock()

    def alive(self) -> bool:
        return self.proc.poll() is None

    def call(self, **payload) -> dict:
        with self.lock:
            if not self.alive():
                err = ""
                try:
                    err = self.proc.stderr.read() if self.proc.stderr else ""
                except Exception:
                    pass
                raise CoreError(f"core process is not running: {err[:300]}")
            assert self.proc.stdin and self.proc.stdout
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise CoreError("core closed the pipe")
            out = json.loads(line)
            if not out.get("ok", False):
                raise CoreError(str(out.get("error", "core error")))
            return out

    def close(self) -> None:
        try:
            if self.alive():
                self.call(cmd="quit")
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=2)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


# -------------------------------------------------------------------- seed
class Seed:
    def __init__(self, sid: str, meta: dict) -> None:
        self.id = sid
        self.dir = SEEDS_DIR / sid
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "creations").mkdir(exist_ok=True)
        self.meta = meta
        self.core: Core | None = None
        self.lock = threading.RLock()
        self._last_config = None
        self._last_sleep_emit = 0.0
        self._tick = 0
        self.organs = organs.Organs(self.dir)

    # -- persistence ------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / "seed_meta.json"

    @property
    def brain_path(self) -> Path:
        return self.dir / "brain.mmap"

    def save(self) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.meta_path)

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        with self.lock:
            if self.core and self.core.alive():
                return
            self.core = Core(self.brain_path, int(self.meta.get("seed_value", 1)))
            self._apply_config()

    def stop(self) -> None:
        with self.lock:
            if self.core:
                self.core.close()
                self.core = None

    def _apply_config(self) -> None:
        assert self.core
        cfg = (
            int(self.meta["x_params"]),
            int(self.meta["xy_params"]),
            round(float(self.meta.get("scaffolding", 1.0)), 3),
        )
        if cfg == self._last_config:
            return
        self.core.call(
            cmd="config",
            x_params=cfg[0],
            xy_params=cfg[1],
            scaffolding=cfg[2],
        )
        self._last_config = cfg

    def sync_from(self, st: dict) -> None:
        self.meta["params"] = int(st.get("params", self.meta.get("params", 0)))
        self.meta["stage"] = int(st.get("stage", self.meta.get("stage", 0)))
        self.meta["coined"] = int(st.get("coined_count", self.meta.get("coined", 0)))
        self.meta["lex_count"] = int(st.get("lex_count", self.meta.get("lex_count", 0)))
        self.meta["last_active"] = now()
        stage = self.meta["stage"]
        if stage != self.meta.get("milestone_stage", -1):
            self.meta.setdefault("milestones", []).append(
                {"t": now(), "stage": stage, "params": self.meta["params"]}
            )
            self.meta["milestone_stage"] = stage
            BUS.emit(
                self.id,
                "stage",
                {"stage": stage, "name": STAGE_META[stage][0], "params": self.meta["params"]},
            )
        self.save()

    # -- organ gates ------------------------------------------------------
    def judge(self, text: str) -> dict:
        with self.lock:
            self.start()
            return self.core.call(cmd="judge", text=text[:4000])  # type: ignore[union-attr]

    def organ_view(self) -> dict:
        return self.organs.summary(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta.get("z_params", DEFAULT_Z)),
        )

    def refresh_scaffolding(self) -> float:
        level = pathway.scaffolding_level(
            int(self.meta.get("params", 0)),
            int(self.meta["x_params"]),
            int(self.meta["xy_params"]),
        )
        self.meta["scaffolding"] = level
        return level

    # -- actions ----------------------------------------------------------
    def status(self) -> dict:
        with self.lock:
            self.start()
            self.refresh_scaffolding()
            self._apply_config()
            st = self.core.call(cmd="status")  # type: ignore[union-attr]
            self.sync_from(st)
            return st

    def chat(self, text: str) -> dict:
        with self.lock:
            self.start()
            self.refresh_scaffolding()
            self._apply_config()
            r = self.core.call(cmd="perceive", text=text)  # type: ignore[union-attr]
            self.sync_from(r)
            self.log_choice(text, bool(r["accepted"]), "conversation", r.get("thought", ""))
            if not r["accepted"]:
                BUS.emit(self.id, "choice", {"topic": text[:80], "accepted": False,
                                             "reason": "declined in conversation"})
            return r

    def sleep(self) -> dict:
        with self.lock:
            self.start()
            self._apply_config()
            r = self.core.call(cmd="sleep")  # type: ignore[union-attr]
            self.sync_from(r)
            self.write_lexicon()
            self.meta["last_thought"] = r.get("reply", "")
            self.save()
            BUS.emit(self.id, "sleep", {"thought": r.get("reply", ""),
                                        "coined": r.get("coined_symbols", []),
                                        "params": r.get("params", 0)})
            return r

    def greet(self) -> dict:
        with self.lock:
            self.start()
            r = self.core.call(cmd="greet")  # type: ignore[union-attr]
            self.sync_from(r)
            self.meta["last_greeting"] = r.get("reply", "")
            self.save()
            return r

    def lexicon(self, limit: int = 80) -> dict:
        with self.lock:
            self.start()
            return self.core.call(cmd="lexicon", limit=limit)  # type: ignore[union-attr]

    def write_lexicon(self) -> None:
        """Mirror the lexicon to a human-readable file next to the brain."""
        try:
            lex = self.lexicon(limit=10_000)
        except CoreError:
            return
        lines = ["# SeedMind Mentalese lexicon", "# id|glyph|gloss|coined|uses|depth|valence"]
        for e in reversed(lex.get("lexicon", [])):
            gloss = str(e["gloss"]).replace("|", "/")
            lines.append(
                f"{e['id']}|{e['glyph']}|{gloss}|{e['coined']}|{e['uses']}|{e['depth']}|{e['valence']}"
            )
        (self.dir / "mentalese.lex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def log_choice(self, text: str, accepted: bool, source: str, reason: str = "") -> None:
        choice = {
            "t": now(),
            "topic": " ".join(text.split())[:110],
            "accepted": bool(accepted),
            "source": source,
            "reason": reason[:160],
        }
        choices = self.meta.setdefault("choices", [])
        choices.append(choice)
        del choices[:-200]
        BUS.emit(self.id, "choice", choice)

    def feed(self, kind: str, count: int) -> dict:
        docs = pathway.WOMB_DOCS if kind == "womb" else pathway.PATHWAY_DOCS
        if not docs:
            return {"fed": 0}
        fed = 0
        blocked = 0
        declined = 0
        with self.lock:
            self.start()
            for _ in range(count):
                key = "cursor_" + kind
                idx = int(self.meta.get(key, 0)) % len(docs)
                self.meta[key] = idx + 1
                doc = docs[idx]
                stage = int(self.meta.get("stage", 0))
                scaf = self.refresh_scaffolding()
                verdict = pathway.filter_doc(doc["text"], stage, scaf)
                if verdict["verdict"] == "blocked":
                    blocked += 1
                    self.log_choice(doc["text"], False, kind, verdict["hint"] or "blocked")
                    continue
                r = self.core.call(cmd="nurture", text=doc["text"])  # type: ignore[union-attr]
                fed += 1
                self.sync_from(r)
                reason = verdict["hint"] or (
                    "own judgment" if stage >= 2 else ("scaffolded" if scaf > 0 else "")
                )
                if not r["accepted"]:
                    declined += 1
                self.log_choice(doc["text"], bool(r["accepted"]), kind, reason)
            self.save()
        return {"fed": fed, "blocked": blocked, "declined": declined}

    def feed_auto(self, count: int) -> dict:
        """Feed from the blended curriculum: womb -> 80/20 -> pathway ramp."""
        params = int(self.meta.get("params", 0))
        x = int(self.meta["x_params"])
        xy = int(self.meta["xy_params"])
        plan = pathway.blend_plan(params, x, xy)
        fed = blocked = declined = 0
        with self.lock:
            self.start()
            for _ in range(count):
                cursor = int(self.meta.get("blend_cursor", 0))
                self.meta["blend_cursor"] = cursor + 1
                roll = (cursor % 1000) / 1000.0
                acc = 0.0
                source = plan[0]["source"]
                complexity = plan[0]["complexity"]
                for step in plan:
                    acc += step["weight"]
                    if roll <= acc:
                        source = step["source"]
                        complexity = step["complexity"]
                        break
                key = "cursor_" + source
                idx = int(self.meta.get(key, 0))
                self.meta[key] = idx + 1
                doc = pathway.pick_doc(source, complexity, idx)
                if not doc:
                    continue
                stage = int(self.meta.get("stage", 0))
                scaf = self.refresh_scaffolding()
                verdict = pathway.filter_doc(doc["text"], stage, scaf)
                if verdict["verdict"] == "blocked":
                    blocked += 1
                    self.log_choice(doc["text"], False, source, verdict["hint"] or "blocked")
                    continue
                r = self.core.call(cmd="nurture", text=doc["text"])  # type: ignore[union-attr]
                fed += 1
                self.sync_from(r)
                reason = verdict["hint"] or (
                    "own judgment" if stage >= 2 else ("scaffolded" if scaf > 0 else "")
                )
                if not r["accepted"]:
                    declined += 1
                self.log_choice(doc["text"], bool(r["accepted"]), source, reason)
            self.save()
        return {"fed": fed, "blocked": blocked, "declined": declined, "plan": plan}

    def create_body(self) -> dict:
        with self.lock:
            self.start()
            body = self.core.call(cmd="body")  # type: ignore[union-attr]
            toy = self.core.call(cmd="toy")  # type: ignore[union-attr]
            created = now()
            stamp = int(created)
            entries = []
            for kind, html in (("body", body["html"]), ("toy", toy["html"])):
                name = f"{stamp}-{kind}.html"
                (self.dir / "creations" / name).write_text(html, encoding="utf-8")
                entry = {"id": f"{stamp}-{kind}", "kind": kind, "file": name,
                         "created": created, "mood": body.get("mood", "")}
                entries.append(entry)
            self.meta.setdefault("creations", []).extend(entries)
            self.meta["creations"] = self.meta["creations"][-24:]
            self.save()
            for e in entries:
                BUS.emit(self.id, "creation", e)
            return {"body": body["html"], "toy": toy["html"], "creations": entries,
                    "mood": body.get("mood", "")}

    def creation_html(self, name: str) -> str | None:
        safe = Path(name).name
        path = self.dir / "creations" / safe
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")

    def export_zip(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(self.dir.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(self.dir.parent))
        return buf.getvalue()

    # -- autonomous development -------------------------------------------
    def auto_step(self) -> None:
        if not AUTO_GROW or self.meta.get("paused"):
            return
        with self.lock:
            if not self.core or not self.core.alive():
                return
            st = self.core.call(cmd="status")
            self.sync_from(st)
            self.refresh_scaffolding()
            self._apply_config()
            stage = int(self.meta.get("stage", 0))
            self._tick += 1
            if stage < 2:
                self.feed_auto(BATCH)
            elif self._tick % 4 == 0:
                self.feed_auto(1)
            if float(st.get("sleep_pressure", 0.0)) > 0.82 and now() - self._last_sleep_emit > 30:
                self._last_sleep_emit = now()
                self.sleep()
            if self._tick % 3 == 0:
                BUS.emit(self.id, "growth", self.snapshot(st))

    def snapshot(self, st: dict | None = None) -> dict:
        if st is None:
            st = self.status()
        stage = int(self.meta.get("stage", 0))
        name, icon, blurb = STAGE_META.get(stage, STAGE_META[0])
        x = max(1, int(self.meta["x_params"]))
        xy = max(x + 1, int(self.meta["xy_params"]))
        params = int(self.meta.get("params", 0))
        progress = max(0.0, min(1.0, (params - 0) / float(xy)))
        return {
            "id": self.id,
            "name": self.meta.get("name", "seed"),
            "stage": stage,
            "stage_name": name,
            "stage_icon": icon,
            "stage_blurb": blurb,
            "params": params,
            "x_params": x,
            "xy_params": xy,
            "progress": progress,
            "x_progress": max(0.0, min(1.0, params / float(x))),
            "scaffolding": float(self.meta.get("scaffolding", 1.0)),
            "lex_count": int(st.get("lex_count", self.meta.get("lex_count", 0))),
            "coined_count": int(st.get("coined_count", self.meta.get("coined", 0))),
            "rule_count": int(st.get("rule_count", 0)),
            "episode_count": int(st.get("episode_count", 0)),
            "mood": st.get("mood", "curious"),
            "mood_id": int(st.get("mood_id", 0)),
            "harmony": float(st.get("harmony", 0.5)),
            "free_energy": float(st.get("free_energy", 0.5)),
            "curiosity": float(st.get("curiosity", 0.7)),
            "energy": float(st.get("energy", 0.7)),
            "sleep_pressure": float(st.get("sleep_pressure", 0.0)),
            "sleep_cycles": int(st.get("sleep_cycles", 0)),
            "wake_cycles": int(st.get("wake_cycles", 0)),
            "ticks": int(st.get("ticks", 0)),
            "dream": st.get("dream", ""),
            "n_neurons": int(st.get("n_neurons", 0)),
            "n_synapses": int(st.get("n_synapses", 0)),
            "branches": int(st.get("branches", 0)),
            "value_stability": float(st.get("value_stability", 0.5)),
            "values": st.get("values", []),
            "rss_kb": int(st.get("rss_kb", 0) or 0),
            "choices": self.meta.get("choices", [])[-40:],
            "milestones": self.meta.get("milestones", [])[-12:],
            "creations": self.meta.get("creations", [])[-12:],
            "last_thought": self.meta.get("last_thought", ""),
            "last_greeting": self.meta.get("last_greeting", ""),
            "auto_grow": AUTO_GROW,
            "paused": bool(self.meta.get("paused", False)),
            "running": bool(AUTO_GROW and not self.meta.get("paused", False)),
            "pathway": pathway.corpus_stats(),
            "age": int(st.get("age", 0)),
            "age_name": st.get("age_name", "infant"),
            "phrase_count": int(st.get("phrase_count", 0)),
            "amnesia_cycles": int(st.get("amnesia_cycles", 0)),
            "cortex": st.get("cortex", {"awake": False}),
            "cortex_awake": bool(st.get("cortex_awake", 0)),
            "organs": self.organ_view(),
            "z_params": int(self.meta.get("z_params", DEFAULT_Z)),
            "blend": pathway.blend_plan(int(self.meta.get("params", 0)), x, xy),
        }


# ----------------------------------------------------------------- manager
class Manager:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.seeds: dict[str, Seed] = {}
        SEEDS_DIR.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        for path in sorted(SEEDS_DIR.glob("*/seed_meta.json")):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                sid = meta.get("id") or path.parent.name
                self.seeds[sid] = Seed(sid, meta)
            except Exception as exc:  # pragma: no cover
                log(f"skip unreadable seed {path}: {exc}")

    def ensure_default(self) -> None:
        with self.lock:
            if not self.seeds:
                self.create("Sprout")

    def create(self, name: str) -> Seed:
        with self.lock:
            sid = uuid.uuid4().hex[:10]
            meta = {
                "id": sid,
                "name": (name or "Seed").strip()[:40] or "Seed",
                "created": now(),
                "seed_value": int.from_bytes(os.urandom(6), "big"),
                "x_params": DEFAULT_X,
                "xy_params": DEFAULT_XY,
                "z_params": DEFAULT_Z,
                "stage": 0,
                "params": 1_000_000,
                "scaffolding": 1.0,
                "coined": 0,
                "lex_count": 1,
                "choices": [],
                "milestones": [{"t": now(), "stage": 0, "params": 1_000_000}],
                "milestone_stage": 0,
                "creations": [],
                "cursor_womb": 0,
                "cursor_pathway": 0,
                "paused": False,
            }
            seed = Seed(sid, meta)
            seed.save()
            seed.start()
            self.seeds[sid] = seed
            log(f"created seed {sid} '{meta['name']}'")
            return seed

    def get(self, sid: str) -> Seed | None:
        with self.lock:
            return self.seeds.get(sid)

    def all(self) -> list[Seed]:
        with self.lock:
            return list(self.seeds.values())

    def rename(self, sid: str, name: str) -> Seed | None:
        seed = self.get(sid)
        if not seed:
            return None
        seed.meta["name"] = (name or "").strip()[:40] or seed.meta["name"]
        seed.save()
        return seed

    def delete(self, sid: str) -> bool:
        with self.lock:
            seed = self.seeds.pop(sid, None)
            if not seed:
                return False
            seed.stop()
            shutil.rmtree(seed.dir, ignore_errors=True)
            return True

    def close_all(self) -> None:
        for seed in self.all():
            seed.stop()


MANAGER = Manager()


# ------------------------------------------------------------ dev loop
def developer_loop() -> None:
    while True:
        time.sleep(2.5)
        try:
            for seed in MANAGER.all():
                try:
                    seed.auto_step()
                except Exception as exc:
                    log(f"auto_step {seed.id}: {exc}")
        except Exception as exc:  # pragma: no cover
            log(f"developer loop: {exc}")


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "SeedMind/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # quieter logs
        return

    # -- helpers ----------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _static(self, rel: str) -> None:
        base = WEB.resolve()
        path = (WEB / rel.lstrip("/")).resolve()
        if base not in path.parents and path != base:
            self._json(403, {"error": "forbidden"})
            return
        if not path.is_file():
            self._json(404, {"error": "not found"})
            return
        ctype = MIME.get(path.suffix, "application/octet-stream")
        self._send(200, path.read_bytes(), ctype)

    # -- routing ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = url.path
        query = parse_qs(url.query)
        try:
            if path in ("/", "/index.html"):
                self._static("index.html")
                return
            if path.startswith("/api/"):
                self._api_get(path, query)
                return
            self._static(path)
        except CoreError as exc:
            self._json(503, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            self._api_post(path, self._body())
        except CoreError as exc:
            self._json(503, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)", path)
        if not m:
            self._json(404, {"error": "not found"})
            return
        ok = MANAGER.delete(m.group(1))
        self._json(200 if ok else 404, {"ok": ok})

    def _api_get(self, path: str, query: dict) -> None:
        if path == "/api/health":
            self._json(200, {"ok": True, "core": str(CORE), "core_built": CORE.is_file(),
                             "port": PORT, "auto_grow": AUTO_GROW,
                             "test_mode": TEST_MODE,
                             "pathway": pathway.corpus_stats()})
            return
        if path == "/api/seeds":
            out = []
            for seed in MANAGER.all():
                stage = int(seed.meta.get("stage", 0))
                name, icon, _ = STAGE_META.get(stage, STAGE_META[0])
                out.append({
                    "id": seed.id, "name": seed.meta.get("name", "seed"),
                    "stage": stage, "stage_name": name, "stage_icon": icon,
                    "params": int(seed.meta.get("params", 0)),
                    "coined": int(seed.meta.get("coined", 0)),
                    "paused": bool(seed.meta.get("paused", False)),
                    "created": seed.meta.get("created", 0),
                    "last_active": seed.meta.get("last_active", 0),
                })
            self._json(200, {"seeds": out})
            return
        m = re.fullmatch(r"/api/seeds/([0-9a-f]+)/(state|lexicon|events|export|creations)(?:/(.+))?", path)
        if not m:
            self._json(404, {"error": "not found"})
            return
        sid, action, arg = m.group(1), m.group(2), m.group(3)
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
            return
        if action == "state":
            snap = seed.snapshot()
            if query.get("greet", ["0"])[0] == "1":
                snap["greeting"] = seed.greet().get("reply", "")
            self._json(200, snap)
            return
        if action == "lexicon":
            self._json(200, seed.lexicon(int(query.get("limit", ["80"])[0])))
            return
        if action == "creations":
            if arg:
                html = seed.creation_html(unquote(arg))
                if html is None:
                    self._json(404, {"error": "no such creation"})
                    return
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                           {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"})
                return
            self._json(200, {"creations": seed.meta.get("creations", [])})
            return
        if action == "export":
            data = seed.export_zip()
            self._send(200, data, "application/zip", {
                "Content-Disposition": f'attachment; filename="seedmind-{seed.id}.zip"'})
            return
        if action == "events":
            self._sse(sid)
            return
        self._json(404, {"error": "not found"})

    def _api_post(self, path: str, body: dict) -> None:
        if path == "/api/seeds":
            seed = MANAGER.create(str(body.get("name", "Seed")))
            self._json(200, {"ok": True, "id": seed.id, "name": seed.meta["name"]})
            return
        m = re.fullmatch(
            r"/api/seeds/([0-9a-f]+)/"
            r"(chat|sleep|config|nurture|body|rename|greet|pause|resume|cortexcap|advance|"
            r"organs/forge|organs/run|organs/trust)",
            path,
        )
        if not m:
            self._json(404, {"error": "not found"})
            return
        sid, action = m.group(1), m.group(2)
        seed = MANAGER.get(sid)
        if not seed:
            self._json(404, {"error": "no such seed"})
            return
        if action == "chat":
            text = str(body.get("text", "")).strip()
            if not text:
                self._json(400, {"error": "text required"})
                return
            r = seed.chat(text[:4000])
            self._json(200, r)
            return
        if action == "sleep":
            self._json(200, seed.sleep())
            return
        if action == "greet":
            self._json(200, seed.greet())
            return
        if action == "config":
            x = body.get("x_params")
            xy = body.get("xy_params")
            if x is not None:
                seed.meta["x_params"] = max(1_000_000, min(int(x), 2 * 10**12))
            if xy is not None:
                seed.meta["xy_params"] = max(2_000_000, min(int(xy), 4 * 10**12))
            z = body.get("z_params")
            if z is not None:
                seed.meta["z_params"] = max(2_000_000, min(int(z), 4 * 10**12))
            if seed.meta["xy_params"] <= seed.meta["x_params"]:
                seed.meta["xy_params"] = seed.meta["x_params"] + 1
            seed._last_config = None
            seed.save()
            seed.refresh_scaffolding()
            seed._apply_config()
            self._json(200, {"ok": True, "x_params": seed.meta["x_params"],
                             "xy_params": seed.meta["xy_params"],
                             "z_params": seed.meta.get("z_params", DEFAULT_Z),
                             "scaffolding": seed.meta["scaffolding"]})
            return
        if action == "nurture":
            kind = str(body.get("source", "womb"))
            count = max(1, min(int(body.get("docs", 1)), 64))
            if kind == "auto":
                self._json(200, seed.feed_auto(count))
            else:
                self._json(200, seed.feed(kind, count))
            return
        if action == "cortexcap":
            seed.start()
            seed.core.call(cmd="cortexcap", bytes=int(body.get("max_bytes", 512 * 1024 * 1024)))  # type: ignore[union-attr]
            seed.save()
            self._json(200, {"ok": True, "cortex": seed.snapshot().get("cortex", {})})
            return
        if action == "advance":
            if not TEST_MODE:
                self._json(403, {"error": "advance is only available with SEEDMIND_TEST_MODE=1"})
                return
            target = max(1_000_000, int(body.get("params", seed.meta.get("params", 0))))
            seed.start()
            st = seed.core.call(cmd="setparams", params=target)  # type: ignore[union-attr]
            seed.sync_from(st)
            seed.meta["params"] = target
            seed.refresh_scaffolding()
            seed._apply_config()
            seed.save()
            BUS.emit(sid, "stage", {"stage": seed.meta.get("stage", 0),
                                    "params": target})
            self._json(200, seed.snapshot(st))
            return
        if action == "organs/forge":
            purpose = str(body.get("purpose", "")).strip()
            code = str(body.get("code", "") or "")
            lex = seed.lexicon(limit=200).get("lexicon", [])
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            result = seed.organs.forge(purpose, code, lex, params, x, z, seed.judge)
            seed.log_choice(
                purpose or "organ",
                bool(result.get("ok")),
                "organ-forge",
                result.get("reason", "forged and tested"),
            )
            BUS.emit(sid, "organ", result)
            self._json(200 if result.get("ok") else 409, result)
            return
        if action == "organs/run":
            name = str(body.get("name", "")).strip()
            text = str(body.get("input", ""))
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            result = seed.organs.run(name, text, params, x, z, seed.judge, ROOT / "data")
            seed.log_choice(
                f"{name}: {text[:60]}",
                bool(result.get("ok")),
                "organ-run",
                result.get("reason", "ok"),
            )
            BUS.emit(sid, "organ", result)
            self._json(200, result)
            return
        if action == "organs/trust":
            params = int(seed.meta.get("params", 0))
            x = int(seed.meta["x_params"])
            z = int(seed.meta.get("z_params", DEFAULT_Z))
            view = seed.organs.set_trust(body, params, x, z)
            self._json(200, {"ok": True, "organs": view})
            return
        if action == "body":
            self._json(200, seed.create_body())
            return
        if action == "rename":
            MANAGER.rename(sid, str(body.get("name", "")))
            self._json(200, {"ok": True, "name": seed.meta["name"]})
            return
        if action in ("pause", "resume"):
            seed.meta["paused"] = action == "pause"
            seed.save()
            BUS.emit(sid, "paused" if seed.meta["paused"] else "resumed",
                     {"paused": seed.meta["paused"]})
            self._json(200, {"ok": True, "paused": seed.meta["paused"]})
            return
        self._json(404, {"error": "not found"})

    def _sse(self, sid: str) -> None:
        q = BUS.subscribe(sid)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            seed = MANAGER.get(sid)
            hello = {"kind": "hello", "data": {"seed": sid}, "t": now()}
            self.wfile.write(f"data: {json.dumps(hello)}\n\n".encode("utf-8"))
            self.wfile.flush()
            if seed:
                seed.refresh_scaffolding()
            while True:
                try:
                    item = q.get(timeout=12)
                except queue.Empty:
                    item = {"kind": "heartbeat", "data": {}, "t": now()}
                self.wfile.write(f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            BUS.unsubscribe(sid, q)


def main() -> int:
    args = sys.argv[1:]
    open_browser = "--open" in args
    port = PORT
    for i, a in enumerate(args):
        if a == "--port" and i + 1 < len(args):
            port = int(args[i + 1])
    if not CORE.is_file():
        log("bin/seedmind-core is missing — run `make` or `bash install.sh` first")
        return 1
    try:
        httpd = ThreadingHTTPServer((HOST, port), Handler)
    except OSError as exc:
        log(f"cannot bind {HOST}:{port} — {exc}")
        MANAGER.close_all()
        return 1
    httpd.daemon_threads = True
    url = f"http://{HOST}:{port}"
    MANAGER.ensure_default()
    threading.Thread(target=developer_loop, daemon=True).start()
    log(f"SeedMind living dashboard on {url}")

    def shutdown(*_):
        log("shutting down")

        def run() -> None:
            MANAGER.close_all()
            httpd.shutdown()

        # shutdown() must run off the serve_forever thread.
        threading.Thread(target=run, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    finally:
        MANAGER.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
