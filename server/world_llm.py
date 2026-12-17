"""The World Chatter Router: an optional pool of language models.

SeedMind runs with no model at all. Out of the box the world is composed by
`world_prose`, offline, with no sockets opened and nothing to configure. This
module exists for the companion who happens to have a local model running, or
a Cloudflare account, or an OpenAI-compatible endpoint: it lets them put any
number of those in one pool and have the world's chatter written by them.

Three providers, one shape:

* ``local``      - Ollama, llama.cpp, LM Studio, LocalAI, anything speaking
                   ``/v1/chat/completions`` on this machine;
* ``cloudflare`` - Workers AI, posted to the account's AI gateway;
* ``openai``     - any OpenAI-compatible base URL.

The pool rotates in round robin. A failure puts that endpoint in cooldown (60
seconds for a transient fault, 15 minutes for a rate limit) and the very next
request goes to another endpoint; if none is left, the caller falls back to the
composer without waiting. Everything is `urllib.request` from the standard
library.

Nothing here speaks for the seed. A passage written by a model is an
experience the seed may read, and it passes the same screen every composed
passage passes.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("SEEDMIND_RUNTIME", str(ROOT / "runtime")))

PROVIDERS = ("local", "cloudflare", "openai")
DEFAULT_CLOUDFLARE_MODEL = "@cf/meta/llama-3.2-3b-instruct"
DEFAULT_LOCAL_MODEL = "llama3.2"
TIMEOUT = 4.0
COOLDOWN_TRANSIENT = 60.0
COOLDOWN_RATE = 900.0
MAX_ENDPOINTS = 64

# One click in the UI for each of the ways people actually run a model here.
LOCAL_PRESETS = {
    "ollama": {"label": "Ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "llama3.2"},
    "llamacpp": {"label": "llama.cpp server", "base_url": "http://127.0.0.1:8080/v1",
                 "model": "local-model"},
    "lmstudio": {"label": "LM Studio", "base_url": "http://127.0.0.1:1234/v1",
                 "model": "local-model"},
    "localai": {"label": "LocalAI", "base_url": "http://127.0.0.1:8080/v1",
                "model": "local-model"},
}

# The ports a local model most often listens on, in the order worth trying.
DISCOVER_PORTS = (
    (11434, "ollama"),
    (1234, "lmstudio"),
    (8080, "llamacpp"),
    (5000, "localai"),
    (8000, "openai-compatible"),
)


def _now() -> float:
    return time.time()


def _mask(secret: str) -> str:
    secret = str(secret or "")
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


# A Cloudflare account id is 32 hex characters, but nobody pastes it that way:
# it arrives as `$accountId = "..."`, quoted, or as the whole gateway URL.
_CF_ID = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{32})(?![0-9a-fA-F])")
_CF_PATH = re.compile(r"/accounts/([^/\s'\"?#]+)")


def _clean_account(value) -> str:
    """Read an account id however it was pasted.

    The field is not a form letter. A shell assignment, a quoted id and the
    full gateway URL all name the same account, so all three are accepted and
    only the id is kept."""
    text = str(value or "").strip()
    if not text:
        return ""
    hit = _CF_PATH.search(text)
    if hit:
        text = hit.group(1)
    hit = _CF_ID.search(text)
    if hit:
        return hit.group(1).lower()
    return text.strip("'\"` ").lower()


def _account_problem(account: str) -> str:
    """Why this is not an account id, or "" if it is usable."""
    if not account:
        return "cloudflare needs the account id (32 characters)"
    if "://" in account or "/" in account:
        return "that is a url, not an account id"
    if not re.fullmatch(r"[0-9a-z-]{16,}", account):
        return "that does not look like an account id"
    return ""


def _clean_token(value) -> str:
    """A token pasted from a shell, a doc or a header, without its wrapper."""
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"^\$?[A-Za-z_]*[Tt]oken\s*=\s*", "", text)
    text = re.sub(r"^Bearer\s+", "", text, flags=re.I)
    return text.strip().strip("'\"` ").strip()


def _clean_base(url: str) -> str:
    url = str(url or "").strip().rstrip("/")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


class WorldLLM:
    """A pool of optional model endpoints with fast failover."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or os.environ.get("SEEDMIND_WORLD_LLM_POOL_PATH")
                         or (RUNTIME / "world_llm_pool.json"))
        self.endpoints: list[dict] = []
        self._cursor = 0
        self.last_error = ""
        self.load()

    # ------------------------------------------------------------- storage
    def load(self) -> None:
        seeded = False
        raw = os.environ.get("SEEDMIND_WORLD_LLM_POOL", "").strip()
        if raw:
            try:
                rows = json.loads(raw)
                if isinstance(rows, dict):
                    rows = rows.get("endpoints") or []
                for row in rows or []:
                    if isinstance(row, dict):
                        self.endpoints.append(self._normalise(row))
                seeded = True
            except Exception as exc:
                self.last_error = f"env pool: {type(exc).__name__}: {exc}"[:160]
        if not seeded:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                rows = data.get("endpoints") if isinstance(data, dict) else data
                for row in rows or []:
                    if isinstance(row, dict):
                        self.endpoints.append(self._normalise(row))
            except FileNotFoundError:
                pass
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"[:160]
        self._reindex()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"endpoints": [self._persist(e) for e in self.endpoints]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]

    @staticmethod
    def _persist(ep: dict) -> dict:
        keep = ("id", "label", "provider", "base_url", "api_key", "account_id", "model",
                "enabled", "temperature", "max_tokens")
        return {k: ep.get(k) for k in keep if k in ep}

    def _normalise(self, row: dict) -> dict:
        provider = str(row.get("provider") or "openai").strip().lower()
        if provider not in PROVIDERS:
            provider = "openai"
        ep = {
            "id": str(row.get("id") or f"ep{len(self.endpoints) + 1}-{int(_now() * 1000) % 100000}"),
            "label": str(row.get("label") or provider.title())[:60],
            "provider": provider,
            "base_url": _clean_base(row.get("base_url") or row.get("url") or ""),
            "api_key": _clean_token(row.get("api_key") or row.get("api_token") or ""),
            "account_id": _clean_account(row.get("account_id") or ""),
            "model": str(row.get("model") or ""),
            "enabled": bool(row.get("enabled", True)),
            "temperature": float(row.get("temperature", 0.8) or 0.8),
            "max_tokens": int(row.get("max_tokens", 160) or 160),
            "cooldown_until": 0.0,
            "failures": 0,
            "calls": 0,
            "errors": 0,
            "last_ok": 0.0,
            "last_latency": 0.0,
            "last_error": "",
        }
        if provider == "cloudflare":
            # The gateway URL is composed from the id, never stored: a stale
            # base url is how a pasted one silently wins over the real path.
            ep["account_id"] = ep["account_id"] or _clean_account(ep["base_url"])
            ep["base_url"] = ""
            ep["model"] = ep["model"] or DEFAULT_CLOUDFLARE_MODEL
        elif provider == "local":
            ep["model"] = ep["model"] or DEFAULT_LOCAL_MODEL
        return ep

    def _reindex(self) -> None:
        self.endpoints = self.endpoints[:MAX_ENDPOINTS]
        self._cursor = 0

    # ---------------------------------------------------------------- view
    def pool(self, mask: bool = True) -> dict:
        rows = []
        now = _now()
        for ep in self.endpoints:
            row = {k: v for k, v in ep.items() if k not in ("api_key",)}
            row["api_key"] = _mask(ep.get("api_key", "")) if mask else ep.get("api_key", "")
            row["has_key"] = bool(ep.get("api_key"))
            row["cooling"] = ep.get("cooldown_until", 0.0) > now
            row["cooldown_left"] = round(max(0.0, ep.get("cooldown_until", 0.0) - now), 1)
            row["url"] = self._endpoint_url(ep)
            rows.append(row)
        return {
            "endpoints": rows,
            "count": len(rows),
            "enabled": sum(1 for e in self.endpoints if e.get("enabled")),
            "healthy": sum(1 for e in self.endpoints
                           if e.get("enabled") and e.get("cooldown_until", 0.0) <= now),
            "providers": list(PROVIDERS),
            "presets": LOCAL_PRESETS,
            "timeout": TIMEOUT,
            "offline": not any(e.get("enabled") for e in self.endpoints),
            "error": self.last_error,
        }

    def stats(self) -> dict:
        now = _now()
        return {
            "endpoints": len(self.endpoints),
            "enabled": sum(1 for e in self.endpoints if e.get("enabled")),
            "healthy": sum(1 for e in self.endpoints
                           if e.get("enabled") and e.get("cooldown_until", 0.0) <= now),
            "calls": sum(int(e.get("calls", 0)) for e in self.endpoints),
            "errors": sum(int(e.get("errors", 0)) for e in self.endpoints),
        }

    # ------------------------------------------------------------- mutate
    def apply(self, action: str, payload: dict | None = None) -> dict:
        payload = payload or {}
        action = str(action or "").strip().lower()
        if action in ("add", "update", "upsert"):
            return self.add(payload)
        if action == "remove":
            return self.remove(payload.get("id"))
        if action == "toggle":
            return self.toggle(payload.get("id"), payload.get("enabled"))
        if action == "reorder":
            return self.reorder(payload.get("order") or payload.get("ids") or [])
        if action == "clear":
            self.endpoints = []
            self.save()
            return {"ok": True, "pool": self.pool()}
        if action == "preset":
            return self.add_preset(str(payload.get("preset") or ""))
        return {"ok": False, "error": f"unknown action {action!r}", "pool": self.pool()}

    def add(self, payload: dict) -> dict:
        provider = str(payload.get("provider") or "openai").lower()
        if provider not in PROVIDERS:
            return {"ok": False, "error": f"provider must be one of {PROVIDERS}",
                    "pool": self.pool()}
        base = _clean_base(payload.get("base_url") or "")
        account = _clean_account(payload.get("account_id") or base)
        token = _clean_token(payload.get("api_token") or payload.get("api_key") or "")
        if provider == "cloudflare":
            problem = _account_problem(account)
            if problem:
                return {"ok": False, "error": problem, "pool": self.pool()}
            if not token:
                return {"ok": False, "error": "cloudflare needs an api token",
                        "pool": self.pool()}
            base = ""
        elif not base:
            return {"ok": False, "error": f"{provider} needs a base_url", "pool": self.pool()}
        ep = self._normalise({
            **payload,
            "provider": provider,
            "base_url": base,
            "account_id": account,
            "api_key": token,
            "id": payload.get("id") or "",
        })
        existing = next((e for e in self.endpoints if e.get("id") == ep["id"]), None)
        if existing is not None:
            keep_id = existing["id"]
            existing.update({k: v for k, v in ep.items() if k != "id"})
            existing["id"] = keep_id
            existing["cooldown_until"] = 0.0
        else:
            if len(self.endpoints) >= MAX_ENDPOINTS:
                return {"ok": False, "error": "the pool is full", "pool": self.pool()}
            self.endpoints.append(ep)
        self.save()
        return {"ok": True, "endpoint": self._public(ep), "pool": self.pool()}

    def add_preset(self, name: str) -> dict:
        preset = LOCAL_PRESETS.get(str(name or "").lower())
        if not preset:
            return {"ok": False, "error": f"unknown preset {name!r}", "pool": self.pool()}
        return self.add({**preset, "provider": "local", "enabled": True})

    def remove(self, eid) -> dict:
        before = len(self.endpoints)
        self.endpoints = [e for e in self.endpoints if e.get("id") != eid]
        if len(self.endpoints) == before:
            return {"ok": False, "error": "no such endpoint", "pool": self.pool()}
        self.save()
        return {"ok": True, "pool": self.pool()}

    def toggle(self, eid, enabled=None) -> dict:
        for e in self.endpoints:
            if e.get("id") == eid:
                e["enabled"] = (not e["enabled"]) if enabled is None else bool(enabled)
                if e["enabled"]:
                    e["cooldown_until"] = 0.0
                self.save()
                return {"ok": True, "endpoint": self._public(e), "pool": self.pool()}
        return {"ok": False, "error": "no such endpoint", "pool": self.pool()}

    def reorder(self, order: list) -> dict:
        rank = {str(x): i for i, x in enumerate(order or [])}
        if not rank:
            return {"ok": False, "error": "order is empty", "pool": self.pool()}
        self.endpoints.sort(key=lambda e: rank.get(str(e.get("id")), len(rank)))
        self.save()
        return {"ok": True, "pool": self.pool()}

    def _public(self, ep: dict) -> dict:
        row = {k: v for k, v in ep.items() if k != "api_key"}
        row["api_key"] = _mask(ep.get("api_key", ""))
        row["has_key"] = bool(ep.get("api_key"))
        # The composed URL is what the caller needs to see: for cloudflare it
        # is built from the account id, never typed in.
        row["url"] = self._endpoint_url(ep)
        return row

    # ------------------------------------------------------------ requests
    def _endpoint_url(self, ep: dict) -> str:
        provider = ep.get("provider")
        if provider == "cloudflare":
            account = ep.get("account_id", "")
            return (f"https://api.cloudflare.com/client/v4/accounts/{account}"
                    "/ai/v1/chat/completions")
        base = _clean_base(ep.get("base_url", ""))
        if not base:
            return ""
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _post(self, ep: dict, messages: list[dict], max_tokens: int | None = None,
              timeout: float = TIMEOUT) -> str:
        url = self._endpoint_url(ep)
        if not url:
            raise ValueError("endpoint has no url")
        body = {
            "model": ep.get("model") or DEFAULT_LOCAL_MODEL,
            "messages": messages,
            "temperature": float(ep.get("temperature", 0.8) or 0.8),
            "max_tokens": int(max_tokens or ep.get("max_tokens") or 160),
            "stream": False,
        }
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "SeedMind/1.0"}
        if ep.get("api_key"):
            headers["Authorization"] = f"Bearer {ep['api_key']}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as res:
            raw = res.read(200_000)
        payload = json.loads(raw.decode("utf-8", "replace"))
        return self._text_of(payload)

    @staticmethod
    def _text_of(payload: dict) -> str:
        if not isinstance(payload, dict):
            return ""
        choices = payload.get("choices") or []
        if choices:
            first = choices[0] or {}
            msg = first.get("message") or {}
            text = msg.get("content") if isinstance(msg, dict) else ""
            if not text:
                text = first.get("text") or ""
            if text:
                return str(text).strip()
        # Cloudflare's native shape
        result = payload.get("result")
        if isinstance(result, dict):
            return str(result.get("response") or "").strip()
        if isinstance(result, str):
            return result.strip()
        return ""

    def _cool(self, ep: dict, seconds: float, why: str) -> None:
        ep["cooldown_until"] = _now() + seconds
        ep["failures"] = int(ep.get("failures", 0)) + 1
        ep["errors"] = int(ep.get("errors", 0)) + 1
        ep["last_error"] = str(why)[:160]

    def _live(self) -> list[dict]:
        now = _now()
        return [e for e in self.endpoints
                if e.get("enabled") and e.get("cooldown_until", 0.0) <= now]

    def healthy(self) -> bool:
        return bool(self._live())

    def chat(self, messages: list[dict], max_tokens: int | None = None,
             timeout: float = TIMEOUT) -> tuple[str, str] | None:
        """Ask the pool in round robin. Returns (text, label) or None.

        A failing endpoint is cooled and skipped, so the next call in the same
        tick lands on a healthy one. The caller never waits for a retry.
        """
        live = self._live()
        if not live:
            return None
        start = self._cursor % len(live)
        for k in range(len(live)):
            ep = live[(start + k) % len(live)]
            self._cursor = (start + k + 1) % max(1, len(live))
            t0 = _now()
            try:
                text = self._post(ep, messages, max_tokens=max_tokens, timeout=timeout)
            except urllib.error.HTTPError as exc:
                code = int(getattr(exc, "code", 0) or 0)
                if code in (401, 403):
                    self._cool(ep, COOLDOWN_RATE, f"auth {code}")
                elif code == 429:
                    self._cool(ep, COOLDOWN_RATE, "rate limited")
                elif code >= 500:
                    self._cool(ep, COOLDOWN_TRANSIENT, f"server {code}")
                else:
                    self._cool(ep, COOLDOWN_TRANSIENT, f"http {code}")
                continue
            except Exception as exc:
                self._cool(ep, COOLDOWN_TRANSIENT, f"{type(exc).__name__}: {exc}")
                continue
            text = (text or "").strip()
            if len(text) < 24:
                self._cool(ep, COOLDOWN_TRANSIENT, "empty completion")
                continue
            ep["calls"] = int(ep.get("calls", 0)) + 1
            ep["failures"] = 0
            ep["last_ok"] = _now()
            ep["last_latency"] = round(_now() - t0, 3)
            ep["last_error"] = ""
            ep["cooldown_until"] = 0.0
            return text, str(ep.get("label") or ep.get("provider"))
        return None

    # ---------------------------------------------------------------- probe
    def test(self, eid: str | None = None, timeout: float = TIMEOUT) -> dict:
        """Ping one endpoint, or the whole pool, and report latency."""
        targets = [e for e in self.endpoints if eid in (None, "", e.get("id"))]
        if not targets:
            return {"ok": False, "error": "no such endpoint", "results": []}
        results = []
        for ep in targets:
            t0 = _now()
            ok, detail = False, ""
            try:
                text = self._post(ep, [{"role": "user", "content": "Say hello in five words."}],
                                  max_tokens=32, timeout=timeout)
                ok = bool(text)
                detail = text[:80]
            except urllib.error.HTTPError as exc:
                detail = f"http {getattr(exc, 'code', '?')}"
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"[:120]
            latency = round((_now() - t0) * 1000.0, 1)
            if ok:
                ep["last_ok"] = _now()
                ep["last_latency"] = round(_now() - t0, 3)
                ep["cooldown_until"] = 0.0
                ep["failures"] = 0
            else:
                ep["last_error"] = detail
            results.append({"id": ep.get("id"), "label": ep.get("label"), "ok": ok,
                            "ms": latency, "detail": detail})
        return {"ok": all(r["ok"] for r in results) if results else False, "results": results}

    def discover(self, timeout: float = 0.4) -> dict:
        """Probe the ports a local model usually listens on.

        Only 127.0.0.1 is touched, only ``/v1/models`` is read, and only for a
        fraction of a second: this is a convenience, not a scan.
        """
        found = []
        for port, name in DISCOVER_PORTS:
            url = f"http://127.0.0.1:{port}/v1/models"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SeedMind/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as res:
                    raw = res.read(65536)
                data = json.loads(raw.decode("utf-8", "replace"))
                models = []
                for row in (data.get("data") or []):
                    if isinstance(row, dict):
                        mid = row.get("id") or row.get("name")
                        if mid:
                            models.append(str(mid))
                found.append({"port": port, "kind": name, "base_url": url[:-len("/models")],
                              "models": models[:12], "model": models[0] if models else ""})
            except Exception:
                continue
        return {"ok": True, "found": found, "count": len(found),
                "probed": [p for p, _ in DISCOVER_PORTS]}


_POOL = None
_POOL_TRIED = False


def pool():
    """The process-wide endpoint pool, created once and shared."""
    global _POOL, _POOL_TRIED
    if not _POOL_TRIED:
        _POOL_TRIED = True
        try:
            _POOL = WorldLLM()
        except Exception:
            _POOL = None
    return _POOL
