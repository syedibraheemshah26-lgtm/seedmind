#!/usr/bin/env python3
"""Cross-device portability: one .zip carries a whole lived seed.

A seed grown on a phone has to arrive on a laptop with its brain, its cortex,
its invented lexicon, its bond and its creations intact, and it has to attach
the cortex on the new host without anyone editing a path by hand.

Everything here runs against the real server and the real engine:

1. a seed is grown past 50B so cortex.mmap, mentalese.lex, bond_state.json and
   a custom library pack all exist;
2. GET /api/seeds/<id>/export is a real download with the right filename;
3. the archive holds every artifact under one clean root folder;
4. a device path planted in seed_meta.json is rewritten on import;
5. the imported seed boots with identical parameters, lexicon, bond and cortex;
6. hostile archives (traversal, absolute paths, no brain) are refused;
7. multipart/form-data upload works as well as raw zip bytes;
8. the dashboard exposes both controls.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
RUNTIME = ROOT / "runtime" / "test-portability"
PY = sys.executable
TERMUX = "/data/data/com.termux/files/home/.seedmind/seeds"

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


def section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")


class Server:
    def __init__(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.runtime = RUNTIME / "host-a"
        shutil.rmtree(self.runtime, ignore_errors=True)
        self.runtime.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({
            "SEEDMIND_PORT": str(self.port),
            "SEEDMIND_RUNTIME": str(self.runtime),
            "SEEDMIND_AUTOGROW": "0",
            "SEEDMIND_TEST_MODE": "1",
            "PYTHONUNBUFFERED": "1",
        })
        self.log = open(self.runtime / "server.log", "wb")
        self.proc = subprocess.Popen([PY, str(ROOT / "server" / "app.py")], env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)

    def raw(self, path: str, data: bytes | None = None, ctype: str = "application/json"):
        req = urllib.request.Request(
            self.base + path, data=data,
            method="POST" if data is not None else "GET",
            headers={"Content-Type": ctype},
        )
        with urllib.request.urlopen(req, timeout=120) as res:
            return res.status, dict(res.headers), res.read()

    def json(self, path: str, body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        return json.loads(self.raw(path, data)[2] or b"{}")

    def wait(self) -> bool:
        for _ in range(120):
            if self.proc.poll() is not None:
                return False
            try:
                if self.json("/api/health").get("ok"):
                    return True
            except Exception:
                time.sleep(0.25)
        return False

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        self.log.close()


def seed_dir(srv: Server, sid: str) -> Path:
    return srv.runtime / "seeds" / sid


def grow(srv: Server, sid: str) -> dict:
    """Push the seed past the cortex milestone and give it a lived day."""
    srv.json(f"/api/seeds/{sid}/advance", {"params": 60_000_000_000})
    for text in ("The gardener waters the young tree and waits for the roots.",
                 "A kind friend listens before answering, and the problem shrinks.",
                 "Careful reasoning checks the evidence before it trusts the story."):
        srv.json(f"/api/seeds/{sid}/chat", {"text": text})
    srv.json(f"/api/seeds/{sid}/bond", {"callsign": "Ibraheem"})
    srv.json(f"/api/seeds/{sid}/library",
             {"title": "Cooperation pack",
              "text": "Cooperation grows when people share the work and explain each step.",
              "stage": 1})
    srv.json(f"/api/seeds/{sid}/body", {})
    return srv.json(f"/api/seeds/{sid}/state")


def repack(blob: bytes, mutate_meta) -> bytes:
    """Rebuild an archive with seed_meta.json changed, as another device would."""
    src = zipfile.ZipFile(io.BytesIO(blob))
    meta_name = [n for n in src.namelist() if n.endswith("seed_meta.json")][0]
    meta = json.loads(src.read(meta_name))
    mutate_meta(meta)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            body = json.dumps(meta).encode() if name == meta_name else src.read(name)
            dst.writestr(name, body)
    return out.getvalue()


def multipart(blob: bytes, filename: str = "seed.zip") -> tuple[bytes, str]:
    boundary = "----seedmindportability"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/zip\r\n\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return head + blob + tail, f"multipart/form-data; boundary={boundary}"


def main() -> int:
    print("\033[1mSeedMind cross-device portability test\033[0m")
    if not CORE.is_file():
        subprocess.run(["make"], cwd=ROOT, check=False)
    if not check("engine built", CORE.is_file()):
        return 1
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True, exist_ok=True)

    srv = Server()
    try:
        section("1. a lived seed on the first device")
        up = check("server boots", srv.wait())
        if not up:
            return 1
        sid = srv.json("/api/seeds", {"name": "Porty"})["id"]
        before = grow(srv, sid)
        d = seed_dir(srv, sid)
        check("it is past the cortex milestone", before["params"] >= 50_000_000_000,
              f"{before['params']} params")
        check("cortex.mmap exists", (d / "cortex.mmap").is_file(),
              f"{(d / 'cortex.mmap').stat().st_size if (d / 'cortex.mmap').is_file() else 0} bytes")
        check("bond_state.json exists", (d / "bond_state.json").is_file())
        check("a custom library pack exists", (d / "library" / "library.json").is_file())
        check("it invented words to carry", before["lex_count"] > 1,
              f"{before['lex_count']} lexemes")

        section("2. GET /api/seeds/<id>/export")
        status, headers, blob = srv.raw(f"/api/seeds/{sid}/export")
        check("the download answers 200", status == 200, str(status))
        disp = headers.get("Content-Disposition", "")
        check("it is an attachment", disp.startswith("attachment;"), disp[:60])
        check("the filename is <seed-name>-<params>.zip",
              f'filename="Porty-{before["params"] / 1e9:.1f}B.zip"' in disp, disp[:80])
        check("the body is a zip", blob[:2] == b"PK", blob[:2].hex())
        check("the export refreshed the mentalese.lex mirror",
              (d / "mentalese.lex").is_file()
              and len((d / "mentalese.lex").read_text().strip().splitlines()) > 2)
        zf = zipfile.ZipFile(io.BytesIO(blob))
        check("the archive is intact", zf.testzip() is None)
        names = zf.namelist()
        roots = {n.split("/", 1)[0] for n in names}
        check("everything sits under one root folder", len(roots) == 1, str(sorted(roots))[:60])
        for member in ("brain.mmap", "cortex.mmap", "mentalese.lex", "bond_state.json",
                       "seed_meta.json"):
            check(f"the archive carries {member}", f"{sorted(roots)[0]}/{member}" in names)
        check("the archive carries creations/", any("/creations/" in n for n in names))
        check("the archive carries library/", any("/library/" in n for n in names))
        check("the archive carries forged organs", any("/organs/" in n for n in names))
        check("no transient files ride along",
              not any(n.endswith((".tmp", ".part")) for n in names))
        check("the seed is alive again after the snapshot",
              srv.json(f"/api/seeds/{sid}/state")["params"] == before["params"])

        section("3. importing on a second device")
        phone = repack(blob, lambda m: m.update({
            "cortex_path": f"{TERMUX}/{sid}/cortex.mmap",
            "cortex_dir": f"{TERMUX}/{sid}",
        }))
        status, _, body = srv.raw("/api/seeds/import", phone, "application/zip")
        imp = json.loads(body or b"{}")
        check("the import answers 200", status == 200 and imp.get("ok"), str(status))
        new = imp.get("seed") or {}
        nid = new.get("id", "")
        check("it gets a fresh id", bool(nid) and nid != sid, f"{sid} -> {nid}")
        check("it keeps its name", new.get("name") == "Porty", str(new.get("name")))
        check("it keeps its parameters", new.get("params") == before["params"],
              f"{new.get('params')} vs {before['params']}")
        check("it keeps its Mentalese lexicon", new.get("lex_count") == before["lex_count"],
              f"{new.get('lex_count')} vs {before['lex_count']}")
        check("the cortex attached immediately", bool((new.get("cortex") or {}).get("awake")),
              str(new.get("cortex")))
        nd = seed_dir(srv, nid)
        check("the imported cortex lives in the new seed folder",
              (nd / "cortex.mmap").is_file())
        check("the cortex file reported is the new one",
              str((new.get("cortex") or {}).get("file", "")).startswith(str(nd)),
              str((new.get("cortex") or {}).get("file")))
        meta = json.loads((nd / "seed_meta.json").read_text())
        check("the Termux cortex_path was rewritten", meta.get("cortex_path") == str(nd / "cortex.mmap"),
              str(meta.get("cortex_path")))
        check("the Termux cortex_dir was rewritten", meta.get("cortex_dir") == str(nd),
              str(meta.get("cortex_dir")))
        check("the archive remembered where it came from",
              (meta.get("imported") or {}).get("from") == sid, str(meta.get("imported")))

        section("4. the imported seed is the same companion")
        old_bond = json.loads((d / "bond_state.json").read_text())
        new_bond = json.loads((nd / "bond_state.json").read_text())
        check("the bond travels", abs(new_bond.get("warmth", 0) - old_bond.get("warmth", 0)) < 1e-6,
              f"{new_bond.get('warmth')} vs {old_bond.get('warmth')}")
        check("the callsign travels", new_bond.get("callsign") == old_bond.get("callsign"),
              str(new_bond.get("callsign")))
        old_lex = (d / "mentalese.lex").read_text().strip().splitlines()
        new_lex = (nd / "mentalese.lex").read_text().strip().splitlines()
        check("the lexicon file is identical", old_lex == new_lex,
              f"{len(new_lex)} lines")
        packs = srv.json(f"/api/seeds/{nid}/library")["packs"]
        check("the library pack came across", [p["title"] for p in packs] == ["Cooperation pack"],
              str([p["title"] for p in packs]))
        check("its creations came across", bool(new.get("creations")), str(len(new.get("creations") or [])))
        reply = srv.json(f"/api/seeds/{nid}/chat", {"text": "Hello again, old friend."})
        check("it still speaks on the new device", bool(reply.get("reply")),
              str(reply.get("reply", ""))[:60])
        check("it is registered in the seed list",
              nid in [s["id"] for s in srv.json("/api/seeds")["seeds"]])

        section("5. hostile archives are refused")
        def expect_error(blob_bytes: bytes, ctype: str, needle: str, label: str) -> None:
            try:
                srv.raw("/api/seeds/import", blob_bytes, ctype)
                check(label, False, "accepted")
            except urllib.error.HTTPError as exc:
                text = exc.read().decode("utf-8", "replace")
                check(label, exc.code == 400 and needle in text, f"{exc.code} {text[:70]}")

        bad = io.BytesIO()
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("../escape.txt", "x")
            z.writestr("seed_meta.json", "{}")
            z.writestr("brain.mmap", "x")
        expect_error(bad.getvalue(), "application/zip", "unsafe path",
                     "traversal (../) is refused")

        absolute = io.BytesIO()
        with zipfile.ZipFile(absolute, "w") as z:
            z.writestr("/etc/seedmind.txt", "x")
            z.writestr("seed_meta.json", "{}")
            z.writestr("brain.mmap", "x")
        expect_error(absolute.getvalue(), "application/zip", "unsafe path",
                     "absolute paths are refused")

        nobrain = io.BytesIO()
        with zipfile.ZipFile(nobrain, "w") as z:
            z.writestr("seed_meta.json", "{}")
        expect_error(nobrain.getvalue(), "application/zip", "brain.mmap",
                     "an archive without brain.mmap is refused")

        nometa = io.BytesIO()
        with zipfile.ZipFile(nometa, "w") as z:
            z.writestr("brain.mmap", "x")
        expect_error(nometa.getvalue(), "application/zip", "seed_meta.json",
                     "an archive without seed_meta.json is refused")

        expect_error(b"this is not a zip", "application/zip", "not a zip",
                     "a non-zip body is refused")

        section("6. a form upload imports just as cleanly")
        form, ctype = multipart(phone, "porty.zip")
        status, _, body = srv.raw("/api/seeds/import", form, ctype)
        form_seed = (json.loads(body or b"{}").get("seed") or {})
        check("multipart/form-data works", status == 200 and form_seed.get("ok") is not False
              and form_seed.get("params") == before["params"], str(status))
        check("the form upload also restores the bond",
              abs(float((form_seed.get("bond") or {}).get("warmth", 0))
                  - float(old_bond.get("warmth", 0))) < 1e-6)
        check("the second copy got its own folder",
              form_seed.get("id") not in (sid, nid) and seed_dir(srv, form_seed["id"]).is_dir(),
              str(form_seed.get("id")))

        section("7. the dashboard offers both controls")
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        css = (ROOT / "web" / "style.css").read_text(encoding="utf-8")
        check("the sidebar has an export button", 'id="export-seed"' in html)
        check("the sidebar has an import button", 'id="import-seed"' in html)
        check("the file input accepts zips", 'accept=".zip' in html)
        check("there is a banner for the restored seed", 'id="import-banner"' in html)
        check("the UI posts to the import endpoint", '"/api/seeds/import"' in js)
        check("the UI downloads from the export endpoint", "/export" in js)
        check("the banner names the restored seed", "showImportBanner" in js)
        check("the banner is styled", ".import-banner" in css)
    finally:
        srv.stop()

    print()
    if FAILS:
        print(f"\033[31m{len(FAILS)} failed\033[0m, {PASSES} passed")
        for f in FAILS:
            print("  - " + f)
        return 1
    print(f"\033[32mall {PASSES} checks passed\033[0m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
