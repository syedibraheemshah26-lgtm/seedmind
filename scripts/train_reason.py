#!/usr/bin/env python3
"""Train a new seed on reasoning first, then let it learn to say the answer.

The baby seed's earlier curriculum was mostly question/answer pairs and prose.
A small model's cheapest fit for that is a lookup: match a word, repeat the
stored meaning. The fold made it worse by answering before the speaking model
was even asked.

This trainer starts a NEW model with no prior and no dictionary lookup path:

* every lesson is a reasoning task: two worked examples plus a new case
  (mirror, shift, swap ends, letter map, two-step word chain, number
  sequence, syllogism, underdetermined cases whose answer is "i do not
  know");
* the answer is checked with the model's raw continuation
  (`predict_raw`), straight from the weights, with no fold, anchor or rewrite;
* held-out tasks are drawn from new random cases that are not in training;
* a copy check counts replies that merely echo a prompt word, so keyword
  pasting is visible instead of hidden;
* the best checkpoint by held-out exact match is restored at the end;
* growth is asked for on a stall, and the engine still refuses until learning
  has paid for the room.

An OpenAI-compatible endpoint is optional. When SEEDMIND_AI_BASE is set (and
SEEDMIND_AI_KEY if the endpoint needs one), the trainer sends the metrics to
the model and lets it choose the next focus, exposure and growth request. The
reply is validated and clamped; a bad reply or no endpoint falls back to the
local rule. No endpoint is ever needed to train.

    python3 scripts/train_reason.py --dir runtime/reason --fresh --epochs 20 --no-bpe

After reasoning, the speaking stage starts from that checkpoint:

    python3 scripts/train_seed.py --dir runtime/speak --fresh \
        --prior runtime/reason/best.ckpt --epochs 10
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "bin" / "seedmind-core"
sys.path.insert(0, str(ROOT / "scripts"))

import reason_tasks as rt  # noqa: E402


def norm_answer(text: str) -> str:
    text = " ".join(str(text or "").lower().split())
    return text.strip(".,!?;:")


class Engine:
    def __init__(self, work: Path, cortex_max: int, prior: str = "",
                 no_bpe: bool = False) -> None:
        work.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
        # A new model coins its own alphabet from the tasks it reads, unless
        # the caller holds it still at one letter per token.
        if no_bpe:
            env["SM_PX_NO_BPE"] = "1"
        else:
            env.pop("SM_PX_NO_BPE", None)
        # No birth prior unless the caller names one: this mind starts empty.
        env["SEEDMIND_PREDICT_PRIOR"] = str(prior) if prior else str(work / "no-such-prior")
        self.err = open(work / "err.log", "w")
        self.proc = subprocess.Popen(
            [str(CORE), "--state", str(work / "brain.mmap"), "--seed", "1",
             "--cortex", str(work / "cortex.mmap"), "--cortex-max", str(cortex_max),
             "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
            text=True, bufsize=1, env=env)

    def call(self, parse: bool = True, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("engine closed: " + Path(self.proc.stderr.name).read_text()[-400:])
        if not parse:
            return {"ok": True}
        return json.loads(line)

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def eval_tasks(core: Engine, tasks: list[dict]) -> dict:
    rows: list[dict] = []
    families: dict[str, list[int]] = {f: [0, 0] for f in rt.FAMILIES}
    total_loss = 0.0
    copy_hits = 0
    for task in tasks:
        ev = core.call(cmd="predict_eval", text=task["text"])
        loss = float(ev.get("loss") or 0.0)
        raw = core.call(cmd="predict_raw", prompt=task["eval_prompt"],
                        max_tokens=16, temperature=0.0)
        reply = norm_answer(raw.get("text", ""))
        ok = reply == task["answer"]
        copy = bool(reply) and reply in rt.copy_tokens(task)
        total_loss += loss
        fam = task["family"]
        families.setdefault(fam, [0, 0])
        families[fam][1] += 1
        if ok:
            families[fam][0] += 1
        if copy:
            copy_hits += 1
        rows.append({"family": fam, "prompt": task["prompt"], "want": task["answer"],
                     "got": reply, "ok": ok, "copy": copy, "loss": round(loss, 4)})
    n = len(tasks)
    per_family = {f: round(v[0] / max(1, v[1]), 3) for f, v in families.items()}
    correct = sum(1 for r in rows if r["ok"])
    return {
        "rows": rows,
        "accuracy": round(correct / max(1, n), 4),
        "correct": correct,
        "count": n,
        "loss": round(total_loss / max(1, n), 4),
        "per_family": per_family,
        "copy_count": copy_hits,
        "copy_rate": round(copy_hits / max(1, n), 4),
    }


def parse_plan(text: str) -> dict | None:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(text[a:b + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    focus = str(obj.get("focus", "all")).strip().lower()
    if focus not in rt.FAMILIES and focus != "all":
        focus = "all"
    grow = 1 if obj.get("grow") in (1, True, "1", "true", "yes") else 0
    try:
        weight = int(obj.get("weight", 1))
    except Exception:
        weight = 1
    weight = max(1, min(4, weight))
    reason = " ".join(str(obj.get("reason", "")).split())[:160]
    return {"focus": focus, "grow": grow, "weight": weight, "reason": reason}


class Coach:
    """Optional OpenAI-compatible supervisor of training growth.

    Without an endpoint it never calls anything. With one, it receives only
    the measured metrics of the finished epoch and returns a validated plan.
    """

    def __init__(self, mode: str) -> None:
        self.base = (os.environ.get("SEEDMIND_AI_BASE") or
                     os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
        self.key = (os.environ.get("SEEDMIND_AI_KEY") or
                    os.environ.get("OPENAI_API_KEY") or "").strip()
        self.model = (os.environ.get("SEEDMIND_AI_MODEL") or "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.requested = mode
        self.enabled = mode != "off" and bool(self.base)
        self.calls = 0
        self.errors = 0
        self.last_error = ""
        self.last_reply = ""

    def label(self) -> str:
        if self.requested == "on" and not self.base:
            return "off (SEEDMIND_AI_BASE is not set)"
        if not self.enabled:
            return "off"
        return f"on ({self.model} at configured endpoint)"

    def decide(self, snapshot: dict) -> dict | None:
        if not self.enabled:
            return None
        system = (
            "You are the training supervisor for a small growing neural model that learns "
            "reasoning before speech. Read the metrics snapshot and choose the next epoch. "
            "Reply with one JSON object only, no prose: "
            "{\"focus\": \"<one family name or all>\", \"grow\": 0 or 1, "
            "\"weight\": 1 to 4, \"reason\": \"one short line\"}. "
            "focus makes that task family get double practice next epoch. grow asks the "
            "engine for one growth step; the engine may refuse if learning has not paid for it. "
            "weight is exposures per task next epoch. Use only numbers in the snapshot; "
            "never invent a score. Keep reason in plain lower-case words."
        )
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(snapshot)}],
            "temperature": 0.1,
            "max_tokens": 160,
            "stream": False,
        }
        url = (self.base if self.base.endswith("/chat/completions")
               else self.base + "/chat/completions")
        headers = {"Content-Type": "application/json", "User-Agent": "SeedMind/1.0"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=20) as res:
                raw = res.read(200_000)
            data = json.loads(raw.decode("utf-8", "replace"))
            choices = data.get("choices") or []
            text = ""
            if choices:
                msg = choices[0].get("message") or {}
                text = msg.get("content") or choices[0].get("text") or ""
            self.last_reply = str(text)[:400]
            plan = parse_plan(text)
            if plan is None:
                self.errors += 1
                self.last_error = "reply was not a valid plan"
                return None
            self.calls += 1
            plan["source"] = "ai"
            return plan
        except Exception as exc:
            self.errors += 1
            # Never put the request or headers in the log: the key stays out.
            self.last_error = f"{type(exc).__name__}: {str(exc)[:100]}"
            return None


def local_plan(res: dict, stale: int, grow_patience: int) -> dict:
    per = res["per_family"]
    weakest = min(rt.FAMILIES, key=lambda f: (float(per.get(f, 0.0)), f))
    grow = 1 if (grow_patience > 0 and stale >= grow_patience) else 0
    return {"focus": weakest, "grow": grow, "weight": 1,
            "reason": "local rule: double the weakest family, ask to grow on a stall",
            "source": "local"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "runtime" / "reason"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--tasks", type=int, default=10, help="training tasks per family")
    ap.add_argument("--evals", type=int, default=6, help="held-out tasks per family")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--weight", type=int, default=2, help="exposures per task (1..4)")
    ap.add_argument("--fresh", action="store_true", help="delete the directory and start a new model")
    ap.add_argument("--cortex-max", type=int, default=1 << 30)
    ap.add_argument("--prior", default="", help="start from a saved prior instead of empty weights")
    ap.add_argument("--no-bpe", action="store_true",
                    help="hold the alphabet at single letters instead of learning merges")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop early after this many epochs without a better held-out score (0=off)")
    ap.add_argument("--grow-patience", type=int, default=2,
                    help="ask for one growth step after this many stalled epochs (0=off)")
    ap.add_argument("--min-epochs", type=int, default=2,
                    help="do not stop early before this many epochs")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--ai", choices=("auto", "on", "off"), default="auto",
                    help="let an OpenAI-compatible endpoint choose focus/growth when configured")
    args = ap.parse_args()

    if not CORE.is_file():
        print("build first: make", file=sys.stderr)
        return 1
    args.weight = max(1, min(4, args.weight))
    work = Path(args.dir)
    if args.fresh and work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    curve_path = work / "curve.jsonl"
    ckpt_path = work / "best.ckpt"

    train, evals = rt.make_split(args.tasks, args.evals, seed=args.seed)
    train_text = "".join(t["text"] for t in train)
    leaked = [t["prompt"] for t in evals if t["prompt"] in train_text]
    if leaked:
        print(f"[reason] WARNING {len(leaked)} held-out prompt(s) leaked into training", file=sys.stderr)

    coach = Coach(args.ai)
    print(f"[reason] {len(train)} train tasks, {len(evals)} held-out tasks, "
          f"{len(rt.FAMILIES)} families, weight {args.weight}, ai={coach.label()}", flush=True)

    core = Engine(work, args.cortex_max, prior=args.prior, no_bpe=args.no_bpe)
    rng = random.Random(args.seed)
    plan = {"focus": "all", "grow": 0, "weight": args.weight, "reason": "first epoch", "source": "local"}
    best_acc: float | None = None
    best_loss: float | None = None
    best_epoch: int | None = None
    stale = 0
    epoch0 = 0
    if not args.fresh and curve_path.is_file():
        for line in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            epoch0 = max(epoch0, int(row.get("epoch") or 0))
            acc = row.get("accuracy")
            v = row.get("loss")
            if acc is not None and (best_acc is None or float(acc) > best_acc or
                                    (float(acc) == best_acc and v is not None and
                                     float(v) < float(best_loss or 1e9))):
                best_acc = float(acc)
                best_loss = float(v) if v is not None else None
                best_epoch = int(row.get("epoch") or 0) or None
    try:
        core.call(cmd="setparams", params=3e12)
        st = core.call(cmd="status")
        px = st["cortex"]["predict"]
        print(f"[start] tokens={px['tokens']} params={px['params']} arch={px['arch']} "
              f"loss={px['loss']:.3f} merges={px['merges']}", flush=True)

        for ep in range(args.epochs):
            t0 = time.time()
            talk = list(train)
            rng.shuffle(talk)
            focus = str(plan.get("focus") or "all")
            base_weight = max(1, min(4, int(plan.get("weight") or args.weight)))
            for task in talk:
                w = min(4, base_weight + (base_weight if focus != "all" and task["family"] == focus else 0))
                core.call(parse=False, cmd="nurture", text=task["text"], domain="reason",
                          weight=w, surface=1)

            st = core.call(cmd="status")
            px = st["cortex"]["predict"]
            res = eval_tasks(core, evals)
            ep_no = epoch0 + ep + 1
            acc = res["accuracy"]
            improved = (best_acc is None or acc > best_acc + 1e-9 or
                        (abs(acc - best_acc) <= 1e-9 and
                         (best_loss is None or res["loss"] < best_loss - 0.0005)))
            grew = 0
            if improved:
                best_acc = acc
                best_loss = res["loss"]
                best_epoch = ep_no
                stale = 0
                if not args.no_checkpoint:
                    core.call(cmd="predict_export", path=str(ckpt_path))
                with (work / "eval-best.json").open("w") as fh:
                    json.dump(res["rows"], fh, indent=1)
            else:
                stale += 1

            # The supervisor sees the epoch that just ended, then picks what
            # the next epoch focuses on. No endpoint means the local rule.
            snapshot = {
                "epoch": ep_no,
                "accuracy": acc,
                "loss": res["loss"],
                "copy_rate": res["copy_rate"],
                "per_family": res["per_family"],
                "best_accuracy": best_acc,
                "stalled_epochs": stale,
                "params": px.get("params"),
                "tokens": px.get("tokens"),
                "arch": px.get("arch"),
                "growth_steps": px.get("growth"),
                "families": list(rt.FAMILIES),
            }
            chosen = coach.decide(snapshot) if args.ai != "off" else None
            if chosen is None:
                chosen = local_plan(res, stale, args.grow_patience)
            grow_wanted = bool(chosen.get("grow")) or (
                args.grow_patience > 0 and stale >= args.grow_patience)
            if grow_wanted:
                gr = core.call(cmd="predict_grow")
                grew = int(gr.get("grew") or 0)
                if grew:
                    stale = 0
            stopped = (args.patience > 0 and stale >= args.patience and
                       ep + 1 >= args.min_epochs and ep + 1 < args.epochs)
            row = {
                "epoch": ep_no,
                "secs": round(time.time() - t0, 1),
                "tokens": px.get("tokens"),
                "params": px.get("params"),
                "arch": px.get("arch"),
                "merges": px.get("merges"),
                "train_loss": round(float(px.get("loss") or 0.0), 3),
                "loss": res["loss"],
                "accuracy": acc,
                "correct": res["correct"],
                "count": res["count"],
                "copy_rate": res["copy_rate"],
                "per_family": res["per_family"],
                "best_accuracy": best_acc,
                "best_epoch": best_epoch,
                "improved": improved,
                "grew": grew,
                "coach": chosen,
                "coach_error": coach.last_error if chosen.get("source") == "local" else "",
                "stopped": stopped,
            }
            with curve_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("[epoch] " + json.dumps(row), flush=True)
            plan = chosen
            if stopped:
                break

        if not args.no_checkpoint and ckpt_path.is_file():
            core.call(cmd="predict_import", path=str(ckpt_path))
        final = eval_tasks(core, evals)
        with (work / "eval-best.json").open("w") as fh:
            json.dump(final["rows"], fh, indent=1)
        per = " ".join(f"{f}={final['per_family'].get(f, 0):.2f}" for f in rt.FAMILIES)
        print(f"[best] epoch={best_epoch} accuracy={final['accuracy']:.4f} "
              f"({final['correct']}/{final['count']}) loss={final['loss']:.4f} "
              f"copy={final['copy_rate']:.2f} | {per}", flush=True)
        for r in final["rows"]:
            if not r["ok"]:
                print(f"  miss {r['family']}: {r['prompt']} -> {r['got']!r} (want {r['want']!r})")
    finally:
        core.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
