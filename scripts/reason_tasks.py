#!/usr/bin/env python3
"""Reasoning tasks that cannot be solved by storing one answer per question.

Every task shows two worked examples, then asks for a new case. The format is
the same for every family:

    <examples> ; <query> ? answer: <result>

The answer is never a word copied from a dictionary. It must be worked out
from the relation the examples show: reverse a string, shift letters, swap the
ends, apply a letter map, follow a two-step word chain, continue an arithmetic
sequence, or draw a syllogistic conclusion (yes, no, unknown). One family
shows underdetermined cases: the evidence is missing, clashes, or does not
settle the claim. Its answer is "i do not know", so abstaining is learned from
the examples and scored as an answer, not planted in the reply path.

Training and held-out tasks come from different random draws. A held-out
prompt is never written into the training text, so a correct held-out answer
shows the model applied the relation to a case it did not memorise.
"""
from __future__ import annotations

import random

FAMILIES = ("mirror", "shift", "ends", "sub", "chain", "sequence", "syllogism",
            "unknown")

LETTERS = "abcdefghijklmnopqrstuvwxyz"
CONS = "bcdfghjklmnprstvwz"
VOW = "aeiou"

NOUNS = (("zorp", "zorps"), ("blip", "blips"), ("dax", "daxes"),
         ("wug", "wugs"), ("frem", "frems"), ("kib", "kibs"))
NAMES = ("tiv", "mip", "rov", "nal", "sug", "pex", "bem", "lom")


def _word(rng: random.Random, n_letters: int, pool: str = LETTERS) -> str:
    return "".join(rng.choice(pool) for _ in range(n_letters))


def _cvc(rng: random.Random) -> str:
    return rng.choice(CONS) + rng.choice(VOW) + rng.choice(CONS)


def _mirror(rng: random.Random) -> tuple[str, str]:
    seen: set[str] = set()
    words: list[str] = []
    while len(words) < 3:
        w = _word(rng, rng.choice((3, 4)))
        if w in seen or w == w[::-1]:
            continue
        seen.add(w)
        words.append(w)
    a, b, q = words
    prompt = f"{a} -> {a[::-1]} ; {b} -> {b[::-1]} ; {q} -> ?"
    return prompt, q[::-1]


def _shift(rng: random.Random) -> tuple[str, str]:
    pool = "abcdefghijklmnopqrstuvwxy"
    words: list[str] = []
    seen: set[str] = set()
    while len(words) < 3:
        w = _word(rng, 3, pool)
        if w in seen:
            continue
        seen.add(w)
        words.append(w)
    a, b, q = words
    shift = lambda s: "".join(chr(ord(c) + 1) for c in s)
    prompt = f"{a} -> {shift(a)} ; {b} -> {shift(b)} ; {q} -> ?"
    return prompt, shift(q)


def _ends(rng: random.Random) -> tuple[str, str]:
    words: list[str] = []
    seen: set[str] = set()
    while len(words) < 3:
        w = _word(rng, 4)
        if w in seen or w[0] == w[-1]:
            continue
        seen.add(w)
        words.append(w)
    a, b, q = words
    swap = lambda s: s[-1] + s[1:-1] + s[0]
    prompt = f"{a} -> {swap(a)} ; {b} -> {swap(b)} ; {q} -> ?"
    return prompt, swap(q)


def _sub(rng: random.Random) -> tuple[str, str]:
    src = rng.sample("abcde", 3)
    dst = rng.sample("kmnprstuvw", 3)
    mapping = dict(zip(src, dst))
    rules = " ; ".join(f"{s} -> {mapping[s]}" for s in src)
    q = "".join(rng.sample(src, 3))
    prompt = f"{rules} ; {q} -> ?"
    return prompt, "".join(mapping[ch] for ch in q)


def _chain(rng: random.Random) -> tuple[str, str]:
    words: list[str] = []
    while len(words) < 3:
        w = _cvc(rng) + rng.choice(VOW) + rng.choice(CONS)
        if w not in words:
            words.append(w)
    a, b, c = words
    prompt = f"{a} -> {b} ; {b} -> {c} ; {a} -> ?"
    return prompt, c


def _sequence(rng: random.Random) -> tuple[str, str]:
    step = rng.randint(2, 7)
    rows = []
    used: set[str] = set()
    for _ in range(3):
        start = rng.randint(1, 14)
        seq = [start + step * k for k in range(4)]
        key = " ".join(str(x) for x in seq)
        while key in used:
            start += 3
            seq = [start + step * k for k in range(4)]
            key = " ".join(str(x) for x in seq)
        used.add(key)
        rows.append(seq)
    a, b, q = rows
    prompt = (f"{' '.join(map(str, a))} -> {a[-1] + step} ; "
              f"{' '.join(map(str, b))} -> {b[-1] + step} ; "
              f"{' '.join(map(str, q))} -> ?")
    return prompt, str(q[-1] + step)


def _unknown(rng: random.Random) -> tuple[str, str]:
    """Cases where the examples do not fix one answer.

    A missing example, a letter with no shown mapping, two different outputs
    for the same input, or a claim that does not follow. The right answer is
    to say it is not known instead of guessing from a keyword.
    """
    kind = rng.choice(("one", "gap", "clash", "follow"))
    if kind == "one":
        w = _word(rng, 4)
        prompt = f"{w} -> {w[::-1]} ; {_word(rng, 4)} -> ?"
    elif kind == "gap":
        src = rng.sample("abcde", 3)
        dst = rng.sample("kmnprstuvw", 3)
        mapping = dict(zip(src, dst))
        rules = " ; ".join(f"{s} -> {mapping[s]}" for s in src)
        missing = rng.choice([c for c in "abcdefgh" if c not in mapping])
        prompt = f"{rules} ; {missing}{rng.choice(src)} -> ?"
    elif kind == "clash":
        w = _word(rng, 3)
        prompt = f"{w} -> {w[::-1]} ; {w} -> {_word(rng, 3)} ; {w} -> ?"
    else:
        a_s, a_p = rng.choice(NOUNS)
        b_s, b_p = rng.choice([n for n in NOUNS if n[0] != a_s])
        name = rng.choice(NAMES)
        prompt = (f"all {a_p} are {b_p} ; no {b_s} are {a_p} ; "
                  f"is {name} a {a_s} ?")
    return prompt, "i do not know"


def _syllogism(rng: random.Random) -> tuple[str, str]:
    a_s, a_p = rng.choice(NOUNS)
    b_s, b_p = rng.choice([n for n in NOUNS if n[0] != a_s])
    name = rng.choice(NAMES)
    kind = rng.choice(("yes", "no", "unknown", "yes"))
    if kind == "yes":
        prompt = (f"all {a_p} are {b_p} ; {name} is a {a_s} ; "
                  f"is {name} a {b_s} ?")
    elif kind == "no":
        prompt = (f"no {a_p} are {b_p} ; {name} is a {a_s} ; "
                  f"is {name} a {b_s} ?")
    else:
        prompt = (f"all {a_p} are {b_p} ; {name} is not a {a_s} ; "
                  f"is {name} a {b_s} ?")
    return prompt, kind


MAKERS = {
    "mirror": _mirror,
    "shift": _shift,
    "ends": _ends,
    "sub": _sub,
    "chain": _chain,
    "sequence": _sequence,
    "syllogism": _syllogism,
    "unknown": _unknown,
}


def make_task(family: str, rng: random.Random) -> dict:
    prompt, answer = MAKERS[family](rng)
    prompt = " ".join(prompt.lower().split())
    answer = answer.lower().strip()
    return {
        "family": family,
        "prompt": prompt,
        "answer": answer,
        "text": f"{prompt} answer: {answer}\n",
        "eval_prompt": f"{prompt} answer:",
    }


def make_split(n_train: int, n_eval: int, seed: int = 20261224) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train: list[dict] = []
    evals: list[dict] = []
    seen_train: set[str] = set()
    seen_eval: set[str] = set()
    for family in FAMILIES:
        got = 0
        while got < n_train:
            t = make_task(family, rng)
            if t["prompt"] in seen_train:
                continue
            seen_train.add(t["prompt"])
            train.append(t)
            got += 1
        got = 0
        while got < n_eval:
            t = make_task(family, rng)
            if t["prompt"] in seen_train or t["prompt"] in seen_eval:
                continue
            seen_eval.add(t["prompt"])
            evals.append(t)
            got += 1
    return train, evals


def copy_tokens(task: dict) -> set[str]:
    """Pieces a keyword-copy reply would echo from the prompt."""
    prompt = task["prompt"]
    out: set[str] = set()
    for part in prompt.replace(";", " ").replace("->", " ").replace("?", " ").split():
        if part and part not in ("all", "are", "is", "no", "not", "a"):
            out.add(part.lower())
    return out
