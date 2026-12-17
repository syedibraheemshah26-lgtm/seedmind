"""Organs the seed grows for itself.

A seed is not handed a fixed biology. When a night's consolidation shows a
recurring bottleneck - clauses it cannot split, numbers it cannot solve, a
lexicon it cannot compress, rules it cannot check, domains that never link -
it writes a small organ to close that gap, runs it in its own sandbox, and
keeps it only if the tests pass and the Heart accepts it.

Everything here is plain stdlib and every organ ships a `self_test()` that
prints OK: the same bar a hand-forged organ must clear.
"""
from __future__ import annotations

import time

# At most one new organ per this many nights, and never more than MAX_ORGANS
# in the body: growth is deliberate, not a flood of half-tested code.
NIGHTS_PER_ORGAN = 3
MAX_ORGANS = 24


def _purpose(kind: str) -> str:
    return {
        "parser": "split what it reads into clauses and words it can file",
        "solver": "solve the small arithmetic and linear problems it meets",
        "compressor": "compress its own notes so more of them fit in memory",
        "checker": "check whether a logical statement holds for every case",
        "linker": "link concepts that keep appearing in different domains",
        "predictor": "predict what comes next where its own error stays high",
    }[kind]


# --------------------------------------------------------------- the sources
PARSER = '''
"""Organ: clause and token parser.

Written by the seed during a night, because passages kept arriving that it
could not cut into clauses it could file.
"""


def tokens(text):
    out, cur = [], ""
    for ch in str(text):
        if ch.isalnum() or ch == "_":
            cur += ch.lower()
        elif cur:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def clauses(text):
    parts, cur = [], ""
    for ch in str(text):
        cur += ch
        if ch in ".!?;\\n":
            if cur.strip():
                parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())
    return parts


def run(text):
    return {"tokens": tokens(text), "clauses": clauses(text)}


def self_test():
    assert tokens("Hello, world!") == ["hello", "world"]
    assert clauses("One. Two! Three") == ["One.", "Two!", "Three"]
    assert run("a b")["tokens"] == ["a", "b"]
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

SOLVER = '''
"""Organ: a small arithmetic and linear solver.

Written by the seed during a night, because numbers kept turning up in what it
read and it had nothing to work them with. It reads three shapes: a bare
arithmetic expression ("2 * (3 + 4)"), a linear expression ("3x + 6"), and a
linear equation ("3x + 6 = 0").
"""

import ast


def gcd(a, b):
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def lcm(a, b):
    a, b = abs(int(a)), abs(int(b))
    if not a or not b:
        return 0
    return a // gcd(a, b) * b


def _coefficient(head):
    head = head.replace("*", "")
    if head in ("", "+"):
        return 1.0
    if head == "-":
        return -1.0
    return float(head)


def parse_linear(expr):
    """'3x + 6 = 0' -> (3.0, 6.0), the a and b of a*x + b = 0.

    A bare expression is read as equal to zero, and the right-hand side is
    moved across the '=' with its sign flipped, so an equation the seed meets
    in a passage is solved the same way as one it writes itself.
    """
    s = str(expr).replace(" ", "").replace("**", "")
    if s.count("=") > 1:
        raise ValueError("more than one =")
    left, right = s.split("=", 1) if "=" in s else (s, "0")
    a = b = 0.0
    for side, sign in ((left, 1.0), (right, -1.0)):
        side = side.replace("-", "+-")
        for term in side.split("+"):
            if not term:
                continue
            if "x" in term:
                a += sign * _coefficient(term.replace("x", ""))
            else:
                b += sign * float(term)
    return a, b


def solve_linear(a, b):
    if a == 0:
        return None
    return -b / a


def _walk(node):
    """Evaluate an arithmetic tree without eval: numbers, + - * / // % **."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _walk(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            return left ** right
    raise ValueError("not an arithmetic expression")


def evaluate(expr):
    """'2 * (3 + 4)' -> 14.0, using a tree walk rather than eval."""
    src = str(expr).replace("^", "**").replace("x", "*").replace("\u00d7", "*")
    src = src.replace("\u00f7", "/")
    return _walk(ast.parse(src, mode="eval").body)


def run(text):
    s = str(text).strip()
    try:
        if "x" in s.lower():
            a, b = parse_linear(s)
            return {"a": a, "b": b, "x": solve_linear(a, b)}
        return {"value": evaluate(s)}
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        return {"error": str(exc)[:80]}


def self_test():
    assert gcd(12, 18) == 6
    assert lcm(4, 6) == 12
    assert parse_linear("3x + 6") == (3.0, 6.0)
    assert parse_linear("3x + 6 = 0") == (3.0, 6.0)
    assert parse_linear("2x - 10 = 4") == (2.0, -14.0)
    assert parse_linear("-x + 3 = 0") == (-1.0, 3.0)
    assert solve_linear(2, -8) == 4.0
    assert solve_linear(0, 5) is None
    assert run("2x-10")["x"] == 5.0
    assert run("3x + 6 = 0")["x"] == -2.0
    assert run("2 * (3 + 4)")["value"] == 14.0
    assert run("10 / 4")["value"] == 2.5
    assert run("7 + 5")["value"] == 12.0
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

COMPRESSOR = '''
"""Organ: a dictionary compressor for the seed's own notes.

Written by the seed during a night, because its notes were growing faster than
the room it keeps for them.
"""


def _pairs(data):
    seen = {}
    for word in str(data).split():
        seen[word] = seen.get(word, 0) + 1
    ranked = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, n in ranked if n > 1][:48]


def compress(text):
    table = _pairs(text)
    index = {w: i for i, w in enumerate(table)}
    body = " ".join(str(index[w]) if w in index else w for w in str(text).split())
    return table, body


def decompress(table, body):
    return " ".join(table[int(tok)] if tok.isdigit() and int(tok) < len(table) else tok
                    for tok in str(body).split())


def ratio(text):
    table, body = compress(text)
    raw = max(1, len(str(text)))
    return round(1.0 - (len(body) + sum(len(w) for w in table)) / raw, 3)


def run(text):
    table, body = compress(text)
    return {"table": len(table), "body": body, "ratio": ratio(text)}


def self_test():
    sample = "the seed reads the world and the world reads the seed"
    table, body = compress(sample)
    assert decompress(table, body) == sample
    assert len(table) > 0
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

CHECKER = '''
"""Organ: a truth-table checker for small logical statements.

Written by the seed during a night, because it kept concluding things it had no
way to test.
"""


def _eval(expr, env):
    toks = expr.replace("(", " ( ").replace(")", " ) ").replace("!", " ! ").split()
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        tok = peek()
        pos[0] += 1
        return tok

    def atom():
        tok = take()
        if tok == "(":
            val = orx()
            take()
            return val
        if tok == "!":
            return not atom()
        if tok in ("true", "false"):
            return tok == "true"
        return bool(env.get(tok, False))

    def andx():
        val = atom()
        while peek() == "&":
            take()
            val = atom() and val
        return val

    def orx():
        val = andx()
        while peek() == "|":
            take()
            val = andx() or val
        return val

    return orx()


def variables(expr):
    return sorted({t for t in expr.replace("(", " ").replace(")", " ").replace("!", " ").split()
                   if t not in ("&", "|", "!", "true", "false")})


def classify(expr):
    """True for a tautology, False for a contradiction, None for contingent."""
    names = variables(expr)
    seen = set()
    for mask in range(1 << len(names)):
        env = {n: bool(mask & (1 << i)) for i, n in enumerate(names)}
        seen.add(bool(_eval(expr, env)))
    if seen == {True}:
        return True
    if seen == {False}:
        return False
    return None


def run(text):
    verdict = classify(text)
    return {"statement": text, "tautology": verdict is True,
            "contradiction": verdict is False, "contingent": verdict is None}


def self_test():
    assert classify("a | !a") is True
    assert classify("a & !a") is False
    assert classify("a & b") is None
    assert run("a | !a")["tautology"] is True
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

LINKER = '''
"""Organ: a cross-domain linker.

Written by the seed during a night, because the same concept kept turning up in
domains that never knew about each other.
"""


def build(pairs):
    """pairs: [(domain, [words])] -> {(a, b): weight} across domains."""
    links = {}
    for domain, words in pairs:
        for w in words:
            links.setdefault(str(w).lower(), set()).add(str(domain))
    out = {}
    for word, domains in links.items():
        if len(domains) < 2:
            continue
        ordered = sorted(domains)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                key = ordered[i] + "~" + ordered[j]
                out[key] = out.get(key, 0) + 1
    return out


def strongest(links, n=5):
    return sorted(links.items(), key=lambda kv: -kv[1])[:n]


def run(text):
    """Text of the form 'domain: word word; domain: word'."""
    pairs = []
    for part in str(text).split(";"):
        if ":" not in part:
            continue
        domain, words = part.split(":", 1)
        pairs.append((domain.strip(), words.split()))
    links = build(pairs)
    return {"links": len(links), "strongest": strongest(links)}


def self_test():
    links = build([("code", ["loop", "array"]), ("math", ["loop", "proof"])])
    assert links == {"code~math": 1}
    assert run("code: loop; math: loop")["links"] == 1
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

PREDICTOR = '''
"""Organ: a small next-token predictor.

Written by the seed during a night, because in some domains its own
prediction error stayed high and it wanted a second opinion about what
comes next.
"""

import math


def train(pairs):
    table = {}
    for ctx, nxt in pairs:
        row = table.setdefault(ctx, {})
        row[nxt] = row.get(nxt, 0) + 1
    return table


def predict(table, ctx):
    row = table.get(ctx) or {}
    if not row:
        return None
    return max(row, key=row.get)


def entropy(table, ctx):
    row = table.get(ctx) or {}
    total = sum(row.values())
    if not total:
        return 0.0
    out = 0.0
    for count in row.values():
        p = count / total
        out -= p * (math.log(p) if p else 0.0)
    return out


def run(pairs):
    table = train(pairs)
    return {"contexts": len(table), "predict": predict(table, pairs[-1][0]) if pairs else None}


def self_test():
    table = train([("a b", "c"), ("a b", "c"), ("a b", "d")])
    assert predict(table, "a b") == "c"
    assert predict(table, "zz") is None
    assert entropy(table, "a b") > 0
    assert run([("x", "y")])["predict"] == "y"
    return "OK"


if __name__ == "__main__":
    print(self_test())
'''

SOURCES = {
    "parser": PARSER,
    "solver": SOLVER,
    "compressor": COMPRESSOR,
    "checker": CHECKER,
    "linker": LINKER,
    "predictor": PREDICTOR,
}
KINDS = tuple(SOURCES)


# ------------------------------------------------------------ the bottleneck
def _have(seed) -> set:
    """Which kinds the body already carries, by purpose text."""
    have = set()
    for organ in (seed.organs.data.get("organs") or []):
        purpose = str(organ.get("purpose", "")).lower()
        for kind in KINDS:
            if _purpose(kind).lower() == purpose:
                have.add(kind)
    return have


def bottleneck(seed, st: dict, stats: dict):
    """What the seed is short of, measured from its own numbers.

    Every score is a real signal: words with no clauses to file them, numbers
    it has met, notes growing faster than the room for them, rules it cannot
    check, and anchors that never link to each other.
    """
    cx = st.get("cortex") or {}
    nodes = int(cx.get("nodes", 0) or 0)
    branches = int(cx.get("branches", 0) or 0)
    trunks = int(cx.get("trunks", 0) or 0)
    lex = int(st.get("lex_count", 0) or 0)
    rules = int(st.get("rule_count", 0) or 0)
    numbers = int(st.get("numbers", 0) or 0)
    docs = int(st.get("absorbed_docs", 0) or 0)
    queued = int((stats or {}).get("queue_total", 0) or 0)
    have = _have(seed)
    scores = {}
    if "parser" not in have and nodes > 200 and branches == 0:
        scores["parser"] = 2.0
    if "solver" not in have and numbers > 12:
        scores["solver"] = 1.0 + min(2.0, numbers / 40.0)
    if "compressor" not in have and nodes > 4000:
        scores["compressor"] = 1.0 + min(2.0, nodes / 20000.0)
    if "checker" not in have and rules > 8:
        scores["checker"] = 1.0 + min(2.0, rules / 60.0)
    if "linker" not in have and trunks > 7 and lex > 60:
        scores["linker"] = 1.0 + min(2.0, trunks / 20.0)
    # The predictive core reports its own error. A domain the seed reads a lot
    # but still cannot predict is exactly where a second opinion is worth
    # writing, so the loss it measures is the score.
    px = cx.get("predict") or {}
    loss = float(px.get("loss") or 0.0)
    if ("predictor" not in have and px.get("on") and int(px.get("tokens") or 0) > 2000
            and loss > 6.0):
        scores["predictor"] = 1.0 + min(2.0, (loss - 6.0) / 2.0)
    if "parser" not in have and docs > 40 and queued > 0:
        scores["parser"] = max(scores.get("parser", 0.0), 1.5)
    if not scores:
        return None, "nothing missing"
    kind = max(scores, key=lambda k: scores[k])
    return kind, "%s bottleneck, score %.1f" % (kind, scores[kind])


def _nights(seed) -> int:
    return int(seed.meta.get("organogenesis_nights", 0) or 0)


def _last_night(seed) -> int:
    """The night the body last grew something; the first is always due."""
    raw = seed.meta.get("organogenesis_last_night")
    return -NIGHTS_PER_ORGAN if raw is None else int(raw)


def nights_until_due(seed) -> int:
    return max(0, NIGHTS_PER_ORGAN - (_nights(seed) - _last_night(seed)))


def due(seed) -> bool:
    """One organ every NIGHTS_PER_ORGAN nights, and a body with a limit."""
    if int(seed.meta.get("organs_grown", 0) or 0) >= MAX_ORGANS:
        return False
    return nights_until_due(seed) == 0


def grow(seed) -> dict:
    """Synthesize, sandbox-test and attach one organ, or report why not."""
    if not seed.meta.get("organogenesis", True):
        return {"ok": False, "off": True}
    if not due(seed):
        return {"ok": False, "waiting": True}
    st = seed.core.call(cmd="status") if seed.core else {}
    stats = seed.library.stats() if getattr(seed, "library", None) else {}
    kind, why = bottleneck(seed, st or {}, stats)
    if kind is None:
        return {"ok": False, "reason": why}
    purpose = _purpose(kind)
    lex = seed.lexicon(limit=200).get("lexicon", [])
    params = int(seed.meta.get("params", 0))
    x = int(seed.meta["x_params"])
    z = int(seed.meta.get("z_params", 0) or 0)
    started = time.time()
    result = seed.organs.forge(purpose, SOURCES[kind], lex, params, x, z, seed.judge)
    result["kind"] = kind
    result["bottleneck"] = why
    result["secs"] = round(time.time() - started, 3)
    if result.get("ok"):
        seed.meta["organs_grown"] = int(seed.meta.get("organs_grown", 0) or 0) + 1
        seed.meta["organogenesis_last_night"] = _nights(seed)
        organ = result.get("organ") or {}
        seed.meta.setdefault("organs_self", []).append({
            "name": organ.get("name", kind),
            "kind": kind,
            "file": organ.get("file", ""),
            "purpose": purpose,
            "created": time.time(),
            "tests": result.get("tests", "passed"),
        })
        del seed.meta["organs_self"][:-40]
        seed.log_choice(purpose, True, "organogenesis", "%s grown from %s" % (kind, why))
    else:
        seed.log_choice(purpose, False, "organogenesis",
                        str(result.get("reason") or result.get("error") or "refused"))
    return result
