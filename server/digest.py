"""The digest gate: what crosses from raw reading into what the seed can say.

Raw text a seed reads is trained into the *study* region of the cortex (a
separate set of SeedNet weights). The speaking region, which chat and the
digest gate train, only ever learns two things: dialogue the seed actually
took part in, and the short concept lines this module extracts from what was
read. Nothing else crosses.

This is a rule-based compressor, not a language model: it picks definitional
sentences out of a document, clips them to a line, and hands them to the
engine's ``digest`` command, which files them under the "concepts" trunk and
trains the base region only. That is honest about what it is; the benefit is
that the speaking weights see distilled facts and plain sentences instead of
whichever raw web page or source file happened to arrive.

Dialogue documents are treated differently: a question and its answer are
already the unit the speaking region needs, so ``extract_dialogue`` pulls the
pairs out (stripping "Q:"/"A:" labels) and the server feeds them straight to
the speaking region as talk practice. They are not sent through the concept
gate.

Accounting: every received byte is either digested (its concepts reached the
gate) or dropped (queue overflow, empty text, or lost with the process on
restart). Progress is the share that is no longer waiting, so the bar always
ends at 100% and never claims more than was actually processed.
"""
from __future__ import annotations

import collections
import re
import threading
import time

MAX_PENDING_DOCS = 48
MAX_PENDING_BYTES = 384_000
MAX_DOC_CHARS = 6_000
CONCEPTS_PER_DOC = 4
MAX_LINE_CHARS = 140
MAX_PAIR_CHARS = 360
GATE_WEIGHT = 2

# Per-call budgets so a tick stays responsive: the UI asks for status between
# batches, and a giant page must not stall the whole loop behind its digest.
GATE_TICK_SECONDS = 0.20
GATE_TICK_BYTES = 6_000
GATE_DRAIN_SECONDS = 0.60
GATE_DRAIN_BYTES = 24_000

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_URL_RE = re.compile(r"https?://|www\.|\[\d+\]|==+")
_MD_RE = re.compile(r"^\s*(?:[#>*\-•]+\s*|\d+[.)]\s*)")

_STOP = frozenset("""
a an the and or but if then else of to in on at by for with from as is are was
were be been being it its this that these those they them their he she his her
we our you your i me my not no so than too very can will just do does did have
has had there here when where which who whom what how why all any each more
most some such only own same also into over under again once about up out off
""".split())

_DEF_CUES = (
    " is ", " are ", " was ", " were ", " means ", " refers to ", " stores ",
    " holds ", " takes ", " returns ", " allows ", " called ", " describes ",
    " contains ", " represents ", " measures ", " converts ", " defines ",
    " so that ", " because ", " happens when ",
)
_CODE_CUES = ("def ", "class ", "return ", " = ", "{", "};", "):")


def _norm(text: str) -> str:
    text = _MD_RE.sub("", " ".join(str(text or "").split()))
    return text.strip()


def _is_code(s: str) -> bool:
    return s.startswith(("def ", "class ", "return ", "import ", "from ", "#include")) or (
        " = " in s and ("(" in s or "[" in s or "+" in s or "*" in s)
    )


def _content_words(s: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(s) if len(w) > 2 and w.lower() not in _STOP]


def extract_concepts(text: str, limit: int | None = None) -> list[str]:
    """Pull up to `limit` concept lines out of raw text, in document order."""
    text = str(text or "")
    if not text.strip():
        return []
    if limit is None:
        # A small page yields one or two lines, a long one up to four.
        limit = max(1, min(CONCEPTS_PER_DOC, 1 + len(text) // 1_400))
    raw = _SENT_SPLIT.split(text.replace("\r", "\n"))
    cands: list[tuple[int, str, float]] = []
    freq: dict[str, int] = collections.Counter()
    def _keep(s: str) -> bool:
        if _URL_RE.search(s):
            return False
        # A short line of code ("def double(x):") is a complete concept; prose
        # needs enough words to mean something.
        return 8 <= len(s) <= 360 if _is_code(s) else 24 <= len(s) <= 360

    for line in raw:
        s = _norm(line)
        if not _keep(s):
            continue
        freq.update(set(_content_words(s)))
    if not freq:
        return []
    n = len(raw)
    for idx, line in enumerate(raw):
        s = _norm(line)
        if not _keep(s):
            continue
        code = _is_code(s)
        if s.endswith("?") and not code:
            continue
        # Speaker labels belong to dialogue, not to a concept line.
        if _LABEL_LINE.match(s) and not code:
            continue
        low = " " + s.lower() + " "
        score = 0.0
        code_cue = code or any(c in s for c in _CODE_CUES)
        def_cue = any(c in low for c in _DEF_CUES)
        if def_cue:
            score += 2.5
        if code_cue:
            score += 3.0
        if not code_cue and not s.endswith((".", "!", ":", ";")):
            score -= 0.5
        if not code_cue and not s[:1].isupper():
            score -= 0.4
        if not code_cue and s.startswith(("it ", "this ", "that ", "they ", "these ", "there ")):
            score -= 0.9
        cw = _content_words(s)
        if cw:
            uniq = set(cw)
            avg = sum(min(freq[w], 8) for w in uniq) / len(uniq)
            score += min(2.0, avg / 2.0)
            if len(cw) / max(1, len(s.split())) < 0.35:
                score -= 0.4
        ratio = idx / max(1, n - 1)
        if ratio < 0.15:
            score += 1.0
        elif ratio < 0.35:
            score += 0.4
        if 50 <= len(s) <= 160:
            score += 0.5
        elif len(s) > 260:
            score -= 0.8
        if any(ch.isdigit() for ch in s):
            score += 0.2
        cands.append((idx, s, score))
    if not cands:
        return []
    top = sorted(cands, key=lambda c: (-c[2], c[0]))[: max(1, limit)]
    top.sort(key=lambda c: c[0])
    out: list[str] = []
    seen: set[str] = set()
    for _, s, _ in top:
        line = _clip(s)
        key = line.lower()
        if not line or key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


_DIALOG_RE = re.compile(
    r"^(?:(?:a|an|the)\s+)?([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){0,2})\s+"
    r"(?:is|are|means)\s+(.+)$",
    re.IGNORECASE,
)
_DIALOG_BAD = ("it", "this", "that", "there", "they", "these", "those", "he", "she", "we", "i")


def digest_line(s: str) -> str:
    """Reshape a definitional concept line into the shape of a question and
    its answer: "A cache is ..." -> "what is a cache? a cache is ...".

    This is a spelling rule over the real sentence, not invention: the answer
    half is the concept line unchanged (lower-cased first letter), and only
    copular definitions are reshaped. Lines that are not definitions or that
    open with a pronoun pass through as they are. The speaking region then
    sees the question-to-answer shape it is expected to produce in chat.
    """
    s = _norm(s)
    if not s or _is_code(s) or len(s) < 16:
        return s
    m = _DIALOG_RE.match(s)
    if not m:
        return s
    subj = m.group(1).strip()
    low_subj = subj.lower()
    if low_subj.split()[0] in _DIALOG_BAD:
        return s
    answer = s[0].lower() + s[1:] if s[0].isupper() and not s[1:2].isupper() else s
    line = f"what is {low_subj}? {answer}"
    if len(line) > MAX_LINE_CHARS + 40:
        return s
    return line


# --- dialogue pairs --------------------------------------------------------
# Two shapes occur in real corpora: explicit "Q: ... A: ..." blocks (answers
# may wrap over several lines), and the plain one-pair-per-line shape of
# conversation transcripts ("hey. hello, how are you?"). Prose is never
# mistaken for a transcript: the unlabeled shape is accepted only when nearly
# every line is short and pair-shaped, which wrapped paragraphs are not.
_LABEL_LINE = re.compile(r"^\s*(?:Q|A|Question|Answer)\s*:", re.IGNORECASE)
_Q_LABEL = re.compile(r"^\s*(?:Q|Question|You)\s*:\s*(.*)$", re.IGNORECASE)
_A_LABEL = re.compile(r"^\s*(?:A|Answer|Seed)\s*:\s*(.*)$", re.IGNORECASE)
_PAIR_LINE = re.compile(r"^(.{2,140}?[.?!])\s+(\S.*)$")
_PAIR_Q_MAX = 70
_PAIR_A_MAX = 300
_PAIR_LINE_MAX = 200


def _pair_text(q: str, a: str) -> str:
    """One clean 'question answer' training line, or '' if either half is empty."""
    q = " ".join(str(q or "").split())
    a = " ".join(str(a or "").split())
    if len(q) < 2 or len(a) < 2:
        return ""
    if len(q) > _PAIR_Q_MAX:
        cut = q[:_PAIR_Q_MAX]
        q = (cut[: cut.rfind(" ")] if " " in cut else cut).rstrip(" ,;:-") + "..."
    if len(a) > _PAIR_A_MAX:
        cut = a[:_PAIR_A_MAX]
        a = (cut[: cut.rfind(" ")] if " " in cut else cut).rstrip(" ,;:-") + "."
    if q[-1] not in ".?!":
        q += "?"
    if a[-1] not in ".?!":
        a += "."
    if q[:1].isalpha() and q[:1].islower():
        q = q[:1].upper() + q[1:]
    if a[:1].isalpha() and a[:1].islower():
        a = a[:1].upper() + a[1:]
    return f"{q} {a}"


def extract_dialogue(text: str) -> list[str]:
    """Pull question/answer pairs out of a dialogue-shaped document.

    Labeled pairs win when present. Otherwise a document counts as a
    transcript only if at least 80% of its non-empty lines are short lines of
    the form "prompt. answer" (and there are at least three of them); a
    wrapped prose article fails that test and yields nothing.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return []
    lines = raw.split("\n")
    pairs: list[str] = []
    q = ""
    ans: list[str] = []

    def _flush() -> None:
        nonlocal q, ans
        if q and ans:
            p = _pair_text(q, " ".join(ans))
            if p:
                pairs.append(p)
        q, ans = "", []

    for line in lines:
        s = line.strip()
        if not s:
            if q and ans:
                _flush()
            continue
        mq = _Q_LABEL.match(line)
        if mq:
            _flush()
            q = mq.group(1).strip()
            continue
        ma = _A_LABEL.match(line)
        if ma and q:
            ans = [ma.group(1).strip()]
            continue
        if q and not _LABEL_LINE.match(line):
            # A wrapped answer continues on the following line.
            ans.append(s)
    _flush()
    if pairs:
        return pairs

    plain: list[str] = []
    nonempty = 0
    for line in lines:
        s = " ".join(line.split())
        if not s:
            continue
        nonempty += 1
        if _LABEL_LINE.match(line):
            continue
        if len(s) > _PAIR_LINE_MAX:
            continue
        m = _PAIR_LINE.match(s)
        if not m or len(m.group(1)) > _PAIR_Q_MAX:
            continue
        p = _pair_text(m.group(1), m.group(2))
        if p:
            plain.append(p)
    if len(plain) >= 3 and len(plain) >= 0.8 * nonempty:
        return plain
    return []


# --- self-questioning ------------------------------------------------------
# The second way reading becomes talk: a definition-shaped sentence already
# holds a question inside it ("A cache is a small fast store." -> "What is a
# cache? A cache is a small fast store."). Turning it into a pair gives the
# speaking region question/answer practice made from what the seed actually
# read, instead of only from passages someone else wrote as dialogue. These
# are learning pairs, never replies: nothing here is shown as the seed's own
# words.
_DEF_A = re.compile(r"^((?:a|an|the)\s+[A-Za-z][A-Za-z0-9' -]{1,38}?)\s+"
                    r"(is|are|was|were|means|refers to)\b", re.IGNORECASE)
_DEF_B = re.compile(r"^([A-Za-z][A-Za-z0-9'-]{1,22}(?:\s+[A-Za-z][A-Za-z0-9'-]{1,22})?)\s+"
                    r"(is|are|means|refers to)\b", re.IGNORECASE)
_DEF_NOT_SUBJECT = {"it", "this", "that", "there", "these", "those", "he", "she",
                    "they", "we", "i", "you", "one", "its", "their", "which", "who", "what", "here",
                    "then", "now", "and", "but", "so", "if", "as", "when", "where",
                    "why", "how", "such", "some", "many", "most", "all", "each"}
_DEF_NOT_HEAD = {"every", "each", "some", "any", "no", "all", "most", "many", "few",
                 "both", "other", "another", "such", "one", "two", "three", "four",
                 "five", "ten", "not", "only", "also", "just", "even", "still"}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_SELF_Q_MAX = 220


def _is_plural(verb: str) -> bool:
    return verb in ("are", "were")


def self_questions(text: str, limit: int = 4) -> list[str]:
    """Question/answer pairs the seed can ask itself about a passage it read.

    Only definition-shaped declarative sentences qualify, the answer is always
    the sentence as written (never invented), and prose yields at most
    `limit` distinct pairs. Dialogue-labeled lines and questions are skipped.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    seen: set[str] = set()
    for para in raw.split("\n"):
        s = para.strip()
        if not s or _LABEL_LINE.match(para):
            continue
        for sent in _SENT_SPLIT.split(s):
            if len(out) >= limit:
                return out
            sent = " ".join(sent.split()).strip()
            if len(sent) < 28 or len(sent) > _SELF_Q_MAX:
                continue
            if sent.endswith("?") or _LABEL_LINE.match(sent) or ":" in sent[:24]:
                continue
            if not sent[0].isupper():
                continue
            sent = re.sub(r"[,;:]$", "", sent)
            m = _DEF_A.match(sent) or _DEF_B.match(sent)
            if not m:
                continue
            subject = m.group(1).strip().lower()
            if subject in _DEF_NOT_SUBJECT:
                continue
            head = subject.split()[0]
            if head in _DEF_NOT_SUBJECT or head in _DEF_NOT_HEAD:
                continue
            if head.endswith("ing"):
                continue
            if len(subject.split()) > 4:
                continue
            q = ("What are " if _is_plural(m.group(2)) else "What is ") + subject + "?"
            pair = _pair_text(q, sent)
            if pair and pair not in seen and len(out) < limit:
                seen.add(pair)
                out.append(pair)
    return out


def _clip(s: str) -> str:
    code = _is_code(s)
    if len(s) > MAX_LINE_CHARS:
        cut = s[: MAX_LINE_CHARS - 1]
        if " " in cut:
            cut = cut[: cut.rfind(" ")]
        s = cut.rstrip(" ,;:-") + ("." if not code else "")
    if not code and not s.endswith((".", "!", "?")):
        s += "."
    return s


class DigestGate:
    """Queue of received documents plus the counters the UI shows."""

    def __init__(self, state: dict | None = None) -> None:
        st = state if isinstance(state, dict) else {}
        self.lock = threading.Lock()
        self.received_bytes = int(st.get("received_bytes", 0) or 0)
        self.digested_bytes = int(st.get("digested_bytes", 0) or 0)
        self.dropped_bytes = int(st.get("dropped_bytes", 0) or 0)
        self.received_docs = int(st.get("received_docs", 0) or 0)
        self.digested_docs = int(st.get("digested_docs", 0) or 0)
        self.concepts = int(st.get("concepts", 0) or 0)
        self.concept_bytes = int(st.get("concept_bytes", 0) or 0)
        self.last_at = float(st.get("last_at", 0.0) or 0.0)
        self.pending: collections.deque = collections.deque()
        self.pending_bytes = 0
        # The queue lives in RAM only. Anything that was waiting when the
        # process stopped can no longer be digested, so it is booked dropped
        # rather than leaving the progress bar stuck forever.
        waiting = self.received_bytes - self.digested_bytes - self.dropped_bytes
        if waiting > 0:
            self.dropped_bytes += waiting

    def state(self) -> dict:
        with self.lock:
            return {
                "received_bytes": self.received_bytes,
                "digested_bytes": self.digested_bytes,
                "dropped_bytes": self.dropped_bytes,
                "received_docs": self.received_docs,
                "digested_docs": self.digested_docs,
                "concepts": self.concepts,
                "concept_bytes": self.concept_bytes,
                "last_at": self.last_at,
            }

    def receive(self, text: str, source: str = "stream", domain: str = "") -> None:
        """Queue one received document (the bytes are already counted as read)."""
        if not isinstance(text, str):
            return
        raw = text.encode("utf-8", "ignore")
        n = len(raw)
        if n == 0:
            return
        head = text.strip()[:MAX_DOC_CHARS]
        with self.lock:
            self.received_bytes += n
            self.received_docs += 1
            if not head:
                self.dropped_bytes += n
                return
            doc = {"text": head, "bytes": n, "source": source, "domain": domain}
            self.pending.append(doc)
            self.pending_bytes += len(head)
            while (len(self.pending) > MAX_PENDING_DOCS
                   or self.pending_bytes > MAX_PENDING_BYTES):
                old = self.pending.popleft()
                self.pending_bytes -= len(old["text"])
                self.dropped_bytes += old["bytes"]
            self.last_at = time.time()

    def digest_tick(self, learn, budget_bytes: int = GATE_TICK_BYTES,
                    seconds: float = GATE_TICK_SECONDS) -> int:
        """Digest queued documents until the byte or time budget runs out.

        `learn(text, weight)` performs one concept line (the engine call) and
        returns the reply dict. A failure requeues the document and stops this
        tick, so a stopped engine never loses a page or lies about progress.
        """
        if not self.lock.acquire(blocking=False):
            return 0
        processed = 0
        done_bytes = 0
        t0 = time.monotonic()
        try:
            while self.pending:
                if processed and done_bytes >= budget_bytes:
                    break
                if time.monotonic() - t0 >= seconds:
                    break
                doc = self.pending.popleft()
                self.pending_bytes -= len(doc["text"])
                lines = extract_concepts(doc["text"])
                ok = 0
                failed = False
                for raw_line in lines:
                    line = digest_line(raw_line)
                    try:
                        r = learn(line, GATE_WEIGHT)
                    except Exception:
                        r = None
                    if not isinstance(r, dict) or not r.get("ok"):
                        failed = True
                        break
                    ok += 1
                    self.concept_bytes += len(line.encode("utf-8", "ignore"))
                    self.concepts += 1
                if failed:
                    self.pending.appendleft(doc)
                    self.pending_bytes += len(doc["text"])
                    break
                self.digested_docs += 1
                self.digested_bytes += doc["bytes"]
                done_bytes += doc["bytes"]
                processed += 1
                self.last_at = time.time()
        finally:
            self.lock.release()
        return processed

    def snapshot(self) -> dict:
        with self.lock:
            received = self.received_bytes
            processed = self.digested_bytes + self.dropped_bytes
            waiting = sum(len(d["text"]) for d in self.pending)
            pct = (100.0 * processed / received) if received else 0.0
            pct = max(0.0, min(100.0, pct))
            comp = (self.digested_bytes / self.concept_bytes) if self.concept_bytes else 0.0
            return {
                "received_bytes": received,
                "digested_bytes": self.digested_bytes,
                "dropped_bytes": self.dropped_bytes,
                "received_docs": self.received_docs,
                "digested_docs": self.digested_docs,
                "concepts": self.concepts,
                "concept_bytes": self.concept_bytes,
                "pending_docs": len(self.pending),
                "pending_bytes": waiting,
                "percent": round(pct, 1),
                "compression": round(comp, 1),
                "regions": ["study:raw", "concepts:base", "dialogue:base"],
                "extractor": "rule-based",
                "last_at": self.last_at,
            }
