"""The pre-training stream: real text from the world, deduplicated and mixed.

A frontier run does not read one book in order. It reads a firehose of
documents from many sources at once, drops what it has already seen, and keeps
the domain mix balanced so no single source skews what the model knows. This
module is that firehose for SeedMind, and it feeds the C11 engine directly.

Sources, in the order they are drained:

* **web**   - a crawler over a small allowlist of open knowledge hosts
              (Wikipedia/Wikimedia, arXiv, GitHub raw, MDN, language docs).
              It follows links it finds, retries with backoff, and stops
              cleanly when the network does.
* **local** - any directory or file the companion points at, walked once and
              chunked, with code kept as code.
* **packs** - text pasted or uploaded into the library.

Nothing here invents a passage. If every source is empty the stream is empty
and the seed rests; it never learns from prose a script made up to fill a gap.

Two invariants matter and are tested:

* **A document is read once.** Every passage is fingerprinted by content, and
  a fingerprint already seen is dropped before it reaches the queue.
* **The mix is balanced.** Domains are drawn by deficit against a target mix,
  with the seed's own weak domains getting a bonus, so a flood of one source
  cannot drown the rest.
"""
from __future__ import annotations

import collections
import hashlib
import json
import mmap
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent import futures
from pathlib import Path

import fsutil
import pathway

DOMAINS = ("language", "code", "math", "science", "dialogue")

# A companion speaks before it reads encyclopedias: talk and plain language
# get the largest share so the speaking region learns turn-taking and simple
# sentences, not only the prose style of code documentation.
TARGET_MIX = {
    "dialogue": 0.34,
    "language": 0.28,
    "science": 0.16,
    "code": 0.12,
    "math": 0.10,
}

QUEUE_PER_DOMAIN = 900          # passages held in RAM per domain bucket
REPLAY_SIZE = 400               # high-value passages kept for anti-forgetting
REPLAY_SHARE = 0.10             # share of every batch that is replay
REREAD_PER_DOMAIN = 4000        # passages kept so a corpus can be read again
SEEN_MEMORY = 600_000           # fingerprints kept in RAM (8 bytes each)
CRAWL_INTERVAL = 1.2            # seconds between polite fetches
MAX_BACKOFF = 90.0
# Prefetching is a small, polite pool: two to four fetches in flight, one per
# host at a time, spaced so a night of reading never looks like an attack.
PREFETCH_WORKERS = max(2, min(4, int(os.environ.get("SEEDMIND_PREFETCH_WORKERS", "3"))))
PER_DOMAIN_SECONDS = float(os.environ.get("SEEDMIND_DOMAIN_PACE", "1.0"))
SEEN_RING_SLOTS = 200_000
WEB_TIMEOUT = 6.0
WEB_MAX_BYTES = 900_000
UA = "SeedMind/1.0 (local developmental seed; +https://github.com/syedibraheemshah26-lgtm/seedmind)"

WEB_HOSTS = (
    "en.wikipedia.org",
    "simple.wikipedia.org",
    "en.wikibooks.org",
    "en.wikiversity.org",
    "en.wikiquote.org",
    "en.wikinews.org",
    "en.wikivoyage.org",
    "en.wikisource.org",
    "en.wiktionary.org",
    "export.arxiv.org",
    "arxiv.org",
    "raw.githubusercontent.com",
    "api.github.com",
    "developer.mozilla.org",
    "docs.python.org",
    "doc.rust-lang.org",
    "go.dev",
    "man7.org",
    "www.gutenberg.org",
    "www.gnu.org",
    "docs.kernel.org",
    "www.w3.org",
    "plato.stanford.edu",
    "openstax.org",
    "ocw.mit.edu",
)
# A companion can add more open hosts without editing code. The default list
# stays curated; the extra list is read once when the stream module loads.
EXTRA_WEB_HOSTS = tuple(
    h.strip().lower() for h in os.environ.get("SEEDMIND_WEB_EXTRA_HOSTS", "").split(",")
    if h.strip()
)


def host_allowed(host: str) -> bool:
    host = str(host or "").strip().lower()
    return bool(host) and (host in WEB_HOSTS or host in EXTRA_WEB_HOSTS)

TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".c", ".h", ".cc", ".cpp", ".hpp", ".py",
    ".js", ".mjs", ".ts", ".tsx", ".rs", ".go", ".java", ".rb", ".sh", ".sql",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".tex",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
             ".mypy_cache", ".pytest_cache", "target", ".idea", ".vscode"}
MAX_FILE_BYTES = 4_000_000

# A tiny deterministic "web" for tests and for a laptop with no network. These
# are real definitions, not stories: the crawler is exercised end to end
# without inventing fiction.
FIXTURE_PAGES = {
    "https://en.wikipedia.org/wiki/Hash_table": {
        "title": "Hash table",
        "links": ["https://en.wikipedia.org/wiki/Linear_probing",
                  "https://en.wikipedia.org/wiki/Bloom_filter"],
        "text": (
            "A hash table is a data structure that maps keys to values using a hash "
            "function to compute an index into an array of buckets. A good hash "
            "function distributes keys uniformly, so lookup takes constant time on "
            "average. Collisions, where two keys share an index, are resolved by "
            "chaining or by open addressing such as linear probing.\n\n"
            "The load factor is the ratio of stored entries to buckets. When it "
            "grows past a threshold the table is resized and every key is rehashed. "
            "Resizing costs linear time, but it happens rarely, so the amortised "
            "cost of an insertion stays constant."
        ),
    },
    "https://en.wikipedia.org/wiki/Linear_probing": {
        "title": "Linear probing",
        "links": ["https://en.wikipedia.org/wiki/Hash_table"],
        "text": (
            "Linear probing resolves hash collisions by scanning forward from the "
            "computed index until an empty slot is found. It has good cache "
            "behaviour because it touches adjacent memory, but long runs of "
            "occupied slots make both search and insertion slower.\n\n"
            "Deletion in an open-addressed table needs tombstones: a slot marked "
            "as deleted keeps probe sequences intact, and a later resize clears "
            "them."
        ),
    },
    "https://en.wikipedia.org/wiki/Bloom_filter": {
        "title": "Bloom filter",
        "links": [],
        "text": (
            "A Bloom filter is a probabilistic data structure that answers set "
            "membership using a bit array and several hash functions. It can say "
            "that an item is definitely absent, or that it is probably present; "
            "false positives are possible and false negatives are not.\n\n"
            "The false positive rate falls as the bit array grows relative to the "
            "number of stored items, and rises as more hash functions are used "
            "beyond the optimum."
        ),
    },
    "https://en.wikipedia.org/wiki/Entropy": {
        "title": "Entropy",
        "links": ["https://en.wikipedia.org/wiki/Information_theory"],
        "text": (
            "Entropy is a measure of the number of ways a system can be arranged "
            "while looking the same from outside. In thermodynamics it counts "
            "microstates; in information theory it measures the average surprise "
            "of a message, written H = -sum p log p.\n\n"
            "A system left alone moves toward higher entropy because there are "
            "more ways to be disordered than ordered. Work must be done to hold "
            "order in place."
        ),
    },
    "https://en.wikipedia.org/wiki/Information_theory": {
        "title": "Information theory",
        "links": [],
        "text": (
            "Information theory studies the quantification of information. The "
            "central result is that a source can be compressed no further than its "
            "entropy, and a noisy channel can carry no more than its capacity.\n\n"
            "Error-correcting codes add redundancy so that a receiver can recover "
            "the original message despite noise. The trade-off is between the rate "
            "of transmission and the probability of error."
        ),
    },
    "https://docs.python.org/3/tutorial/datastructures.html": {
        "title": "Python data structures",
        "links": ["https://docs.python.org/3/library/stdtypes.html"],
        "text": (
            "A list in Python is a mutable sequence that supports indexing, "
            "slicing and appending. Appending to the end is amortised constant "
            "time, while inserting at the front shifts every later element.\n\n"
            "A dictionary maps hashable keys to values and preserves insertion "
            "order. Lookup, insertion and deletion are expected constant time, "
            "and the dictionary grows by rehashing when it becomes too full."
        ),
    },
    "https://docs.python.org/3/library/stdtypes.html": {
        "title": "Built-in types",
        "links": [],
        "text": (
            "Python's built-in types include int, float, bool, str, bytes, list, "
            "tuple, set and dict. Integers have arbitrary precision, so arithmetic "
            "does not overflow; floating point follows IEEE 754 and rounds.\n\n"
            "Strings are immutable sequences of Unicode code points. Concatenating "
            "many strings in a loop is quadratic, so joining a list of pieces is "
            "the usual fix."
        ),
    },
    "https://en.wikipedia.org/wiki/Linear_regression": {
        "title": "Linear regression",
        "links": [],
        "text": (
            "Linear regression fits a line y = a + b x by choosing the slope and "
            "intercept that minimise the sum of squared residuals. The least "
            "squares solution has a closed form, and it is the maximum likelihood "
            "estimate when the errors are independent and normally distributed.\n\n"
            "The coefficient of determination R squared reports the fraction of "
            "variance explained, but a high R squared does not prove that the "
            "model is causal or correct."
        ),
    },
    "https://raw.githubusercontent.com/example/seedmind/HEAD/README.md": {
        "title": "seedmind/README",
        "links": [],
        "text": (
            "A small system is easier to understand than a large one. Keep each "
            "part honest about what it does, test it, and let the whole grow from "
            "parts that already work.\n\n"
            "Measure before optimising. A benchmark that runs the real code path "
            "is worth more than an argument about what should be fast."
        ),
    },
    "https://en.wikipedia.org/wiki/Quicksort": {
        "title": "Quicksort",
        "links": [],
        "text": (
            "Quicksort sorts by choosing a pivot, partitioning the array into "
            "elements below and above it, and sorting each part recursively. The "
            "average running time is n log n, while the worst case is quadratic "
            "when the pivot is always the smallest or largest element.\n\n"
            "Randomising the pivot makes the worst case unlikely. A three-way "
            "partition handles arrays with many equal keys efficiently."
        ),
    },
}

TOPIC_SEEDS = (
    "data structure", "algorithm", "linear algebra", "probability", "operating system",
    "computer network", "compiler", "database", "machine learning", "thermodynamics",
    "cell biology", "linguistics", "history of science", "cryptography", "graph theory",
)

# What the crawler reaches for once it has read its way through the seeds. The
# mix is deliberate: general knowledge, coding, mathematics and the plain
# question-and-answer prose a companion needs to hold a conversation.
TOPIC_POOL = (
    "how do plants make food", "why does the sky look blue", "what is a prime number",
    "how does a computer store a file", "what is recursion", "how do vaccines work",
    "what causes the seasons", "how do birds navigate", "what is an algorithm",
    "how does the internet work", "what is a function in programming", "what is a variable",
    "how do you solve a quadratic equation", "what is a fraction", "what is a percentage",
    "how does memory work in the brain", "what is photosynthesis", "what is gravity",
    "how do people learn to read", "what is a conversation", "how do you ask a good question",
    "what is kindness", "how do teams cooperate", "what is a fair decision",
    "how do you debug a program", "what is a loop in code", "what is a database table",
    "what is a proof in mathematics", "how do you estimate a sum", "what is an average",
    "what is electricity", "how does a battery work", "what is a chemical reaction",
    "what is evolution", "how do maps work", "what is a poem", "how do you write clearly",
    "what is a country", "how do laws get made", "what is a language",
    "what is sorting in computing", "how do you find the greatest common divisor",
    "what is a coordinate", "how do you read a graph", "what is probability",
    "how does sound travel", "what is a cell", "how do you keep food safe",
    "what is trust", "how do you apologise well",
)
TOPIC_FLOOR = 10       # topics kept on the queue so the crawler never runs dry

# arXiv is a preprint archive for mathematics, physics and computing. Asking it
# about kindness returns a paper about something else entirely, so the archive
# is only consulted for topics that belong there.
TECHNICAL_TOPICS = (
    "algorithm", "linear", "probability", "compiler", "database", "machine",
    "thermodynamics", "cryptography", "graph", "prime", "equation", "math",
    "physics", "computing", "programming", "recursion", "sorting", "proof",
    "fraction", "percentage", "coordinate", "average", "cell", "evolution",
    "electricity", "gravity", "photosynthesis", "energy", "network", "memory",
)


def _now() -> float:
    return time.time()


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def strip_html(raw: str) -> str:
    import html as _html
    raw = re.sub(r"(?is)<(script|style|noscript|nav|footer|header)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?is)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>", "\n\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return re.sub(r"\n{3,}", "\n\n", _html.unescape(raw)).strip()


class SeenRing:
    """The dedupe index: a fixed-size binary ring of URL hashes.

    `seen_urls.db` is the durable record, but sqlite is a lock and a syscall
    per lookup, and the prefetch workers ask the question far more often than
    they write. The ring is one mmap of 64-bit hashes: lookups are a set hit,
    writes append a hash and flush a page. A URL that is in either store is
    never fetched twice.
    """

    MAGIC = b"SMU1"

    def __init__(self, path, slots: int = SEEN_RING_SLOTS) -> None:
        self.path = Path(path) if path else None
        self.slots = max(1024, int(slots))
        self._hashes: set[int] = set()
        self._order: collections.deque = collections.deque()
        self._mm = None
        self._count = 0
        self._head = 0
        self._lock = threading.Lock()
        self._open()

    @staticmethod
    def _hash(url: str) -> int:
        return int.from_bytes(hashlib.blake2b(url.encode("utf-8", "replace"),
                                              digest_size=8).digest(), "little")

    def _open(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            head = 32
            size = head + self.slots * 8
            fresh = not self.path.exists() or self.path.stat().st_size < head
            fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
            if fresh or os.fstat(fd).st_size < size:
                os.ftruncate(fd, size)
            self._mm = mmap.mmap(fd, size)
            os.close(fd)
            if self._mm[:4] != self.MAGIC:
                self._mm[:4] = self.MAGIC
                struct.pack_into("<II", self._mm, 4, self.slots, 0)
                struct.pack_into("<Q", self._mm, 12, 0)
            self.slots = struct.unpack_from("<I", self._mm, 4)[0]
            self._count = struct.unpack_from("<I", self._mm, 8)[0]
            self._head = struct.unpack_from("<Q", self._mm, 12)[0] % self.slots
            base = 32
            for i in range(min(self._count, self.slots)):
                h = struct.unpack_from("<Q", self._mm, base + i * 8)[0]
                if h:
                    self._hashes.add(h)
                    self._order.append(h)
        except Exception:
            self._mm = None

    def __len__(self) -> int:
        return len(self._hashes)

    def has(self, url: str) -> bool:
        return self._hash(url) in self._hashes

    def add(self, url: str) -> bool:
        h = self._hash(url)
        with self._lock:
            if h in self._hashes:
                return False
            self._hashes.add(h)
            self._order.append(h)
            if len(self._order) > self.slots:
                self._hashes.discard(self._order.popleft())
            if self._mm is not None:
                try:
                    struct.pack_into("<Q", self._mm, 32 + (self._head % self.slots) * 8, h)
                    self._head = (self._head + 1) % self.slots
                    struct.pack_into("<II", self._mm, 4, self.slots,
                                     min(self.slots, len(self._hashes)))
                    struct.pack_into("<Q", self._mm, 12, self._head)
                except (ValueError, TypeError):
                    pass
        return True


class Crawler:
    """A polite crawler over an allowlist, with link discovery and backoff.

    Every URL it fetches is remembered in `seen_urls.db`, a small sqlite file
    beside the stream state, together with the title it found there. The
    queue is a suggestion; the seen-set is the rule. A page that has been read
    is never fetched again, however it was reached - from a queued link, from
    an article's own links, or from a topic search that would otherwise ask
    the same question every night.
    """

    def __init__(self, fixtures: bool = False, db_path=None) -> None:
        self.fixtures = fixtures or bool(os.environ.get("SEEDMIND_WEB_FIXTURES", ""))
        self.urls: collections.deque[str] = collections.deque()
        self.topics: collections.deque[str] = collections.deque()
        # Simple-English mode, set by the seed while it is still learning to
        # talk: searches go to simple.wikipedia.org, whose short sentences are
        # the right food for a speaking region that is just starting out.
        self.simple = False
        self.backoff = 0.0
        self.failures = 0
        self.pages = 0
        self.bytes = 0
        self.last_error = ""
        self.last_fetch = 0.0
        self.skipped = 0          # targets dropped because they were already read
        self._rotor = 0
        self._lock = threading.Lock()
        self._db = None
        self._db_path = Path(db_path) if db_path else None
        self._seen: set[str] = set()
        self._host_at: dict[str, float] = {}
        self._pace_lock = threading.Lock()
        self.workers = PREFETCH_WORKERS
        self.ring = SeenRing(self._db_path.parent / "seen_urls.bin") if self._db_path else None
        self._open_db()

    # -- the seen-set ----------------------------------------------------
    def _open_db(self) -> None:
        if not self._db_path:
            return
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            import sqlite3  # noqa: PLC0415 - only needed once a crawler exists
            self._db = sqlite3.connect(str(self._db_path), check_same_thread=False,
                                       timeout=10.0)
            self._db.execute("CREATE TABLE IF NOT EXISTS seen ("
                             "url TEXT PRIMARY KEY, title TEXT, first REAL, last REAL, "
                             "hits INTEGER DEFAULT 1)")
            self._db.commit()
            for (url,) in self._db.execute("SELECT url FROM seen"):
                self._seen.add(url)
                if self.ring is not None:
                    self.ring.add(url)
        except Exception as exc:  # a disk that will not hold it must not stop the crawl
            self.last_error = f"seen-set: {type(exc).__name__}: {exc}"[:160]
            self._db = None

    def seen_count(self) -> int:
        return len(self._seen)

    def _remember(self, url: str, title: str = "") -> None:
        """Record a URL as read. Returns False when it was already there."""
        url = str(url or "")
        if not url:
            return False
        if url in self._seen:
            if self._db:
                try:
                    with self._lock:
                        self._db.execute("UPDATE seen SET last=?, hits=hits+1 WHERE url=?",
                                         (_now(), url))
                        self._db.commit()
                except Exception:
                    pass
            return False
        self._seen.add(url)
        if self.ring is not None:
            self.ring.add(url)
        if self._db:
            try:
                with self._lock:
                    self._db.execute(
                        "INSERT OR REPLACE INTO seen(url,title,first,last,hits) "
                        "VALUES(?,?,?,?,1)", (url, str(title or "")[:160], _now(), _now()))
                    self._db.commit()
            except Exception:
                pass
        return True

    def close(self) -> None:
        if self._db:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None

    # -- queue -----------------------------------------------------------
    def add_url(self, url: str) -> bool:
        url = str(url or "").strip()
        if not url:
            return False
        if not url.startswith("https://"):
            url = "https://" + url
        if not host_allowed(urllib.parse.urlsplit(url).netloc):
            return False
        with self._lock:
            if url in self._seen or url in self.urls:
                return False
            self.urls.append(url)
        return True

    def add_topic(self, topic: str) -> bool:
        topic = _clean(topic)[:80]
        if not topic:
            return False
        with self._lock:
            if topic in self.topics:
                return False
            self.topics.append(topic)
        return True

    def drop_topic(self, topic: str) -> bool:
        with self._lock:
            before = len(self.topics)
            self.topics = collections.deque(t for t in self.topics if t != topic)
            return len(self.topics) != before

    def _top_up_topics(self) -> None:
        """Keep the topic queue full from the diverse pool.

        A crawler that only ever asks the same ten questions reads the same
        ten pages forever. When the queue thins, topics are drawn from the
        pool that have not been asked yet; once the pool is spent the seeds
        come round again, and the seen-set is what stops a repeat from being
        fetched a second time.
        """
        if len(self.topics) >= TOPIC_FLOOR:
            return
        for topic in TOPIC_POOL:
            if len(self.topics) >= TOPIC_FLOOR:
                return
            if topic not in self.topics:
                self.topics.append(topic)
        for topic in TOPIC_SEEDS:
            if len(self.topics) >= TOPIC_FLOOR:
                return
            if topic not in self.topics:
                self.topics.append(topic)

    def next_target(self) -> str:
        """A URL to fetch that has not been read before.

        A queued link comes first; when the queue is empty a search is built
        from the topic rotor. Each topic is asked with a different page offset
        and a different host, and a search URL that has already been used is
        skipped, so a long night keeps finding new articles instead of
        re-reading the same three.
        """
        if self.fixtures:
            for url in FIXTURE_PAGES:
                if url not in self._seen:
                    return url
            return ""
        with self._lock:
            for _ in range(256):
                if self.urls:
                    url = self.urls.popleft()
                    if url in self._seen or (self.ring is not None and self.ring.has(url)):
                        self.skipped += 1
                        continue
                    return url
                self._top_up_topics()
                if not self.topics:
                    return ""
                topic = self.topics[0]
                self.topics.rotate(-1)
                url = self._search_url(topic, self._rotor)
                self._rotor += 1
                if url in self._seen or (self.ring is not None and self.ring.has(url)):
                    self.skipped += 1
                    continue
                return url
        return ""

    @staticmethod
    def _query(topic: str) -> str:
        """The subject of a topic, without the grammar around it.

        A search engine matches nouns, not questions: "how do plants make
        food" asks for "plants make food", and asking it in full is what
        returned an article about the philosophy of religion.
        """
        drop = {"how", "why", "what", "which", "who", "when", "where", "does", "do",
                "did", "is", "are", "was", "were", "can", "could", "would", "should",
                "the", "a", "an", "you", "your", "it", "its", "in", "of", "to", "and",
                "for", "with", "on", "at", "by", "from", "that", "this"}
        kept = [w for w in re.split(r"\s+", str(topic).strip().lower())
                if w and w not in drop]
        return " ".join(kept) or str(topic)

    def _search_url(self, topic: str, rotor: int) -> str:
        """One search URL for a topic, varied across open knowledge hosts."""
        kind = rotor % 4
        offset = (rotor // 4) % 12
        q = urllib.parse.quote(self._query(topic))
        if self.simple:
            # The talk-stage diet: Simple English Wikipedia, where a page is a
            # handful of short, plain sentences - the shape a beginner learns
            # from. Deep archives stay for the study region, later.
            return ("https://simple.wikipedia.org/w/api.php?action=query&format=json"
                    "&generator=search&gsrlimit=3&prop=extracts|info&inprop=url"
                    "&explaintext=1&exlimit=3&redirects=1&gsroffset="
                    + str(offset % 24) + "&gsrsearch=" + q)
        technical = any(t in str(topic).lower() for t in TECHNICAL_TOPICS)
        if kind == 2 and technical:
            return ("https://export.arxiv.org/api/query?search_query=all:"
                    + q + "&start=" + str(offset) + "&max_results=2")
        if kind == 0:
            return ("https://en.wikipedia.org/w/api.php?action=query&format=json"
                    "&generator=search&gsrlimit=3&prop=extracts|info&inprop=url"
                    "&explaintext=1&exlimit=3&redirects=1&gsroffset="
                    + str(offset) + "&gsrsearch=" + q)
        if kind == 1:
            return ("https://en.wikibooks.org/w/api.php?action=query&format=json"
                    "&generator=search&gsrlimit=2&prop=extracts|info&inprop=url"
                    "&explaintext=1&exlimit=2&redirects=1&gsroffset="
                    + str(offset) + "&gsrsearch=" + q)
        if kind == 2:
            return ("https://en.wikivoyage.org/w/api.php?action=query&format=json"
                    "&generator=search&gsrlimit=2&prop=extracts|info&inprop=url"
                    "&explaintext=1&exlimit=2&redirects=1&gsroffset="
                    + str(offset) + "&gsrsearch=" + q)
        return ("https://en.wikiversity.org/w/api.php?action=query&format=json"
                "&generator=search&gsrlimit=2&prop=extracts|info&inprop=url"
                "&explaintext=1&exlimit=2&redirects=1&gsroffset="
                + str(offset) + "&gsrsearch=" + q)

    # -- fetching --------------------------------------------------------
    @staticmethod
    def _allowed(url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        return parts.scheme == "https" and host_allowed(parts.netloc)

    def _get(self, url: str) -> str:
        if self.fixtures:
            return ""
        req = urllib.request.Request(url, headers={"User-Agent": UA,
                                                   "Accept": "text/html,application/json,"
                                                             "application/atom+xml,text/plain"})
        with urllib.request.urlopen(req, timeout=WEB_TIMEOUT) as res:
            raw = res.read(WEB_MAX_BYTES)
        self.bytes += len(raw)
        return raw.decode("utf-8", "replace")

    def _fixture_docs(self, url: str) -> list[dict]:
        page = FIXTURE_PAGES.get(url)
        if not page:
            return []
        with self._lock:
            for link in page.get("links") or []:
                if link not in self._seen and link not in self.urls:
                    self.urls.append(link)
        self.pages += 1
        self._remember(url, page["title"])
        return [{"title": page["title"], "url": url, "text": page["text"],
                 "source": "web"}]

    def _wiki_docs(self, url: str, raw: str) -> list[dict]:
        data = json.loads(raw)
        pages = (data.get("query") or {}).get("pages") or {}
        out = []
        for page in pages.values():
            text = strip_html(str(page.get("extract") or ""))
            if len(text) < 160:
                continue
            title = str(page.get("title") or "wikipedia")
            link = str(page.get("fullurl") or
                       "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")))
            out.append({"title": title, "url": link, "text": text, "source": "wikipedia"})
            self._remember(link, title)
            # Discovery: the article's own links keep the queue fed, so the
            # crawl walks the graph instead of re-asking the same question.
            for back in re.findall(r"https://en\.wikipedia\.org/wiki/[A-Za-z0-9_()%.,-]+", text)[:6]:
                self.add_url(back)
        return out

    def _arxiv_docs(self, raw: str) -> list[dict]:
        out = []
        for entry in re.findall(r"(?s)<entry>(.*?)</entry>", raw)[:2]:
            title = re.search(r"(?s)<title>(.*?)</title>", entry)
            summary = re.search(r"(?s)<summary>(.*?)</summary>", entry)
            text = strip_html(summary.group(1)) if summary else ""
            if len(text) < 160:
                continue
            out.append({"title": strip_html(title.group(1)) if title else "arxiv",
                        "url": "", "text": text, "source": "arxiv"})
        return out

    def _pace(self, url: str) -> None:
        """One request per host at a time, spaced by PER_DOMAIN_SECONDS.

        Three workers on one host is a burst; three workers spread over three
        hosts is a conversation. The slot is claimed before the sleep so two
        threads cannot claim the same instant.
        """
        host = urllib.parse.urlsplit(url).netloc
        with self._pace_lock:
            at = self._host_at.get(host, 0.0)
            wait = at + PER_DOMAIN_SECONDS - _now()
            self._host_at[host] = max(_now(), at) + PER_DOMAIN_SECONDS
        if wait > 0:
            time.sleep(min(wait, 5.0))

    def _fetch_one(self, url: str) -> list[dict]:
        """Fetch and parse one target. Never raises: an empty list is a valid night."""
        if not url:
            return []
        if self.fixtures:
            self.last_fetch = _now()
            return self._fixture_docs(url)
        self._pace(url)
        try:
            raw = self._get(url)
        except urllib.error.HTTPError as exc:
            self.failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            if exc.code == 429:
                # Asked to slow down: the target is not lost, it goes back on
                # the queue and the whole crawl waits.
                self.backoff = min(MAX_BACKOFF, max(5.0, self.backoff * 2 or 5.0))
                with self._lock:
                    self.urls.append(url)
            return []
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self.failures += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:160]
            self.backoff = min(MAX_BACKOFF, max(2.0, self.backoff * 2 or 2.0))
            return []
        self.backoff = 0.0
        self.failures = 0
        self.last_fetch = _now()
        # A target that answered is a target that has been read. A target that
        # failed is not remembered, so a night with a broken network retries it
        # instead of silently losing the page.
        self._remember(url)
        try:
            if "api.php" in url:
                docs = self._wiki_docs(url, raw)
            elif "arxiv.org/api" in url:
                docs = self._arxiv_docs(raw)
            elif url.endswith((".md", ".txt", ".rst")):
                docs = [{"title": url.rsplit("/", 1)[-1], "url": url,
                         "text": strip_html(raw), "source": "raw"}]
            else:
                text = strip_html(raw)
                title = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
                docs = ([{"title": _clean(title.group(1)) if title else url,
                          "url": url, "text": text, "source": "web"}]
                        if len(text) > 400 else [])
                self._remember(url, docs[0]["title"] if docs else "")
                host = "https://" + urllib.parse.urlsplit(url).netloc
                for link in re.findall(r'href="(/wiki/[A-Za-z0-9_()%.,-]+)"', raw)[:8]:
                    self.add_url(host + link)
        except (ValueError, TypeError) as exc:
            self.last_error = f"parse: {type(exc).__name__}: {exc}"[:160]
            return []
        self.pages += len(docs)
        return docs

    def fetch_once(self) -> list[dict]:
        return self._fetch_one(self.next_target())

    def fetch_batch(self, want: int = 4) -> list[dict]:
        """Prefetch `want` targets on the worker pool.

        The queue is filled on the calling thread (so the shared deques are
        touched by one thread only), then the fetches run in parallel with one
        request in flight per host. Results come back in completion order; the
        stream does not care which page arrived first.
        """
        if self.fixtures or want <= 1 or self.workers <= 1:
            out: list[dict] = []
            for _ in range(max(1, want)):
                out.extend(self.fetch_once())
                if self.backoff:
                    break
            return out
        urls: list[str] = []
        while len(urls) < want:
            url = self.next_target()
            if not url:
                break
            urls.append(url)
        if not urls:
            return []
        out = []
        with futures.ThreadPoolExecutor(max_workers=min(self.workers, len(urls))) as pool:
            for docs in pool.map(self._fetch_one, urls):
                out.extend(docs or [])
        return out


class Stream:
    """The training stream: crawl, dedup, mix, hand to the engine."""

    @property
    def simple(self) -> bool:
        """Is web reading restricted to Simple English right now?"""
        return bool(getattr(self.crawler, "simple", False))

    @simple.setter
    def simple(self, value: bool) -> None:
        self.crawler.simple = bool(value)

    def __init__(self, directory: Path, library: pathway.Library | None = None,
                 online: bool = True) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "stream.json"
        self.seen_path = self.dir / "seen.bin"
        self.library = library
        self.lock = threading.RLock()
        self.crawler = Crawler(db_path=self.dir / "seen_urls.db")
        self.queues: dict[str, collections.deque] = {d: collections.deque() for d in DOMAINS}
        self.replay: collections.deque = collections.deque(maxlen=REPLAY_SIZE)
        # What the seed has already read from local sources, kept so it can be
        # read again. One pass over a corpus is not learning; a small mind
        # learns the way a child re-reads a favourite book.
        self.reread: dict[str, list[dict]] = {d: [] for d in DOMAINS}
        self.epochs = 0
        self.paths: list[str] = []
        self.online = bool(online)
        self.local_busy = False
        self._seen: set[int] = set()
        self._seen_order: collections.deque = collections.deque()
        self._dirty = 0
        # counters
        self.docs_in = 0
        self.docs_deduped = 0
        self.pages = 0
        self.files = 0
        self.tokens_in = 0
        self.clauses_in = 0
        self.batches = 0
        self._rate = collections.deque(maxlen=24)   # (t, tokens)
        self._load()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        for t in data.get("topics") or []:
            self.crawler.add_topic(t)
        for u in data.get("urls") or []:
            self.crawler.add_url(u)
        self.paths = [str(p) for p in (data.get("paths") or []) if str(p).strip()]
        self.online = bool(data.get("online", self.online))
        for key in ("docs_in", "docs_deduped", "pages", "files", "tokens_in", "clauses_in"):
            setattr(self, key, int(data.get(key, 0) or 0))
        if not self.crawler.topics and not self.crawler.urls:
            for t in TOPIC_SEEDS[:8]:
                self.crawler.add_topic(t)
        try:
            blob = self.seen_path.read_bytes()
        except OSError:
            blob = b""
        for i in range(0, len(blob) - 7, 8):
            self._remember(int.from_bytes(blob[i:i + 8], "big"), persist=False)

    def save(self) -> None:
        with self.lock:
            fsutil.atomic_write_json(self.state_path, {
                "topics": list(self.crawler.topics),
                "urls": list(self.crawler.urls)[:200],
                "paths": self.paths,
                "online": self.online,
                "docs_in": self.docs_in,
                "docs_deduped": self.docs_deduped,
                "pages": self.pages,
                "files": self.files,
                "tokens_in": self.tokens_in,
                "clauses_in": self.clauses_in,
            })
            if self._dirty:
                with self.seen_path.open("ab") as fh:
                    fh.write(self._dirty_bytes)
                self._dirty = 0
                self._dirty_bytes = b""

    _dirty_bytes = b""

    def _remember(self, key: int, persist: bool = True) -> None:
        if key in self._seen:
            return
        self._seen.add(key)
        self._seen_order.append(key)
        while len(self._seen_order) > SEEN_MEMORY:
            self._seen.discard(self._seen_order.popleft())
        if persist:
            self._dirty_bytes += key.to_bytes(8, "big")
            self._dirty += 1
            if self._dirty >= 64:
                with self.seen_path.open("ab") as fh:
                    fh.write(self._dirty_bytes)
                self._dirty = 0
                self._dirty_bytes = b""

    @staticmethod
    def _key(text: str) -> int:
        body = " ".join(str(text or "").lower().split())
        return int.from_bytes(hashlib.blake2b(body.encode("utf-8", "replace"),
                                              digest_size=8).digest(), "big")

    # -- intake ----------------------------------------------------------
    def push_doc(self, doc: dict) -> bool:
        """Fingerprint, split and enqueue one document. False if already seen."""
        text = str(doc.get("text") or "")
        ok, _ = pathway.sanitize(text[:pathway.SANITY_MAX_CHARS])
        if not ok:
            return False
        key = self._key(text)
        with self.lock:
            if key in self._seen:
                self.docs_deduped += 1
                return False
        domain = doc.get("domain") or pathway.classify(text)
        if domain not in self.queues:
            domain = "language"
        pieces = pathway.chunks(text)
        if not pieces:
            return False
        keep_for_reread = str(doc.get("source") or "") != "web"
        with self.lock:
            bucket = self.queues[domain]
            for piece in pieces:
                pkey = self._key(piece)
                if pkey in self._seen:
                    self.docs_deduped += 1
                    continue
                self._remember(pkey)
                item = {
                    "text": piece, "title": str(doc.get("title") or "")[:120],
                    "url": str(doc.get("url") or ""), "source": str(doc.get("source") or "web"),
                    "domain": domain, "words": len(piece.split()),
                    "clauses": max(1, piece.count(".") + piece.count("?") + piece.count("!")),
                    "at": _now(),
                }
                bucket.append(item)
                if keep_for_reread:
                    kept = self.reread[domain]
                    if len(kept) >= REREAD_PER_DOMAIN:
                        del kept[0]
                    kept.append(item)
            while len(bucket) > QUEUE_PER_DOMAIN:
                bucket.popleft()
        with self.lock:
            self.docs_in += 1
            self.tokens_in += len(text.split())
            self.clauses_in += max(1, text.count(".") + text.count("?") + text.count("!"))
            self._rate.append((_now(), len(text.split())))
        return True

    def ingest_text(self, text: str, title: str = "pasted", domain: str = "",
                    source: str = "pack") -> dict:
        """A pasted or uploaded document enters the stream immediately."""
        ok, reason = pathway.sanitize(str(text or "")[:pathway.SANITY_MAX_CHARS * 4])
        if not ok:
            return {"ok": False, "reason": reason}
        added = self.push_doc({"text": text, "title": title,
                               "domain": domain or pathway.classify(text), "source": source})
        return {"ok": True, "queued": bool(added),
                "reason": "" if added else "already seen (content hash match)",
                "domain": domain or pathway.classify(text)}

    # -- sources ---------------------------------------------------------
    def add_topic(self, topic: str) -> dict:
        ok = self.crawler.add_topic(topic)
        return {"ok": ok, "topics": list(self.crawler.topics)}

    def add_url(self, url: str) -> dict:
        ok = self.crawler.add_url(url)
        return {"ok": ok, "urls": list(self.crawler.urls)[:50],
                "reason": "" if ok else "host not in the allowlist, or already queued"}

    def drop_topic(self, topic: str) -> dict:
        return {"ok": self.crawler.drop_topic(topic), "topics": list(self.crawler.topics)}

    def add_path(self, path: str) -> dict:
        raw = str(path or "").strip()
        if not raw:
            return {"ok": False, "reason": "a path is required"}
        p = Path(os.path.expanduser(raw))
        if not p.exists():
            return {"ok": False, "reason": f"not found: {p}"}
        if not p.is_dir() and p.suffix.lower() not in TEXT_SUFFIXES:
            return {"ok": False, "reason": f"not a text or code file: {p.name}"}
        with self.lock:
            if str(p) not in self.paths:
                self.paths.append(str(p))
        return {"ok": True, "paths": list(self.paths), "queued": self.ingest_path(p)}

    def drop_path(self, path: str) -> dict:
        with self.lock:
            self.paths = [p for p in self.paths if p != str(path)]
        return {"ok": True, "paths": list(self.paths)}

    def ingest_path(self, root: Path, budget: int = 400) -> int:
        """Walk a directory (or read one file) into the stream. Returns files read."""
        root = Path(root)
        files: list[Path] = []
        if root.is_file():
            files = [root]
        else:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
                for name in filenames:
                    if Path(name).suffix.lower() in TEXT_SUFFIXES:
                        files.append(Path(dirpath) / name)
                    if len(files) >= budget:
                        break
                if len(files) >= budget:
                    break
        read = 0
        for f in files:
            try:
                if f.stat().st_size > MAX_FILE_BYTES:
                    continue
                raw = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(raw.strip()) < 80:
                continue
            if self.push_doc({"text": raw, "title": f.name, "source": "local",
                              "domain": pathway.classify(raw)}):
                read += 1
                self.files += 1
        return read

    def drain_paths(self, budget: int = 200) -> int:
        if not self.paths:
            return 0
        read = 0
        for path in list(self.paths):
            try:
                read += self.ingest_path(Path(path), budget=budget)
            except OSError:
                continue
        return read

    def poll_web(self, rounds: int = 2) -> int:
        """One crawler pass: fetch up to `rounds` targets and queue what they hold."""
        if not self.online:
            return 0
        if self.crawler.backoff and _now() - self.crawler.last_fetch < self.crawler.backoff:
            return 0
        queued = 0
        for _ in range(max(1, rounds)):
            for doc in self.crawler.fetch_batch(self.crawler.workers):
                if self.push_doc(doc):
                    queued += 1
            if self.crawler.backoff:
                break
        self.pages = self.crawler.pages
        return queued

    # -- output ----------------------------------------------------------
    def _pick_domain(self, counts: dict, total: int, weak: set[str]) -> str:
        best, best_gap = "", -1e9
        for d in DOMAINS:
            target = TARGET_MIX[d] + (0.06 if d in weak else 0.0)
            have = counts.get(d, 0) / float(total) if total else 0.0
            gap = target - have
            if self.queues[d] and gap > best_gap:
                best, best_gap = d, gap
        return best

    def _refill(self, domains: list[str]) -> bool:
        """Queue what the seed has already read, for another pass."""
        filled = False
        for d in domains:
            if self.queues[d]:
                continue
            kept = self.reread.get(d) or []
            if not kept:
                continue
            self.queues[d].extend(dict(p) for p in kept)
            self.epochs += 1
            filled = True
        return filled

    def take(self, n: int, weak: set[str] | None = None) -> list[dict]:
        """Take `n` passages honouring the domain mix, with a replay share."""
        weak = weak or set()
        out: list[dict] = []
        with self.lock:
            counts: dict[str, int] = {}
            replay_n = int(round(n * REPLAY_SHARE)) if self.replay else 0
            for _ in range(n - replay_n):
                d = self._pick_domain(counts, len(out) + 1, weak)
                if not d and self._refill(list(DOMAINS)):
                    d = self._pick_domain(counts, len(out) + 1, weak)
                if not d:
                    break
                out.append(self.queues[d].popleft())
                counts[d] = counts.get(d, 0) + 1
            if replay_n:
                for _ in range(replay_n):
                    doc = self.replay.popleft() if self.replay else None
                    if doc:
                        out.append(dict(doc, replay=True))
            # Keep the most surprising recent passages for anti-forgetting.
            for doc in out[-max(2, n // 6):]:
                if not doc.get("replay"):
                    self.replay.append(doc)
            self.batches += 1
        return out

    def weak_domains(self, limit: int = 2) -> list[str]:
        """The domains with the fewest passages read so far."""
        totals = {d: 0 for d in DOMAINS}
        for d in DOMAINS:
            totals[d] = len(self.queues[d])
        return [d for d, _ in sorted(totals.items(), key=lambda kv: kv[1])][:limit]

    def rate(self) -> tuple[float, float]:
        """(tokens/sec, clauses/sec) over the last few seconds of intake."""
        now = _now()
        while self._rate and now - self._rate[0][0] > 10.0:
            self._rate.popleft()
        if len(self._rate) < 2:
            return 0.0, 0.0
        span = max(1e-3, self._rate[-1][0] - self._rate[0][0])
        tokens = sum(t for _, t in self._rate)
        return round(tokens / span, 1), round(tokens / 22.0 / span, 1)

    def stats(self) -> dict:
        with self.lock:
            queued = {d: len(self.queues[d]) for d in DOMAINS}
            passes = self.epochs
            total_q = sum(queued.values())
            mix = {d: round(queued[d] / total_q, 3) if total_q else 0.0 for d in DOMAINS}
            tps, cps = self.rate()
            return {
                "online": self.online,
                "queued": queued,
                "queue_total": total_q,
                "mix": mix,
                "target_mix": dict(TARGET_MIX),
                "replay": len(self.replay),
                "passes": passes,
                "topics": list(self.crawler.topics),
                "urls": list(self.crawler.urls)[:40],
                "paths": list(self.paths),
                "pages": self.crawler.pages or self.pages,
                "files": self.files,
                "docs_in": self.docs_in,
                "docs_deduped": self.docs_deduped,
                "dedup_ratio": round(self.docs_deduped / max(1, self.docs_in + self.docs_deduped), 3),
                "tokens_in": self.tokens_in,
                "clauses_in": self.clauses_in,
                "tokens_per_sec": tps,
                "clauses_per_sec": cps,
                "seen": len(self._seen),
                "urls_seen": self.crawler.seen_count(),
                "urls_skipped": self.crawler.skipped,
                "backoff": round(self.crawler.backoff, 1),
                "last_error": self.crawler.last_error,
                "batches": self.batches,
                "fixtures": self.crawler.fixtures,
                "paused_web": not self.online,
            }
