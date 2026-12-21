#!/usr/bin/env python3
"""Build a large training corpus for SeedNet.

The decoder needs far more than the bundled dialogue to stop overfitting, and
the Wikipedia extract API only returns article intros. This fetches public
domain books (clean prose), optionally raw wiki articles, and joins them with
the bundled conversation and code. Output goes under runtime/ (gitignored).
"""
import argparse
import glob
import os
import re
import sys
import time
import urllib.request

BOOKS = [
    ("alice", "https://www.gutenberg.org/files/11/11-0.txt"),
    ("frankenstein", "https://www.gutenberg.org/files/84/84-0.txt"),
    ("time-machine", "https://www.gutenberg.org/files/35/35-0.txt"),
    ("pride", "https://www.gutenberg.org/files/1342/1342-0.txt"),
    ("sherlock", "https://www.gutenberg.org/files/1661/1661-0.txt"),
]
UA = {"User-Agent": "SeedMind/1.0 (corpus builder)"}


def fetch(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - a flaky mirror must not stop the build
            if i + 1 == tries:
                print(f"  skip {url}: {exc}", file=sys.stderr)
                return ""
            time.sleep(1.5 * (i + 1))
    return ""


def gutenberg(text):
    start = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    end = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", text, re.I)
    if start:
        text = text[start.end():]
    if end:
        text = text[:end.start()]
    return text


def wiki_raw(text):
    text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\]]*\]", " ", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"^=+\s*|\s*=+$", "", text, flags=re.M)
    return text


def paragraphs(text):
    """One paragraph per line, never cut in the middle of a sentence.

    The decoder trains on ~2 KB blocks of consecutive lines, so a newline is a
    real paragraph break to it. Hard-wrapping prose at 160 columns taught it
    to predict a line break in the middle of a sentence; keeping each
    paragraph whole lets the model learn where sentences actually end.
    """
    out = []
    for para in text.split("\n"):
        para = " ".join(para.split())
        if para:
            out.append(para)
    return out


def code_lines(text):
    """Source lines verbatim: indentation is syntax in Python and Go, and a
    builder that collapsed it taught the decoder to write functions whose
    bodies do not line up with their headers."""
    return [line.rstrip() for line in text.split("\n") if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runtime/corpus/large.txt")
    ap.add_argument("--books", default=",".join(b[0] for b in BOOKS))
    ap.add_argument("--wiki", default="", help="comma-separated article titles (raw wikitext)")
    args = ap.parse_args()

    lines = []
    want = set(b for b in args.books.split(",") if b)
    for name, url in BOOKS:
        if name not in want:
            continue
        text = fetch(url)
        if not text:
            continue
        lines.extend(paragraphs(gutenberg(text)))
        print(f"  {name}: {len(text)} bytes")

    for title in [t.strip() for t in args.wiki.split(",") if t.strip()]:
        url = "https://en.wikipedia.org/w/index.php?title=%s&action=raw" % urllib.parse.quote(title.replace(" ", "_"))
        text = fetch(url)
        if text:
            lines.extend(paragraphs(wiki_raw(text)))
            print(f"  wiki {title}: {len(text)} bytes")

    for path in sorted(glob.glob("data/corpus/*.txt")):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines.extend(paragraphs(f.read()))
        print(f"  {path}")
    for path in sorted(glob.glob("data/code/*")):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines.extend(code_lines(f.read()))
        print(f"  {path}")

    # Keep ASCII: the decoder learns bytes, and curly quotes are noise on a phone.
    clean = []
    for line in lines:
        # rstrip, never strip: a code line's leading indentation is syntax.
        line = line.encode("ascii", "ignore").decode("ascii").rstrip()
        if line.strip():
            clean.append(line)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="ascii") as f:
        f.write("\n".join(clean) + "\n")
    print(f"wrote {args.out}: {len(clean)} lines, {sum(len(l) + 1 for l in clean)} bytes")


if __name__ == "__main__":
    import urllib.parse  # noqa: E402 - only the wiki branch needs it
    main()
