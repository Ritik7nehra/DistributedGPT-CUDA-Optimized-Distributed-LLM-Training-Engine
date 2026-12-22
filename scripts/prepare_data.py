"""Create a training corpus at data/input.txt (or --out).

  --source stdlib       (default) the Python standard library's own source, ASCII only.
                        Fully offline and deterministic for a given Python version; the
                        SHA-256 is printed so results can state exactly what they trained on.
  --source shakespeare  downloads the public "tiny Shakespeare" text (~1.1 MB) from the
                        char-rnn GitHub repository. Needs network access; run it yourself.
  --source file --path  copy/normalise your own text file.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sysconfig
import urllib.request

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def stdlib_corpus(max_bytes: int) -> str:
    root = sysconfig.get_paths()["stdlib"]
    skip = {"site-packages", "test", "tests", "idlelib", "lib2to3", "__pycache__", "turtledemo", "ensurepip"}
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        files += [os.path.join(dirpath, f) for f in sorted(filenames) if f.endswith(".py")]
    chunks, total = [], 0
    for path in files:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = "".join(ch for ch in f.read() if ch == "\n" or 32 <= ord(ch) < 127)
        chunks.append(text)
        total += len(text)
        if total >= max_bytes:
            break
    return "".join(chunks)[:max_bytes]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["stdlib", "shakespeare", "file"], default="stdlib")
    p.add_argument("--path", help="input file for --source file")
    p.add_argument("--out", default="data/input.txt")
    p.add_argument("--max-bytes", type=int, default=2_000_000)
    a = p.parse_args()

    if a.source == "stdlib":
        text = stdlib_corpus(a.max_bytes)
    elif a.source == "shakespeare":
        with urllib.request.urlopen(SHAKESPEARE_URL, timeout=30) as r:  # noqa: S310 (fixed https URL)
            text = r.read().decode("utf-8")
    else:
        if not a.path:
            p.error("--path is required with --source file")
        with open(a.path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"wrote {a.out}: {len(text):,} chars, {len(set(text))} unique, sha256={digest}")


if __name__ == "__main__":
    main()
