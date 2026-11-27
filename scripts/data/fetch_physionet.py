#!/usr/bin/env python3
"""Polite parallel fetcher for OPEN-ACCESS PhysioNet files (stdlib only).

PhysioNet can be slow per connection from some networks, so:
  * `index`   splits each large file into byte ranges fetched in parallel, resumable
              (a part file's current size is its resume offset), then concatenates;
  * `records` fetches WFDB records (.hea + .dat) listed in a CSV, resumable, skipping any
              record whose files are complete and whose .hea checksum matches the samples.
Parallelism defaults to 6 connections: a normal download-manager level, not an attempt to
defeat the server's throttle with hundreds of sockets.

  python scripts/data/fetch_physionet.py index   --dest DIR --files record_list.csv machine_measurements.csv
  python scripts/data/fetch_physionet.py records --dest DIR --paths results/mimic/ecg/cohort_ecg_records.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # wfdb_complete imports numpy: one
    os.environ.setdefault(_v, "1")                                         # BLAS thread (login-node thread limit)

BASE = "https://physionet.org/files/mimic-iv-ecg/1.0"
UA = "CPF-research-fetch/0.1 (+contact: researcher; open-access PhysioNet download)"
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(url: str, out: Path, start: int, end: int, *, retries: int = 1000) -> None:
    """Fetch bytes [start, end] (inclusive) into `out`, appending from out's current size."""
    want = end - start + 1
    delay = 5
    for _ in range(retries):
        have = out.stat().st_size if out.exists() else 0
        if have >= want:
            return
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, out.open("ab") as fh:
                if r.status not in (206, 200):
                    raise urllib.error.HTTPError(url, r.status, "bad status", r.headers, None)
                while True:
                    chunk = r.read(64 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            delay = 5
        except Exception as e:  # noqa: BLE001 -- network blips: back off and resume
            log(f"  retry {out.name}: {type(e).__name__}: {str(e)[:80]}")
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"gave up on {out}")


def fetch_index(dest: Path, name: str, conns: int) -> None:
    url = f"{BASE}/{name}"
    out = dest / name
    size = head_size(url)
    if out.exists() and out.stat().st_size == size and not list(dest.glob(f"{name}.part*")):
        log(f"ok    {name} ({size:,} B)")
        return
    parts_dir = dest / f".{name}.parts"
    parts_dir.mkdir(exist_ok=True)
    if out.exists() and out.stat().st_size < size and not any(parts_dir.iterdir()):
        out.rename(parts_dir / "base")          # reuse a partial single-connection download as bytes [0, have)
    base = parts_dir / "base"
    base_len = base.stat().st_size if base.exists() else 0
    rem = size - base_len
    step = -(-rem // conns)
    ranges = [(base_len + i * step, min(base_len + (i + 1) * step, size) - 1) for i in range(conns) if base_len + i * step < size]
    t0 = time.time()
    log(f"get   {name}: {size:,} B, {len(ranges)} ranges (+{base_len:,} B already)")
    with ThreadPoolExecutor(len(ranges)) as ex:
        futs = [ex.submit(fetch_range, url, parts_dir / f"p{i:03d}", a, b) for i, (a, b) in enumerate(ranges)]
        for f in as_completed(futs):
            f.result()
    tmp = dest / f".{name}.assembling"
    with tmp.open("wb") as fh:
        if base.exists():
            fh.write(base.read_bytes())
        for i in range(len(ranges)):
            fh.write((parts_dir / f"p{i:03d}").read_bytes())
    if tmp.stat().st_size != size:
        raise RuntimeError(f"{name}: assembled {tmp.stat().st_size} != {size}")
    tmp.replace(out)
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()
    dt = time.time() - t0
    log(f"done  {name}: {size:,} B in {dt / 60:.1f} min ({(size - base_len) / max(dt, 1) / 1024:.0f} KB/s)")


def wfdb_complete(stem: Path) -> bool:
    """True if <stem>.hea and <stem>.dat exist and the samples match the header checksums."""
    hea, dat = stem.with_suffix(".hea"), stem.with_suffix(".dat")
    if not (hea.exists() and dat.exists() and hea.stat().st_size > 0 and dat.stat().st_size > 0):
        return False
    try:
        import numpy as np
        import wfdb
        rec = wfdb.rdrecord(str(stem), physical=False)
        # WFDB header checksums are UNSIGNED 16-bit: sum of samples mod 65536 (0..65535)
        got = np.asarray(rec.d_signal, dtype=np.int64).sum(axis=0) % 65536
        return len(rec.checksum) == len(got) and all(int(g) == int(c) % 65536 for g, c in zip(got, rec.checksum))
    except Exception:  # noqa: BLE001 -- unreadable == incomplete
        return False


def fetch_record(dest: Path, rel: str) -> str:
    stem = dest / rel
    if wfdb_complete(stem):
        return "skip"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".hea", ".dat"):
        f = stem.with_suffix(ext)
        if f.exists():
            f.unlink()                     # incomplete/corrupt: refetch from scratch
        fetch_small(f"{BASE}/{rel}{ext}", f)
    return "ok" if wfdb_complete(stem) else "bad"


def fetch_small(url: str, out: Path, retries: int = 1000) -> None:
    """One GET per file (no HEAD round trip): small files are refetched whole on any failure;
    completeness = received bytes == Content-Length (and the WFDB checksum afterwards)."""
    part = out.with_suffix(out.suffix + ".part")
    delay = 5
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                want = int(r.headers.get("Content-Length", -1))
                data = r.read()
            if want >= 0 and len(data) != want:
                raise IOError(f"short read {len(data)}/{want}")
            part.write_bytes(data)
            part.replace(out)
            return
        except Exception as e:  # noqa: BLE001
            log(f"  retry {out.name}: {type(e).__name__}: {str(e)[:80]}")
            time.sleep(delay)
            delay = min(delay * 2, 120)
    raise RuntimeError(f"gave up on {out}")


def fetch_records(dest: Path, paths_csv: Path, conns: int, col: str = "path") -> int:
    rels = [r[col] for r in csv.DictReader(paths_csv.open())]
    log(f"records: {len(rels):,} listed in {paths_csv}")
    stats = {"ok": 0, "skip": 0, "bad": 0, "err": 0}
    t0, done = time.time(), 0
    failed = dest / "_failed_records.txt"
    with ThreadPoolExecutor(conns) as ex:
        futs = {ex.submit(fetch_record, dest, r): r for r in rels}
        for f in as_completed(futs):
            try:
                stats[f.result()] += 1
            except Exception as e:  # noqa: BLE001
                stats["err"] += 1
                with LOCK, failed.open("a") as fh:
                    fh.write(f"{futs[f]}\t{type(e).__name__}: {e}\n")
            done += 1
            if done % 200 == 0 or done == len(rels):
                rate = (stats["ok"] or 1) / max(time.time() - t0, 1)
                eta = (len(rels) - done) / max(rate, 1e-9) / 3600
                log(f"  {done:,}/{len(rels):,}  {stats}  ~{rate * 3600:,.0f} new rec/h  eta {eta:.1f} h")
    log(f"records finished: {stats}")
    return 0 if stats["bad"] == 0 and stats["err"] == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["index", "records"])
    ap.add_argument("--dest", default=os.environ.get("CPF_MIMIC_ECG", str(Path(__file__).resolve().parents[2] / "data/mimic-iv-ecg/1.0")))
    ap.add_argument("--files", nargs="*", default=["record_list.csv", "machine_measurements.csv", "waveform_note_links.csv"])
    ap.add_argument("--paths", default=None)
    ap.add_argument("--conns", type=int, default=6)
    args = ap.parse_args()
    dest = Path(args.dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    if args.conns > 8:
        raise SystemExit("--conns > 8 refused: stay at download-manager levels against PhysioNet")
    if args.mode == "index":
        for name in args.files:
            fetch_index(dest, name, args.conns)
        return 0
    if not args.paths:
        raise SystemExit("--paths CSV (column 'path') required for records")
    return fetch_records(dest, Path(args.paths), args.conns)


if __name__ == "__main__":
    raise SystemExit(main())
