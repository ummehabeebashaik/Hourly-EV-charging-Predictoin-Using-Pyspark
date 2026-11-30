"""Find ACN .csv.gz files that Hadoop's gzip codec cannot read and write repaired copies.

A handful of files in ACN-Data-Static (7 of 85,877 at the time of writing) have trailing bytes
after the gzip stream ("decompression OK, trailing garbage ignored" in `gzip -t`). Spark fails on
them with "not a gzip file". We decompress the valid stream and re-compress it into
data/interim/repaired/<site_group>/<site>/<file>, keeping the directory layout so the
path-parsing in acn_timeseries.py still works. No data is dropped.
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import zlib
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _has_trailing_garbage(path: str) -> bool:
    with open(path, "rb") as fh:
        data = fh.read()
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    d.decompress(data)
    return len(d.unused_data) > 0


def _repair(src: str, dst: Path) -> None:
    with open(src, "rb") as fh:
        data = fh.read()
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    raw = d.decompress(data) + d.flush()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dst, "wb") as out:
        out.write(raw)


def file_list(cfg: dict[str, Any], site_groups: list[str]) -> list[str]:
    """All session files to read, with broken ones replaced by repaired copies (cached)."""
    root = Path(cfg["paths"]["acn_root"])
    interim = Path(cfg["paths"]["interim"])
    cache = interim / "repaired_files.json"
    rep_root = interim / "repaired"
    files = [
        os.path.join(dp, f)
        for g in site_groups
        for dp, _, fs in os.walk(root / g)
        for f in fs
        if f.endswith(".csv.gz")
    ]
    if cache.exists():  # stored relative to acn_root so the cache is portable
        bad = [str(root / r) for r in json.loads(cache.read_text())]
    else:
        log.info("Scanning %d files for gzip trailing garbage ...", len(files))
        bad = [f for f in files if _has_trailing_garbage(f)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([str(Path(f).relative_to(root)) for f in bad], indent=1))
    bad_set = set(bad)
    out = [f for f in files if f not in bad_set]
    for f in bad:
        rel = Path(f).relative_to(root)
        dst = rep_root / rel
        if not dst.exists():
            _repair(f, dst)
        out.append(str(dst))
    log.info("%d files (%d repaired)", len(out), len(bad))
    return out
