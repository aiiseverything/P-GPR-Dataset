#!/usr/bin/env python3
"""Rebuild train/val/test so that survey lines of the same acquisition setting
(工况) never straddle two splits.

Grouping rule -- two images belong to the same group when all three hold:
  1. same filename prefix   (same GPR device / session, e.g. AIR_ vs IECAS_)
  2. close file index       (|i - j| <= --gap, i.e. acquired back to back)
  3. close image width      (|wi - wj| / max <= --tol, i.e. same line length)
Groups are then transitively merged (union-find) and assigned atomically.

Width alone is not usable as the grouping key: transitive chaining over the
full dataset collapses ~100 images into a single component.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                   help="dataset root holding the current train/val/test dirs")
    p.add_argument("--out", type=Path, default=None,
                   help="output root (default: <root>/dataset_grouped)")
    p.add_argument("--tol", type=float, default=0.05,
                   help="max relative width difference to call two lines equal")
    p.add_argument("--gap", type=int, default=3,
                   help="max file-index distance to call two lines consecutive")
    p.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.20, 0.10),
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--in-place", action="store_true",
                   help="replace <root>/{train,val,test} instead of writing --out")
    p.add_argument("--dry-run", action="store_true", help="report only, copy nothing")
    return p.parse_args()


class Sample:
    """One image plus its label, wherever it currently lives."""

    __slots__ = ("stem", "prefix", "index", "width", "image", "label", "n_pipe", "n_steel")

    def __init__(self, image: Path, label: Path | None):
        self.stem = image.stem
        prefix, _, num = self.stem.rpartition("_")
        self.prefix = prefix or self.stem
        self.index = int(num) if num.isdigit() else -1
        self.width = Image.open(image).size[0]
        self.image = image
        self.label = label
        self.n_pipe = self.n_steel = 0
        if label is not None and label.exists():
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                cls = line.split()[0]
                if cls == "1":
                    self.n_pipe += 1
                elif cls == "0":
                    self.n_steel += 1


def collect(root: Path) -> list[Sample]:
    """Load every unique sample from the existing splits.

    The published dataset ships 4 images in two splits at once (identical bytes);
    de-duplicating by stem here is what removes that leakage.
    """
    seen: dict[str, Sample] = {}
    dupes: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        img_dir = root / split / "images"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() != ".png":
                continue
            dupes[img.stem].append(split)
            if img.stem in seen:
                continue
            label = root / split / "labels" / f"{img.stem}.txt"
            seen[img.stem] = Sample(img, label if label.exists() else None)

    cross = {s: v for s, v in dupes.items() if len(v) > 1}
    if cross:
        print(f"[dedup] {len(cross)} image(s) appeared in multiple splits, kept once:")
        for stem, splits in sorted(cross.items()):
            print(f"         {stem}: {' + '.join(splits)}")
    return list(seen.values())


def build_groups(samples: list[Sample], tol: float, gap: int) -> list[list[Sample]]:
    """Union-find over (same prefix, close index, close width)."""
    order = sorted(range(len(samples)), key=lambda i: (samples[i].prefix, samples[i].index))
    parent = list(range(len(samples)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for pos, i in enumerate(order):
        si = samples[i]
        for j in order[pos + 1:]:
            sj = samples[j]
            if sj.prefix != si.prefix:
                break
            if sj.index - si.index > gap:
                break
            if abs(si.width - sj.width) / max(si.width, sj.width) <= tol:
                union(i, j)

    buckets: dict[int, list[Sample]] = defaultdict(list)
    for i in range(len(samples)):
        buckets[find(i)].append(samples[i])
    groups = [sorted(g, key=lambda s: s.index) for g in buckets.values()]
    groups.sort(key=lambda g: (g[0].prefix, g[0].index))
    return groups


def assign(groups: list[list[Sample]], ratios, seed: int) -> dict[str, list[Sample]]:
    """Greedy largest-first packing: place each group in the split that is
    furthest below its image quota, so ratios stay close despite atomic groups."""
    total = sum(len(g) for g in groups)
    quota = dict(zip(SPLITS, (r * total for r in ratios)))

    # per-device quota, so each split keeps both GPR devices represented
    dev_total = Counter(s.prefix for g in groups for s in g)
    dev_quota = {sp: {d: n * r for d, n in dev_total.items()}
                 for sp, r in zip(SPLITS, ratios)}

    out: dict[str, list[Sample]] = {s: [] for s in SPLITS}
    pipes: dict[str, int] = {s: 0 for s in SPLITS}
    dev_have: dict[str, Counter] = {s: Counter() for s in SPLITS}

    rng = random.Random(seed)
    shuffled = groups[:]
    rng.shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)

    def score(split: str, g: list[Sample]) -> tuple:
        dev = g[0].prefix  # groups are device-pure: prefix is part of the key
        # normalized remaining room, overall and for this group's device;
        # last term keeps the rare `pipe` class from piling up in one split.
        return (
            -(quota[split] - len(out[split])) / max(quota[split], 1e-9)
            - (dev_quota[split][dev] - dev_have[split][dev]) / max(dev_quota[split][dev], 1e-9),
            pipes[split] / max(quota[split], 1e-9),
            split,
        )

    for g in shuffled:
        target = min(SPLITS, key=lambda s: score(s, g))
        out[target].extend(g)
        pipes[target] += sum(x.n_pipe for x in g)
        dev_have[target].update(x.prefix for x in g)
    for s in SPLITS:
        out[s].sort(key=lambda x: (x.prefix, x.index))
    return out


def verify(assignment: dict[str, list[Sample]], groups: list[list[Sample]]) -> None:
    """Fail loudly if any group or any stem crosses a split boundary."""
    where = {s.stem: split for split, items in assignment.items() for s in items}

    seen = Counter(s.stem for items in assignment.values() for s in items)
    dupes = [k for k, v in seen.items() if v > 1]
    assert not dupes, f"stem in more than one split: {dupes}"

    bad = []
    for g in groups:
        splits = {where[s.stem] for s in g}
        if len(splits) > 1:
            bad.append(([s.stem for s in g], sorted(splits)))
    assert not bad, f"group split across sets: {bad}"
    print("[verify] no image duplicated, no group split across sets -- OK")


def report(assignment: dict[str, list[Sample]], groups: list[list[Sample]]) -> None:
    total = sum(len(v) for v in assignment.values())
    print(f"\n{len(groups)} groups over {total} images "
          f"(largest {max(len(g) for g in groups)}, "
          f"singletons {sum(1 for g in groups if len(g) == 1)})\n")
    devices = sorted({s.prefix for g in groups for s in g})
    dev_hdr = "".join(f"{d:>8}" for d in devices)
    hdr = (f"{'split':<6}{'imgs':>6}{'ratio':>8}{'groups':>8}{'pipe':>7}{'steel':>7}"
           f"{dev_hdr}{'width range':>16}")
    print(hdr)
    print("-" * len(hdr))
    where = {s.stem: sp for sp, items in assignment.items() for s in items}
    for split in SPLITS:
        items = assignment[split]
        ng = sum(1 for g in groups if where[g[0].stem] == split)
        widths = [s.width for s in items]
        per_dev = Counter(s.prefix for s in items)
        print(f"{split:<6}{len(items):>6}{len(items) / total:>8.1%}{ng:>8}"
              f"{sum(s.n_pipe for s in items):>7}{sum(s.n_steel for s in items):>7}"
              f"{''.join(f'{per_dev.get(d, 0):>8}' for d in devices)}"
              f"{f'{min(widths)}-{max(widths)}':>16}")
    print("-" * len(hdr))
    all_items = [s for v in assignment.values() for s in v]
    all_dev = Counter(s.prefix for s in all_items)
    print(f"{'all':<6}{total:>6}{1:>8.1%}{len(groups):>8}"
          f"{sum(s.n_pipe for s in all_items):>7}{sum(s.n_steel for s in all_items):>7}"
          f"{''.join(f'{all_dev.get(d, 0):>8}' for d in devices)}")


def write_out(assignment: dict[str, list[Sample]], groups: list[list[Sample]],
              out_root: Path, src_root: Path) -> None:
    gid = {s.stem: i for i, g in enumerate(groups) for s in g}
    for split in SPLITS:
        for sub in ("images", "labels"):
            d = out_root / split / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        for s in assignment[split]:
            shutil.copy2(s.image, out_root / split / "images" / s.image.name)
            if s.label is not None:
                shutil.copy2(s.label, out_root / split / "labels" / f"{s.stem}.txt")
        # a stale Ultralytics cache would silently re-serve the old file list
        for stale in (out_root / split).glob("labels.cache"):
            stale.unlink()

    (out_root / "data.yaml").write_text(
        f"path: {out_root}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "nc: 2\n"
        "names:\n"
        "  0: steel\n"
        "  1: pipe\n"
    )

    manifest = out_root / "splits_grouped.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "split", "group_id", "prefix", "index", "width", "pipe", "steel"])
        for split in SPLITS:
            for s in assignment[split]:
                w.writerow([s.image.name, split, gid[s.stem], s.prefix,
                            s.index, s.width, s.n_pipe, s.n_steel])
    print(f"\nwrote {out_root}  (data.yaml + splits_grouped.csv)")
    if out_root != src_root:
        print(f"point training at {out_root / 'data.yaml'}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_root = root if args.in_place else (args.out or root / "dataset_grouped").resolve()

    samples = collect(root)
    if not samples:
        raise SystemExit(f"no images found under {root}/{{train,val,test}}/images")
    groups = build_groups(samples, args.tol, args.gap)
    assignment = assign(groups, args.ratios, args.seed)
    verify(assignment, groups)
    report(assignment, groups)

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return
    write_out(assignment, groups, out_root, root)


if __name__ == "__main__":
    main()
