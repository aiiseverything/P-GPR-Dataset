#!/usr/bin/env python3
"""Swap dataset images for their calibrated versions and remap YOLO labels.

Calibration resamples each B-scan's traces onto a uniform 2 mm spacing using the
recorded odometer positions, so every image width changes and the horizontal
axis is warped *non-uniformly*. Copying the PNGs over the old ones without
touching the labels would leave every box misplaced, so this script recovers the
old-column -> new-column correspondence from the pixel data itself.

Method
------
1. Build the normalized cross-correlation matrix between old and new columns
   (both are the same traces, only repositioned, so corresponding columns
   correlate ~1.0).
2. Find the best *monotonic* alignment through that matrix with DTW. Monotonicity
   matters: survey lines are spatial, so column order cannot be permuted, and a
   plain per-column argmax produces order inversions (13-24 per image observed).
3. Map each box's left and right edge through the alignment and rebuild
   cx/w. Edges are mapped rather than the center alone so that non-uniform
   stretching changes box width as it should.

`y`/`h` are untouched: calibration only affects the horizontal axis (height
stays 256).

Why not the provided `clabels/`: it maps only each box's center column and drops
any box whose correlation falls below 0.98, which silently deletes 507 of 1504
boxes (70 IECAS images, 8 of them emptied). This script keeps all 1504.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path,
                   default=Path(__file__).resolve().parents[1] / "dataset_grouped",
                   help="dataset root with train/val/test to update")
    p.add_argument("--calibrated", type=Path,
                   default=Path("/Users/maple/Desktop/P-GPR/calibrated"),
                   help="directory of calibrated PNGs (flat, named <stem>.png)")
    p.add_argument("--out", type=Path, default=None,
                   help="write here instead of updating --dataset in place")
    p.add_argument("--band", type=int, default=0,
                   help="DTW band half-width in columns. 0 (default) scales the "
                        "band to 30%% of the larger width per image, which covers "
                        "the widest old<->new ratio observed (3.2x) at ~2s/image "
                        "for the largest files; pass a fixed value to override")
    p.add_argument("--min-corr", type=float, default=0.90,
                   help="warn if an image's mean path correlation falls below this")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def load_gray(path: Path) -> np.ndarray:
    """Grayscale float array, H x W. Calibrated PNGs are RGBA-wrapped gray."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def zscore_columns(a: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=0, keepdims=True)
    return a / (a.std(axis=0, keepdims=True) + 1e-8)


def align_columns(old: np.ndarray, new: np.ndarray, band: int) -> tuple[np.ndarray, float]:
    """Monotonic old-column -> new-column map via banded DTW on correlation.

    Returns (map of length W_old, mean correlation along the chosen path).
    """
    O, N = zscore_columns(old), zscore_columns(new)
    corr = (O.T @ N) / O.shape[0]           # W_old x W_new, ~1.0 on true pairs
    w_old, w_new = corr.shape

    # cost = 1 - corr, restricted to a diagonal band for speed and to forbid
    # wild jumps (widths differ by at most a few percent).
    NEG = -1e18
    diag = np.abs(np.arange(w_new)[None, :] * (w_old - 1)
                  - np.arange(w_old)[:, None] * (w_new - 1))
    scale = max(w_old - 1, 1)
    allowed = diag <= band * scale

    score = np.full((w_old, w_new), NEG, dtype=np.float64)
    back = np.zeros((w_old, w_new), dtype=np.int8)  # 0 diag, 1 up(skip new), 2 left(skip old)

    first = np.where(allowed[0])[0]
    score[0, first] = corr[0, first]
    for i in range(1, w_old):
        cols = np.where(allowed[i])[0]
        prev = score[i - 1]
        # candidates: match (i-1,j-1), consume a new column (i,j-1), consume an
        # old column (i-1,j)
        cand_diag = np.full(w_new, NEG)
        cand_diag[1:] = prev[:-1]
        cand_diag[0] = prev[0] if i == 1 else NEG
        cand_up = prev                      # i-1 -> i with same j
        row = np.full(w_new, NEG)
        for j in cols:
            best, arg = cand_diag[j], 0
            if cand_up[j] > best:
                best, arg = cand_up[j], 1
            if j > 0 and row[j - 1] > best:  # left move within this row
                best, arg = row[j - 1], 2
            if best <= NEG / 2:
                continue
            row[j] = best + corr[i, j]
            back[i, j] = arg
        score[i] = row

    # backtrack from the best end cell
    j = int(np.argmax(score[w_old - 1]))
    mapping = np.zeros(w_old, dtype=np.int64)
    path_corr: list[float] = []
    i = w_old - 1
    while i >= 0:
        mapping[i] = j
        path_corr.append(float(corr[i, j]))
        move = back[i, j]
        if i == 0:
            break
        if move == 0:
            i, j = i - 1, max(j - 1, 0)
        elif move == 1:
            i -= 1
        else:
            j = max(j - 1, 0)
    # enforce non-decreasing (left moves can leave plateaus, never inversions)
    mapping = np.maximum.accumulate(mapping)
    return mapping, float(np.mean(path_corr))


def remap_label(text: str, mapping: np.ndarray, w_old: int, w_new: int) -> tuple[str, int]:
    """Rewrite cx/w of every YOLO box through `mapping`. y/h pass through."""
    out: list[str] = []
    clipped = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = parts[0], *(float(v) for v in parts[1:])

        # box edges in old pixels
        x0 = (cx - bw / 2) * w_old
        x1 = (cx + bw / 2) * w_old
        i0 = int(np.clip(round(x0), 0, w_old - 1))
        i1 = int(np.clip(round(x1), 0, w_old - 1))
        if i1 < i0:
            i0, i1 = i1, i0

        n0, n1 = float(mapping[i0]), float(mapping[i1])
        if n1 < n0:
            n0, n1 = n1, n0
        # a degenerate mapping (both edges onto one column) would zero the width;
        # keep at least one pixel
        if n1 - n0 < 1.0:
            mid = (n0 + n1) / 2
            n0, n1 = mid - 0.5, mid + 0.5

        new_cx = (n0 + n1) / 2 / w_new
        new_bw = (n1 - n0) / w_new
        # clamp fully inside the frame
        lo, hi = new_cx - new_bw / 2, new_cx + new_bw / 2
        lo_c, hi_c = max(lo, 0.0), min(hi, 1.0)
        if (lo_c, hi_c) != (lo, hi):
            clipped += 1
        new_cx, new_bw = (lo_c + hi_c) / 2, hi_c - lo_c
        out.append(f"{cls} {new_cx:.8f} {cy:.8f} {new_bw:.8f} {bh:.8f}")
    return "\n".join(out) + ("\n" if out else ""), clipped


def main() -> None:
    args = parse_args()
    src = args.dataset.resolve()
    cal = args.calibrated.resolve()
    dst = (args.out.resolve() if args.out else src)

    if not cal.is_dir():
        raise SystemExit(f"calibrated dir not found: {cal}")

    tasks = []
    missing = []
    for split in SPLITS:
        img_dir = src / split / "images"
        if not img_dir.is_dir():
            raise SystemExit(f"missing {img_dir}")
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() != ".png":
                continue
            c = cal / img.name
            if not c.exists():
                missing.append(img.name)
                continue
            tasks.append((split, img, c, src / split / "labels" / f"{img.stem}.txt"))
    if missing:
        raise SystemExit(f"{len(missing)} image(s) have no calibrated counterpart: "
                         f"{missing[:10]}")

    if dst != src and not args.dry_run:
        for split in SPLITS:
            for sub in ("images", "labels"):
                (dst / split / sub).mkdir(parents=True, exist_ok=True)
        for extra in ("data.yaml", "splits_grouped.csv"):
            if (src / extra).exists():
                shutil.copy2(src / extra, dst / extra)

    rows = []
    worst = []
    total_boxes = total_clipped = 0
    for split, img, c, lab in tasks:
        old = load_gray(img)
        new = load_gray(c)
        if old.shape[0] != new.shape[0]:
            raise SystemExit(f"{img.name}: height changed {old.shape[0]} -> {new.shape[0]}")
        mapping, mean_corr = align_columns(old, new, args.band or max(150, round(0.3 * max(old.shape[1], new.shape[1]))))
        w_old, w_new = old.shape[1], new.shape[1]

        text = lab.read_text() if lab.exists() else ""
        n_old = sum(1 for l in text.splitlines() if len(l.split()) == 5)
        new_text, clipped = remap_label(text, mapping, w_old, w_new)
        n_new = sum(1 for l in new_text.splitlines() if l.strip())
        assert n_new == n_old, f"{img.name}: lost boxes {n_old} -> {n_new}"
        total_boxes += n_new
        total_clipped += clipped

        rows.append((img.name, split, w_old, w_new, n_new, round(mean_corr, 4)))
        worst.append((mean_corr, img.name))

        if not args.dry_run:
            # store as 8-bit grayscale to match the dataset's documented format
            Image.fromarray(new.astype(np.uint8), mode="L").save(
                dst / split / "images" / img.name, optimize=True)
            (dst / split / "labels" / f"{img.stem}.txt").write_text(new_text)

    worst.sort()
    low = [w for w in worst if w[0] < args.min_corr]
    print(f"processed {len(rows)} images, {total_boxes} boxes remapped "
          f"({total_clipped} clipped at the frame edge)")
    print("lowest mean path correlation:")
    for corr, name in worst[:8]:
        print(f"  {name:<16} {corr:.4f}")
    if low:
        print(f"\n{len(low)} image(s) below --min-corr={args.min_corr} "
              f"(alignment less certain, spot-check these): "
              f"{[n for _, n in low]}")

    if not args.dry_run:
        with (dst / "calibration_remap.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "split", "width_old", "width_new", "boxes", "mean_corr"])
            w.writerows(rows)
        print(f"\nwrote images + labels under {dst}")
        print(f"remap report: {dst / 'calibration_remap.csv'}")
    else:
        print("\n[dry-run] nothing written")


if __name__ == "__main__":
    main()
