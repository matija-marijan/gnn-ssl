"""Check whether two generated datasets are paired sample-by-sample.

Two datasets are "paired" when sample i in both holds the same scene: same room,
RT60, and source/mic (x, y). This is what paired comparisons across grid cells
(e.g. `compare.py`, h1 vs hrand) assume when they match rows by `sample_idx`.

What is compared, per split, from `<dataset>/<split>/metadata.json`:
- room_dims, rt60                   (drawn first; should always match)
- source and mic (x, y)             (must match for the pair to hold)
- source and mic z                  (only compared with --compare-z; differs by design
                                     between h1 and hrand cells)

The speech file is not stored in the metadata. It is drawn after the geometry from
the same per-sample RNG stream, so if a sample's geometry matches exactly, the
same number of draws were consumed and the speech file and crop match too.

Why pairing can break between h1 and hrand: the mic/source rejection loop
(`sydra/sydra/random/coordinates.py`, `generate_mic_and_source_coords`) checks the
3-D distance. With all devices at z = 1, distances are smaller, so some draws are
rejected in the h1 cell but accepted in the hrand cell; from that point on the two
samples use different random numbers.

Usage:
    python scripts/check_pairing.py datasets/<a> datasets/<b> [--splits test_4m ...]
        [--compare-z] [--tol 1e-9] [--show 5]
"""

import argparse
import json
import math
from pathlib import Path


def _load(dataset_dir, split):
    with open(Path(dataset_dir) / split / "metadata.json") as f:
        return json.load(f)


def _flatten_points(points):
    """Return a list of [x, y, z] from arbitrarily nested coordinate lists."""
    if points and isinstance(points[0], (int, float)):
        return [points]
    out = []
    for p in points:
        out.extend(_flatten_points(p))
    return out


def _max_abs_diff(a, b, dims):
    pa, pb = _flatten_points(a), _flatten_points(b)
    if len(pa) != len(pb):
        return math.inf
    return max((abs(p[d] - q[d]) for p, q in zip(pa, pb) for d in dims), default=0.0)


def _sample_key(meta):
    """Sample index from signals_dir ("samples/<i>"), so ordering differences are caught."""
    return int(Path(meta["signals_dir"]).name)


def compare_split(meta_a, meta_b, tol, compare_z):
    a = {_sample_key(m): m for m in meta_a}
    b = {_sample_key(m): m for m in meta_b}
    common = sorted(set(a) & set(b))
    xy_dims = (0, 1, 2) if compare_z else (0, 1)

    fields = {"room_dims": [], "rt60": [], "source_xy": [], "mic_xy": []}
    mismatched = []
    for i in common:
        ma, mb = a[i], b[i]
        diffs = {
            "room_dims": _max_abs_diff(ma["room_dims"], mb["room_dims"], (0, 1, 2)),
            "rt60": abs(ma["rt60"] - mb["rt60"]),
            "source_xy": _max_abs_diff(ma["source_coordinates"], mb["source_coordinates"], xy_dims),
            "mic_xy": _max_abs_diff(ma["mic_coordinates"], mb["mic_coordinates"], xy_dims),
        }
        bad = [k for k, v in diffs.items() if v > tol]
        for k in fields:
            fields[k].append(diffs[k] <= tol)
        if bad:
            mismatched.append((i, bad, diffs))

    return {
        "n_a": len(a), "n_b": len(b), "n_common": len(common),
        "match_frac": {k: (sum(v) / len(v) if v else float("nan")) for k, v in fields.items()},
        "n_fully_paired": len(common) - len(mismatched),
        "mismatched": mismatched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset_a")
    parser.add_argument("dataset_b")
    parser.add_argument("--splits", nargs="+",
                        default=["test_4m", "test_5m", "test_6m", "test_7m"])
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--compare-z", action="store_true",
                        help="Also require z to match (use for cells with the same height mode).")
    parser.add_argument("--show", type=int, default=5, help="Mismatched samples to print per split.")
    args = parser.parse_args()

    print(f"A: {args.dataset_a}\nB: {args.dataset_b}\n"
          f"compare z: {args.compare_z}, tol: {args.tol}\n")
    header = f"{'split':<10} {'n_a':>6} {'n_b':>6} {'room':>7} {'rt60':>7} {'src_xy':>7} {'mic_xy':>7} {'paired':>14}"
    print(header)
    print("-" * len(header))
    results = {}
    for split in args.splits:
        r = compare_split(_load(args.dataset_a, split), _load(args.dataset_b, split),
                          args.tol, args.compare_z)
        results[split] = r
        f = r["match_frac"]
        paired = f"{r['n_fully_paired']}/{r['n_common']} ({r['n_fully_paired'] / max(r['n_common'], 1):.1%})"
        print(f"{split:<10} {r['n_a']:>6} {r['n_b']:>6} {f['room_dims']:>7.1%} {f['rt60']:>7.1%} "
              f"{f['source_xy']:>7.1%} {f['mic_xy']:>7.1%} {paired:>14}")

    for split, r in results.items():
        if not r["mismatched"]:
            continue
        print(f"\n{split}: first {min(args.show, len(r['mismatched']))} of {len(r['mismatched'])} mismatched samples")
        for i, bad, diffs in r["mismatched"][:args.show]:
            d = ", ".join(f"{k}={diffs[k]:.3g}" for k in bad)
            print(f"  sample {i}: {d}")


if __name__ == "__main__":
    main()
