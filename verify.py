"""Check the grouped study counts with the standard library."""
import csv
from pathlib import Path


def read_counts(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(rows):
    if sorted((r["targets"], r["queries"]) for r in rows) != [(1, 40), (2, 10)]:
        raise ValueError("Expected the two original study groups")
    for r in rows:
        q = r["queries"]
        n = r["targets"] * q * 10
        if min(r.values()) < 0 or r["overlap"] > 10*q:
            raise ValueError("Out-of-range count")
        if any(r[k] != q for k in ("sift_checks", "dino_checks", "same_top10")):
            raise ValueError("Missing ranking check")
        if r["sift_geometry"] + r["sift_coarse"] != n:
            raise ValueError("Classical box count mismatch")
        if r["dino_geometry"] + r["pre_coarse"] != n:
            raise ValueError("Deep box count mismatch")
        if r["dino_masks"] + r["dino_coarse"] != r["pre_coarse"]:
            raise ValueError("Refinement count mismatch")
    return {key: sum(r[key] for r in rows) for key in rows[0] if key != 'targets'}


if __name__ == "__main__":
    s = summarize(read_counts(Path(__file__).with_name('study.csv')))
    print(f"{s['sift_checks'] + s['dino_checks']} full rankings checked in the study")
    print(f"Mean top-ten overlap = {s['overlap']/s['queries']:.2f} images")
    print(f"{s['dino_masks']} of {s['pre_coarse']} coarse boxes refined | "
          f"{s['dino_coarse']} fallbacks | {s['same_top10']} unchanged lists")
