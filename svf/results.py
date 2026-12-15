"""Reading results/results*.jsonl: one place that decides which rows count.

On Colab results/ is a folder on Drive that only ever grows, so it still holds rows that must not be used:
smoke-test rows, and detection rows trained before the DETR learning-rate fix (DETR heads at 10x the base lr
collapsed to "no object", 0 mAP; the ViT used DETR implicitly then). Those are skipped here, so the grid
re-runs them and the tables never show them, whatever is on Drive.
"""
import json
from pathlib import Path

DET_REV = 2  # detection rows from the fixed code carry "det_rev": 2


def is_stale(r):
    if "_smoke" in r.get("tag", ""):
        return True
    if r.get("task") == "det" and r.get("det_rev", 1) < DET_REV:
        # only DETR and the ViT were broken; RetinaNet on CNNs was trained correctly before the fix
        return r.get("det_head") == "detr" or str(r.get("backbone", "")).startswith("vit")
    return False


def read_rows(path):
    try:
        return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    except (OSError, ValueError):  # a half-synced Drive file: the next read gets it whole
        return []


def load_results(folder="results"):
    """Valid rows of results.jsonl, results.local.jsonl and every shard's results.s<i>.jsonl, one per tag."""
    rows = {}
    for p in sorted(Path(folder).glob("results*.jsonl")):
        for r in read_rows(p):
            if not is_stale(r):
                rows[r["tag"]] = r
    return rows


def clean_file(path):
    """Drop stale rows from one results file in place (used on the copy that gets published)."""
    rows = read_rows(path)
    keep = [r for r in rows if not is_stale(r)]
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in keep))
    return len(rows) - len(keep)


if __name__ == "__main__":  # python -m svf.results <folder>: clean every results*.jsonl in it
    import sys
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for p in sorted(folder.glob("results*.jsonl")):
        n = clean_file(p)
        if n:
            print(f"{p}: dropped {n} stale row(s)")
