"""Benchmark OCR engines on a fixed set of labeled frames.

    python3 bench.py                                  # every engine
    python3 bench.py --engines rapid-v4-cuda rapid-v6-tiny-trt

Each engine runs in its own process so GPU memory and CUDA state from one
engine can't affect the next. Results:
    results/summary.csv            one row per engine per run
    results/<engine>_frames.csv    per-frame details
    results/fails/<engine>/        frames it got wrong, with boxes drawn
"""
import argparse
import csv
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

from common import draw_dets, draw_lines, list_frames, load_labels, score_frame
from engines import ENGINES, build
from jetson_stats import TegraStats

SUMMARY_FIELDS = [
    "run", "engine", "frames", "load_s", "fps", "p50_ms", "p95_ms", "max_ms",
    "word_f1", "word_recall", "word_precision", "cer", "hit_rate", "false_alarm_rate",
    "gpu_pct", "cpu_pct", "power_w", "fps_per_w", "ram_used_mb",
]


def pct(sorted_vals, p):
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * p))]


def fmt(v, nd=2):
    return "" if v is None else round(v, nd)


def run_one(name, args):
    out_dir = Path(args.out)
    frames = list_frames(args.frames)
    if not frames:
        raise SystemExit(f"No images in {args.frames}/")
    labels = load_labels(args.labels)
    imgs = [(p.name, cv2.imread(str(p))) for p in frames]

    stats = TegraStats().start()
    time.sleep(2)  # idle reading before the engine loads
    idle = stats.summary()

    t0 = time.perf_counter()
    engine = build(name)
    load_s = time.perf_counter() - t0

    for i in range(args.warmup):  # first calls are slow: CUDA init, autotuning
        engine(imgs[i % len(imgs)][1])

    mark = stats.mark()
    preds, lat = [], []
    t_run = time.perf_counter()
    for _ in range(args.repeat):
        for fname, img in imgs:
            t = time.perf_counter()
            dets = [d for d in engine(img) if d.score >= args.min_score]
            lat.append((time.perf_counter() - t) * 1000)
            preds.append((fname, img, dets))
    total = time.perf_counter() - t_run
    hw = stats.summary(mark)
    stats.stop()

    # --- accuracy (first pass only; repeats are for timing) ---
    rows, by_tag = [], defaultdict(list)
    fail_dir = out_dir / "fails" / name
    fail_dir.mkdir(parents=True, exist_ok=True)
    for fname, img, dets in preds[: len(imgs)]:
        pred_text = " ".join(d.text for d in dets)
        lab = labels.get(fname)
        row = {"frame": fname, "pred": pred_text, "gt": lab["text"] if lab else ""}
        if lab is not None:
            s = score_frame(pred_text, lab["text"])
            row.update(s)
            for tag in lab.get("tags", []) or ["untagged"]:
                by_tag[tag].append(s)
            if not s.get("hit", True) or s.get("false_alarm"):
                vis = draw_dets(img.copy(), dets)
                draw_lines(vis, [f"GT:  {lab['text']}", f"OCR: {pred_text}"])
                cv2.imwrite(str(fail_dir / fname), vis)
        rows.append(row)

    scored = [r for r in rows if "matched" in r]
    gt_w = sum(r["gt_words"] for r in scored)
    pr_w = sum(r["pred_words"] for r in scored)
    m = sum(r["matched"] for r in scored)
    recall = m / gt_w if gt_w else None
    precision = m / pr_w if pr_w else None
    f1 = 2 * recall * precision / (recall + precision) if recall and precision else 0.0
    text_rows = [r for r in scored if "cer" in r]
    empty_rows = [r for r in scored if "false_alarm" in r]

    lat_s = sorted(lat)
    fps = len(lat) / total
    ram_used = (hw["ram_peak_mb"] - idle["ram_peak_mb"]
                if hw["ram_peak_mb"] and idle["ram_peak_mb"] else None)
    summary = {
        "run": args.run, "engine": name, "frames": len(imgs),
        "load_s": fmt(load_s, 1), "fps": fmt(fps, 1),
        "p50_ms": fmt(statistics.median(lat_s), 1), "p95_ms": fmt(pct(lat_s, 0.95), 1),
        "max_ms": fmt(lat_s[-1], 1),
        "word_f1": fmt(f1, 3), "word_recall": fmt(recall, 3),
        "word_precision": fmt(precision, 3),
        "cer": fmt(statistics.mean(r["cer"] for r in text_rows), 3) if text_rows else "",
        "hit_rate": fmt(sum(r["hit"] for r in text_rows) / len(text_rows), 3) if text_rows else "",
        "false_alarm_rate": fmt(sum(r["false_alarm"] for r in empty_rows) / len(empty_rows), 3)
        if empty_rows else "",
        "gpu_pct": fmt(hw["gpu_pct"], 0), "cpu_pct": fmt(hw["cpu_pct"], 0),
        "power_w": fmt(hw["power_w"], 1),
        "fps_per_w": fmt(fps / hw["power_w"], 2) if hw["power_w"] else "",
        "ram_used_mb": fmt(ram_used, 0),
    }

    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"{name}_frames.csv", "w", newline="") as f:
        keys = ["frame", "gt", "pred", "gt_words", "pred_words", "matched",
                "cer", "hit", "false_alarm"]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    summary_path = out_dir / "summary.csv"
    new = not summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        w = csv.DictWriter(f, SUMMARY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(summary)

    print(f"\n=== {name} ===")
    for k in SUMMARY_FIELDS[2:]:
        print(f"  {k:17} {summary[k]}")
    if by_tag:
        print("  by tag:            recall   CER    hit")
        for tag, ss in sorted(by_tag.items()):
            g = sum(s["gt_words"] for s in ss)
            rc = sum(s["matched"] for s in ss) / g if g else 0
            t = [s for s in ss if "cer" in s]
            cer = statistics.mean(s["cer"] for s in t) if t else 0
            hit = sum(s["hit"] for s in t) / len(t) if t else 0
            print(f"    {tag:15} {rc:6.2f} {cer:6.2f} {hit:6.2f}  ({len(ss)} frames)")
    print(f"  wrong frames saved to {fail_dir}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+", default=list(ENGINES))
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--repeat", type=int, default=1, help="timing passes over the set")
    ap.add_argument("--min-score", type=float, default=0.5, help="drop reads below this confidence")
    ap.add_argument("--run", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        run_one(args.child, args)
        return

    failed = []
    for name in args.engines:
        cmd = [sys.executable, __file__, "--child", name, "--run", args.run,
               "--frames", args.frames, "--labels", args.labels, "--out", args.out,
               "--warmup", str(args.warmup), "--repeat", str(args.repeat),
               "--min-score", str(args.min_score)]
        if subprocess.run(cmd).returncode != 0:
            failed.append(name)

    path = Path(args.out) / "summary.csv"
    if path.exists():
        rows = [r for r in csv.DictReader(open(path)) if r["run"] == args.run]
        cols = ["engine", "fps", "p95_ms", "word_f1", "cer", "hit_rate",
                "false_alarm_rate", "power_w", "fps_per_w", "ram_used_mb"]
        print("\n" + " | ".join(f"{c:>18}" if c == "engine" else f"{c:>10}" for c in cols))
        for r in sorted(rows, key=lambda r: -float(r["word_f1"] or 0)):
            print(" | ".join(f"{r[c]:>18}" if c == "engine" else f"{r[c]:>10}" for c in cols))
    if failed:
        print(f"\nEngines that crashed (see errors above): {', '.join(failed)}")


if __name__ == "__main__":
    main()
