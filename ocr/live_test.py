"""Live webcam OCR with an on-screen readout of speed, stability, sharpness and power.

    python3 live_test.py --engine rapid-v6-tiny-trt

Keys:  s = save the raw frame to frames/ (for the benchmark set)
       space = pause / resume     q = quit

Box colors: green = confident (>= 0.85), yellow = unsure, red = likely wrong.
"""
import argparse
import csv
import statistics
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from common import blur_score, draw_dets, draw_lines, words
from engines import ENGINES, build
from jetson_stats import TegraStats


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Can't open camera {index}. Try --cam 1, or check `ls /dev/video*`.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="rapid-v4-cuda", choices=list(ENGINES))
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--save-dir", default="frames")
    ap.add_argument("--log", help="write every frame's result to this CSV")
    ap.add_argument("--headless", action="store_true", help="no window; print stats once a second (for SSH)")
    args = ap.parse_args()

    print(f"Loading {args.engine} (TensorRT engines take minutes the first time)...")
    engine = build(args.engine)
    cap = open_camera(args.cam, args.width, args.height)
    stats = TegraStats(interval_ms=500).start()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    log = None
    if args.log:
        log = csv.writer(open(args.log, "w", newline=""))
        log.writerow(["t", "latency_ms", "sharpness", "n_boxes", "mean_score", "text"])

    lat = deque(maxlen=60)       # OCR latency, last 60 frames
    changed = deque(maxlen=30)   # did the read words change vs. the previous frame?
    loop_t = deque(maxlen=30)
    prev_words, paused, last_print = None, False, 0.0
    frame = vis = None

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed")
                break
            t = time.perf_counter()
            dets = [d for d in engine(frame) if d.score >= args.min_score]
            ms = (time.perf_counter() - t) * 1000
            lat.append(ms)
            loop_t.append(time.perf_counter())

            cur = sorted(words(" ".join(d.text for d in dets)))
            if prev_words is not None:
                changed.append(cur != prev_words)
            prev_words = cur
            sharp = blur_score(frame)
            # height of the smallest text line read: tells you how far away signs can be
            heights = [(np.linalg.norm(d.box[3] - d.box[0]) + np.linalg.norm(d.box[2] - d.box[1])) / 2
                       for d in dets if len(d.box) == 4]
            min_h = f"{min(heights):.0f}px" if heights else "-"

            if log:
                mean_s = statistics.mean(d.score for d in dets) if dets else 0
                log.writerow([f"{time.time():.3f}", f"{ms:.1f}", f"{sharp:.0f}",
                              len(dets), f"{mean_s:.2f}", " ".join(cur)])

            s_lat = sorted(lat)
            p50, p95 = statistics.median(s_lat), s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))]
            fps = (len(loop_t) - 1) / (loop_t[-1] - loop_t[0]) if len(loop_t) > 1 else 0
            flicker = 100 * sum(changed) / len(changed) if changed else 0
            hw = stats.latest()
            hud = [
                f"{args.engine}",
                f"OCR {p50:.0f} ms p50 / {p95:.0f} ms p95   loop {fps:.1f} FPS",
                f"GPU {hw.get('gpu', '-')}%  CPU {hw.get('cpu', 0):.0f}%  "
                f"{hw.get('power_w', 0):.1f} W  RAM {hw.get('ram_mb', '-')} MB",
                f"sharpness {sharp:.0f}{'  BLURRY' if sharp < 100 else ''}   "
                f"text changed in {flicker:.0f}% of last {len(changed)} frames",
                f"smallest text {min_h}   read: {' '.join(cur)[:50]}",
            ]

            if args.headless:
                if time.time() - last_print > 1:
                    print(" | ".join(hud))
                    last_print = time.time()
                continue
            vis = draw_dets(frame.copy(), dets)
            draw_lines(vis, hud)
            draw_lines(vis, ["s=save  space=pause  q=quit"], origin=(10, vis.shape[0] - 12))

        cv2.imshow("drone OCR live test", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("s") and frame is not None:
            p = save_dir / f"live_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
            cv2.imwrite(str(p), frame)
            print(f"saved {p}")

    stats.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
