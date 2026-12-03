"""Type the correct text for each saved frame. Saves to labels.json as you go.

    python3 label.py                # only frames that have no label yet
    python3 label.py --all          # go through every frame again

For each frame, type exactly what a person can read on the sign(s), then
optional tags that describe the conditions, e.g.:  far blur tilt dark glare
Tags let bench.py show where each engine breaks down.
"""
import argparse
import json
from pathlib import Path

import cv2

from common import blur_score, list_frames, load_labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-window", action="store_true", help="print paths instead of showing images")
    args = ap.parse_args()

    labels = load_labels(args.labels)
    todo = [p for p in list_frames(args.frames) if args.all or p.name not in labels]
    print(f"{len(todo)} frames to label. Enter = no readable text, '-' = skip, 'q' = quit.\n")

    for i, p in enumerate(todo, 1):
        img = cv2.imread(str(p))
        hint = f"sharpness {blur_score(img):.0f}{' (blurry)' if blur_score(img) < 100 else ''}"
        if not args.no_window:
            h, w = img.shape[:2]
            scale = min(1.0, 1280 / w)
            cv2.imshow("label", cv2.resize(img, (int(w * scale), int(h * scale))))
            cv2.waitKey(50)
        old = labels.get(p.name, {}).get("text")
        print(f"[{i}/{len(todo)}] {p}  {hint}" + (f"  current: {old!r}" if old is not None else ""))
        text = input("  text: ").strip()
        if text == "q":
            break
        if text == "-":
            continue
        tags = input("  tags: ").split()
        labels[p.name] = {"text": text, "tags": tags}
        Path(args.labels).write_text(json.dumps(labels, indent=1))

    cv2.destroyAllWindows()
    print(f"\n{len(labels)} labeled frames in {args.labels}")


if __name__ == "__main__":
    main()
