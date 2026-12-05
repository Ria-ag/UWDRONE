"""Shirt and pants color of each person seen by the USB stereo camera.

Pipeline, one frame at a time:
  1. exposure + white balance
                     - brighten dim frames (the camera tends to underexpose, which
                       makes dark colors look black), then a white-balance
                       correction measured on gray things (walls, pavement)
  2. find people     - YOLOv8n, class 0 ("person"). Side view uses the pose model
                       (finds shoulders, hips, knees); top-down uses the
                       segmentation model (outlines exactly which pixels are the person)
  3. clothing pixels - shirt: the area between shoulders and hips
                       pants: a strip down each leg, mid-thigh to mid-shin
                       (long coats and jackets cover the upper thighs)
                       (top-down: shirt only - a ring around the head, kept only
                       where the person is; pants can't be told apart from above)
  4. name the color  - every pixel votes for a color name (HSV rules);
                       the winner's share of the votes is the confidence
     (people cut off by the left/right edge of the frame are reported "unsure")
  5. smooth          - each person's last N answers are voted on, so one
                       bad frame doesn't flip the result

Needs: pip install ultralytics  (the YOLO models download on the first run, ~7 MB each)
Run from the folder that has rapidocr_usb_stereo.py next to it:
    python3 clothing_color_usb_stereo.py --cam 0
    python3 clothing_color_usb_stereo.py --cam 0 --view down     # camera looking down
    python3 clothing_color_usb_stereo.py --headless              # over SSH

Keys: s = save frame   e = switch eye (left/right)   d = show clothing masks   q = quit
On the Jetson, use a TensorRT model for speed:
    yolo export model=yolov8n-pose.pt format=engine half=True
    python3 clothing_color_usb_stereo.py --model yolov8n-pose.engine
"""
import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from rapidocr_usb_stereo import fourcc_str, open_camera, split

REGIONS = ("shirt", "pants")
TINT = {"shirt": (255, 0, 255), "pants": (255, 255, 0)}  # mask colors with d: magenta, cyan

# BGR colors used to draw each answer on screen
DRAW = {
    "red": (40, 40, 220), "orange": (0, 140, 255), "yellow": (0, 220, 240),
    "green": (60, 180, 60), "blue": (220, 110, 30), "purple": (170, 60, 140),
    "pink": (190, 130, 255), "brown": (40, 80, 130), "beige": (160, 200, 225), "black": (30, 30, 30),
    "white": (245, 245, 245), "gray": (140, 140, 140), "unsure": (0, 200, 255), "-": (0, 200, 255),
}


# ---------- step 1: exposure + white balance ----------
def auto_exposure(img, target=230, max_gain=3.0):
    """Brighten an underexposed frame so its brightest 0.5% of pixels reach ~target.

    Returns (image, gain). Never darkens. Multiplying all channels by the same gain
    keeps hues, and spreads dark colors apart again: dark green (25,40,25) becomes
    (55,88,55), clearly green, while black (20,20,22) stays nearly neutral.
    """
    # 99.5th percentile: small highlights (a white sign, a window) count, so a normally
    # exposed scene isn't brightened - over-brightening turns brown into orange
    bright = np.percentile(img.max(axis=2), 99.5)
    gain = float(np.clip(target / max(bright, 1.0), 1.0, max_gain))
    if gain < 1.05:
        return img, 1.0
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8), gain


def gray_world(img, max_change=0.18):
    """Remove the light's color cast, judged only from pixels that are already near-gray.

    Walls, pavement and white signs show the cast; colorful clothing doesn't, and
    using it (plain gray-world) would wash out a big beige or green hoodie.
    Each channel changes by at most ~18%.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    neutral = (hsv[..., 1] < 60) & (hsv[..., 2] > 60)
    if neutral.mean() < 0.05:  # almost nothing gray in view: leave the colors alone
        return img
    means = img[neutral].astype(np.float32).mean(axis=0) + 1e-6
    gains = np.clip(means.mean() / means, 1 - max_change, 1 + max_change)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


# ---------- step 3: clothing pixels ----------
L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 5, 6, 11, 12, 13, 14, 15, 16  # COCO keypoints


def seen(kpts, *idx):
    return kpts is not None and all(kpts[i, 2] > 0.5 for i in idx)


def clothing_masks(shape, box, view, kpts=None, outline=None):
    """{"shirt": mask, "pants": mask or None} - full-image masks for one person.

    kpts:    17 x 3 pose keypoints (x, y, confidence), from a -pose model
    outline: N x 2 polygon around the person, from a -seg model
    pants is None when it can't be judged (legs not visible, or top-down view).
    """
    h, w = shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    shirt = np.zeros((h, w), np.uint8)
    pants = None

    if view == "side":
        if seen(kpts, L_SH, R_SH):
            ls, rs = kpts[L_SH, :2], kpts[R_SH, :2]
            if seen(kpts, L_HIP, R_HIP):
                lh, rh = kpts[L_HIP, :2], kpts[R_HIP, :2]
            else:  # hips out of view (close-up): assume the torso is ~1.3 shoulder-widths tall
                down = np.array([0, 1.3 * np.linalg.norm(ls - rs)])
                lh, rh = ls + down, rs + down
            quad = np.array([ls, rs, rh, lh], np.float32)
            c = quad.mean(axis=0)
            cv2.fillPoly(shirt, [(c + 0.7 * (quad - c)).astype(np.int32)], 255)  # shrink 30%
        else:  # no pose keypoints: below the face, above the belt, away from the arms
            shirt[y1 + int(0.20 * bh):y1 + int(0.55 * bh), x1 + int(0.25 * bw):x1 + int(0.75 * bw)] = 255

        if seen(kpts, L_HIP, R_HIP, L_KNEE, R_KNEE):
            pants = np.zeros((h, w), np.uint8)
            lh, rh = kpts[L_HIP, :2], kpts[R_HIP, :2]
            thick = max(3, int(0.40 * np.linalg.norm(lh - rh)))  # narrower than the leg
            for hip, knee, ank in ((lh, kpts[L_KNEE, :2], L_ANK), (rh, kpts[R_KNEE, :2], R_ANK)):
                # mid-thigh to mid-shin: long coats and jackets often cover the upper thigh
                a = hip + 0.5 * (knee - hip)
                b = knee + 0.5 * (kpts[ank, :2] - knee) if kpts[ank, 2] > 0.5 else knee
                cv2.line(pants, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, thick)
        elif kpts is None:  # no pose model: upper legs are roughly 60-85% down the box
            pants = np.zeros((h, w), np.uint8)
            pants[y1 + int(0.60 * bh):y1 + int(0.85 * bh), x1 + int(0.30 * bw):x1 + int(0.70 * bw)] = 255
    else:
        # top-down: the middle of the box, minus the head in the very center
        c = (x1 + bw // 2, y1 + bh // 2)
        cv2.ellipse(shirt, c, (int(0.35 * bw), int(0.35 * bh)), 0, 0, 360, 255, -1)
        cv2.ellipse(shirt, c, (int(0.15 * bw), int(0.15 * bh)), 0, 0, 360, 0, -1)

    if outline is not None and len(outline) >= 3:  # keep only pixels that are the person
        person = np.zeros((h, w), np.uint8)
        cv2.fillPoly(person, [outline.astype(np.int32)], 255)
        shirt &= person
        if pants is not None:
            pants &= person
    return {"shirt": shirt, "pants": pants}


# ---------- step 4: color name for each pixel ----------
def name_pixels(hsv):
    """Return an array of color names, one per pixel (hsv: N x 3, OpenCV ranges)."""
    H, S, V = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    chroma = S * V // 255  # = max(B,G,R) - min(B,G,R): how colorful, regardless of brightness
    out = np.empty(len(hsv), dtype=object)

    # Black: very dark, or dark AND nearly neutral. Testing darkness alone called
    # dark brown, navy and dark green "black"; black cloth stays neutral even in warm light.
    dark = (V < 30) | ((V < 80) & (chroma < 22))
    grayish = (S < 45) & ~dark
    out[dark] = "black"
    out[grayish & (V >= 185)] = "white"
    out[grayish & (V < 185)] = "gray"

    col = ~dark & ~grayish
    # OpenCV hue runs 0-179 (degrees / 2)
    hue_names = [(0, 8, "red"), (8, 21, "orange"), (21, 34, "yellow"), (34, 85, "green"),
                 (85, 128, "blue"), (128, 148, "purple"), (148, 170, "pink"), (170, 180, "red")]
    for lo, hi, name in hue_names:
        out[col & (H >= lo) & (H < hi)] = name
    # dark orange/red is brown; pale orange/yellow is beige; pale red is pink
    out[col & (H < 21) & (V < 120)] = "brown"
    out[col & (H >= 8) & (H < 34) & (S < 100) & (V >= 120)] = "beige"
    out[col & ((H < 8) | (H >= 170)) & (S < 110) & (V > 150)] = "pink"
    return out


def region_color(hsv_img, mask, min_share):
    """(name, share, runner_up_name, runner_up_share) for the pixels under mask."""
    if mask is None:
        return "-", 0.0, "", 0.0
    pix = hsv_img[mask > 0]
    if len(pix) < 50:  # too few pixels to judge
        return "unsure", 0.0, "", 0.0
    top = Counter(name_pixels(pix)).most_common(2) + [("", 0)]
    (name, n), (name2, n2) = top[0], top[1]
    share = n / len(pix)
    return (name if share >= min_share else "unsure"), share, name2, n2 / len(pix)


# ---------- step 5: per-person smoothing ----------
class Smoother:
    """Matches each box to the nearest person from the last frames and votes on their answers."""

    def __init__(self, history, max_jump):
        self.tracks, self.history, self.max_jump, self.next_id = [], history, max_jump, 1

    def update(self, people):
        """people: [(box, {"shirt": name, "pants": name})] -> [(id, {"shirt": stable, ...})]"""
        now, out = time.time(), []
        for box, colors in people:
            c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            best = min(self.tracks, key=lambda t: np.linalg.norm(t["c"] - c), default=None)
            if best is None or np.linalg.norm(best["c"] - c) > self.max_jump or best["seen"] == now:
                best = {"id": self.next_id, "votes": {r: deque(maxlen=self.history) for r in REGIONS}}
                self.next_id += 1
                self.tracks.append(best)
            best.update(c=c, seen=now)
            stable = {}
            for r in REGIONS:
                if colors[r] not in ("unsure", "-"):
                    best["votes"][r].append(colors[r])
                v = best["votes"][r]
                stable[r] = Counter(v).most_common(1)[0][0] if v else colors[r]
            out.append((best["id"], stable))
        self.tracks = [t for t in self.tracks if now - t["seen"] < 2.0]  # forget people gone 2 s
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", default="0", help="camera index, /dev/videoN, image or video file")
    ap.add_argument("--width", type=int, default=2560, help="FULL stereo frame width (both eyes)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stereo", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--eye", choices=["left", "right"], default="left")
    ap.add_argument("--view", choices=["side", "down"], default="side",
                    help="side = camera at people's height, down = drone looking straight down")
    ap.add_argument("--model", help="YOLO weights (.pt, or .engine on the Jetson). Default: "
                    "yolov8n-pose.pt for --view side, yolov8n-seg.pt for --view down")
    ap.add_argument("--conf", type=float, default=0.4, help="minimum person-detection confidence")
    ap.add_argument("--min-share", type=float, default=0.35,
                    help="below this share of the pixels, answer 'unsure'")
    ap.add_argument("--history", type=int, default=10, help="frames each person's answer is voted over")
    ap.add_argument("--no-wb", action="store_true", help="turn off gray-world white balance")
    ap.add_argument("--no-exposure", action="store_true", help="turn off automatic brightening")
    ap.add_argument("--max-gain", type=float, default=3.0, help="most the frame may be brightened")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--save-dir", default="frames")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO
    args.model = args.model or ("yolov8n-pose.pt" if args.view == "side" else "yolov8n-seg.pt")
    print(f"Loading {args.model} ...")
    model = YOLO(args.model)

    is_live = args.cam.isdigit() or args.cam.startswith("/dev/")
    is_image = Path(args.cam).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    eye, n_frames, show_masks = args.eye, 0, False

    cap = None
    while not is_image:
        cap = open_camera(args.cam, args.width, args.height, args.fps)
        if cap is not None:
            break
        if not is_live:
            raise SystemExit(f"Can't open {args.cam}")
        print(f"Camera {args.cam} not found - retrying in 3s")
        time.sleep(3)

    def read():
        if is_image:
            img = cv2.imread(args.cam)
            return img is not None, img
        return cap.read()

    ok, frame = read()
    if not ok or frame is None:
        raise SystemExit("No frame from the camera")
    h, w = frame.shape[:2]
    stereo = {"on": True, "off": False}.get(args.stereo, w / h >= 2.2)
    src = "image" if is_image else f"{fourcc_str(cap)} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps"
    print(f"Input: {w}x{h} {src}  ->  {'side-by-side stereo, using the ' + eye + ' half' if stereo else 'single image'}")
    smoother = Smoother(args.history, max_jump=0.15 * (w // 2 if stereo else w))

    try:
        while ok:
            img = split(frame, stereo)[eye if stereo else "left"]
            gain = 1.0
            if not args.no_exposure:
                img, gain = auto_exposure(img, max_gain=args.max_gain)
            if not args.no_wb:
                img = gray_world(img)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            t = time.perf_counter()
            res = model(img, classes=[0], conf=args.conf, verbose=False)[0]
            det_ms = (time.perf_counter() - t) * 1000
            boxes = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes is not None else []
            confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
            kpts = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
            outlines = res.masks.xy if res.masks is not None else None

            found = []  # (box, person_conf, masks, {region: (name, share, name2, share2)})
            for i, (box, pconf) in enumerate(zip(boxes, confs)):
                box = np.clip(box, 0, [img.shape[1], img.shape[0]] * 2)
                masks = clothing_masks(img.shape, box, args.view,
                                       kpts[i] if kpts is not None else None,
                                       outlines[i] if outlines is not None else None)
                result = {r: region_color(hsv, masks[r], args.min_share) for r in REGIONS}
                if box[0] <= 2 or box[2] >= img.shape[1] - 3:  # cut off by the frame edge: a guess
                    result = {r: ("unsure" if result[r][0] != "-" else "-",) + result[r][1:] for r in REGIONS}
                found.append((box, pconf, masks, result))
            stable = smoother.update([(f[0], {r: f[3][r][0] for r in REGIONS}) for f in found])

            for (box, pconf, masks, result), (pid, st) in zip(found, stable):
                now = ", ".join(f"{r} {n} {s:.2f}" + (f" [{n2} {s2:.2f}]" if n2 else "")
                                for r, (n, s, n2, s2) in result.items() if n != "-")
                print(f"person {pid}: shirt {st['shirt']:7s} pants {st['pants']:7s}  (this frame: {now})")
            if not found:
                print(f"(no people)  {det_ms:.0f} ms")
            if n_frames == 0 and gain > 1.0:
                print(f"Frame was dark: brightening x{gain:.1f}" +
                      ("  - at the limit; raise the camera's exposure if you can" if gain >= args.max_gain - 0.01 else ""))

            n_frames += 1
            if args.max_frames and n_frames >= args.max_frames:
                break

            if not args.headless:
                vis = img.copy()
                for (box, pconf, masks, result), (pid, st) in zip(found, stable):
                    x1, y1, x2, y2 = box
                    if show_masks:  # tint the pixels that voted
                        for r in REGIONS:
                            if masks[r] is not None:
                                m = masks[r] > 0
                                vis[m] = (0.5 * vis[m] + 0.5 * np.array(TINT[r])).astype(np.uint8)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), DRAW[st["shirt"]], 3)
                    lines = [f"#{pid} shirt: {st['shirt']}"] + ([f"pants: {st['pants']}"] if st["pants"] != "-" else [])
                    for j, label in enumerate(lines):
                        y = y1 + 26 * (j + 1)  # inside the top of the box
                        col = DRAW[st["shirt" if j == 0 else "pants"]]
                        cv2.putText(vis, label, (x1 + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
                        cv2.putText(vis, label, (x1 + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                hud = (f"{args.model}  {det_ms:.0f} ms  view={args.view}  eye={eye}  "
                       f"brightened x{gain:.1f}{' (camera too dark)' if gain >= args.max_gain - 0.01 else ''}  "
                       f"wb={'off' if args.no_wb else 'on'}")
                cv2.putText(vis, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(vis, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                if show_masks:
                    cv2.putText(vis, "magenta = shirt pixels, cyan = pants pixels", (10, vis.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow("clothing color", vis)
                key = cv2.waitKey(0 if is_image else 1) & 0xFF
                if key == ord("d"):
                    show_masks = not show_masks
                    if is_image:
                        continue  # redraw the same picture
                elif key == ord("q") or is_image:
                    break
                if key == ord("e") and stereo:
                    eye = "right" if eye == "left" else "left"
                if key == ord("s"):
                    Path(args.save_dir).mkdir(exist_ok=True)
                    p = Path(args.save_dir) / f"people_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(p), frame)
                    print(f"saved {p}")
            elif is_image:
                break

            ok, frame = read()
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
