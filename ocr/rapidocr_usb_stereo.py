"""OCR on the USB stereo camera (one USB cable, both lenses in one frame).

Most USB stereo cameras show up as ONE ordinary webcam (/dev/videoN) whose
frames hold the left and right images side by side, e.g. 2560x720 = two
1280x720 images. This script opens that camera, cuts each frame in half and
runs RapidOCR (PP-OCRv6 tiny on TensorRT by default) on one half or both.

On the Jetson, from this folder:
    v4l2-ctl --list-devices                       # which /dev/videoN is the camera
    v4l2-ctl -d /dev/video0 --list-formats-ext    # which sizes it offers
    python3 rapidocr_usb_stereo.py                # window with boxes
    python3 rapidocr_usb_stereo.py --headless     # over SSH: prints text only
    python3 rapidocr_usb_stereo.py --cam 1 --width 1280 --height 480

Keys (window mode):  s = save the full stereo frame to frames/
                     e = switch eye (left / right / both)    q = quit
Stop headless mode with Ctrl+C.
"""
import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from common import blur_score, draw_dets, draw_lines
from engines import ENGINES, build

EYES = ["left", "right", "both"]


def fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"


def open_camera(src, width, height, fps):
    """src: camera index ("0"), a device path ("/dev/video0") or a video file."""
    if src.isdigit() or src.startswith("/dev/"):
        dev = int(src) if src.isdigit() else src
        # Windows: DirectShow honors MJPG + custom sizes; the default (MSMF) often doesn't
        backend = {"Linux": cv2.CAP_V4L2, "Windows": cv2.CAP_DSHOW}.get(platform.system(), cv2.CAP_ANY)
        cap = cv2.VideoCapture(dev, backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(dev)
        if cap.isOpened():
            # Ask for MJPG first: raw YUYV at stereo sizes is limited to a few FPS over USB 2.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep only the newest frame
    else:
        cap = cv2.VideoCapture(src)  # a recorded video, for testing without the camera
    return cap if cap.isOpened() else None


def split(frame, stereo):
    """Return {"left": img, "right": img} for side-by-side frames, else {"left": frame}."""
    if not stereo:
        return {"left": frame}
    half = frame.shape[1] // 2
    return {"left": np.ascontiguousarray(frame[:, :half]),
            "right": np.ascontiguousarray(frame[:, half:])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", default="0", help="camera index, /dev/videoN, or a video file")
    ap.add_argument("--width", type=int, default=2560, help="FULL stereo frame width (both eyes)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stereo", choices=["auto", "on", "off"], default="auto",
                    help="auto = treat the frame as side by side if it's much wider than tall")
    ap.add_argument("--eye", choices=EYES, default="left", help="which half to run OCR on")
    ap.add_argument("--engine", default="rapid-v6-tiny-trt", choices=list(ENGINES))
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--headless", action="store_true", help="no window; print results (for SSH)")
    ap.add_argument("--save-dir", default="frames")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = run until stopped)")
    args = ap.parse_args()

    print(f"Loading {args.engine} (a TensorRT engine is built on its first run: several minutes)...")
    engine = build(args.engine)
    is_live = args.cam.isdigit() or args.cam.startswith("/dev/")
    save_dir = Path(args.save_dir)
    eye, n_frames, quit_ = args.eye, 0, False

    try:
        while not quit_:
            cap = open_camera(args.cam, args.width, args.height, args.fps)
            if cap is None:
                if not is_live:
                    raise SystemExit(f"Can't open {args.cam}")
                print(f"Camera {args.cam} not found - retrying in 3s (check `ls /dev/video*`)")
                time.sleep(3)
                continue

            ok, frame = cap.read()
            if not ok:
                print("Camera opened but gave no frame - retrying in 3s")
                cap.release()
                time.sleep(3)
                continue
            h, w = frame.shape[:2]
            stereo = {"on": True, "off": False}.get(args.stereo, w / h >= 2.2)
            print(f"Camera connected: {w}x{h} {fourcc_str(cap)} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps "
                  f"(asked for {args.width}x{args.height})")
            if stereo:
                print(f"Side-by-side stereo: each eye is {w // 2}x{h}")
            else:
                print("Frame isn't side by side, so OCR runs on the whole frame. If this camera should be "
                      "stereo, pick a wider size from `v4l2-ctl --list-formats-ext`, or pass --stereo on.")
                if eye != "left":
                    eye = "left"

            while ok:
                views = split(frame, stereo)
                run_eyes = ["left", "right"] if (eye == "both" and stereo) else [eye]
                results = {}
                for e in run_eyes:
                    t = time.perf_counter()
                    dets = [d for d in engine(views[e]) if d.score >= args.min_score]
                    results[e] = (dets, (time.perf_counter() - t) * 1000)

                for e, (dets, ms) in results.items():
                    text = "  ".join(f"{d.text} ({d.score:.2f})" for d in dets) or "(no text)"
                    tag = f"[{e}] " if stereo else ""
                    print(f"{tag}{ms:4.0f} ms  {text}")

                n_frames += 1
                if args.max_frames and n_frames >= args.max_frames:
                    quit_ = True
                    break

                if not args.headless:
                    halves = []
                    for e in (["left", "right"] if stereo else ["left"]):
                        v = views[e].copy()
                        if e in results:
                            draw_dets(v, results[e][0])
                        halves.append(v)
                    vis = cv2.hconcat(halves) if len(halves) > 1 else halves[0]
                    ms_txt = "  ".join(f"{e} {ms:.0f} ms" for e, (_, ms) in results.items())
                    draw_lines(vis, [f"{args.engine}   OCR on: {eye}   {ms_txt}",
                                     f"{w}x{h} {'stereo' if stereo else 'single'}   "
                                     f"sharpness {blur_score(views[run_eyes[0]]):.0f}"])
                    draw_lines(vis, ["s=save  e=switch eye  q=quit"], origin=(10, vis.shape[0] - 12))
                    if vis.shape[1] > 1600:  # fit a 2560-wide frame on screen
                        s = 1600 / vis.shape[1]
                        vis = cv2.resize(vis, None, fx=s, fy=s)
                    cv2.imshow("USB stereo OCR", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_ = True
                        break
                    if key == ord("e") and stereo:
                        eye = EYES[(EYES.index(eye) + 1) % len(EYES)]
                        print(f"OCR on: {eye}")
                    if key == ord("s"):
                        save_dir.mkdir(exist_ok=True)
                        p = save_dir / f"stereo_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                        cv2.imwrite(str(p), frame)
                        print(f"saved {p}")

                ok, frame = cap.read()

            cap.release()
            if not quit_:
                if not is_live:
                    break
                print("Lost the camera - reconnecting in 3s")
                time.sleep(3)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
