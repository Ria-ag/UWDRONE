# Drone OCR comparison kit (Jetson Orin Nano)

Compares OCR engines on the Jetson's GPU, using your own sign footage.

| File | What it does |
|---|---|
| `live_test.py` | Webcam view with boxes, speed, power, sharpness and stability on screen. Press `s` to save frames. |
| `label.py` | You type the correct text for each saved frame; it writes `labels.json`. |
| `bench.py` | Runs every engine on the same labeled frames and prints a comparison table. |
| `engines.py` | The engines. Add new ones here. |
| `rapidocr_jetson_csi.py` | Live RapidOCR on a CSI ribbon-cable camera (IMX219) through GStreamer. |
| `rapidocr_usb_stereo.py` | Live RapidOCR on the USB stereo camera (DC5V). Splits the side-by-side frame into left and right eyes. |
| `clothing_color_usb_stereo.py` | Finds people on the USB stereo camera and names their shirt and pants colors. See section 5. |

## Engines included

| Name | Model | Runs on |
|---|---|---|
| `rapid-v4-cuda` | PP-OCRv4 mobile (**the baseline**) | ONNX Runtime + CUDA |
| `rapid-v5-cuda` | PP-OCRv5 mobile | ONNX Runtime + CUDA |
| `rapid-v6-tiny-cuda` / `rapid-v6-small-cuda` | PP-OCRv6 tiny / small (newest) | ONNX Runtime + CUDA |
| `rapid-v5-trt`, `rapid-v6-tiny-trt`, `rapid-v6-small-trt` | same models | **TensorRT FP16** |
| `easyocr` | CRAFT + CRNN | PyTorch + CUDA |

These PP-OCR models are the same ones PaddleOCR uses. PaddlePaddle itself has
no easy install on JetPack 6, so RapidOCR is the practical way to run them on
the Jetson, and testing them here is your PaddleOCR test. NVIDIA's own
OCDNet/OCRNet is listed at the end as a second round.

---

## 1. Setup on the Jetson (one time)

Everything below runs **on the Jetson**, not on your Mac.

### 1a. Check JetPack

```bash
cat /etc/nv_tegra_release
dpkg -l | grep nvidia-jetpack
```

**JetPack 6.2 or newer** (CUDA 12.6) is strongly recommended. It adds the
"MAXN SUPER" power mode, which makes the Orin Nano much faster, and the
TensorRT engines need CUDA 12.6 or newer. If you're on JetPack 5 or 6.0/6.1,
upgrade first.

### 1b. Python (system-wide, no virtual environment)

Everything installs into the Jetson's own Python 3 with `pip3`. Use `pip3 install`
**without** `sudo`: the packages land in `~/.local` and every script you run as
your user sees them, and nothing under `/usr` gets overwritten. Always type
`python3` and `pip3`, because Ubuntu has no plain `python` command.

```bash
sudo apt install -y python3-pip
pip3 install -U pip "numpy<2"
python3 -c "import cv2, tensorrt; print('OpenCV', cv2.__version__, '| TensorRT', tensorrt.__version__)"
```

The last line should print both versions. Both come with JetPack, and JetPack's
OpenCV can read CSI cameras through GStreamer, which the drone camera may need.
If `cv2` is missing, run `sudo apt install -y python3-opencv`.

Note that global packages are shared by everything on the Jetson. If you also
run ROS or other Python tools on it, a version change here (numpy especially)
affects them too.

### Offline install of RapidOCR + TensorRT (replaces 1d and 1e)

This folder already contains everything for the TensorRT engines (`rapid-*-trt`):
`jetson_wheels/` holds the Python packages for the Jetson (ARM64, Python 3.10),
and `models/` holds the OCR model files. On the Jetson, from this folder:

```bash
bash install_jetson.sh
python3 smoke_test.py rapid-v6-tiny-trt
```

The install script checks Python, TensorRT and OpenCV, installs the wheels into
`~/.local`, and tests that `cuda-python` can use the GPU. The smoke test builds
the TensorRT engine (several minutes the first time, then cached in `models/`)
and reads a test image.

To refresh the wheels or models later, run these on a computer with internet:
`bash download_wheels.sh` and `OCR_ALLOW_CPU=1 python3 prefetch_models.py`.

The `-cuda` engines also need ONNX Runtime with GPU support (1c), and EasyOCR
needs PyTorch (1f). Neither is included in the offline wheels.

### 1c. ONNX Runtime with GPU support (needed for all `rapid-*` engines)

Don't use the plain `pip3 install onnxruntime-gpu`: PyPI has no Jetson build of it.
NVIDIA's Jetson AI Lab hosts one:

```bash
pip3 install onnxruntime-gpu --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

The output must include `CUDAExecutionProvider`. If the index URL doesn't
work, find the current JetPack 6 pip index on jetson-ai-lab.io, or download the
wheel from the "Jetson Zoo" page on elinux.org.

### 1d. RapidOCR

```bash
pip3 install rapidocr
# rapidocr pulls in a pip copy of OpenCV with no windows and no GStreamer.
# Remove it so JetPack's own OpenCV is used:
pip3 uninstall -y opencv-python-headless
python3 -c "import cv2; print(cv2.__file__)"    # should be under /usr/lib, not ~/.local
```

`pip3 check` will now say rapidocr is missing opencv-python-headless. That's
expected and harmless. If a later `pip3 install` brings it back, uninstall it again.

### 1e. TensorRT support (for the `-trt` engines)

```bash
python3 -c "import tensorrt; print(tensorrt.__version__)"   # comes with JetPack
pip3 install "cuda-python>=12.6.1,<13"
python3 -c "from cuda.bindings import runtime; print('cuda-python OK')"
```

### 1f. EasyOCR (PyTorch)

Install the Jetson build of PyTorch **first**. The normal PyPI build doesn't use the Jetson GPU.

```bash
pip3 install torch torchvision --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
python3 -c "import torch; print(torch.cuda.is_available())"     # must print True
pip3 install easyocr --no-deps
pip3 install scipy scikit-image python-bidi PyYAML Shapely pyclipper ninja Pillow
```

`--no-deps` stops pip from replacing your Jetson PyTorch. Afterwards, run the
`torch.cuda.is_available()` check again.

### 1g. Lock the power mode (before every test session)

```bash
sudo nvpmodel -q          # shows the current mode
sudo jetson_clocks        # pins clocks at max so results are repeatable
```

Use the power mode the drone will actually fly in, and keep it the same for
every test. Results from different modes can't be compared. You can change the
mode from the power icon in the Jetson desktop's top bar, or with `sudo nvpmodel -m <id>`.

Copy this folder to the Jetson (for example `scp -r drone-ocr user@jetson:~/`) and `cd` into it.

---

## 2. The workflow

```
live_test.py  ->  press s on interesting frames  ->  label.py  ->  bench.py
   (look)              (collect)                     (truth)       (decide)
```

The **live test** shows you how an engine behaves and where it fails.
The **benchmark** gives you numbers you can compare and decide with. Both are
needed: never pick an engine from the live view alone, because it's never the
same scene twice.

### Step 1: Collect frames with the baseline

```bash
python3 live_test.py --engine rapid-v4-cuda
```

Press `s` to save the frame on screen into `frames/`. Aim for **200–500
frames**, with roughly equal numbers of each:

- **near** (sign fills a good part of the frame)
- **far** (small text, near the edge of what's readable)
- **blur** (moving the camera while you save)
- **tilt** (sign at 30–60°)
- **dark**, **glare** or **backlit** (sign in front of a window)
- **none**: frames with **no text** (to catch engines that read text that isn't there)

Include the kinds of signs the drone will really look for.

### Step 2: Label

```bash
python3 label.py
```

Type exactly what's readable, then tags such as `far blur`. Press Enter with no
text for frames that have no text in them.

### Step 3: Benchmark

```bash
python3 bench.py                                   # every engine (TensorRT builds take a while the first time)
python3 bench.py --engines rapid-v4-cuda rapid-v6-tiny-trt   # just some
```

Each engine's wrong frames are saved under `results/fails/<engine>/` with boxes
drawn on them. **Open those images**: they show you *why* it fails, not just how often.

---

## 3. What to measure, and what "good" looks like

### From `bench.py` (use these to decide)

| Metric | What it means | Target for a drone |
|---|---|---|
| `fps` | OCR frames per second, end to end | **≥ 10** (≥ 15 is better) |
| `p95_ms` | 95% of frames finish within this time. Slow frames are what make a drone react late. | **≤ 100 ms** |
| `max_ms` | worst single frame | watch for spikes > 3× p50 |
| `word_recall` | share of the real words it found and read correctly | ≥ 0.90 on near/clear, as high as possible on far/blur |
| `word_precision` | share of the words it output that were actually there | ≥ 0.95. Wrong reads are worse than missed ones on a drone. |
| `word_f1` | recall and precision combined into one score | **your main accuracy number** |
| `cer` | character error rate: share of characters wrong | < 0.10 |
| `hit_rate` | frames where *every* word on the sign was read | the number that matters if the drone needs the full sign |
| `false_alarm_rate` | text reported on frames with no text | **< 0.05** |
| `power_w` | whole-board power while running | lower = longer flights |
| `fps_per_w` | how much speed each watt buys you | higher is better; use it to break ties |
| `gpu_pct` | GPU busy % | low GPU % **and** low FPS means the CPU is the bottleneck (preprocessing, Python) |
| `ram_used_mb` | extra memory used | the Orin Nano's 8 GB is shared by CPU and GPU; leave room for the flight stack and other models (aim < 1.5 GB) |
| **by tag** table | recall and CER per condition | shows *where* each engine breaks: far, blur, glare… |

**How to pick:**
1. Drop every engine whose `p95_ms` is over your time budget.
2. From the rest, choose the highest `word_f1`, judged on the tags you care
   about most (usually `far` and `blur` for a drone, not the easy near shots).
3. If two are close, take the one with the better `fps_per_w` and lower `ram_used_mb`.

Why 10 FPS: at 5 m/s a sign is typically readable for 1–2 seconds as the drone
passes. At 10 FPS that's 10–20 chances to read it. At 2 FPS it's 2–4.

### From `live_test.py` (on-screen readout and what to watch)

| On screen | Watch for |
|---|---|
| `OCR xx ms p50 / yy ms p95` | p95 jumping when more text is in view. That means recognition slows down as the amount of text grows. |
| `loop FPS` | the real end-to-end rate, including the camera |
| `GPU % / CPU % / W / RAM` | GPU should be busy. CPU near 100% means a CPU bottleneck. |
| box color | green = confident, yellow = unsure, red = likely wrong. Lots of yellow on a clear sign is a bad sign. |
| `text changed in N% of last 30 frames` | **stability**. Hold the camera still on a sign: under 10–20% is good. High = the read flickers frame to frame, which you'd have to smooth out in software. |
| `sharpness` (BLURRY < 100) | if reads fail only when sharpness drops, the problem is motion blur. Faster shutter or stabilization will help more than a different model. |
| `smallest text NNpx` | the smallest text line it still reads. Find the point where reads stop. That pixel height plus your drone camera's lens tells you the **maximum distance** at which it can read a sign of a given size. |

**Webcam test routine** (run it the same way for each engine):
1. **Steady:** print 3–4 signs with different letter sizes and tape them up.
   Hold still at about 1 m, 3 m and 5 m. Note stability % and box colors.
2. **Distance:** back away slowly until the reads drop out. Note the `smallest text` px just before that.
3. **Motion:** pan slowly, then fast. Note the sharpness value where reads start failing.
4. **Angle:** 0°, 30°, 60°.
5. **Light:** dim room, sign in front of a window (backlit), and a lamp shining on glossy paper.
6. Whenever it fails in an interesting way, press `s`. Those frames go into
   the benchmark set, so every engine gets tested on its hardest cases.

Use `--log live.csv` to record every frame's result if you want to look at a run afterwards.
Use `--headless` when connected over SSH without a display.

### Things that skew results

- **Different camera settings between tests.** Keep `--width/--height` the same. Resolution changes both speed and accuracy.
- **Different power mode.** Lock it with `jetson_clocks` (see 1g).
- **Thermal throttling.** On long runs, check the temperatures in `tegrastats`. The drone needs airflow over the heatsink.
- **The first runs of a `-trt` engine.** The TensorRT engine build takes several minutes. bench.py's warm-up and caching handle this, so only compare after it's built.
- **Webcam ≠ drone camera.** Re-run the benchmark on real drone footage before final decisions.

---

## 4. Round two (after you have baseline numbers)

- **NVIDIA OCDNet + OCRNet.** NVIDIA's OCR models, built for Jetson and
  TensorRT. Code: github.com/NVIDIA-AI-IOT/NVIDIA-Optical-Character-Detection-and-Recognition-Solution.
  Models: NVIDIA NGC catalog. Setup is heavier (build a C++ library, convert
  the models with `trtexec`). Worth it if the `-trt` engines above aren't fast enough.
- **Tuning the winner:** lower the detection input size (`Det.limit_side_len`
  in engines.py) for speed, turn on `use_cls` if signs can be upside down, and
  only run recognition on regions that changed since the last frame.

---

## 5. Clothing color (USB stereo camera)

`clothing_color_usb_stereo.py` is for SUAS Task 4, which asks for the shirt and
pants colors of the person we find. It imports the camera helpers from
`rapidocr_usb_stereo.py`, so run it from this folder.

### Setup

```bash
pip install ultralytics   # YOLO models download on first run, about 7 MB each
```

### Run

```bash
python3 clothing_color_usb_stereo.py --cam 0                 # camera at people's height
python3 clothing_color_usb_stereo.py --cam 0 --view down     # camera looking straight down
python3 clothing_color_usb_stereo.py --headless              # over SSH, no display
```

`--cam` also takes `/dev/videoN` or an image or video file, so you can rerun it
on saved footage.

Keys: `s` save frame, `e` switch eye (left/right), `d` show clothing masks, `q` quit.

On the Jetson, export the YOLO model to TensorRT first for speed:

```bash
yolo export model=yolov8n-pose.pt format=engine half=True
python3 clothing_color_usb_stereo.py --model yolov8n-pose.engine
```

### How it works

1. Brightens dim frames and applies gray-world white balance (measured on gray
   things like walls and pavement).
2. Finds people with YOLOv8n. Side view uses the pose model (shoulders, hips,
   knees). Top-down uses the segmentation model (exact person pixels).
3. Picks the clothing pixels. Shirt is shoulders to hips. Pants are a strip
   down each leg, mid-thigh to mid-shin. From above, only the shirt is
   reported, since pants can't be separated from the shirt.
4. Each pixel votes for a color name using HSV rules. The winning share is the
   confidence. Below `--min-share` (default 0.35), or if the person is cut off
   at the frame edge, it reports "unsure".
5. Votes over each person's last `--history` frames (default 10) so one bad
   frame doesn't flip the answer.

### Useful options

| Option | Default | What it does |
|---|---|---|
| `--view side\|down` | `side` | Camera at people's height, or looking straight down |
| `--conf` | 0.4 | Minimum person-detection confidence |
| `--min-share` | 0.35 | Below this share of pixels, answer "unsure" |
| `--history` | 10 | Frames each person's answer is voted over |
| `--max-gain` | 3.0 | Most a frame can be brightened |
| `--no-exposure` | off | Turn off automatic brightening |
| `--no-wb` | off | Turn off gray-world white balance |
| `--width` / `--height` / `--fps` | 2560 / 720 / 30 | Full stereo frame size (both eyes) |

### Known issue: dark colors read as black

In indoor testing, brown and dark green hoodies were often labeled black. The
camera seems to underexpose, and the indoor lighting may also be part of it.
Chroma-based black detection, automatic brightening and gray-world white
balance are all in the script, but they didn't noticeably fix it. Brightening
in software can't bring back color the sensor never captured.

Next things to try:

- Set exposure, gain and saturation on the camera itself (for example
  `v4l2-ctl -d /dev/video0 --list-ctrls` on the Jetson to see what it exposes),
  then compare with `--no-exposure` on.
- Test outdoors in daylight before changing the color rules, since that's
  closer to competition conditions.
- Test from flight altitude and on mannequins lying down, since the person
  will be small in the frame and may not be standing.
