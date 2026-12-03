#!/usr/bin/env bash
# Run ON THE JETSON from this folder. Installs RapidOCR + TensorRT support from
# ./jetson_wheels with no internet. Packages go into ~/.local, so every
# program you run as your user sees them; nothing under /usr is touched.
#
#   bash install_jetson.sh          (no sudo)
set -euo pipefail
cd "$(dirname "$0")"
W=jetson_wheels

if [ "$(id -u)" = 0 ]; then
  echo "Run this without sudo: packages go into your user's ~/.local."
  exit 1
fi

echo "== 1/4 Checking the Jetson"
[ "$(uname -m)" = "aarch64" ] || { echo "This isn't an ARM64 Jetson ($(uname -m))."; exit 1; }
PYV=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[ "$PYV" = "3.10" ] || { echo "The wheels are for Python 3.10 (JetPack 6); this Jetson has Python $PYV."; exit 1; }
python3 -c "import tensorrt as t; print('  TensorRT', t.__version__)" || {
  echo "TensorRT's Python module is missing. It's part of JetPack; with internet:"
  echo "  sudo apt install -y python3-libnvinfer"
  exit 1
}
python3 -c "import cv2; print('  OpenCV', cv2.__version__)" || {
  echo "OpenCV's Python module is missing. With internet:  sudo apt install -y python3-opencv"
  exit 1
}

if python3 -m pip --version >/dev/null 2>&1; then
  echo "  $(python3 -m pip --version | cut -d' ' -f1-2)"
else
  echo "  pip is missing: installing it from the wheel"
  PIPWHL=$(ls "$W"/pip-*.whl)
  python3 "$PIPWHL/pip" install --user --no-index --disable-pip-version-check "$PIPWHL"
fi

echo "== 2/4 Installing packages"
# --no-deps: install exactly these files. rapidocr asks for pip's OpenCV, which
# we skip on purpose so JetPack's OpenCV (windows, CSI cameras) is used.
mapfile -t WHEELS < <(ls "$W"/*.whl | grep -v -e '/pip-' -e '/numpy-')
python3 -m pip install --user --no-index --no-deps --disable-pip-version-check "${WHEELS[@]}"
if python3 -c "import sys, numpy; sys.exit(tuple(map(int, numpy.__version__.split('.')[:2])) < (1, 21))" 2>/dev/null; then
  echo "  keeping existing numpy $(python3 -c 'import numpy; print(numpy.__version__)')"
else
  echo "  numpy missing or older than 1.21: installing numpy 1.26"
  python3 -m pip install --user --no-index --no-deps --disable-pip-version-check "$W"/numpy-*.whl
fi

echo "== 3/4 Checking which OpenCV Python uses"
CV=$(python3 -c "import cv2; print(cv2.__file__)")
case "$CV" in
  /usr/*) echo "  JetPack's OpenCV ($CV)" ;;
  *) echo "  NOTE: OpenCV comes from a pip copy ($CV)."
     echo "  It can't open windows or CSI cameras. To use JetPack's instead:"
     echo "    python3 -m pip uninstall -y opencv-python-headless opencv-python" ;;
esac

echo "== 4/4 Checking the GPU from Python"
python3 - <<'EOF'
from importlib.metadata import version

import tensorrt
from cuda.bindings import runtime as rt

ok = rt.cudaError_t.cudaSuccess
err, n = rt.cudaGetDeviceCount()
if err != ok or n == 0:
    raise SystemExit(f"  FAILED: cuda-python can't reach the GPU ({err}).")
_, drv = rt.cudaDriverGetVersion()
_, prop = rt.cudaGetDeviceProperties(0)
# The calls RapidOCR's TensorRT engine makes: stream, GPU memory, copy.
err1, stream = rt.cudaStreamCreate()
err2, ptr = rt.cudaMalloc(1 << 20)
if err1 != ok or err2 != ok:
    raise SystemExit(f"  FAILED: GPU memory/stream test ({err1}, {err2}).")
rt.cudaFree(ptr)
rt.cudaStreamDestroy(stream)
print(f"  GPU: {prop.name.decode(errors='ignore').strip(chr(0))}, CUDA driver {drv // 1000}.{drv % 1000 // 10}")
print(f"  rapidocr {version('rapidocr')}, TensorRT {tensorrt.__version__}, cuda-python {version('cuda-python')}")
print("  OK")
EOF

echo
echo "Installed. Next, test a TensorRT engine (the first run builds it: several minutes):"
echo "  python3 smoke_test.py rapid-v6-tiny-trt"
