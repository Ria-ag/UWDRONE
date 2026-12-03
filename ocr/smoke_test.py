"""Quick check that one engine loads and reads text, no camera needed.

    python3 smoke_test.py rapid-v6-tiny-trt
"""
import statistics
import sys
import time

import cv2
import numpy as np

from engines import build

name = sys.argv[1] if len(sys.argv) > 1 else "rapid-v6-tiny-trt"
img = np.full((240, 900, 3), 255, np.uint8)
cv2.putText(img, "EXIT ONLY 42", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 8)

print(f"loading {name} (a TensorRT engine is built on its first run: several minutes)...")
t = time.perf_counter()
run = build(name)
run(img)
print(f"first run, including load/build: {time.perf_counter() - t:.1f} s")

times = []
for _ in range(20):
    t = time.perf_counter()
    dets = run(img)
    times.append((time.perf_counter() - t) * 1000)

read = " ".join(d.text for d in dets)
print(f"read: {read or '(nothing)'}")
print(f"median {statistics.median(times):.1f} ms per frame over 20 runs")
print("OK" if "EXIT" in read.upper() else "WARNING: it didn't read the test text")
