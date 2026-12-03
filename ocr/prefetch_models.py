"""Download every RapidOCR model file into ./models on a computer with internet.

    OCR_ALLOW_CPU=1 python3 prefetch_models.py

Copy the whole folder to the Jetson afterwards; the engines then run with no
internet. TensorRT engines are NOT made here: they're built on the Jetson the
first time each "-trt" engine runs, and cached in models/.
"""
import os
from pathlib import Path

os.environ.setdefault("OCR_ALLOW_CPU", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rapidocr import EngineType, LangRec, ModelType, OCRVersion  # noqa: E402
from rapidocr.ch_ppocr_rec.main import DEFAULT_DICT_URL  # noqa: E402
from rapidocr.inference_engine.base import FileInfo, InferSession  # noqa: E402
from rapidocr.utils.download_file import DownloadFile, DownloadFileInput  # noqa: E402
from rapidocr.utils.log import logger  # noqa: E402
from rapidocr.utils.typings import TaskType  # noqa: E402

from engines import ENGINES, MODEL_DIR, build  # noqa: E402

# RapidOCR loads (and downloads) models on the first image, so run each
# ONNX Runtime engine once on a small image with text in it.
img = np.full((120, 400, 3), 255, np.uint8)
cv2.putText(img, "TEST 123", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
seen = set()
for name in ENGINES:
    if name.startswith("rapid-") and name.endswith("-cuda"):
        print(f"fetching models for {name}")
        build(name)(img)

# TensorRT engines also need the recognizer's character list as a .txt file
# (ONNX Runtime reads it from inside the model). Same lookup RapidOCR does.
for version, mtype in [("PP-OCRv4", "mobile"), ("PP-OCRv5", "mobile"),
                       ("PP-OCRv6", "tiny"), ("PP-OCRv6", "small")]:
    url = None
    for eng in (EngineType.PADDLE, EngineType.ONNXRUNTIME):
        try:
            info = InferSession.get_model_url(FileInfo(
                engine_type=eng, ocr_version=OCRVersion(version), task_type=TaskType.REC,
                lang_type=LangRec.EN, model_type=ModelType(mtype)))
            url = info.get("dict_url") if info else None
        except Exception:
            url = None
        if url:
            break
    url = url or DEFAULT_DICT_URL
    path = MODEL_DIR / Path(url).name
    if url not in seen and not path.exists():
        print(f"fetching character list {path.name}")
        DownloadFile.run(DownloadFileInput(file_url=url, sha256=None, save_path=path, logger=logger))
    seen.add(url)

files = sorted(MODEL_DIR.iterdir())
print(f"\n{len(files)} files in {MODEL_DIR}, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB")
for f in files:
    print(f"  {f.name}")
