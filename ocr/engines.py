"""OCR engines behind one interface: run(img_bgr) -> list[Det].

Add a new engine by writing a builder that returns such a function and
registering it in ENGINES. Everything else (bench.py, live_test.py) works
unchanged.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Model files (and cached TensorRT engines) live next to the scripts, so the
# folder can be filled on a computer with internet and copied to the Jetson.
MODEL_DIR = Path(__file__).resolve().parent / "models"


@dataclass
class Det:
    box: np.ndarray  # 4x2 corner points, pixels
    text: str
    score: float  # 0..1 confidence


def _rapidocr(ocr_version, model_type, engine_type="onnxruntime", use_cls=False):
    """PP-OCR models (the same models PaddleOCR uses) through RapidOCR."""
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    if engine_type == "onnxruntime" and not os.environ.get("OCR_ALLOW_CPU"):
        import onnxruntime as ort

        # RapidOCR silently falls back to CPU, which would make every number wrong
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise SystemExit(
                f"ONNX Runtime has no CUDA support (providers: {ort.get_available_providers()}).\n"
                "Install the Jetson onnxruntime-gpu wheel (README step 1c), "
                "or set OCR_ALLOW_CPU=1 to run on CPU anyway."
            )

    eng = EngineType(engine_type)
    params = {
        "Global.log_level": "error",
        "Global.model_root_dir": str(MODEL_DIR),
        "Global.use_cls": use_cls,  # 180-degree flip classifier; costs time
        "Det.engine_type": eng,
        "Det.ocr_version": OCRVersion(ocr_version),
        "Det.model_type": ModelType(model_type),
        "Cls.engine_type": eng,
        "Rec.engine_type": eng,
        "Rec.ocr_version": OCRVersion(ocr_version),
        "Rec.model_type": ModelType(model_type),
        "Rec.lang_type": LangRec.EN,
    }
    if engine_type == "onnxruntime":
        params["EngineConfig.onnxruntime.use_cuda"] = True
    ocr = RapidOCR(params=params)

    def run(img):
        out = ocr(img)
        if not out.txts:
            return []
        return [
            Det(np.asarray(b, dtype=np.float32), t, float(s))
            for b, t, s in zip(out.boxes, out.txts, out.scores)
        ]

    return run


def _easyocr():
    import easyocr

    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    def run(img):
        return [
            Det(np.asarray(b, dtype=np.float32), t, float(s))
            for b, t, s in reader.readtext(img)
        ]

    return run


# name -> builder. The "-trt" engines build a TensorRT engine on first use
# (several minutes on an Orin Nano); later runs load it from cache.
ENGINES = {
    # Baseline: PP-OCRv4 on CUDA, the setup most RapidOCR tutorials use.
    "rapid-v4-cuda": lambda: _rapidocr("PP-OCRv4", "mobile"),
    "rapid-v5-cuda": lambda: _rapidocr("PP-OCRv5", "mobile"),
    "rapid-v6-tiny-cuda": lambda: _rapidocr("PP-OCRv6", "tiny"),
    "rapid-v6-small-cuda": lambda: _rapidocr("PP-OCRv6", "small"),
    "rapid-v5-trt": lambda: _rapidocr("PP-OCRv5", "mobile", "tensorrt"),
    "rapid-v6-tiny-trt": lambda: _rapidocr("PP-OCRv6", "tiny", "tensorrt"),
    "rapid-v6-small-trt": lambda: _rapidocr("PP-OCRv6", "small", "tensorrt"),
    "easyocr": _easyocr,
}


def build(name):
    if name not in ENGINES:
        raise SystemExit(f"Unknown engine {name!r}. Choose from: {', '.join(ENGINES)}")
    return ENGINES[name]()
