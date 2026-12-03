# Runs on the Jetson by itself. Reads frames from the IMX219 CSI camera,
# runs RapidOCR (PP-OCRv6 tiny) on TensorRT, and prints the text it finds.
# If the camera isn't connected yet, it keeps retrying until it is.
# Keep this file next to the models/ folder. The first run builds the
# TensorRT engine (several minutes); later runs load it from models/.
# Stop with Ctrl+C.
import time
from pathlib import Path
import cv2
from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

SENSOR_ID = 0   # 0 = left camera, 1 = right camera
MODEL_DIR = Path(__file__).resolve().parent / "models"

# 1280x720 at 60 fps is one of the IMX219's built-in modes
PIPELINE = (
    f"nvarguscamerasrc sensor-id={SENSOR_ID} ! "
    "video/x-raw(memory:NVMM),width=1280,height=720,framerate=60/1 ! "
    "nvvidconv ! video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1"   # always hand us the newest frame
)

print("Loading RapidOCR on TensorRT (the first run builds the engine: several minutes)...")
trt = EngineType("tensorrt")
ocr = RapidOCR(params={
    "Global.log_level": "error",
    "Global.model_root_dir": str(MODEL_DIR),
    "Global.use_cls": False,   # skip the upside-down text check; it costs time
    "Det.engine_type": trt,
    "Det.ocr_version": OCRVersion("PP-OCRv6"),
    "Det.model_type": ModelType("tiny"),
    "Cls.engine_type": trt,
    "Rec.engine_type": trt,
    "Rec.ocr_version": OCRVersion("PP-OCRv6"),
    "Rec.model_type": ModelType("tiny"),
    "Rec.lang_type": LangRec.EN,
})

while True:
    cam = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    if not cam.isOpened():
        print("Camera not found - retrying in 3s")
        time.sleep(3)
        continue
    print("Camera connected")

    while True:
        ok, frame = cam.read()
        if not ok:
            print("Lost the camera - reconnecting")
            break

        start = time.time()
        out = ocr(frame)
        ms = (time.time() - start) * 1000

        if out.txts:
            for text, conf in zip(out.txts, out.scores):
                print(f"{text} ({conf:.2f})")
        else:
            print("(no text)")
        print(f"--- OCR took {ms:.0f} ms")

    cam.release()
    time.sleep(3)
