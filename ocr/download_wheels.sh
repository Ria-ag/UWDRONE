#!/usr/bin/env bash
# Run on a computer WITH internet (your Mac). Downloads everything RapidOCR +
# TensorRT needs for the Jetson (Linux ARM64, Python 3.10 / JetPack 6) into
# ./jetson_wheels, then copy this whole folder to the Jetson.
#
#   bash download_wheels.sh
#   OCR_ALLOW_CPU=1 python3 prefetch_models.py     # model files, into ./models
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
OUT=jetson_wheels
mkdir -p "$OUT"

JETSON=(--disable-pip-version-check --only-binary=:all:
        --python-version 3.10 --implementation cp --abi cp310
        --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64
        --platform manylinux_2_24_aarch64 --platform manylinux_2_17_aarch64
        --platform manylinux2014_aarch64)

# rapidocr would pull in pip's OpenCV (we use JetPack's); omegaconf would pull
# in antlr4, which only exists as source. Fetch both without dependencies.
"$PY" -m pip download -q -d "$OUT" "${JETSON[@]}" --no-deps rapidocr==3.10.0 omegaconf

# Everything else. cuda-python is what RapidOCR's TensorRT engine uses to talk
# to the GPU; 12.8 is the oldest version with ARM64 Linux wheels.
"$PY" -m pip download -q -d "$OUT" "${JETSON[@]}" \
    "cuda-python>=12.8,<13" pyclipper six "Shapely!=2.0.4,>=1.7.1" PyYAML Pillow \
    tqdm requests colorlog "numpy<2" pip

# antlr4 is pure Python, so a wheel built here works on the Jetson too.
"$PY" -m pip wheel -q -w "$OUT" --no-deps "antlr4-python3-runtime==4.9.3"

ls "$OUT"
du -sh "$OUT"
