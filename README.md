# Real-time Face and Eye Detection

[![Verify detection](https://github.com/SSaiSathvik/Face-and-Eye-Detection/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Face-and-Eye-Detection/actions/workflows/check.yml)

A Python and OpenCV application that finds frontal faces, eyes and smiles in a webcam feed, a local video or a still image. It runs on the CPU with the Haar cascades included in OpenCV.

## What changes when you resize a photo?

The same detector processed the same photograph twice. At **400 × 400** it found a face, two eyes and a smile. At **512 × 512** it missed the smile.

| 400 × 400 · 4 detections | 512 × 512 · 3 detections |
|:---:|:---:|
| ![Blue face, green eyes and red smile boxes](examples/astronaut-400.jpg) | ![The same portrait without a smile box](examples/astronaut-512.jpg) |

The blue box marks a face, green boxes mark eyes and red boxes mark potential smiles. Resizing changes the pixel patterns examined at each scale. This example illustrates sensitivity to scale. It does not measure accuracy or indicate how a person feels.

Photo credit: NASA, astronaut Eileen Collins, via [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). The example images contain OpenCV annotations.

## Run locally

Use Python 3.12 and a virtual environment. On Windows PowerShell:

```powershell
git clone https://github.com/SSaiSathvik/Face-and-Eye-Detection.git
cd Face-and-Eye-Detection
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python detect.py
```

On Linux or macOS, create the environment with `python3.12 -m venv .venv` and activate it with `source .venv/bin/activate`. Use a desktop session for preview windows.

Press **Q** or **Esc** to exit. The FPS counter shows average processing throughput since startup. Video files run at processing speed.

| Task | Command |
|---|---|
| Select another camera | `python detect.py --camera 1` |
| Annotate a photo | `python detect.py --image photo.jpg --output output/result.jpg` |
| Preview a local video | `python detect.py --video clip.mp4` |
| Measure video throughput without a window | `python detect.py --video clip.mp4 --headless` |
| Automatically save face crops | `python detect.py --save-faces` |

Webcam and video frames stay in memory by default. The optional crop mode writes one JPEG per detected face per frame to `faces/`. Use it only with permission. It can fill disk space quickly. Crops are taken before drawing labels. Both `faces/` and `output/` are ignored by Git.

## Detection pipeline

1. Convert each BGR frame to grayscale.
2. Search the whole frame using the frontal-face cascade.
3. Run eye and smile detection only inside each face. Translate those coordinates back into the original frame.
4. Draw labels and rectangles on a separate copy of the frame.

| OpenCV cascade | Search area | Scale factor | Minimum neighbours |
|---|---|---:|---:|
| `haarcascade_frontalface_default.xml` | Full frame | 1.3 | 5 |
| `haarcascade_eye.xml` | Face | 1.1 | 3 |
| `haarcascade_smile.xml` | Face | 1.7 | 20 |

The eye cascade uses OpenCV defaults. A missed face also prevents eye and smile detection in that region. Tilted faces, shadows, glasses and small faces can produce misses or extra boxes. The app does not identify people or track them between frames.

## Reproduce the examples and tests

After installing the runtime requirements:

```bash
python -m pip install -r requirements-test.txt
python demo.py
python -m unittest -v
```

The demo writes both annotated images to `output/`. The tests exercise the real classifiers, a blank frame, offsets for multiple faces, crop export, default privacy behaviour, camera failure and a generated MJPEG video. No camera is required for these checks.
