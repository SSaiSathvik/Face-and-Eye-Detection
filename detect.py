"""Local face, eye and smile detection with OpenCV Haar cascades."""
import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2

COLORS = {"Face": (255, 0, 0), "Eye": (0, 255, 0), "Smile": (0, 0, 255)}


def cascade(name):
    path = Path(cv2.data.haarcascades) / f"haarcascade_{name}.xml"
    model = cv2.CascadeClassifier(str(path))
    if model.empty():
        raise RuntimeError(f"Could not load {path}")
    return model


class Detector:
    def __init__(self):
        self.face = cascade("frontalface_default")
        self.eye = cascade("eye")
        self.smile = cascade("smile")

    def detect(self, frame):
        """Return (label, x, y, width, height) tuples in full-frame coordinates."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = []
        for x, y, w, h in self.face.detectMultiScale(gray, 1.3, 5):
            boxes.append(("Face", x, y, w, h))
            roi = gray[y:y+h, x:x+w]
            for label, hits in (
                ("Eye", self.eye.detectMultiScale(roi)),
                ("Smile", self.smile.detectMultiScale(roi, 1.7, 20)),
            ):
                for dx, dy, width, height in hits:
                    boxes.append((label, x + dx, y + dy, width, height))
        return boxes


def annotate(frame, boxes):
    result = frame.copy()
    for label, x, y, w, h in boxes:
        color = COLORS[label]
        cv2.rectangle(result, (x, y), (x+w-1, y+h-1), color, 2)
        cv2.putText(result, label, (x, max(14, y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1, cv2.LINE_AA)
    return result


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def process(detector, frame, folder=None):
    boxes = detector.detect(frame)
    if folder is not None:
        for label, x, y, w, h in boxes:
            if label == "Face":
                write_image(folder / f"face_{uuid4().hex}.jpg", frame[y:y+h, x:x+w])
    return annotate(frame, boxes), boxes


def stream(detector, source, folder, headless):
    cap = cv2.VideoCapture(source)
    count = 0
    start = perf_counter()
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {source}. Check the path or camera permissions.")
        while True:
            ok, frame = cap.read()
            if not ok:
                if count == 0 or isinstance(source, int):
                    raise RuntimeError("Could not read a frame from the video source.")
                break
            output, _ = process(detector, frame, folder)
            count += 1
            fps = count / max(perf_counter() - start, 1e-9)
            if not headless:
                cv2.putText(output, f"FPS: {fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow("Face, Eye & Smile Detection", output)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        print(f"Processed {count} frames at {fps:.1f} FPS")
        return count
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--video")
    parser.add_argument("--output", type=Path, help="Annotated image path")
    parser.add_argument("--headless", action="store_true", help="Process video without a window")
    parser.add_argument("--save-faces", action="store_true", help="Write every face crop to faces/")
    args = parser.parse_args()
    if args.output and not args.image:
        parser.error("--output requires --image")
    if args.headless and not args.video:
        parser.error("--headless requires --video")
    if args.video and not Path(args.video).is_file():
        parser.error("Provide a local video file")
    folder = Path("faces") if args.save_faces else None
    try:
        detector = Detector()
        if args.image:
            dest = args.output or Path("output/annotated.jpg")
            if dest.exists():
                parser.error(f"{dest} already exists. Choose a new --output path.")
            frame = cv2.imread(str(args.image))
            if frame is None:
                parser.error(f"Cannot read {args.image}")
            image, boxes = process(detector, frame, folder)
            write_image(dest, image)
            print(dest, {k: sum(b[0] == k for b in boxes) for k in COLORS})
        else:
            stream(detector, args.video or args.camera, folder, args.headless)
    except (OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
