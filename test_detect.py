import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from demo import example
from detect import Detector, process, stream


class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = Detector()

    def test_blank_frame(self):
        self.assertEqual(self.detector.detect(np.zeros((240, 320, 3), np.uint8)), [])

    def test_real_cascades(self):
        hits = self.detector.detect(example(400))
        for label in ("Face", "Eye", "Smile"):
            self.assertIn(label, [h[0] for h in hits])

    def test_regions_and_offsets(self):
        detector = Detector()
        detector.face = Mock()
        detector.face.detectMultiScale.return_value = [(10, 20, 50, 60), (90, 10, 30, 40)]
        detector.eye = Mock()
        detector.eye.detectMultiScale.return_value = [(2, 3, 8, 9)]
        detector.smile = Mock()
        detector.smile.detectMultiScale.return_value = [(5, 21, 16, 10)]
        boxes = detector.detect(np.zeros((100, 140, 3), np.uint8))
        self.assertIn(("Eye", 12, 23, 8, 9), boxes)
        self.assertIn(("Smile", 95, 31, 16, 10), boxes)
        self.assertEqual(detector.eye.detectMultiScale.call_args.args[0].shape, (40, 30))

    def test_crops_are_clean_and_unique(self):
        detector = Mock()
        detector.detect.return_value = [("Face", 10, 15, 30, 40), ("Eye", 12, 20, 8, 8)]
        frame = np.full((80, 90, 3), 180, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                out, _ = process(detector, frame, Path(tmp))
            files = list(Path(tmp).glob("*.jpg"))
            self.assertEqual(len(files), 2)
            crop = cv2.imread(str(files[0]))
            self.assertEqual(crop.shape, (40, 30, 3))
            self.assertTrue(np.all(crop == 180))
            self.assertTrue(np.all(frame == 180))
            self.assertFalse(np.array_equal(frame, out))

    @patch("detect.write_image")
    def test_default_is_no_storage(self, write):
        process(self.detector, example(400))
        write.assert_not_called()

    @patch("detect.cv2.VideoCapture")
    def test_camera_error_releases_device(self, capture):
        capture.return_value.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            stream(self.detector, 0, None, True)
        capture.return_value.release.assert_called_once()

    def test_local_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "sample.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (400, 400))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(5):
                    writer.write(example(400))
            finally:
                writer.release()
            self.assertEqual(stream(self.detector, path, None, True), 5)


if __name__ == "__main__":
    unittest.main()
