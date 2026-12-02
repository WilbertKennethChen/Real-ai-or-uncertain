from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from src.patch_extraction import build_local_views
from src.preprocessing import InvalidImage, build_global_view, decode_image, normalize_view


def encode(image, format, **options):
    buffer = BytesIO()
    image.save(buffer, format, **options)
    return buffer.getvalue()


class DecodeTests(unittest.TestCase):
    def test_supported_formats_and_path(self):
        image = Image.new("RGB", (12, 8), (80, 120, 160))
        for format in ("JPEG", "PNG", "WEBP"):
            with self.subTest(format=format):
                decoded = decode_image(encode(image, format))
                self.assertEqual((decoded.mode, decoded.size), ("RGB", (12, 8)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.png"
            image.save(path)
            self.assertEqual(decode_image(path).tobytes(), image.tobytes())

    def test_orientation_and_transparency(self):
        image = Image.new("RGB", (12, 8))
        exif = Image.Exif()
        exif[274] = 6
        self.assertEqual(decode_image(encode(image, "JPEG", exif=exif)).size, (8, 12))

        transparent = Image.new("RGBA", (2, 1), (255, 0, 0, 0))
        transparent.putpixel((1, 0), (255, 0, 0, 255))
        decoded = decode_image(encode(transparent, "PNG"))
        self.assertEqual(decoded.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(decoded.getpixel((1, 0)), (255, 0, 0))

    def test_invalid_oversize_and_animated_inputs(self):
        first = Image.new("RGB", (8, 8), "red")
        second = Image.new("RGB", (8, 8), "blue")
        animated = encode(first, "PNG", save_all=True, append_images=[second])
        for data in (b"", b"invalid", encode(first, "BMP"), animated):
            with self.subTest(header=data[:8]):
                with self.assertRaises(InvalidImage):
                    decode_image(data)
        static = encode(first, "PNG")
        with self.assertRaises(InvalidImage):
            decode_image(static, max_bytes=len(static) - 1)
        with self.assertRaises(InvalidImage):
            decode_image(static, max_pixels=63)


class ViewTests(unittest.TestCase):
    def test_global_aspect_ratio_padding_and_normalization(self):
        image = Image.new("RGB", (640, 320), "white")
        view = build_global_view(image)
        self.assertEqual(view.resized_size, (224, 112))
        self.assertEqual(view.padding, (0, 56, 0, 56))
        self.assertEqual(view.original_box, (0, 0, 640, 320))
        values = normalize_view(view)
        self.assertEqual((values.shape, values.dtype), ((3, 224, 224), np.float32))
        self.assertTrue(values.flags.c_contiguous)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        np.testing.assert_allclose(values[:, 0, 0], (128 / 255 - mean) / std, atol=1e-6)
        np.testing.assert_allclose(values[:, 56, 0], (1 - mean) / std, atol=1e-6)

    def test_local_grid_is_unique_ordered_and_covers_working_image(self):
        for size, working_size, count in (
            ((1200, 300), (560, 224), 3),
            ((300, 1200), (224, 560), 3),
            ((1200, 1200), (560, 560), 9),
            ((225, 225), (225, 225), 4),
            ((100, 70), (224, 224), 1),
        ):
            with self.subTest(size=size):
                views = build_local_views(Image.new("RGB", size))
                boxes = [view.working_box for view in views]
                self.assertEqual(len(set(boxes)), count)
                self.assertEqual(boxes, sorted(boxes, key=lambda box: (box[1], box[0])))
                width, height = working_size
                coverage = np.zeros((height, width), dtype=bool)
                for view in views:
                    left, top, right, bottom = view.working_box
                    self.assertEqual(view.image.size, (224, 224))
                    self.assertTrue(0 <= left < right <= width and 0 <= top < bottom <= height)
                    coverage[top:bottom, left:right] = True
                self.assertTrue(coverage.all())
        self.assertEqual(build_local_views(Image.new("RGB", (224, 224))), [])

    def test_document_edge_is_visible_and_maps_back_to_original(self):
        image = Image.new("RGB", (1000, 250), "white")
        marker = (255, 0, 0)
        image.paste(marker, (960, 220, 1000, 250))
        first, _, last = build_local_views(image)
        self.assertEqual(first.original_box, (0, 0, 400, 250))
        self.assertEqual(last.original_box, (600, 0, 1000, 250))
        self.assertEqual(last.image.getpixel((223, 180)), marker)


if __name__ == "__main__":
    unittest.main()
