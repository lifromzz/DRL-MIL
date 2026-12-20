from unittest import TestCase

import numpy as np
from PIL import Image
import torch

from process.patch_wsi import coordinates, tissue_mask
from feature_extraction.common import patch_transform


class PreprocessingTests(TestCase):
    def test_mask_and_grid(self):
        rgb = np.full((512, 530, 3), 255, dtype=np.uint8)
        rgb[:256, :256] = [120, 20, 60]
        rgb[100:150, 100:150] = 255
        rgb[320:335, 320:335] = [120, 20, 60]
        mask = tissue_mask(rgb)
        self.assertEqual(mask[120, 120], 255)
        self.assertEqual(mask[325, 325], 0)
        self.assertEqual(list(coordinates(mask)), [(0, 0)])
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask.flat[:52428] = 255
        self.assertEqual(list(coordinates(mask)), [])
        mask.flat[52428] = 255
        self.assertEqual(list(coordinates(mask)), [(0, 0)])

    def test_center_crop_and_normalization(self):
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        image[16:240, 16:240] = [255, 0, 0]
        tensor = patch_transform()(Image.fromarray(image))
        expected = torch.tensor([(1 - .485) / .229, -.456 / .224, -.406 / .225])
        torch.testing.assert_close(tensor, expected[:, None, None].expand(3, 224, 224))
