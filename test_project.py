import unittest
from pathlib import Path
import torch
from evaluate import auroc
from models import load_model, count_parameters
from train import grid_mask
from detect import evaluate_maps, reconstruct_blocks
from score import gradient_map


class RegressionTests(unittest.TestCase):
    def test_auc_ties_and_order(self):
        for scores, labels in [([0, 0], [0, 1]), ([1, 2, 2, 3, 3], [0, 0, 1, 1, 0]), ([2, 1], [1, 0])]:
            s, y = torch.tensor(scores), torch.tensor(labels).bool()
            delta = s[y][:, None] - s[~y]
            expected = ((delta > 0).float() + 0.5 * (delta == 0)).mean().item()
            for seq in (torch.arange(len(s)), torch.arange(len(s)).flip(0)):
                self.assertAlmostEqual(auroc(s[seq], y[seq]), expected, places=6)
        with self.assertRaises(ValueError):
            auroc(torch.ones(3), torch.ones(3))

    def test_mask_coverage(self):
        for side in (8, 16, 32):
            total = sum(grid_mask(256, 256, side, y, x) for y in (0, side) for x in (0, side))
            self.assertTrue((total == 1).all())

    def test_cropped_away_defect_has_undefined_pixel_auc(self):
        masks = torch.zeros(2, 1, 8, 8)
        masks[1, 0, 0, 0] = 1
        labels = ["good", "glue"]
        full = evaluate_maps(masks, masks, labels, ["glue"])
        center = masks[:, :, 1:-1, 1:-1]
        cropped = evaluate_maps(center, center, labels, ["glue"])
        self.assertEqual(full["pixel_auroc"], 1.0)
        self.assertIsNone(cropped["pixel_auroc"])
        self.assertIsNone(cropped["by_type"]["glue"]["ratio_inside_outside"])
        self.assertEqual(cropped["image_auroc"], 0.5)

    def test_checkpoints_preserve_visible_pixels(self):
        image = torch.randn(1, 3, 32, 32)
        mask = grid_mask(32, 32, 8)[None, None]
        for folder in sorted(Path("runs").iterdir()):
            if not (folder / "model.pt").is_file():
                continue
            model = load_model(folder, "cpu")
            with torch.no_grad():
                result = model(image, mask, 2)[:, :3]
            self.assertTrue(torch.isfinite(result).all(), folder)
            self.assertTrue(torch.equal(result * (1 - mask), image * (1 - mask)), folder)

    def test_reconstruction_and_gradient(self):
        model = load_model(Path("runs/grid_grid"), "cpu")
        self.assertEqual(count_parameters(model), 7872)
        image = torch.rand(1, 3, 32, 32)
        self.assertEqual(reconstruct_blocks(model, image, 8, 2).shape, image.shape)
        self.assertTrue(torch.allclose(gradient_map(image, image), torch.zeros(1, 1, 32, 32), atol=1e-6))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
