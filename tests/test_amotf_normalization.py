from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPTS = (
    ROOT / "Model_Codes" / "soh_dino_amotf_npz_soc_horizontal.py",
    ROOT / "Model_Codes" / "soh_dino_amotf_npz_horiz_train_core.py",
    ROOT / "Model_Codes" / "soh_dino_amotf_npz_dataset_cycles_all_classes_soc_horizontal.py",
)


def load_module(path: Path):
    name = f"test_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AmotfNormalizationTests(unittest.TestCase):
    def test_all_entry_points_default_to_log1p_per_channel_minmax(self) -> None:
        tensor = np.stack(
            [
                np.arange(9, dtype=np.float32).reshape(3, 3),
                np.full((3, 3), 7.0, dtype=np.float32),
            ],
            axis=2,
        )
        logged = np.log1p(tensor)
        expected = np.zeros_like(logged)
        expected[:, :, 0] = (
            logged[:, :, 0] - logged[:, :, 0].min()
        ) / (logged[:, :, 0].max() - logged[:, :, 0].min())

        with tempfile.TemporaryDirectory() as temp_dir:
            npz_path = Path(temp_dir) / "amotf.npz"
            np.savez_compressed(npz_path, amotf=tensor)

            for path in TRAIN_SCRIPTS:
                with self.subTest(script=path.name):
                    module = load_module(path)
                    self.assertEqual(
                        module.DualImageDataset.__init__.__kwdefaults__["npz_norm"],
                        "log1p_minmax",
                    )
                    dataset = module.DualImageDataset.__new__(module.DualImageDataset)
                    dataset.npz_norm = "log1p_minmax"
                    dataset.npz_global_max_log = 10.0
                    dataset.npz_bytes_cache = {}
                    actual = dataset._load_npz_amotf(str(npz_path))
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
