from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
    def test_partial_worker_passes_scalar_span_log_explicitly(self) -> None:
        module = load_module(ROOT / "Model_Codes" / "soh_dino_amotf_npz_horiz_train_core.py")
        payload = ("source", "partial", 0, 5, 1, [1, 2, 4, 8], 2000, False, 20, 1, "charge", "scalar_span_log")
        with patch.object(module, "build_and_save_amotf_for_partial_cycle", return_value=(True, "ok")) as build:
            self.assertEqual(module._partial_amotf_worker(payload), (True, "ok"))
        self.assertEqual(build.call_args.kwargs["field_mode"], "scalar_span_log")

    def test_scalar_span_log_is_selectable_and_keeps_legacy_default(self) -> None:
        series = np.array([0.0, 1.0, 2.0, 1.0, 0.0, 2.0])
        for path in TRAIN_SCRIPTS:
            with self.subTest(script=path.name):
                module = load_module(path)
                default = module.build_amotf_single_modality(series, 2, 1, [1])
                legacy = module.build_amotf_single_modality(series, 2, 1, [1], field_mode="legacy")
                np.testing.assert_array_equal(default, legacy)

                scalar = module.build_amotf_single_modality(series, 2, 1, [1], field_mode="scalar_span_log")
                expected = np.zeros((2, 2, 1), dtype=np.float32)
                patterns = [module.get_permutation_index(series[i : i + 2]) for i in range(5)]
                for t in range(4):
                    expected[patterns[t], patterns[t + 1], 0] += 1.0 + np.log1p(abs(series[t + 1] - series[t]))
                row_sums = expected[:, :, 0].sum(axis=1, keepdims=True)
                np.divide(expected[:, :, 0], row_sums, out=expected[:, :, 0], where=row_sums > 0)
                np.testing.assert_allclose(scalar, expected, rtol=1e-6, atol=1e-6)
                self.assertNotEqual(module._amotf_output_paths("sample", max_points=2000, field_mode="legacy")["out_dir"], module._amotf_output_paths("sample", max_points=2000, field_mode="scalar_span_log")["out_dir"])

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
