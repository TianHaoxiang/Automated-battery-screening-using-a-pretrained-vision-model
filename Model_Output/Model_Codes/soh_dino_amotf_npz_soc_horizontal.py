#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build AMOTF representations and train the retired-battery SOH classifier.

The public root launcher dispatches build_amotf, train, and run_all here.
Each qualified complete charge-discharge cycle needs a curve.csv. Training in
amotf_npz mode needs paired charge/discharge NPZ files built with the same
max_points setting. Charge and discharge are encoded separately; the loader's
log1p_minmax option acts on encoded NPZ channels, after signal preprocessing.
See README.md and docs/REPRODUCIBILITY.md for portable commands and release
limitations. Historical filenames and stored paths are retained for compatibility.
"""

import argparse
import csv
import faulthandler
import importlib
import io
from functools import partial
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


LOGGER = logging.getLogger("soh_amotf_dino")

try:
    faulthandler.enable(all_threads=True)
except Exception:
    pass


ALLOWED_DATASETS = [
    "CALCE",
    "HNEI",
    "Michigan_Expansion",
    "Michigan_Formation",
    "Oxford",
    "SNL_LFP",
    "SNL_NCA",
    "SNL_NMC",
    "UL_Purdue",
]

LABEL_MAP = {"A": 0, "B": 1, "C": 2}
INV_LABEL = {v: k for k, v in LABEL_MAP.items()}



PLATFORM_IS_WIN = os.name == "nt"
KNOWN_WIN_ROOT = r"F:\\"
KNOWN_LINUX_ROOT = "/media/haoxiang/THX_HP_P900"

KNOWN_LINUX_ROOTS = [
    "/mnt/sdb/THX/Battery_THX_HP_P9000",
    KNOWN_LINUX_ROOT,
]

def _split_all_parts(p: str) -> Tuple[str, ...]:
    return tuple([q for q in re.split(r"[\\/]+", str(p)) if q])


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_data_root() -> str:
    env_root = str(os.environ.get("BATTERY_SOH_DINO_DATA_ROOT", "")).strip()
    if env_root:
        return env_root
    return _platform_root()


def _normalize_slashes(p: str) -> str:
    return str(p).replace("\\", "/")


def _is_explicit_path(p: str) -> bool:
    s = str(p).strip()
    return os.path.isabs(s) or bool(re.match(r"^[A-Za-z]:[\\/]", s))


def _resolve_relative_data_path(p: str) -> str:
    s = _normalize_slashes(p).strip()
    if not s:
        return s
    rel = s.lstrip("./")
    candidates: List[str] = []
    env_root = str(os.environ.get("BATTERY_SOH_DINO_DATA_ROOT", "")).strip()
    if env_root:
        if rel.startswith("no_title_outputs/features/"):
            current = os.path.join(env_root, "Data", "Data_Process_Output", "features", rel[len("no_title_outputs/features/"):])
            if os.path.exists(current):
                return os.path.normpath(current)
        candidates.append(env_root)
    candidates.extend(KNOWN_LINUX_ROOTS)
    candidates.append(str(_repo_root()))
    seen: set = set()
    ordered: List[str] = []
    for base in candidates:
        b = str(base).strip()
        if not b or b in seen:
            continue
        seen.add(b)
        ordered.append(b)
    for base in ordered:
        out = os.path.normpath(os.path.join(base, rel))
        if os.path.exists(out):
            return out
    return os.path.normpath(os.path.join(_default_data_root(), rel))


def _to_portable_original_path(p: str) -> str:
    s = _normalize_slashes(str(p).strip())
    if not s:
        return s
    prefixes = [
        _default_data_root(),
        *KNOWN_LINUX_ROOTS,
        KNOWN_WIN_ROOT,
        "F:/",
        "F:\\",
    ]
    for prefix in prefixes:
        q = _normalize_slashes(prefix).rstrip("/")
        if not q:
            continue
        if s.lower().startswith((q + "/").lower()):
            return s[len(q) + 1 :]
        if s.lower() == q.lower():
            return ""
    return s


def remap_known_root(p: str) -> str:
    s = str(p).strip()
    if not s:
        return s
    if not _is_explicit_path(s):
        return _resolve_relative_data_path(s)
    if PLATFORM_IS_WIN:

        for root in KNOWN_LINUX_ROOTS:
            if s.startswith(root):
                rest = s[len(root):].lstrip("/\\")
                out = KNOWN_WIN_ROOT + rest
                return out.replace("/", "\\")
        return s.replace("/", "\\")
    else:

        m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
        if m:
            drive = m.group(1).upper()
            if drive == "F":
                rest = m.group(2)
                tail = rest.replace("\\", "/")
                for root in KNOWN_LINUX_ROOTS:
                    out = root.rstrip("/\\") + "/" + tail
                    if os.path.exists(out):
                        return out
                return KNOWN_LINUX_ROOTS[0].rstrip("/\\") + "/" + tail
        out = s.replace("\\", "/")

        for root in KNOWN_LINUX_ROOTS:
            r = str(root).rstrip("/\\")
            old_feat = r + "/Battery/dataset/Tao/Battery_Archive/outputs/features"
            new_feat = r + "/no_title_outputs/features"
            if out.startswith(old_feat):
                tail = out[len(old_feat):].lstrip("/")
                cand = new_feat + ("/" + tail if tail else "")
                try:
                    if os.path.exists(cand):
                        return cand
                except Exception:
                    pass
        return out

def _platform_root() -> str:
    if PLATFORM_IS_WIN:
        return KNOWN_WIN_ROOT
    for root in KNOWN_LINUX_ROOTS:
        if os.path.exists(root):
            return root
    return KNOWN_LINUX_ROOTS[0]

def _default_labels_csv() -> str:
    portable = _repo_root() / "Data_Process_Output" / "data" / "soh_classification_results_portable.csv"
    if portable.exists():
        return str(portable)
    return os.path.join(
        _platform_root(),
        "Battery",
        "dataset",
        "Tao",
        "Battery_Archive",
        "outputs",
        "soh_classification_results.csv",
    )

def _default_runs_root() -> str:
    data_root = str(os.environ.get("BATTERY_SOH_DINO_DATA_ROOT", "")).strip()
    if data_root:
        return os.path.join(data_root, "Data", "Model_Output")
    return os.path.join(
        _platform_root(),
        "Battery",
        "dataset",
        "Tao",
        "Battery_Archive",
        "outputs",
        "soh_amotf_dino_runs",
    )


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _setup_logging(log_path: Path, level: str = "INFO") -> None:
    _ensure_dir(log_path.parent)
    lvl = getattr(logging, str(level).upper(), logging.INFO)
    LOGGER.setLevel(lvl)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(str(log_path), encoding="utf-8")
    fh.setLevel(lvl)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(lvl)
    sh.setFormatter(fmt)

    LOGGER.handlers.clear()
    LOGGER.addHandler(fh)
    LOGGER.addHandler(sh)


def _install_exception_logging() -> None:
    def _hook(exc_type, exc_value, exc_tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            LOGGER.error("UNHANDLED_EXCEPTION\n%s", text.rstrip())
        except Exception:
            pass
        try:
            sys.__stderr__.write(text)
            sys.__stderr__.flush()
        except Exception:
            pass

    sys.excepthook = _hook


def _state_dict_to_cpu(state: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in state.items():
        if hasattr(v, "detach"):
            out[str(k)] = v.detach().cpu()
        else:
            out[str(k)] = v
    return out


def _save_torch_checkpoint_atomic(path: Path, payload: Dict[str, Any]) -> None:
    import torch

    tmp_path = Path(str(path) + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _capture_training_rng_state(torch_mod: Any, train_loader: Any) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch_mod.get_rng_state(),
    }
    if torch_mod.cuda.is_available():
        state["torch_cuda"] = torch_mod.cuda.get_rng_state_all()
    generator = getattr(train_loader, "generator", None)
    if generator is not None:
        state["train_loader_generator"] = generator.get_state()
    return state


def _restore_training_rng_state(torch_mod: Any, train_loader: Any, state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_mod.set_rng_state(state["torch_cpu"])
    if torch_mod.cuda.is_available() and "torch_cuda" in state:
        torch_mod.cuda.set_rng_state_all(state["torch_cuda"])
    generator = getattr(train_loader, "generator", None)
    if generator is not None and "train_loader_generator" in state:
        generator.set_state(state["train_loader_generator"])







def _tqdm(it: Iterable, *, total: Optional[int] = None, desc: str = ""):
    try:
        from tqdm import tqdm

        return tqdm(it, total=total, desc=desc)
    except Exception:
        return it


def _try_import_pandas():
    try:
        import pandas as pd

        return pd
    except Exception:
        return None


def _try_import_sklearn():
    try:
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

        return StratifiedKFold, StratifiedShuffleSplit, accuracy_score, confusion_matrix, f1_score
    except Exception:
        return None


def _ensure_sklearn():
    try:
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
        from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

        return StratifiedKFold, StratifiedShuffleSplit, accuracy_score, confusion_matrix, f1_score
    except Exception as e:
        raise RuntimeError(
            "scikit-learn is required for joint-stratified k-fold and metrics. "
            "Install it with either: pip install scikit-learn  OR  conda install scikit-learn. "
            f"import_error={e}"
        )


def _now_run_name() -> str:
    return time.strftime("run_%Y%m%d_%H%M%S", time.localtime())


def _sha1_short(s: str, n: int = 12) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:n]


def infer_dataset_name_from_original_path(original_path: str) -> Optional[str]:
    s = remap_known_root(original_path)
    parts = _split_all_parts(s)
    allowed_norm = {re.sub(r"[\s\-]+", "_", str(x)).lower(): str(x) for x in ALLOWED_DATASETS}
    for p in parts:
        pn = re.sub(r"[\s\-]+", "_", str(p)).lower()
        if pn in allowed_norm:
            return allowed_norm[pn]
    return None


def _exists(p: str) -> bool:
    try:
        q = remap_known_root(p)
        return isinstance(q, str) and len(q) > 0 and os.path.exists(q)
    except Exception:
        return False


def _is_valid_npz(p: str) -> bool:
    try:
        q = remap_known_root(p)
        if not isinstance(q, str) or not q:
            return False
        if not os.path.exists(q):
            return False
        if os.path.getsize(q) <= 0:
            return False
        return True
    except Exception:
        return False


def _p_or_missing(p: str) -> str:
    return p if _exists(p) else "MISSING"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _configure_reproducibility(seed: int) -> Dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _set_seed(int(seed))
    info: Dict[str, Any] = {
        "seed": int(seed),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }
    try:
        import torch

        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            info["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
            info["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            info["torch_deterministic_algorithms"] = True
            info["torch_deterministic_warn_only"] = True
        except TypeError:
            torch.use_deterministic_algorithms(True)
            info["torch_deterministic_algorithms"] = True
            info["torch_deterministic_warn_only"] = False
        except Exception as e:
            info["torch_deterministic_algorithms_error"] = str(e)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception as e:
        info["torch_reproducibility_error"] = str(e)
    return info


def _seed_dataloader_worker(worker_id: int, *, base_seed: int) -> None:
    worker_seed = int(base_seed) + int(worker_id)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    try:
        import torch

        torch.manual_seed(worker_seed)
        torch.cuda.manual_seed_all(worker_seed)
    except Exception:
        pass


def _make_loader_kwargs(torch_mod: Any, *, seed: int, num_workers: int) -> Dict[str, Any]:
    generator = torch_mod.Generator()
    generator.manual_seed(int(seed))
    kwargs: Dict[str, Any] = {
        "num_workers": int(num_workers),
        "pin_memory": False,
        "generator": generator,
    }
    if int(num_workers) > 0:
        kwargs["worker_init_fn"] = partial(_seed_dataloader_worker, base_seed=int(seed))
    return kwargs


def _infer_npz_input_channels(a: np.ndarray) -> Tuple[int, Tuple[int, int, int]]:
    a = np.asarray(a)
    if a.ndim != 3:
        raise RuntimeError(f"Unexpected npz tensor ndim={int(a.ndim)}")
    h0, w0, k0 = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
    if (k0 <= 64) and (h0 > 64) and (w0 > 64):
        return int(k0), (int(h0), int(w0), int(k0))
    if (h0 <= 64) and (w0 > 64) and (k0 > 64):
        return int(h0), (int(w0), int(k0), int(h0))
    return int(k0), (int(h0), int(w0), int(k0))


def _inspect_npz_tensor(path: str, *, key: str) -> Tuple[int, Tuple[int, int, int]]:
    q = remap_known_root(path)
    try:
        with np.load(q, allow_pickle=False) as z:
            if str(key) not in z.files:
                raise RuntimeError(f"Missing key {key!r} in npz: {q}")
            a = z[str(key)]
    except Exception as e:
        raise RuntimeError(f"Failed to inspect npz: {q} err={e}") from e
    return _infer_npz_input_channels(np.asarray(a))


def _validate_npz_tensor_consistency(
    records: Sequence['SampleRecord'],
    *,
    key: str,
    charge_attr: str,
    discharge_attr: str,
    max_records: int = 256,
) -> Dict[str, Any]:
    expected_channels: Optional[int] = None
    example_shape: Optional[Tuple[int, int, int]] = None
    checked = 0
    total = int(len(records))
    limit = int(max_records) if int(max_records) > 0 else total
    if total > limit:
        step = max(1, int(math.ceil(float(total) / float(limit))))
        subset = [records[i] for i in range(0, total, step)][:limit]
    else:
        subset = list(records)
    for r in subset:
        cp = str(getattr(r, charge_attr))
        dp = str(getattr(r, discharge_attr))
        c_ch, c_shape = _inspect_npz_tensor(cp, key=str(key))
        d_ch, d_shape = _inspect_npz_tensor(dp, key=str(key))
        if int(c_ch) != int(d_ch):
            raise RuntimeError(
                f"Charge/discharge channel mismatch sample_id={r.sample_id} charge_channels={int(c_ch)} discharge_channels={int(d_ch)} charge_path={cp} discharge_path={dp}"
            )
        if expected_channels is None:
            expected_channels = int(c_ch)
            example_shape = tuple(int(x) for x in c_shape)
        elif int(c_ch) != int(expected_channels):
            raise RuntimeError(
                f"Inconsistent input_channels sample_id={r.sample_id} expected={int(expected_channels)} got={int(c_ch)} charge_path={cp} canonical_shape={tuple(int(x) for x in c_shape)}"
            )
        checked += 1
    return {
        "samples_checked": int(checked),
        "samples_total": int(total),
        "sample_stride": int(max(1, int(math.ceil(float(total) / float(max(1, checked)))))) if checked > 0 else 0,
        "input_channels": int(expected_channels or 3),
        "example_shape": list(example_shape) if example_shape is not None else [0, 0, 0],
    }


def _build_npz_bytes_cache(
    records: Sequence['SampleRecord'],
    *,
    charge_attr: str,
    discharge_attr: str,
) -> Dict[str, bytes]:
    cache: Dict[str, bytes] = {}
    total_bytes = 0
    total_files = 0
    for r in records:
        for attr in (str(charge_attr), str(discharge_attr)):
            p = remap_known_root(str(getattr(r, attr, "") or "").strip())
            if not p or p in cache:
                continue
            try:
                with _open_binary_read_noatime(p) as f:
                    payload = f.read()
            except Exception as e:
                raise RuntimeError(f"Failed to cache npz bytes: {p} err={e}") from e
            cache[p] = payload
            total_files += 1
            total_bytes += len(payload)
    LOGGER.info(
        "npz_bytes_cache_ready files=%d total_bytes=%d total_mb=%.3f",
        int(total_files),
        int(total_bytes),
        float(total_bytes) / float(1024 * 1024),
    )
    return cache


def _build_npz_bytes_cache_for_indices(
    records: Sequence['SampleRecord'],
    indices: Sequence[int],
    *,
    charge_attr: str,
    discharge_attr: str,
) -> Dict[str, bytes]:
    picked = [records[int(i)] for i in indices]
    return _build_npz_bytes_cache(
        picked,
        charge_attr=str(charge_attr),
        discharge_attr=str(discharge_attr),
    )


def _extend_npz_bytes_cache_for_indices(
    cache: Optional[Dict[str, bytes]],
    records: Sequence['SampleRecord'],
    indices: Sequence[int],
    *,
    charge_attr: str,
    discharge_attr: str,
    log_prefix: str,
) -> Dict[str, bytes]:
    out: Dict[str, bytes] = dict(cache or {})
    added_files = 0
    added_bytes = 0
    for i in indices:
        r = records[int(i)]
        for attr in (str(charge_attr), str(discharge_attr)):
            p = remap_known_root(str(getattr(r, attr, "") or "").strip())
            if not p or p in out:
                continue
            try:
                with _open_binary_read_noatime(p) as f:
                    payload = f.read()
            except Exception as e:
                raise RuntimeError(f"Failed to extend npz bytes cache: {p} err={e}") from e
            out[p] = payload
            added_files += 1
            added_bytes += len(payload)
    LOGGER.info(
        "%s added_files=%d added_bytes=%d total_files=%d total_mb=%.3f",
        str(log_prefix),
        int(added_files),
        int(added_bytes),
        int(len(out)),
        float(sum(len(v) for v in out.values())) / float(1024 * 1024) if out else 0.0,
    )
    return out


@contextmanager
def _open_binary_read_noatime(path: str):
    q = remap_known_root(str(path))
    flags = int(getattr(os, "O_RDONLY", 0))
    noatime = int(getattr(os, "O_NOATIME", 0))
    fd: Optional[int] = None
    file_obj = None
    try:
        try:
            fd = os.open(q, flags | noatime)
        except (AttributeError, PermissionError, OSError):
            fd = os.open(q, flags)
        file_obj = os.fdopen(fd, "rb", closefd=True)
        fd = None
        yield file_obj
    finally:
        try:
            if file_obj is not None:
                file_obj.close()
        finally:
            if fd is not None:
                os.close(fd)


def _try_module_version(module_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "MISSING"


def _git_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return "UNKNOWN"


def _runtime_manifest(*, seed: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    manifest: Dict[str, Any] = {
        "command": list(sys.argv),
        "cwd": os.getcwd(),
        "script": str(Path(__file__).resolve()),
        "repo_root": str(repo_root),
        "data_root": _default_data_root(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_head(repo_root),
        "package_versions": {
            "numpy": _try_module_version("numpy"),
            "pandas": _try_module_version("pandas"),
            "scikit_learn": _try_module_version("sklearn"),
            "torch": _try_module_version("torch"),
            "torchvision": _try_module_version("torchvision"),
            "transformers": _try_module_version("transformers"),
            "timm": _try_module_version("timm"),
            "peft": _try_module_version("peft"),
        },
        "reproducibility": _configure_reproducibility(int(seed)),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _try_import_pil_image():
    try:
        from PIL import Image

        return Image
    except Exception:
        return None


def stable_argsort(a: np.ndarray) -> np.ndarray:
    return np.argsort(a, kind="stable")


def permutation_to_index(perm: np.ndarray) -> int:
    m = len(perm)
    code = 0
    for i in range(m):
        c = 0
        pi = perm[i]
        for j in range(i + 1, m):
            if perm[j] < pi:
                c += 1
        code = code * (m - i) + c
    return int(code)


def get_permutation_index(window: np.ndarray) -> int:
    idx = stable_argsort(window)
    return permutation_to_index(idx)


def calculate_emd_weight(window_a_sorted: np.ndarray, window_b_sorted: np.ndarray) -> float:
    m = int(window_a_sorted.size)
    if m <= 0:
        return 1.0
    emd = np.abs(window_a_sorted - window_b_sorted).mean()
    return 1.0 + float(emd)


def build_amotf_single_modality(series: np.ndarray, m: int, tau: int, span_set: List[int], field_mode: str = "legacy") -> np.ndarray:
    """Build weighted ordinal transitions; legacy preserves published model inputs."""
    if field_mode not in {"legacy", "scalar_span_log"}:
        raise ValueError(f"Unsupported AMOTF transition mode: {field_mode}")

    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)

    num_patterns = math.factorial(int(m))

    if n < (m - 1) * tau + 1:
        return np.zeros((num_patterns, num_patterns, len(span_set)), dtype=np.float32)

    num_windows = n - (m - 1) * tau
    windows = np.stack([x[i : i + m * tau : tau] for i in range(num_windows)], axis=0)

    patterns = np.array([get_permutation_index(w) for w in windows], dtype=np.int32)

    windows_sorted = np.sort(windows, axis=1, kind="stable")

    out = np.zeros((num_patterns, num_patterns, len(span_set)), dtype=np.float32)


    for s_idx, s in enumerate(span_set):
        if s <= 0:
            continue
        max_t = num_windows - 1 - s
        if max_t < 0:
            continue
        mat = out[:, :, s_idx]
        for t in range(0, max_t + 1):

            src = int(patterns[t])
            tgt = int(patterns[t + s])

            w_src = windows_sorted[t]
            w_tgt = windows_sorted[t + s]
            if field_mode == "scalar_span_log":
                # Paper eqs. (7)-(8): scalar difference at transition span k.
                delta = abs(float(x[t + s]) - float(x[t]))
                weight = 1.0 + math.log1p(delta)
            else:
                weight = calculate_emd_weight(w_src, w_tgt)
            mat[src, tgt] += weight
        if field_mode == "scalar_span_log":
            # Paper text following eq. (6): row-normalized transition matrix.
            row_sums = mat.sum(axis=1, keepdims=True)
            np.divide(mat, row_sums, out=mat, where=row_sums > 0)
    return out


def _amotf_worker(payload: Tuple[str, int, int, int, List[int], int, bool, str]) -> Tuple[bool, str]:
    sample_dir, out_size, m, tau, spans, max_points, overwrite, field_mode = payload
    return build_and_save_amotf_for_sample(
        sample_dir,
        out_size=int(out_size),
        m=int(m),
        tau=int(tau),
        spans=list(spans),
        max_points=int(max_points),
        overwrite=bool(overwrite),
        field_mode=field_mode,
    )


def build_amotf_multimodal(voltage: np.ndarray, current: np.ndarray, m: int, tau: int, span_set: List[int], field_mode: str = "legacy") -> np.ndarray:
    av = build_amotf_single_modality(voltage, m, tau, span_set, field_mode=field_mode)
    ai = build_amotf_single_modality(current, m, tau, span_set, field_mode=field_mode)
    return np.concatenate([av, ai], axis=2)


def to_uint8_img(x: np.ndarray, per_channel: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x[..., None]
    eps = 1e-8
    y = np.zeros_like(x)
    if per_channel:
        for c in range(int(x.shape[2])):
            v = x[:, :, c]
            vmin = float(np.min(v))
            vmax = float(np.max(v))
            if vmax - vmin < eps:
                y[:, :, c] = 0.0
            else:
                y[:, :, c] = (v - vmin) / (vmax - vmin)
    else:
        vmin = float(np.min(x))
        vmax = float(np.max(x))
        if vmax - vmin < eps:
            y = np.zeros_like(x)
        else:
            y = (x - vmin) / (vmax - vmin)
    y = np.clip(y * 255.0, 0, 255).astype(np.uint8)
    return y


def make_rgb_from_multichan(tensor_hwk: np.ndarray) -> np.ndarray:
    H, W, K = tensor_hwk.shape
    half = int(K // 2)
    v = tensor_hwk[:, :, :half]
    i = tensor_hwk[:, :, half:]
    R = v.mean(axis=2)
    G = i.mean(axis=2)
    B = 0.5 * (R + G)
    rgb = np.stack([R, G, B], axis=2)
    return to_uint8_img(rgb, per_channel=True)


def save_png_uint8(arr_uint8_hw3: np.ndarray, path: Path, out_size: int = 224) -> None:
    Image = _try_import_pil_image()
    if Image is None:
        raise RuntimeError("Pillow is required to save PNG")
    _ensure_dir(path.parent)
    im = Image.fromarray(arr_uint8_hw3, mode="RGB")
    if int(out_size) > 0 and (im.size[0] != int(out_size) or im.size[1] != int(out_size)):
        im = im.resize((int(out_size), int(out_size)), resample=Image.BICUBIC)
    im.save(str(path))



def _pick_col(cols: Sequence[str], patterns: Sequence[str]) -> Optional[str]:
    cols_s = [str(c) for c in cols]
    lower_map = {c.lower(): c for c in cols_s}
    for p in patterns:
        if p.lower() in lower_map:
            return lower_map[p.lower()]
    for p in patterns:
        rg = re.compile(p, flags=re.IGNORECASE)
        for c in cols_s:
            if rg.search(c):
                return c
    return None



def read_curve_csv(curve_csv: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(curve_csv):
        return None

    pd = _try_import_pandas()
    if pd is not None:
        try:
            df = pd.read_csv(curve_csv)
        except Exception:
            return None
        cols = list(df.columns)
        time_col = _pick_col(cols, [r"^t_s$", r"^t$", r"time", r"test_time", r"seconds", r"\(s\)"])
        soc_col = _pick_col(cols, [r"^soc_pct$"])
        volt_col = _pick_col(cols, [r"voltage", r"^v$", r"voltage_v"])
        curr_col = _pick_col(cols, [r"current", r"^i$", r"current_a", r"current_abs_a"])
        phase_col = _pick_col(cols, [r"^phase$"])
        if volt_col is None or curr_col is None:
            return None
        return {
            "backend": "pandas",
            "df": df,
            "time_col": time_col,
            "soc_col": soc_col,
            "volt_col": volt_col,
            "curr_col": curr_col,
            "phase_col": phase_col,
        }

    with open(curve_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
        rdr = csv.DictReader(f)
        cols = rdr.fieldnames or []
        time_col = _pick_col(cols, [r"^t_s$", r"^t$", r"time", r"test_time", r"seconds", r"\(s\)"])
        soc_col = _pick_col(cols, [r"^soc_pct$"])
        volt_col = _pick_col(cols, [r"voltage", r"^v$", r"voltage_v"])
        curr_col = _pick_col(cols, [r"current", r"^i$", r"current_a", r"current_abs_a"])
        phase_col = _pick_col(cols, [r"^phase$"])
        if volt_col is None or curr_col is None:
            return None
        rows = [dict(r) for r in rdr]
    return {
        "backend": "csv",
        "rows": rows,
        "time_col": time_col,
        "soc_col": soc_col,
        "volt_col": volt_col,
        "curr_col": curr_col,
        "phase_col": phase_col,
    }


def split_charge_discharge(curve: Dict[str, Any], min_points: int = 30) -> Tuple[
     Optional[Tuple[np.ndarray, np.ndarray]],
     Optional[Tuple[np.ndarray, np.ndarray]],
     str,
 ]:
     backend = curve.get("backend")
     time_col = curve.get("time_col")
     volt_col = curve.get("volt_col")
     curr_col = curve.get("curr_col")
     phase_col = curve.get("phase_col")

     if backend == "pandas":
         pd = _try_import_pandas()
         df = curve["df"].copy()
         if time_col is not None and time_col in df.columns:
             df[time_col] = pd.to_numeric(df[time_col], errors="coerce").astype(float)
         else:
             time_col = "__t"
             df[time_col] = np.arange(len(df), dtype=float)
         df[volt_col] = pd.to_numeric(df[volt_col], errors="coerce").astype(float)
         df[curr_col] = pd.to_numeric(df[curr_col], errors="coerce").astype(float)
         df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[time_col, volt_col, curr_col])
         if df.empty or len(df) < 2:
             return None, None, "no_valid_rows"
         df = df.sort_values(time_col, kind="stable")


         if phase_col is not None and phase_col in df.columns:
             ph = df[phase_col].astype(str)
             df_c = df.loc[ph == "charge"]
             df_d = df.loc[ph == "discharge"]
             if len(df_c) >= min_points and len(df_d) >= min_points:
                 return (
                     df_c[volt_col].to_numpy(dtype=float),
                     df_c[curr_col].to_numpy(dtype=float),
                 ), (
                     df_d[volt_col].to_numpy(dtype=float),
                     df_d[curr_col].to_numpy(dtype=float),
                 ), "phase"


         vv = df[volt_col].to_numpy(dtype=float)
         ii = df[curr_col].to_numpy(dtype=float)
         k = int(np.nanargmax(vv))
         c = (vv[: k + 1], ii[: k + 1])
         d = (vv[k + 1 :], ii[k + 1 :])
         if len(c[0]) < min_points or len(d[0]) < min_points:
             return None, None, "phase_split_failed"
         return c, d, "fallback_maxV"

     def _to_float(x: Any) -> float:
         try:
             return float(x)
         except Exception:
             return float("nan")

     rows: List[Dict[str, Any]] = curve.get("rows") or []
     items: List[Tuple[float, float, float, str]] = []
     for idx, r in enumerate(rows):
         t = _to_float(r.get(time_col)) if time_col else float(idx)
         v = _to_float(r.get(volt_col))
         i = _to_float(r.get(curr_col))
         ph = str(r.get(phase_col)) if phase_col else ""
         if np.isfinite(t) and np.isfinite(v) and np.isfinite(i):
             items.append((t, v, i, ph))
     if len(items) < 2:
         return None, None, "too_few_points"
     items.sort(key=lambda x: x[0])
     if phase_col:
         c2 = [(v, i) for (_, v, i, ph) in items if ph == "charge"]
         d2 = [(v, i) for (_, v, i, ph) in items if ph == "discharge"]
         if len(c2) >= min_points and len(d2) >= min_points:
             return (
                 np.array([x[0] for x in c2], dtype=float),
                 np.array([x[1] for x in c2], dtype=float),
             ), (
                 np.array([x[0] for x in d2], dtype=float),
                 np.array([x[1] for x in d2], dtype=float),
             ), "phase"
     vv = np.array([x[1] for x in items], dtype=float)
     ii = np.array([x[2] for x in items], dtype=float)
     k = int(np.nanargmax(vv))
     c = (vv[: k + 1], ii[: k + 1])
     d = (vv[k + 1 :], ii[k + 1 :])
     if len(c[0]) < min_points or len(d[0]) < min_points:
         return None, None, "phase_split_failed"
     return c, d, "fallback_maxV"


def split_charge_discharge_with_soc(curve: Dict[str, Any], min_points: int = 30) -> Tuple[
     Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
     Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
     str,
 ]:
     backend = curve.get("backend")
     time_col = curve.get("time_col")
     soc_col = curve.get("soc_col")
     volt_col = curve.get("volt_col")
     curr_col = curve.get("curr_col")
     phase_col = curve.get("phase_col")

     if soc_col is None:
         return None, None, "missing_soc_col"

     if backend == "pandas":
         pd = _try_import_pandas()
         df = curve["df"].copy()
         if time_col is not None and time_col in df.columns:
             df[time_col] = pd.to_numeric(df[time_col], errors="coerce").astype(float)
         else:
             time_col = "__t"
             df[time_col] = np.arange(len(df), dtype=float)
         df[volt_col] = pd.to_numeric(df[volt_col], errors="coerce").astype(float)
         df[curr_col] = pd.to_numeric(df[curr_col], errors="coerce").astype(float)
         df[soc_col] = pd.to_numeric(df[soc_col], errors="coerce").astype(float)
         df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[time_col, volt_col, curr_col, soc_col])
         if df.empty or len(df) < 2:
             return None, None, "no_valid_rows"
         df = df.sort_values(time_col, kind="stable")

         if phase_col is not None and phase_col in df.columns:
             ph = df[phase_col].astype(str)
             df_c = df.loc[ph == "charge"]
             df_d = df.loc[ph == "discharge"]
             if len(df_c) >= min_points and len(df_d) >= min_points:
                 return (
                     df_c[soc_col].to_numpy(dtype=float),
                     df_c[volt_col].to_numpy(dtype=float),
                     df_c[curr_col].to_numpy(dtype=float),
                 ), (
                     df_d[soc_col].to_numpy(dtype=float),
                     df_d[volt_col].to_numpy(dtype=float),
                     df_d[curr_col].to_numpy(dtype=float),
                 ), "phase"

         ss = df[soc_col].to_numpy(dtype=float)
         vv = df[volt_col].to_numpy(dtype=float)
         ii = df[curr_col].to_numpy(dtype=float)
         k = int(np.nanargmax(vv))
         c = (ss[: k + 1], vv[: k + 1], ii[: k + 1])
         d = (ss[k + 1 :], vv[k + 1 :], ii[k + 1 :])
         if len(c[0]) < min_points or len(d[0]) < min_points:
             return None, None, "phase_split_failed"
         return c, d, "fallback_maxV"

     def _to_float(x: Any) -> float:
         try:
             return float(x)
         except Exception:
             return float("nan")

     rows: List[Dict[str, Any]] = curve.get("rows") or []
     items: List[Tuple[float, float, float, float, str]] = []
     for idx, r in enumerate(rows):
         t = _to_float(r.get(time_col)) if time_col else float(idx)
         s = _to_float(r.get(soc_col))
         v = _to_float(r.get(volt_col))
         i = _to_float(r.get(curr_col))
         ph = str(r.get(phase_col)) if phase_col else ""
         if np.isfinite(t) and np.isfinite(s) and np.isfinite(v) and np.isfinite(i):
             items.append((t, s, v, i, ph))
     if len(items) < 2:
         return None, None, "too_few_points"
     items.sort(key=lambda x: x[0])

     if phase_col:
         c2 = [(s, v, i) for (_, s, v, i, ph) in items if str(ph) == "charge"]
         d2 = [(s, v, i) for (_, s, v, i, ph) in items if str(ph) == "discharge"]
         if len(c2) >= min_points and len(d2) >= min_points:
             return (
                 np.array([x[0] for x in c2], dtype=float),
                 np.array([x[1] for x in c2], dtype=float),
                 np.array([x[2] for x in c2], dtype=float),
             ), (
                 np.array([x[0] for x in d2], dtype=float),
                 np.array([x[1] for x in d2], dtype=float),
                 np.array([x[2] for x in d2], dtype=float),
             ), "phase"

     ss = np.array([x[1] for x in items], dtype=float)
     vv = np.array([x[2] for x in items], dtype=float)
     ii = np.array([x[3] for x in items], dtype=float)
     k = int(np.nanargmax(vv))
     c = (ss[: k + 1], vv[: k + 1], ii[: k + 1])
     d = (ss[k + 1 :], vv[k + 1 :], ii[k + 1 :])
     if len(c[0]) < min_points or len(d[0]) < min_points:
         return None, None, "phase_split_failed"
     return c, d, "fallback_maxV"


def resample_series_by_x(x: np.ndarray, y: np.ndarray, max_points: int = 2000) -> np.ndarray:
     x = np.asarray(x, dtype=float)
     y = np.asarray(y, dtype=float)
     m = int(max_points)
     mask = np.isfinite(x) & np.isfinite(y)
     x = x[mask]
     y = y[mask]
     if m <= 0:
         return y
     if x.size == 0:
         return np.zeros((m,), dtype=float)
     if x.size == 1:
         return np.full((m,), float(y[0]), dtype=float)


     reverse_out = False
     if float(x[0]) > float(x[-1]):
         x = x[::-1]
         y = y[::-1]
         reverse_out = True

     order = np.argsort(x, kind="stable")
     x = x[order]
     y = y[order]
     uniq_x, _ = np.unique(x, return_index=True)
     if uniq_x.size != x.size:
         means = []
         for ux in uniq_x:
             sel = (x == ux)
             means.append(float(np.mean(y[sel])))
         x = uniq_x
         y = np.array(means, dtype=float)
     if x.size == 1:
         out = np.full((m,), float(y[0]), dtype=float)
         return out[::-1] if reverse_out else out

     xi = np.linspace(float(x[0]), float(x[-1]), num=m)
     yi = np.interp(xi, x, y).astype(float)
     return yi[::-1] if reverse_out else yi


def resample_series(x: np.ndarray, max_points: int = 2000) -> np.ndarray:
     x = np.asarray(x, dtype=float)
     x = x[np.isfinite(x)]
     tgt = int(max_points)
     if tgt <= 0:
         return x
     if x.size == 0:
         return x
     if x.size == 1:
         return np.full((tgt,), float(x[0]), dtype=float)
     if x.size == tgt:
         return x


     idx = np.linspace(0, x.size - 1, num=tgt)
     i0 = np.floor(idx).astype(int)
     i1 = np.minimum(i0 + 1, x.size - 1)
     w = idx - i0
     return (1.0 - w) * x[i0] + w * x[i1]


def _norm_minmax(x: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x)
    if not bool(np.any(mask)):
        return np.zeros_like(x, dtype=float)
    vmin = float(np.min(x[mask]))
    vmax = float(np.max(x[mask]))
    denom = float(vmax - vmin)
    if denom < float(eps):
        return np.zeros_like(x, dtype=float)
    y = (x - vmin) / denom
    y = np.where(mask, y, 0.0)
    return np.clip(y, 0.0, 1.0).astype(float)


def _norm_maxabs(x: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x)
    if not bool(np.any(mask)):
        return np.zeros_like(x, dtype=float)
    m = float(np.max(np.abs(x[mask])))
    if m < float(eps):
        return np.zeros_like(x, dtype=float)
    y = x / m
    y = np.where(mask, y, 0.0)
    return y.astype(float)


def load_label_rows(labels_csv: str) -> List[Dict[str, Any]]:
    labels_csv = remap_known_root(labels_csv)
    if not os.path.exists(labels_csv):
        raise FileNotFoundError(labels_csv)
    pd = _try_import_pandas()
    if pd is not None:
        df = pd.read_csv(labels_csv)
        rows = df.to_dict(orient="records")
    else:
        with open(labels_csv, "r", encoding="utf-8", errors="replace", newline="") as f:
            rows = [dict(r) for r in csv.DictReader(f)]
    out: List[Dict[str, Any]] = []
    for r in rows:
        op = str(r.get("original_path", "")).strip()
        lab = str(r.get("assigned_class", "")).strip()
        if not op or not lab:
            continue
        cell_raw = r.get("matched_cell_id", "")
        cell_id = "" if cell_raw is None or (isinstance(cell_raw, float) and np.isnan(cell_raw)) else str(cell_raw).strip()
        out.append({
            "sample_id": str(r.get("sample_id", "")).strip(),
            "original_path": op,
            "matched_cell_id": cell_id,
            "assigned_class": lab,
        })
    return out


def _base_sample_id(sample_id: str) -> str:
    s = str(sample_id or "").strip()
    if not s:
        return s
    s = re.sub(r"(_(charge|discharge))?_p\d+$", "", s)
    s = re.sub(r"_p\d+$", "", s)
    return s


def _default_exclude_samples_txt() -> str:
    for root in KNOWN_LINUX_ROOTS:
        cand = os.path.join(str(root).rstrip("/\\"), "no_title_outputs", "exclude_samples.txt")
        try:
            if os.path.exists(cand):
                return cand
        except Exception:
            continue
    return os.path.join(str(KNOWN_LINUX_ROOTS[0]).rstrip("/\\"), "no_title_outputs", "exclude_samples.txt")


def _load_exclude_sets(exclude_samples_txt: str, *, labels_csv: str) -> Tuple[set, set]:
    p = remap_known_root(str(exclude_samples_txt or "").strip())
    if (not p) or (not os.path.exists(p)):
        return set(), set()

    raw_sids: set = set()
    raw_paths: set = set()
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = str(line).strip()
            if not s:
                continue
            if s.startswith("#"):
                continue
            s = remap_known_root(s)

            if ("/" in s) or ("\\" in s):
                if s.lower().endswith(".png"):
                    raw_sids.add(os.path.splitext(os.path.basename(s))[0])
                else:
                    raw_paths.add(s)
                    raw_sids.add(os.path.basename(s.rstrip("/\\")))
            else:
                raw_sids.add(s)

    rows = load_label_rows(labels_csv)
    sid2op: Dict[str, str] = {}
    for r in rows:
        sid = _base_sample_id(str(r.get("sample_id", "")))
        op = remap_known_root(str(r.get("original_path", "")).strip())
        if sid and op:
            sid2op[sid] = op

    exclude_sid_base: set = set([_base_sample_id(x) for x in raw_sids if str(x).strip()])
    exclude_paths: set = set([remap_known_root(x) for x in raw_paths if str(x).strip()])
    for sid in list(exclude_sid_base):
        op = sid2op.get(str(sid))
        if op:
            exclude_paths.add(op)
    return exclude_sid_base, exclude_paths


AMOTF_FIELD_MODE = "legacy"


def _amotf_name_suffix(max_points: int) -> str:
    mp = int(max_points)
    if mp == 2000:
        return ""
    return f"_mp{mp}"


def _amotf_output_paths(sample_dir: str, *, max_points: int, field_mode: Optional[str] = None) -> Dict[str, Path]:
    mode = field_mode or AMOTF_FIELD_MODE
    if mode == "dense_field_m5":
        out_dir = Path(remap_known_root(sample_dir)) / "amotf_v2_dense_m5"
        suf = ""
    elif mode == "scalar_span_log":
        out_dir = Path(remap_known_root(sample_dir)) / "amotf_scalar_span_log"
        suf = _amotf_name_suffix(int(max_points))
    else:
        out_dir = Path(remap_known_root(sample_dir)) / "amotf"
        suf = _amotf_name_suffix(int(max_points))
    return {
        "out_dir": out_dir,
        "c_png": out_dir / f"amotf_charge{suf}.png",
        "d_png": out_dir / f"amotf_discharge{suf}.png",
        "c_npz": out_dir / f"amotf_charge{suf}.npz",
        "d_npz": out_dir / f"amotf_discharge{suf}.npz",
    }


def build_and_save_amotf_for_sample(
    sample_dir: str,
    *,
    out_size: int,
    m: int,
    tau: int,
    spans: List[int],
    max_points: int,
    overwrite: bool,
    field_mode: str = "legacy",
) -> Tuple[bool, str]:
    curve_csv = os.path.join(sample_dir, "curve.csv")
    if not os.path.exists(curve_csv):
        return False, "missing_curve_csv"
    paths = _amotf_output_paths(sample_dir, max_points=int(max_points), field_mode=field_mode)
    out_dir = paths["out_dir"]
    c_png = paths["c_png"]
    d_png = paths["d_png"]
    c_npz = paths["c_npz"]
    d_npz = paths["d_npz"]
    if (
        (not overwrite)
        and c_png.exists()
        and d_png.exists()
        and _is_valid_npz(str(c_npz))
        and _is_valid_npz(str(d_npz))
    ):
        return True, "exists"

    if field_mode == "dense_field_m5":
        # The complete historical implementation is in amotf_dense_field_m5.py.
        from amotf_dense_field_m5 import encode_phase as dense_encode_phase
        from amotf_dense_field_m5 import read_curve_csv as dense_read_curve_csv
        from amotf_dense_field_m5 import split_charge_discharge as dense_split_phases

        curve = dense_read_curve_csv(Path(curve_csv))
        if curve is None:
            return False, "curve_parse_failed"
        charge, discharge = dense_split_phases(curve)
        if charge is None or discharge is None:
            return False, "split_failed"
        dense_kwargs = dict(
            m=int(m), tau=int(tau), spans=list(spans), image_size=120,
            transition_mix=0.50, signed_mix=0.25, emd_mix=0.25,
        )
        try:
            tens_c = dense_encode_phase(charge, **dense_kwargs)
            tens_d = dense_encode_phase(discharge, **dense_kwargs)
        except ValueError as exc:
            return False, f"dense_encode_failed:{exc}"
    else:
        curve = read_curve_csv(curve_csv)
        if curve is None:
            return False, "curve_parse_failed"
        c_trip, d_trip, why = split_charge_discharge_with_soc(curve)
        if c_trip is None or d_trip is None:
            return False, f"split_failed:{why}"


        s_c, v_c, i_c = c_trip
        s_d, v_d, i_d = d_trip


        v_c = resample_series_by_x(s_c, v_c, max_points=max_points)
        i_c = resample_series_by_x(s_c, i_c, max_points=max_points)
        v_d = resample_series_by_x(s_d, v_d, max_points=max_points)
        i_d = resample_series_by_x(s_d, i_d, max_points=max_points)


        v_c = _norm_minmax(v_c)
        v_d = _norm_minmax(v_d)
        i_c = _norm_maxabs(i_c)
        i_d = _norm_maxabs(i_d)


        tens_c = build_amotf_multimodal(v_c, i_c, m=m, tau=tau, span_set=spans, field_mode=field_mode)
        tens_d = build_amotf_multimodal(v_d, i_d, m=m, tau=tau, span_set=spans, field_mode=field_mode)

    _ensure_dir(out_dir)
    np.savez_compressed(str(c_npz), amotf=tens_c.astype(np.float32))
    np.savez_compressed(str(d_npz), amotf=tens_d.astype(np.float32))


    rgb_c = make_rgb_from_multichan(tens_c)
    rgb_d = make_rgb_from_multichan(tens_d)
    save_png_uint8(rgb_c, c_png, out_size=out_size)
    save_png_uint8(rgb_d, d_png, out_size=out_size)

    return True, "ok"


def amotf_core() -> Dict[str, Any]:
    return {
        "stable_argsort": stable_argsort,
        "permutation_to_index": permutation_to_index,
        "get_permutation_index": get_permutation_index,
        "calculate_emd_weight": calculate_emd_weight,
        "build_amotf_single_modality": build_amotf_single_modality,
        "build_amotf_multimodal": build_amotf_multimodal,
        "make_rgb_from_multichan": make_rgb_from_multichan,
    }


def build_amotf_images_from_csv(
    *,
    labels_csv: str,
    out_size: int = 0,
    m: int = 5,
    tau: int = 1,
    spans: Optional[List[int]] = None,
    max_points: int = 2000,
    overwrite: bool = False,
    num_workers: int = 0,
    field_mode: str = "legacy",
) -> int:
    if field_mode not in {"legacy", "dense_field_m5", "scalar_span_log"}:
        raise ValueError(f"Unsupported AMOTF field mode: {field_mode}")
    if field_mode == "dense_field_m5" and int(m) != 5:
        raise ValueError("dense_field_m5 requires m=5")
    global AMOTF_FIELD_MODE
    AMOTF_FIELD_MODE = field_mode
    if spans is None:
        spans = [1, 2, 4, 8]
    rows = load_label_rows(labels_csv)
    if not rows:
        LOGGER.error("No rows in labels_csv=%s", labels_csv)
        return 2

    total = len(rows)
    ok = 0
    fail = 0
    reasons: Dict[str, int] = {}

    payloads = [
        (
            str(remap_known_root(r["original_path"])),
            int(out_size),
            int(m),
            int(tau),
            list(spans or []),
            int(max_points),
            bool(overwrite),
            field_mode,
        )
        for r in rows
    ]

    if num_workers and num_workers > 0:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(num_workers)) as pool:
            for success, reason in _tqdm(pool.imap(_amotf_worker, payloads), total=total, desc="build_amotf"):
                if success:
                    ok += 1
                else:
                    fail += 1
                reasons[reason] = reasons.get(reason, 0) + 1
    else:
        for payload in _tqdm(payloads, total=total, desc="build_amotf"):
            success, reason = _amotf_worker(payload)
            if success:
                ok += 1
            else:
                fail += 1
            reasons[reason] = reasons.get(reason, 0) + 1

    LOGGER.info("AMOTF build done. total=%d ok=%d fail=%d", total, ok, fail)
    for k, v in sorted(reasons.items(), key=lambda x: (-x[1], x[0]))[:20]:
        LOGGER.info("reason_top: %s = %d", k, v)
    return 0

@dataclass
class SampleRecord:
    sample_id: str
    matched_cell_id: str
    original_path: str
    dataset_name: str
    assigned_class: str
    y: int
    charge_png: str
    discharge_png: str
    amotf_charge_png: str
    amotf_discharge_png: str
    amotf_charge_npz: str
    amotf_discharge_npz: str


def _load_records(
    labels_csv: str,
    *,
    max_points: int = 2000,
    path_check: str = "fast",
) -> Tuple[List[SampleRecord], Dict[str, int]]:
    rows = load_label_rows(labels_csv)
    dropped: Dict[str, int] = {}
    out: List[SampleRecord] = []
    for r in rows:
        lab = str(r.get("assigned_class", "")).strip()
        if lab not in LABEL_MAP:
            dropped["invalid_label"] = dropped.get("invalid_label", 0) + 1
            continue
        op = remap_known_root(str(r.get("original_path", "")).strip())
        if not op:
            dropped["missing_original_path"] = dropped.get("missing_original_path", 0) + 1
            continue
        if str(path_check).strip().lower() == "strict" and (not os.path.exists(op)):
            dropped["missing_original_path"] = dropped.get("missing_original_path", 0) + 1
            continue
        ds = infer_dataset_name_from_original_path(op)
        if ds is None:
            dropped["unknown_dataset"] = dropped.get("unknown_dataset", 0) + 1
            continue
        sid = str(r.get("sample_id", "")).strip() or os.path.basename(op.rstrip("\\/")) or _sha1_short(op)

        paths = _amotf_output_paths(op, max_points=int(max_points))
        out.append(
            SampleRecord(
                sample_id=sid,
                matched_cell_id=str(r.get("matched_cell_id", "")).strip(),
                original_path=op,
                dataset_name=ds,
                assigned_class=lab,
                y=int(LABEL_MAP[lab]),
                charge_png=os.path.join(op, "charge.png"),
                discharge_png=os.path.join(op, "discharge.png"),
                amotf_charge_png=str(paths["c_png"]),
                amotf_discharge_png=str(paths["d_png"]),
                amotf_charge_npz=str(paths["c_npz"]),
                amotf_discharge_npz=str(paths["d_npz"]),
            )
        )
    return out, dropped


def _filter_by_input_mode(records: Sequence[SampleRecord], input_mode: str) -> Tuple[List[SampleRecord], Dict[str, int]]:
    kept: List[SampleRecord] = []
    dropped: Dict[str, int] = {}
    for r in records:
        if input_mode == "png":
            ok = _exists(r.charge_png) and _exists(r.discharge_png)
            reason = "missing_charge_or_discharge_png"
        elif input_mode == "amotf":
            ok = _is_valid_npz(r.amotf_charge_npz) and _is_valid_npz(r.amotf_discharge_npz)
            reason = "missing_or_invalid_amotf_charge_or_discharge_npz"
        else:
            ok = _is_valid_npz(r.amotf_charge_npz) and _is_valid_npz(r.amotf_discharge_npz)
            reason = "missing_or_invalid_amotf_charge_or_discharge_npz"
        if ok:
            kept.append(r)
        else:
            dropped[reason] = dropped.get(reason, 0) + 1
    return kept, dropped


def _make_joint_keys(records: Sequence[SampleRecord]) -> np.ndarray:
    return np.array([f"{r.dataset_name}|{r.assigned_class}" for r in records], dtype=object)


def _build_backbone(hf_model_id: str, hf_local_only: bool, allow_fallback_backbone: bool):
    try:
        from transformers import AutoModel

        bb = AutoModel.from_pretrained(hf_model_id, trust_remote_code=False, local_files_only=bool(hf_local_only))
        bb.eval()
        return bb, f"transformers::{hf_model_id}"
    except Exception as e:
        if not allow_fallback_backbone:
            raise RuntimeError(
                "Failed to load DINOv3 backbone via transformers. "
                "Install transformers or pass --allow_fallback_backbone to use timm convnext_tiny. "
                f"reason={e}"
            )
        LOGGER.warning("DINOv3 transformers backbone unavailable, fallback to timm convnext_tiny. reason=%s", e)
        import timm

        bb = timm.create_model("convnext_tiny", pretrained=True, num_classes=0, global_pool="avg")
        bb.eval()
        return bb, "timm::convnext_tiny"


def _extract_features(backbone, x3):
    import torch

    out = None
    try:
        out = backbone(pixel_values=x3)
    except TypeError:
        out = backbone(x3)

    if torch.is_tensor(out):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state.mean(dim=1)
    if isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
        t = out[0]
        if t.dim() == 4:
            return t.mean(dim=[2, 3])
        if t.dim() == 3:
            return t.mean(dim=1)
        return t
    raise RuntimeError("Unexpected backbone output")


def _parse_lora_targets(s: str) -> List[str]:
    out: List[str] = []
    for x in str(s or "").split(","):
        x = x.strip()
        if x:
            out.append(x)
    return out


def _inject_lora_linear_modules(
    backbone,
    *,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    lora_targets: str,
) -> Dict[str, Any]:
    import re
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, *, r: int, alpha: float, dropout: float):
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError("base must be nn.Linear")
            self.base = base
            self.r = int(r)
            self.alpha = float(alpha)
            self.scaling = float(alpha) / float(max(1, int(r)))
            self.dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0 else nn.Identity()
            for p in self.base.parameters():
                p.requires_grad = False
            if int(self.r) > 0:
                self.lora_A = nn.Parameter(torch.empty(int(self.r), int(base.in_features)))
                self.lora_B = nn.Parameter(torch.zeros(int(base.out_features), int(self.r)))
                nn.init.normal_(self.lora_A, mean=0.0, std=0.01)
            else:
                self.lora_A = None
                self.lora_B = None

        def forward(self, x):
            y = self.base(x)
            if self.lora_A is None or self.lora_B is None:
                return y
            x2 = self.dropout(x)
            z = torch.matmul(x2, self.lora_A.t())
            z = torch.matmul(z, self.lora_B.t())
            return y + z * float(self.scaling)

    pats = _parse_lora_targets(lora_targets)
    use_all = (len(pats) == 0) or any(str(p).lower() in ("all", "*") for p in pats)
    regs = [re.compile(p, flags=re.IGNORECASE) for p in pats] if (not use_all) else []

    def _match(name: str) -> bool:
        if use_all:
            return True
        return any(r.search(name) for r in regs)

    replaced: List[str] = []
    for full_name, mod in list(backbone.named_modules()):
        if not full_name:
            continue
        if not isinstance(mod, nn.Linear):
            continue
        if not _match(full_name):
            continue
        parent = backbone
        parts = full_name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        try:
            setattr(parent, leaf, LoRALinear(mod, r=int(lora_r), alpha=float(lora_alpha), dropout=float(lora_dropout)))
            replaced.append(full_name)
        except Exception:
            continue
    return {"replaced": replaced, "num_replaced": int(len(replaced))}


def _collect_linear_target_leaf_names(backbone, *, lora_targets: str) -> Tuple[List[str], Dict[str, Any]]:
    import re
    import torch.nn as nn

    pats = _parse_lora_targets(lora_targets)
    use_all = (len(pats) == 0) or any(str(p).lower() in ("all", "*") for p in pats)
    regs = [re.compile(p, flags=re.IGNORECASE) for p in pats] if (not use_all) else []

    def _match(name: str) -> bool:
        if use_all:
            return True
        return any(r.search(name) for r in regs)

    leaf: List[str] = []
    full: List[str] = []
    for full_name, mod in list(backbone.named_modules()):
        if not full_name:
            continue
        if not isinstance(mod, nn.Linear):
            continue
        if not _match(full_name):
            continue
        full.append(full_name)
        leaf.append(full_name.split(".")[-1])

    uniq_leaf = sorted(list(dict.fromkeys(leaf)))
    return uniq_leaf, {"matched_full": full, "num_matched": int(len(full)), "num_leaf": int(len(uniq_leaf))}


def _inject_lora_peft(
    backbone,
    *,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    lora_targets: str,
) -> Tuple[Any, Dict[str, Any]]:
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as e:
        raise RuntimeError(f"peft is required for lora_backend=peft: {e}")

    target_modules, info = _collect_linear_target_leaf_names(backbone, lora_targets=str(lora_targets))
    if not target_modules:
        raise RuntimeError(f"peft LoRA: no nn.Linear matched lora_targets={lora_targets!r}")

    cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=float(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        target_modules=target_modules,
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    bb = get_peft_model(backbone, cfg)
    return bb, {"backend": "peft", **info, "target_modules": target_modules}


def _imagenet_norm_module():
    import torch
    import torch.nn as nn

    class ImageNetNormalize(nn.Module):
        def __init__(self):
            super().__init__()
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)

        def forward(self, x):
            return (x - self.mean) / self.std

    return ImageNetNormalize()


class DualImageDataset:
    def __init__(
        self,
        records: Sequence[SampleRecord],
        input_mode: str,
        img_size: int,
        *,
        npz_norm: str = "log1p_minmax",
        npz_global_max_log: float = 10.0,
        input_channels_hint: Optional[int] = None,
        npz_bytes_cache: Optional[Dict[str, bytes]] = None,
    ):
        self.records = list(records)
        self.input_mode = str(input_mode)
        self.img_size = int(img_size)
        self.npz_norm = str(npz_norm or "log1p_minmax").strip().lower()
        self.npz_global_max_log = float(npz_global_max_log)
        self.npz_bytes_cache = dict(npz_bytes_cache or {})

        self.input_channels = 3
        if self.input_mode in ("amotf_npz", "amotf"):
            hint = int(input_channels_hint or 0)
            if hint > 0:
                self.input_channels = int(hint)
                return
            if self.records:
                try:
                    p0 = remap_known_root(self.records[0].amotf_charge_npz)
                    with np.load(p0) as z:
                        a0 = z["amotf"]
                    a0 = np.asarray(a0)
                    if a0.ndim == 3:
                        h0, w0, k0 = int(a0.shape[0]), int(a0.shape[1]), int(a0.shape[2])
                        if (k0 <= 64) and (h0 > 64) and (w0 > 64):
                            self.input_channels = int(k0)
                        elif (h0 <= 64) and (w0 > 64) and (k0 > 64):
                            self.input_channels = int(h0)
                        else:
                            self.input_channels = int(k0)
                except Exception:
                    self.input_channels = 3
            return

        from torchvision import transforms
        from PIL import Image

        self._Image = Image
        self.tfm = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_img(self, p: str):
        with self._Image.open(p) as im:
            return im.convert("RGB").copy()

    def _load_npz_amotf(self, p: str) -> np.ndarray:
        p = remap_known_root(p)
        try:
            payload = self.npz_bytes_cache.get(str(p)) if isinstance(getattr(self, "npz_bytes_cache", None), dict) else None
            if payload is not None:
                with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                    a = z["amotf"]
            else:
                with _open_binary_read_noatime(p) as f, np.load(f, allow_pickle=False) as z:
                    a = z["amotf"]
        except Exception as e:
            raise ValueError(f"Failed to load amotf npz: {p} err={e}") from e
        a = np.asarray(a, dtype=np.float32)
        if a.ndim != 3:
            raise RuntimeError(f"Unexpected amotf npz tensor ndim={int(a.ndim)} path={p}")
        h0, w0, k0 = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
        if (k0 <= 64) and (h0 > 64) and (w0 > 64):
            hwk = a
        elif (h0 <= 64) and (w0 > 64) and (k0 > 64):
            hwk = np.transpose(a, (1, 2, 0))
        else:
            hwk = a
        hwk = np.nan_to_num(hwk, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        mode = str(getattr(self, "npz_norm", "log1p_minmax") or "log1p_minmax").strip().lower()

        if mode in ("log1p_minmax", "log1p_then_minmax", "log1p_per_channel"):
            eps = np.float32(1e-8)
            hwk = np.log1p(np.maximum(hwk, np.float32(0.0)))
            vmin = np.min(hwk, axis=(0, 1), keepdims=True)
            vmax = np.max(hwk, axis=(0, 1), keepdims=True)
            hwk = np.clip((hwk - vmin) / np.maximum(vmax - vmin, eps), 0.0, 1.0)
        elif mode in ("per_sample_minmax", "sample_minmax", "minmax", "legacy"):
            eps = np.float32(1e-6)
            vmin = np.min(hwk, axis=(0, 1), keepdims=True)
            vmax = np.max(hwk, axis=(0, 1), keepdims=True)
            denom = np.maximum(vmax - vmin, eps)
            hwk = (hwk - vmin) / denom
            hwk = np.clip(hwk, 0.0, 1.0)
        elif mode in ("log1p_global", "log", "log1p"):
            hwk = np.maximum(hwk, np.float32(0.0))
            hwk = np.log1p(hwk)
            denom = float(getattr(self, "npz_global_max_log", 10.0) or 10.0)
            if denom <= 0:
                denom = 10.0
            hwk = hwk / np.float32(denom)
            hwk = np.clip(hwk, 0.0, 1.0)
        else:
            hwk = hwk.astype(np.float32)
        return hwk

    def __getitem__(self, idx: int):
        r = self.records[idx]
        if self.input_mode in ("amotf_npz", "amotf"):
            import torch

            cc = self._load_npz_amotf(r.amotf_charge_npz)
            dd = self._load_npz_amotf(r.amotf_discharge_npz)
            xc = torch.from_numpy(np.transpose(cc, (2, 0, 1))).contiguous()
            xd = torch.from_numpy(np.transpose(dd, (2, 0, 1))).contiguous()
            return (xc, xd), int(r.y)

        if self.input_mode == "png":
            cp, dp = r.charge_png, r.discharge_png
        else:
            cp, dp = r.amotf_charge_png, r.amotf_discharge_png
        xc = self.tfm(self._load_img(cp))
        xd = self.tfm(self._load_img(dp))
        return (xc, xd), int(r.y)


def _build_model(
    backbone,
    *,
    fusion: str,
    finetune_backbone: bool,
    use_lora: bool = False,
    chan_proj: str = "mlp",
    chan_hidden: int = 0,
    chan_norm: str = "group",
    chan_dropout: float = 0.0,
    head_mode: str = "linear",
    dropout: float = 0.1,
    img_size: int = 224,
    input_channels: int = 3,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for n, p in backbone.named_parameters():
        p.requires_grad = bool(finetune_backbone)
        if bool(use_lora) and (not bool(finetune_backbone)):
            nnm = str(n)
            if ("lora_" in nnm) or (".lora_A" in nnm) or (".lora_B" in nnm):
                p.requires_grad = True

    norm = _imagenet_norm_module()

    in_ch = int(input_channels)
    if in_ch <= 0:
        in_ch = 3

    chan_proj = str(chan_proj or "mlp").strip().lower()
    chan_norm = str(chan_norm or "group").strip().lower()

    def _pick_gn_groups(c: int) -> int:
        c = int(c)
        if c <= 0:
            return 1
        for g in [32, 16, 8, 4, 2, 1]:
            if g <= c and (c % g == 0):
                return int(g)
        return 1

    def _make_norm(c: int) -> nn.Module:
        if str(chan_norm) in ("", "none", "no", "false", "0"):
            return nn.Identity()
        if str(chan_norm) in ("group", "gn", "groupnorm"):
            return nn.GroupNorm(num_groups=_pick_gn_groups(int(c)), num_channels=int(c))
        return nn.Identity()

    if chan_proj == "conv_sigmoid":
        chan = nn.Sequential(nn.Conv2d(in_ch, 3, kernel_size=1, bias=True), nn.Sigmoid())
    elif in_ch == 3:
        chan = nn.Identity()
    else:
        if chan_proj in ("linear", "conv", "1x1"):
            chan = nn.Conv2d(in_ch, 3, kernel_size=1, bias=True)
        else:
            hidden = int(chan_hidden)
            if hidden <= 0:
                hidden = int(max(16, min(128, 2 * int(in_ch))))

            class ChanMLP(nn.Module):
                def __init__(self, in_ch: int, hidden: int, out_ch: int = 3):
                    super().__init__()
                    self.norm0 = _make_norm(int(in_ch))
                    self.conv1 = nn.Conv2d(int(in_ch), int(hidden), kernel_size=1, bias=True)
                    self.act = nn.GELU()
                    self.drop = nn.Dropout(p=float(chan_dropout)) if float(chan_dropout) > 0 else nn.Identity()
                    self.norm1 = _make_norm(int(hidden))
                    self.conv2 = nn.Conv2d(int(hidden), int(out_ch), kernel_size=1, bias=True)

                def forward(self, x):
                    x = self.norm0(x)
                    x = self.conv1(x)
                    x = self.act(x)
                    x = self.drop(x)
                    x = self.norm1(x)
                    return self.conv2(x)

            chan = ChanMLP(in_ch=int(in_ch), hidden=int(hidden), out_ch=3)

    class Prep(nn.Module):
        def __init__(self, chan, norm, img_size: int):
            super().__init__()
            self.chan = chan
            self.norm = norm
            self.img_size = int(img_size)

        def forward(self, x):
            x = x.float()
            x = self.chan(x)
            if int(x.shape[-2]) != int(self.img_size) or int(x.shape[-1]) != int(self.img_size):
                x = F.interpolate(x, size=(int(self.img_size), int(self.img_size)), mode="bilinear", align_corners=False)
            return self.norm(x)

    prep = Prep(chan, norm, int(img_size))

    class Feat(nn.Module):
        def __init__(self, bb):
            super().__init__()
            self.bb = bb

        def forward(self, x3):
            return _extract_features(self.bb, x3)

    feat = Feat(backbone)

    with torch.no_grad():

        try:
            first_param = next(backbone.parameters())
            bb_dev = first_param.device
        except StopIteration:
            bb_dev = torch.device("cpu")
        dummy = torch.zeros(1, in_ch, img_size, img_size, device=bb_dev)
        prep = prep.to(bb_dev)
        z = feat(prep(dummy))
        fdim = int(z.shape[1])

    in_dim = fdim * 2 if fusion == "concat" else fdim

    if head_mode == "norm_dropout_linear":
        head = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(p=float(dropout)), nn.Linear(in_dim, 3))
    elif head_mode == "linear":
        head = nn.Linear(in_dim, 3)
    else:
        raise ValueError(f"Unsupported classifier head mode: {head_mode}")

    class Cls(nn.Module):
        def __init__(self, feat, head, prep, fusion):
            super().__init__()
            self.feat = feat
            self.head = head
            self.prep = prep
            self.fusion = fusion
            self.finetune_backbone = bool(finetune_backbone)
            self.use_lora = bool(use_lora)

        def train(self, mode: bool = True):
            super().train(mode)
            if not self.finetune_backbone:
                self.feat.bb.eval()
            return self

        def forward(self, x_pair):
            import torch

            xc, xd = x_pair
            xc = self.prep(xc)
            xd = self.prep(xd)
            if self.finetune_backbone or self.use_lora:
                if not self.finetune_backbone:
                    self.feat.bb.eval()
                zc = self.feat(xc)
                zd = self.feat(xd)
            else:
                self.feat.bb.eval()
                with torch.no_grad():
                    zc = self.feat(xc)
                    zd = self.feat(xd)
            if self.fusion == "concat":
                z = torch.cat([zc, zd], dim=1)
            else:
                z = 0.5 * (zc + zd)
            return self.head(z)

    return Cls(feat, head, prep, fusion)


def _eval_probs(model, loader, device: str) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for (xc, xd), y in loader:
            xc = xc.to(device, non_blocking=False)
            xd = xd.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)
            logits = model((xc, xd))
            p = torch.softmax(logits, dim=1).detach().cpu().numpy()
            ys.append(y.detach().cpu().numpy())
            probs.append(p)
    y_true = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=int)
    y_prob = np.concatenate(probs, axis=0) if probs else np.zeros((0, 3), dtype=float)
    return y_true, y_prob


def _eval_probs_limited(model, loader, device: str, *, max_batches: int) -> Tuple[np.ndarray, np.ndarray, int]:
    import torch

    model.eval()
    ys: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    seen_batches = 0
    limit = int(max_batches) if int(max_batches) > 0 else 1
    with torch.no_grad():
        for (xc, xd), y in loader:
            xc = xc.to(device, non_blocking=False)
            xd = xd.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)
            logits = model((xc, xd))
            p = torch.softmax(logits, dim=1).detach().cpu().numpy()
            ys.append(y.detach().cpu().numpy())
            probs.append(p)
            seen_batches += 1
            if int(seen_batches) >= int(limit):
                break
    y_true = np.concatenate(ys, axis=0) if ys else np.zeros((0,), dtype=int)
    y_prob = np.concatenate(probs, axis=0) if probs else np.zeros((0, 3), dtype=float)
    return y_true, y_prob, int(seen_batches)


def _metrics_from_probs(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    sk = _try_import_sklearn()
    if sk is None:
        raise RuntimeError("sklearn is required")
    _, _, accuracy_score, confusion_matrix, f1_score = sk


    try:
        from sklearn.metrics import precision_recall_fscore_support, precision_score, recall_score, roc_auc_score, cohen_kappa_score, average_precision_score
        from sklearn.preprocessing import label_binarize
    except Exception as e:
        raise RuntimeError(f"sklearn metrics import failed: {e}")

    if y_true.size == 0:
        return {
            "acc": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "weighted_f1": 0.0,
            "per_class_precision": [0.0, 0.0, 0.0],
            "per_class_recall": [0.0, 0.0, 0.0],
            "per_class_f1": [0.0, 0.0, 0.0],
            "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            "roc_auc_ovr_macro": 0.0,
            "roc_auc_ovr_weighted": 0.0,
            "auprc_macro": 0.0,
            "auprc_weighted": 0.0,
            "cohen_kappa": 0.0,
        }

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = np.argmax(y_prob, axis=1)


    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

    pc_prec, pc_rec, pc_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    pc_prec = [float(x) for x in pc_prec]
    pc_rec = [float(x) for x in pc_rec]
    pc_f1 = [float(x) for x in pc_f1]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).astype(int).tolist()


    try:
        y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
        roc_auc_macro = float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="macro"))
        roc_auc_weighted = float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="weighted"))
    except Exception:
        roc_auc_macro = 0.0
        roc_auc_weighted = 0.0

    try:
        y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
        auprc_macro = float(average_precision_score(y_true_bin, y_prob, average="macro"))
        auprc_weighted = float(average_precision_score(y_true_bin, y_prob, average="weighted"))
    except Exception:
        auprc_macro = 0.0
        auprc_weighted = 0.0

    try:
        kappa = float(cohen_kappa_score(y_true, y_pred))
    except Exception:
        kappa = 0.0

    return {
        "acc": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall": weighted_rec,
        "weighted_f1": weighted_f1,
        "per_class_precision": pc_prec,
        "per_class_recall": pc_rec,
        "per_class_f1": pc_f1,
        "confusion_matrix": cm,
        "roc_auc_ovr_macro": roc_auc_macro,
        "roc_auc_ovr_weighted": roc_auc_weighted,
        "auprc_macro": auprc_macro,
        "auprc_weighted": auprc_weighted,
        "cohen_kappa": kappa,
    }


def _bad_cases(
    *,
    records: Sequence[SampleRecord],
    indices: Sequence[int],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fold_id: int,
    split: str,
    method: str,
    confidence_gap_threshold: float,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if y_true.size == 0:
        return out
    y_pred = np.argmax(y_prob, axis=1)
    for local_i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if int(yt) == int(yp):
            continue
        ridx = int(indices[local_i])
        r = records[ridx]
        prob = y_prob[local_i]
        order = np.argsort(prob)[::-1]
        top1 = float(prob[order[0]])
        top2 = float(prob[order[1]]) if len(order) > 1 else 0.0
        gap = float(top1 - top2)
        out.append(
            {
                "sample_id": r.sample_id,
                "original_path": r.original_path,
                "dataset_name": r.dataset_name,
                "assigned_class": r.assigned_class,
                "predicted_class": INV_LABEL.get(int(yp), str(int(yp))),
                "fold_id": int(fold_id),
                "split": str(split),
                "method": str(method),
                "predicted_prob_A": float(prob[0]),
                "predicted_prob_B": float(prob[1]),
                "predicted_prob_C": float(prob[2]),
                "confidence_gap": gap,
                "is_high_confidence_error": bool(gap >= float(confidence_gap_threshold)),
                "charge_image_path": _p_or_missing(r.charge_png),
                "discharge_image_path": _p_or_missing(r.discharge_png),
                "amotf_charge_image_path": _p_or_missing(r.amotf_charge_png),
                "amotf_discharge_image_path": _p_or_missing(r.amotf_discharge_png),
            }
        )
    return out


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    _ensure_dir(path.parent)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return
    cols: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _class_counts_from_indices(records: Sequence['SampleRecord'], indices: Sequence[int], num_classes: int = 3) -> Tuple[List[int], List[float], int]:
    ys = np.array([int(records[i].y) for i in indices], dtype=int) if len(indices) else np.zeros((0,), dtype=int)
    cnt = np.bincount(ys, minlength=num_classes).astype(int)
    total = int(cnt.sum())
    ratios = (cnt / max(1, total)).astype(float)
    return cnt.tolist(), ratios.tolist(), total


def _class_counts_from_all(records: Sequence['SampleRecord'], num_classes: int = 3) -> Tuple[List[int], List[float], int]:
    ys = np.array([int(r.y) for r in records], dtype=int) if len(records) else np.zeros((0,), dtype=int)
    cnt = np.bincount(ys, minlength=num_classes).astype(int)
    total = int(cnt.sum())
    ratios = (cnt / max(1, total)).astype(float)
    return cnt.tolist(), ratios.tolist(), total


def _counts_to_label_dict(counts: Sequence[int]) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for i, c in enumerate(counts):
        d[INV_LABEL.get(int(i), str(int(i)))] = int(c)
    return d


def _write_overall_class_distribution_csv(path: Path, counts: Sequence[int], ratios: Sequence[float]) -> None:
    rows: List[Dict[str, Any]] = []
    for i, (c, r) in enumerate(zip(counts, ratios)):
        rows.append({
            "class": INV_LABEL.get(int(i), str(int(i))),
            "count": int(c),
            "ratio": float(r),
        })
    _write_csv(rows, path)


def _write_split_class_distribution_csv(path: Path, split_map: Dict[str, Tuple[Sequence[int], Sequence[float], int]]) -> None:

    rows: List[Dict[str, Any]] = []
    for split, (cnt, rat, total) in split_map.items():
        row: Dict[str, Any] = {
            "split": split,
            "total": int(total),
        }
        for i, (c, r) in enumerate(zip(cnt, rat)):
            lab = INV_LABEL.get(int(i), str(int(i)))
            row[f"count_{lab}"] = int(c)
            row[f"ratio_{lab}"] = float(r)
        rows.append(row)
    _write_csv(rows, path)


def train_dino_soh_classifier(
    *,
    labels_csv: str,
    runs_root: str,
    run_name: str,
    input_mode: str,
    max_points: int,
    kfold: int,
    split_indices_json: str = "",
    exclude_samples_txt: str = "",
    seed: int,
    img_size: int,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    fusion: str,
    val_ratio: float,
    metric_for_best: str,
    confidence_gap_threshold: float,
    finetune_backbone: bool,
    lr_scheduler: str = "none",
    lr_warmup_ratio: float = 0.0,
    lr_min: float = 0.0,
    lr_plateau_factor: float = 0.5,
    lr_plateau_patience: int = 2,
    backbone_lr_mult: float = 1.0,
    chan_proj: str = "mlp",
    chan_hidden: int = 0,
    chan_norm: str = "group",
    chan_dropout: float = 0.0,
    head_mode: str = "linear",
    npz_norm: str = "log1p_minmax",
    npz_global_max_log: float = 10.0,
    use_lora: bool = False,
    lora_backend: str = "auto",
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    lora_targets: str = "pwconv,fc,qkv,proj",
    allow_fallback_backbone: bool,
    hf_model_id: str,
    hf_local_only: bool,
    grad_clip_norm: float = 0.0,
    group_by_sample_id: bool = False,
    allow_cell_overlap: bool = False,
    use_class_weights: bool = False,
    quick_judge: bool = False,
    quick_judge_train_batches: int = 1,
    quick_judge_eval_batches: int = 1,
    npz_cache_mode: str = "auto",
    npz_cache_scope: str = "all",
    save_last_mode: str = "every_epoch",
    best_checkpoint_mode: str = "immediate",
    artifact_mode: str = "full",
    stability_mode: bool = False,
    path_check: str = "fast",
    input_check: str = "fast",
    log_interval_batches: int = 0,
    **_: Any,
) -> int:
    StratifiedKFold, StratifiedShuffleSplit, _, _, _ = _ensure_sklearn()

    runtime_manifest = _runtime_manifest(seed=int(seed))

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset

    split_indices_json = remap_known_root(str(split_indices_json or "").strip())
    exclude_samples_txt = str(exclude_samples_txt or "").strip()
    if (not exclude_samples_txt) and (not split_indices_json):
        exclude_samples_txt = _default_exclude_samples_txt()

    if not run_name:
        run_name = _now_run_name()
    run_dir = Path(runs_root) / run_name / input_mode
    _ensure_dir(run_dir)
    _setup_logging(run_dir / "train.log")
    _install_exception_logging()
    LOGGER.info("step=init_run run_dir=%s", str(run_dir))
    LOGGER.info("labels_csv=%s", str(labels_csv))
    LOGGER.info("input_mode=%s", str(input_mode))
    LOGGER.info("split_indices_json=%s", str(split_indices_json))
    LOGGER.info("exclude_samples_txt=%s", remap_known_root(str(exclude_samples_txt)))

    LOGGER.info("step=load_records")
    records_all, dropped0 = _load_records(labels_csv, max_points=int(max_points), path_check=str(path_check))

    LOGGER.info("step=filter_by_input_mode")
    if split_indices_json and input_mode in ("amotf_npz", "amotf"):
        records = list(records_all)
        dropped1 = {}
        LOGGER.info(
            "filter_by_input_mode_fastpath enabled=1 reason=external_split_npz records=%d",
            int(len(records)),
        )
    else:
        if input_mode in ("amotf_npz", "amotf") and str(input_check).strip().lower() in ("fast", "off"):
            records = list(records_all)
            dropped1 = {}
            LOGGER.info(
                "filter_by_input_mode_fastpath enabled=1 reason=input_check=%s records=%d",
                str(input_check),
                int(len(records)),
            )
        else:
            records, dropped1 = _filter_by_input_mode(records_all, input_mode=input_mode)

    records_before_exclude = list(records)
    excluded_keys: set = set()

    dropped = dict(dropped0)
    for k, v in dropped1.items():
        dropped[k] = dropped.get(k, 0) + v

    ex_sid_base, ex_paths = _load_exclude_sets(exclude_samples_txt, labels_csv=labels_csv)
    if ex_sid_base or ex_paths:
        before = int(len(records))
        kept: List[SampleRecord] = []
        n_ex = 0
        for rr in records:
            sidb = _base_sample_id(str(rr.sample_id))
            op = remap_known_root(str(rr.original_path))
            if (sidb in ex_sid_base) or (op in ex_paths):
                n_ex += 1
                k = op if op else sidb
                if k:
                    excluded_keys.add(str(k))
            else:
                kept.append(rr)
        records = kept
        if n_ex > 0:
            dropped["excluded_by_list"] = dropped.get("excluded_by_list", 0) + int(n_ex)
        LOGGER.info("exclude_samples_txt=%s excluded=%d before=%d after=%d", remap_known_root(exclude_samples_txt), int(n_ex), int(before), int(len(records)))

    if len(records) < 20:
        LOGGER.error("Too few usable samples after filtering: %d", len(records))
        LOGGER.error("Dropped summary: %s", dropped)
        return 2

    has_cell_ids = any(rr.matched_cell_id for rr in records)
    if has_cell_ids and not all(rr.matched_cell_id for rr in records):
        LOGGER.error("Some records have no matched_cell_id; cell-disjoint validation is impossible")
        return 2
    if has_cell_ids and not split_indices_json and not allow_cell_overlap:
        LOGGER.error(
            "The default cycle-level k-fold split shares cells across subsets. "
            "Generate cell-disjoint indices with Model_Output/Model_Codes/create_cell_disjoint_splits.py "
            "and pass each fold via --split_indices_json. "
            "Use --allow_cell_overlap only to reproduce an explicitly historical cycle-level run."
        )
        return 2

    LOGGER.info("input_mode=%s samples=%d", input_mode, len(records))
    LOGGER.info("dropped=%s", dropped)

    joint_keys = _make_joint_keys(records)

    kfold_eff = int(1 if split_indices_json else kfold)
    if split_indices_json:
        LOGGER.info("split_mode=external_split split_indices_json=%s", str(split_indices_json))
    else:
        LOGGER.info("split_mode=kfold kfold=%d", int(kfold_eff))

    use_groups = bool(group_by_sample_id)
    base_to_indices: Dict[str, List[int]] = {}
    base_list: List[str] = []
    base_joint_keys = None
    if use_groups:
        for idx, rr in enumerate(records):
            sid = str(rr.sample_id)
            base = re.sub(r"_p\d+$", "", sid)
            if base not in base_to_indices:
                base_to_indices[base] = []
                base_list.append(base)
            base_to_indices[base].append(int(idx))
        base_joint_keys = np.array([joint_keys[base_to_indices[b][0]] for b in base_list], dtype=object)
        uniq, cnt = np.unique(base_joint_keys, return_counts=True)
        min_cnt = int(cnt.min()) if cnt.size else 0
        if int(kfold_eff) > 1 and min_cnt < int(kfold_eff):
            LOGGER.error("Some dataset×class strata have too few samples for kfold. min_count=%d kfold=%d", min_cnt, int(kfold_eff))
            top = sorted([(str(u), int(c)) for u, c in zip(uniq, cnt)], key=lambda x: x[1])[:20]
            LOGGER.error("strata_count_head=%s", top)
            return 2
    else:
        uniq, cnt = np.unique(joint_keys, return_counts=True)
        min_cnt = int(cnt.min()) if cnt.size else 0
        if int(kfold_eff) > 1 and min_cnt < int(kfold_eff):
            LOGGER.error("Some dataset×class strata have too few samples for kfold. min_count=%d kfold=%d", min_cnt, int(kfold_eff))
            top = sorted([(str(u), int(c)) for u, c in zip(uniq, cnt)], key=lambda x: x[1])[:20]
            LOGGER.error("strata_count_head=%s", top)
            return 2

    use_lora = bool(use_lora)
    lora_backend = str(lora_backend or "auto").strip().lower()
    finetune_backbone = bool(finetune_backbone)
    finetune_backbone_effective = bool(finetune_backbone) and (not bool(use_lora))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bb_shared = None
    bb_name = ""
    if (not finetune_backbone_effective) and (not use_lora):
        bb_shared, bb_name = _build_backbone(
            hf_model_id=hf_model_id,
            hf_local_only=hf_local_only,
            allow_fallback_backbone=allow_fallback_backbone,
        )
        bb_shared.eval()

    LOGGER.info("device=%s backbone=%s", device, bb_name if bb_name else "(per-fold)")

    npz_preflight: Optional[Dict[str, Any]] = None
    if input_mode in ("amotf_npz", "amotf") and str(input_check).strip().lower() not in ("off", "0", "false", "none", "skip"):
        try:
            npz_preflight_max_records = 8 if split_indices_json else 64
            npz_preflight = _validate_npz_tensor_consistency(
                records,
                key="amotf",
                charge_attr="amotf_charge_npz",
                discharge_attr="amotf_discharge_npz",
                max_records=int(npz_preflight_max_records),
            )
            LOGGER.info(
                "npz_preflight_ok input_mode=%s samples_checked=%d samples_total=%d sample_stride=%d max_records=%d input_channels=%d example_shape=%s",
                str(input_mode),
                int(npz_preflight.get("samples_checked", 0)),
                int(npz_preflight.get("samples_total", 0)),
                int(npz_preflight.get("sample_stride", 0)),
                int(npz_preflight_max_records),
                int(npz_preflight.get("input_channels", 3)),
                npz_preflight.get("example_shape"),
            )
        except Exception as e:
            LOGGER.error("npz_preflight_failed input_mode=%s err=%s", str(input_mode), e)
            return 2

    npz_cache_mode_eff = str(npz_cache_mode or "auto").strip().lower()
    npz_cache_scope_eff = str(npz_cache_scope or "all").strip().lower()
    save_last_mode_eff = str(save_last_mode or "every_epoch").strip().lower()
    best_checkpoint_mode_eff = str(best_checkpoint_mode or "immediate").strip().lower()
    artifact_mode_eff = str(artifact_mode or "full").strip().lower()



    if bool(stability_mode) and str(npz_cache_mode_eff) == "auto":
        npz_cache_mode_eff = "none"
    if bool(stability_mode):
        if npz_cache_scope_eff == "all":
            npz_cache_scope_eff = "phase_staged"
        if save_last_mode_eff == "every_epoch":
            save_last_mode_eff = "final_only"
        if best_checkpoint_mode_eff == "immediate":
            best_checkpoint_mode_eff = "final_only"
        if artifact_mode_eff == "full":
            artifact_mode_eff = "minimal"
    if npz_cache_mode_eff not in ("auto", "none", "bytes"):
        LOGGER.error("invalid npz_cache_mode=%s", str(npz_cache_mode))
        return 2
    if npz_cache_scope_eff not in ("all", "fold_used", "phase_staged"):
        LOGGER.error("invalid npz_cache_scope=%s", str(npz_cache_scope))
        return 2
    if save_last_mode_eff not in ("every_epoch", "final_only", "off"):
        LOGGER.error("invalid save_last_mode=%s", str(save_last_mode))
        return 2
    if best_checkpoint_mode_eff not in ("immediate", "final_only"):
        LOGGER.error("invalid best_checkpoint_mode=%s", str(best_checkpoint_mode))
        return 2
    if artifact_mode_eff not in ("full", "minimal"):
        LOGGER.error("invalid artifact_mode=%s", str(artifact_mode))
        return 2
    npz_bytes_cache: Optional[Dict[str, bytes]] = None
    if input_mode in ("amotf_npz", "amotf"):
        cache_enabled = bool(npz_cache_mode_eff == "bytes" or npz_cache_mode_eff == "auto")
        LOGGER.info(
            "npz_cache_mode=%s scope=%s enabled=%s stability_mode=%s save_last_mode=%s best_checkpoint_mode=%s artifact_mode=%s",
            str(npz_cache_mode_eff),
            str(npz_cache_scope_eff),
            bool(cache_enabled),
            bool(stability_mode),
            str(save_last_mode_eff),
            str(best_checkpoint_mode_eff),
            str(artifact_mode_eff),
        )
        if cache_enabled and npz_cache_scope_eff == "all":
            try:
                npz_bytes_cache = _build_npz_bytes_cache(
                    records,
                    charge_attr="amotf_charge_npz",
                    discharge_attr="amotf_discharge_npz",
                )
            except Exception as e:
                LOGGER.error("npz_bytes_cache_failed input_mode=%s err=%s", str(input_mode), e)
                return 2

    runtime_manifest["field_mode"] = str(AMOTF_FIELD_MODE)
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "labels_csv": labels_csv,
                "input_mode": input_mode,
                "field_mode": str(AMOTF_FIELD_MODE),
                "max_points": int(max_points),
                "kfold": int(1 if split_indices_json else kfold),
                "split_indices_json": str(split_indices_json),
                "exclude_samples_txt": remap_known_root(str(exclude_samples_txt)),
                "seed": int(seed),
                "img_size": int(img_size),
                "batch_size": int(batch_size),
                "num_workers": int(num_workers),
                "epochs": int(epochs),
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "grad_clip_norm": float(grad_clip_norm),
                "lr_scheduler": str(lr_scheduler),
                "lr_warmup_ratio": float(lr_warmup_ratio),
                "lr_min": float(lr_min),
                "lr_plateau_factor": float(lr_plateau_factor),
                "lr_plateau_patience": int(lr_plateau_patience),
                "backbone_lr_mult": float(backbone_lr_mult),
                "fusion": fusion,
                "val_ratio": float(val_ratio),
                "metric_for_best": metric_for_best,
                "confidence_gap_threshold": float(confidence_gap_threshold),
                "finetune_backbone": bool(finetune_backbone_effective),
                "use_class_weights": bool(use_class_weights),
                "hf_model_id": str(hf_model_id),
                "hf_local_only": bool(hf_local_only),
                "chan_proj": str(chan_proj),
                "chan_hidden": int(chan_hidden),
                "chan_norm": str(chan_norm),
                "chan_dropout": float(chan_dropout),
                "head_mode": str(head_mode),
                "npz_norm": str(npz_norm),
                "npz_global_max_log": float(npz_global_max_log),
                "npz_cache_mode": str(npz_cache_mode_eff),
                "npz_cache_scope": str(npz_cache_scope_eff),
                "npz_bytes_cache_files": int(len(npz_bytes_cache or {})),
                "save_last_mode": str(save_last_mode_eff),
                "best_checkpoint_mode": str(best_checkpoint_mode_eff),
                "artifact_mode": str(artifact_mode_eff),
                "stability_mode": bool(stability_mode),
                "use_lora": bool(use_lora),
                "lora_backend": str(lora_backend),
                "lora_r": int(lora_r),
                "lora_alpha": float(lora_alpha),
                "lora_dropout": float(lora_dropout),
                "lora_targets": str(lora_targets),
                "backbone": bb_name if bb_name else "per-fold",
                "dropped": dropped,
                "runtime_manifest": runtime_manifest,
                "log_interval_batches": int(log_interval_batches),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(run_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(runtime_manifest, f, ensure_ascii=False, indent=2)

    ds = DualImageDataset(
        records,
        input_mode=input_mode,
        img_size=int(img_size),
        npz_norm=str(npz_norm),
        npz_global_max_log=float(npz_global_max_log),
        input_channels_hint=int(npz_preflight.get("input_channels", 0)) if npz_preflight is not None else 0,
        npz_bytes_cache=npz_bytes_cache,
    )
    ds_in_ch = int(npz_preflight.get("input_channels", 3)) if npz_preflight is not None else int(getattr(ds, "input_channels", 3))
    ds.input_channels = int(ds_in_ch)


    counts_all, ratios_all, total_all = _class_counts_from_all(records)
    ratios_map_all = {INV_LABEL.get(i, str(i)): float(ratios_all[i]) for i in range(len(ratios_all))}
    if str(artifact_mode_eff) == "full":
        _write_overall_class_distribution_csv(run_dir / "class_distribution_overall.csv", counts_all, ratios_all)
    LOGGER.info(
        "overall_class_distribution total=%d counts=%s ratios=%s",
        total_all,
        _counts_to_label_dict(counts_all),
        ratios_map_all,
    )

    fold_rows: List[Dict[str, Any]] = []
    all_bad_cases: List[Dict[str, Any]] = []

    ext_tr_idx: Optional[np.ndarray] = None
    ext_va_idx: Optional[np.ndarray] = None
    ext_te_idx: Optional[np.ndarray] = None
    ext_fold_id: int = 0

    if split_indices_json:
        if not os.path.exists(split_indices_json):
            LOGGER.error("split_indices_json not found: %s", split_indices_json)
            return 2
        split_manifest = Path(split_indices_json).parent.parent / "manifest.json"
        if split_manifest.is_file():
            with open(split_manifest, "r", encoding="utf-8") as f:
                expected_sha256 = str(json.load(f).get("labels_sha256", ""))
            if expected_sha256:
                with open(labels_csv, "rb") as f:
                    actual_sha256 = hashlib.sha256(f.read()).hexdigest()
                if actual_sha256 != expected_sha256:
                    LOGGER.error(
                        "Cell-disjoint split labels SHA-256 mismatch: expected=%s actual=%s",
                        expected_sha256,
                        actual_sha256,
                    )
                    return 2
        with open(split_indices_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        try:
            ext_tr_idx = np.array(d.get("train_idx") or [], dtype=int)
            ext_va_idx = np.array(d.get("val_idx") or [], dtype=int)
            ext_te_idx = np.array(d.get("test_idx") or [], dtype=int)
        except Exception as e:
            LOGGER.error("Invalid split_indices_json format: %s err=%s", split_indices_json, e)
            return 2

        all_idx = ext_tr_idx.tolist() + ext_va_idx.tolist() + ext_te_idx.tolist()
        max_idx = int(max(all_idx)) if all_idx else -1
        if max_idx >= int(len(records_before_exclude)):
            LOGGER.error(
                "split_indices_json indices out of range. max_idx=%d n_records(before_exclude)=%d path=%s",
                int(max_idx),
                int(len(records_before_exclude)),
                split_indices_json,
            )
            return 2

        def _stable_key(rr: SampleRecord) -> str:
            op0 = remap_known_root(str(rr.original_path))
            if op0:
                return str(op0)
            return str(_base_sample_id(str(rr.sample_id)))

        key_to_new: Dict[str, int] = {}
        dup_keys: List[str] = []
        for i, rr in enumerate(records):
            kk = _stable_key(rr)
            if not kk:
                continue
            if kk in key_to_new:
                if len(dup_keys) < 20:
                    dup_keys.append(kk)
                continue
            key_to_new[kk] = int(i)
        if dup_keys:
            LOGGER.error("Duplicate stable keys in kept records (showing up to 20): %s", dup_keys)
            return 2

        def _remap_split(old_idx: np.ndarray, split_name: str) -> np.ndarray:
            old_list = [int(x) for x in old_idx.tolist()]
            keys = [_stable_key(records_before_exclude[int(i)]) for i in old_list]
            new_idx_list: List[int] = []
            n_drop_ex = 0
            missing: List[str] = []
            for kk in keys:
                if not kk:
                    continue
                j = key_to_new.get(str(kk))
                if j is not None:
                    new_idx_list.append(int(j))
                else:
                    if str(kk) in excluded_keys:
                        n_drop_ex += 1
                    else:
                        if len(missing) < 20:
                            missing.append(str(kk))
            LOGGER.info(
                "external_split_remap split=%s old_n=%d dropped_excluded=%d new_n=%d",
                str(split_name),
                int(len(old_list)),
                int(n_drop_ex),
                int(len(new_idx_list)),
            )
            if missing:
                LOGGER.error(
                    "external_split_remap missing keys (not excluded) split=%s n_missing=%d examples=%s",
                    str(split_name),
                    int(len(missing)),
                    missing,
                )
                raise RuntimeError("external_split_remap missing keys")
            return np.array(new_idx_list, dtype=int)

        try:
            ext_tr_idx = _remap_split(ext_tr_idx, "train")
            ext_va_idx = _remap_split(ext_va_idx, "val")
            ext_te_idx = _remap_split(ext_te_idx, "test")
        except Exception:
            return 2

        LOGGER.info(
            "external_split_remap_done n_records_before_exclude=%d n_records_after_exclude=%d",
            int(len(records_before_exclude)),
            int(len(records)),
        )

        m = re.search(r"[\\/]fold_(\d+)[\\/]split_indices\.json$", str(split_indices_json))
        ext_fold_id = int(m.group(1)) if m else 0

        split_iter = [(np.array([], dtype=int), np.array([], dtype=int))]
    else:
        kf = StratifiedKFold(n_splits=int(kfold_eff), shuffle=True, random_state=int(seed))
        if use_groups:
            assert base_joint_keys is not None
            split_iter = kf.split(np.zeros(len(base_list)), base_joint_keys)
        else:
            split_iter = kf.split(np.zeros(len(records)), joint_keys)

    for fold_id, (trainval_a, test_a) in enumerate(split_iter):
        if split_indices_json:
            assert ext_tr_idx is not None and ext_va_idx is not None and ext_te_idx is not None
            fold_id = int(ext_fold_id)
            tr_idx = np.array(ext_tr_idx, dtype=int)
            va_idx = np.array(ext_va_idx, dtype=int)
            test_idx = np.array(ext_te_idx, dtype=int)
        elif use_groups:
            trainval_bi = np.array(trainval_a, dtype=int)
            test_bi = np.array(test_a, dtype=int)

            sss = StratifiedShuffleSplit(n_splits=1, test_size=float(val_ratio), random_state=int(seed) + 1000 + int(fold_id))
            tr_bsub, va_bsub = next(sss.split(np.zeros(len(trainval_bi)), base_joint_keys[trainval_bi]))

            tr_idx = np.array([j for bi in trainval_bi[tr_bsub] for j in base_to_indices[base_list[int(bi)]]], dtype=int)
            va_idx = np.array([j for bi in trainval_bi[va_bsub] for j in base_to_indices[base_list[int(bi)]]], dtype=int)
            test_idx = np.array([j for bi in test_bi for j in base_to_indices[base_list[int(bi)]]], dtype=int)
        else:
            trainval_idx = np.array(trainval_a, dtype=int)
            test_idx = np.array(test_a, dtype=int)

            sss = StratifiedShuffleSplit(n_splits=1, test_size=float(val_ratio), random_state=int(seed) + 1000 + int(fold_id))
            tr_sub, va_sub = next(sss.split(np.zeros(len(trainval_idx)), joint_keys[trainval_idx]))
            tr_idx = trainval_idx[tr_sub]
            va_idx = trainval_idx[va_sub]

        split_indices = [tr_idx.tolist(), va_idx.tolist(), test_idx.tolist()]
        combined_indices = [index for subset in split_indices for index in subset]
        if len(combined_indices) != len(records) or set(combined_indices) != set(range(len(records))):
            LOGGER.error("fold=%d split indices do not cover every retained record exactly once", int(fold_id))
            return 2
        if has_cell_ids:
            cell_sets = [{records[index].matched_cell_id for index in subset} for subset in split_indices]
            overlaps = [len(cell_sets[i] & cell_sets[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
            LOGGER.info("fold=%d cell_counts=%s cell_overlap_train_val_test=%s", int(fold_id), [len(s) for s in cell_sets], overlaps)
            if any(overlaps) and not allow_cell_overlap:
                LOGGER.error("fold=%d cell IDs overlap across train, validation, or test", int(fold_id))
                return 2

        fold_dir = run_dir / f"fold_{fold_id}"
        _ensure_dir(fold_dir)
        with open(fold_dir / "split_indices.json", "w", encoding="utf-8") as f:
            json.dump(
                {"train_idx": tr_idx.tolist(), "val_idx": va_idx.tolist(), "test_idx": test_idx.tolist()},
                f,
                ensure_ascii=False,
                indent=2,
            )


        cnt_tr, rat_tr, tot_tr = _class_counts_from_indices(records, tr_idx.tolist())
        cnt_va, rat_va, tot_va = _class_counts_from_indices(records, va_idx.tolist())
        cnt_te, rat_te, tot_te = _class_counts_from_indices(records, test_idx.tolist())
        if str(artifact_mode_eff) == "full":
            _write_split_class_distribution_csv(
                fold_dir / "class_distribution_splits.csv",
                {
                    "train": (cnt_tr, rat_tr, tot_tr),
                    "val": (cnt_va, rat_va, tot_va),
                    "test": (cnt_te, rat_te, tot_te),
                },
            )
        LOGGER.info(
            "fold=%d split_distributions train=%s val=%s test=%s",
            fold_id,
            {"total": tot_tr, "counts": _counts_to_label_dict(cnt_tr), "ratios": {INV_LABEL.get(i, str(i)): float(rat_tr[i]) for i in range(len(rat_tr))}},
            {"total": tot_va, "counts": _counts_to_label_dict(cnt_va), "ratios": {INV_LABEL.get(i, str(i)): float(rat_va[i]) for i in range(len(rat_va))}},
            {"total": tot_te, "counts": _counts_to_label_dict(cnt_te), "ratios": {INV_LABEL.get(i, str(i)): float(rat_te[i]) for i in range(len(rat_te))}},
        )

        fold_npz_cache: Optional[Dict[str, bytes]] = None
        val_cache_prepared = False
        test_cache_prepared = False
        if input_mode in ("amotf_npz", "amotf") and bool(cache_enabled):
            if str(npz_cache_scope_eff) == "fold_used":
                used_idx = sorted(set(tr_idx.tolist()) | set(va_idx.tolist()) | set(test_idx.tolist()))
                fold_npz_cache = _build_npz_bytes_cache_for_indices(
                    records,
                    used_idx,
                    charge_attr="amotf_charge_npz",
                    discharge_attr="amotf_discharge_npz",
                )
                ds.npz_bytes_cache = dict(fold_npz_cache)
                val_cache_prepared = True
                test_cache_prepared = True
                LOGGER.info("fold=%d stage=npz_fold_cache_ready files=%d", int(fold_id), int(len(fold_npz_cache)))
            elif str(npz_cache_scope_eff) == "phase_staged":
                fold_npz_cache = _build_npz_bytes_cache_for_indices(
                    records,
                    tr_idx.tolist(),
                    charge_attr="amotf_charge_npz",
                    discharge_attr="amotf_discharge_npz",
                )
                ds.npz_bytes_cache = dict(fold_npz_cache)
                LOGGER.info("fold=%d stage=npz_phase_cache_train_ready files=%d", int(fold_id), int(len(fold_npz_cache)))
            else:
                fold_npz_cache = dict(getattr(ds, "npz_bytes_cache", {}) or {})
                ds.npz_bytes_cache = dict(fold_npz_cache)
                val_cache_prepared = True
                test_cache_prepared = True

        fold_seed = int(seed) + int(fold_id) * 10000
        train_loader = DataLoader(Subset(ds, tr_idx.tolist()), batch_size=int(batch_size), shuffle=True, **_make_loader_kwargs(torch, seed=fold_seed + 1, num_workers=int(num_workers)))
        val_loader = DataLoader(Subset(ds, va_idx.tolist()), batch_size=int(batch_size), shuffle=False, **_make_loader_kwargs(torch, seed=fold_seed + 2, num_workers=int(num_workers)))
        test_loader = DataLoader(Subset(ds, test_idx.tolist()), batch_size=int(batch_size), shuffle=False, **_make_loader_kwargs(torch, seed=fold_seed + 3, num_workers=int(num_workers)))
        LOGGER.info("fold=%d stage=dataloaders_ready train_batches=%d val_batches=%d test_batches=%d", int(fold_id), int(len(train_loader)), int(len(val_loader)), int(len(test_loader)))

        if finetune_backbone_effective or use_lora:
            LOGGER.info("fold=%d stage=build_backbone_start finetune_backbone=%s use_lora=%s hf_model_id=%s hf_local_only=%s", int(fold_id), bool(finetune_backbone_effective), bool(use_lora), str(hf_model_id), bool(hf_local_only))
            bb, bb_name_local = _build_backbone(
                hf_model_id=hf_model_id,
                hf_local_only=hf_local_only,
                allow_fallback_backbone=allow_fallback_backbone,
            )
            bb.eval()
            LOGGER.info("fold=%d stage=build_backbone_done backbone=%s", int(fold_id), str(bb_name_local))
            if use_lora:
                backend = str(lora_backend)
                if backend == "auto":
                    try:
                        bb, info = _inject_lora_peft(
                            bb,
                            lora_r=int(lora_r),
                            lora_alpha=float(lora_alpha),
                            lora_dropout=float(lora_dropout),
                            lora_targets=str(lora_targets),
                        )
                        bb.eval()
                    except Exception:
                        info = _inject_lora_linear_modules(
                            bb,
                            lora_r=int(lora_r),
                            lora_alpha=float(lora_alpha),
                            lora_dropout=float(lora_dropout),
                            lora_targets=str(lora_targets),
                        )
                elif backend == "peft":
                    bb, info = _inject_lora_peft(
                        bb,
                        lora_r=int(lora_r),
                        lora_alpha=float(lora_alpha),
                        lora_dropout=float(lora_dropout),
                        lora_targets=str(lora_targets),
                    )
                    bb.eval()
                else:
                    info = _inject_lora_linear_modules(
                        bb,
                        lora_r=int(lora_r),
                        lora_alpha=float(lora_alpha),
                        lora_dropout=float(lora_dropout),
                        lora_targets=str(lora_targets),
                    )
                try:
                    nlin = int(info.get("num_replaced", info.get("num_matched", 0)))
                    LOGGER.info("lora_injected fold=%d backend=%s num_linear=%d", int(fold_id), str(info.get("backend", lora_backend)), int(nlin))
                except Exception:
                    pass
        else:
            bb = bb_shared
            bb_name_local = bb_name
            LOGGER.info("fold=%d stage=use_shared_backbone backbone=%s", int(fold_id), str(bb_name_local))

        LOGGER.info("fold=%d stage=build_model_start input_channels=%d img_size=%d fusion=%s", int(fold_id), int(ds_in_ch), int(img_size), str(fusion))
        model = _build_model(
            bb,
            fusion=fusion,
            finetune_backbone=bool(finetune_backbone_effective),
            use_lora=bool(use_lora),
            chan_proj=str(chan_proj),
            chan_hidden=int(chan_hidden),
            chan_norm=str(chan_norm),
            chan_dropout=float(chan_dropout),
            head_mode=str(head_mode),
            img_size=int(img_size),
            input_channels=ds_in_ch,
        )
        LOGGER.info("fold=%d stage=build_model_done", int(fold_id))
        model.to(device)
        LOGGER.info("fold=%d stage=model_to_device_done device=%s", int(fold_id), str(device))

        base_lr = float(lr)
        bb_mult = float(backbone_lr_mult)
        if bb_mult <= 0:
            bb_mult = 1.0

        if bool(finetune_backbone_effective) and float(bb_mult) != 1.0:
            bb_params = []
            other_params = []
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if str(n).startswith("feat.bb."):
                    bb_params.append(p)
                else:
                    other_params.append(p)
            param_groups = []
            if other_params:
                param_groups.append({"params": other_params, "lr": float(base_lr)})
            if bb_params:
                param_groups.append({"params": bb_params, "lr": float(base_lr) * float(bb_mult)})
            opt = optim.AdamW(param_groups, lr=float(base_lr), weight_decay=float(weight_decay))
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            opt = optim.AdamW(params, lr=float(base_lr), weight_decay=float(weight_decay))
        LOGGER.info("fold=%d stage=optimizer_ready param_groups=%d", int(fold_id), int(len(opt.param_groups)))

        sched_name = str(lr_scheduler or "none").strip().lower()
        sched = None
        sched_step_per_batch = False
        steps_per_epoch = max(1, int(len(train_loader)))
        total_steps = int(epochs) * int(steps_per_epoch)
        warmup_ratio = float(lr_warmup_ratio)
        if warmup_ratio < 0:
            warmup_ratio = 0.0
        if warmup_ratio > 0.9:
            warmup_ratio = 0.9
        eta_min = float(lr_min)
        if eta_min < 0:
            eta_min = 0.0

        if sched_name in ("", "none", "off", "false", "0"):
            sched = None
        elif sched_name in ("cosine", "cos"):
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(max(1, int(epochs))), eta_min=float(eta_min))
            sched_step_per_batch = False
        elif sched_name in ("cosine_warmup", "warmup_cosine", "cosinewarmup"):
            warmup_steps = int(round(float(total_steps) * float(warmup_ratio)))
            if warmup_steps < 0:
                warmup_steps = 0
            if warmup_steps >= int(total_steps):
                warmup_steps = int(max(0, int(total_steps) - 1))
            denom = float(max(1, int(total_steps) - int(warmup_steps)))
            base = float(base_lr)
            min_lr_local = float(eta_min)

            def _lr_mult(step: int) -> float:
                s = int(step) + 1
                if int(warmup_steps) > 0 and s <= int(warmup_steps):
                    return float(s) / float(max(1, int(warmup_steps)))
                if int(total_steps) <= 1:
                    return 1.0
                prog = float(s - int(warmup_steps)) / float(denom)
                prog = float(min(1.0, max(0.0, prog)))
                target = float(min_lr_local) + 0.5 * (float(base) - float(min_lr_local)) * (1.0 + math.cos(math.pi * float(prog)))
                if float(base) <= 0:
                    return 1.0
                return float(target) / float(base)

            sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
            sched_step_per_batch = True
        elif sched_name in ("onecycle", "one_cycle", "1cycle"):
            max_lrs = [float(pg.get("lr", base_lr)) for pg in opt.param_groups]
            sched = optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=max_lrs,
                total_steps=int(max(1, int(total_steps))),
                pct_start=float(max(0.0, min(0.9, warmup_ratio if warmup_ratio > 0 else 0.1))),
                anneal_strategy="cos",
                div_factor=25.0,
                final_div_factor=1.0e4,
            )
            sched_step_per_batch = True
        elif sched_name in ("plateau", "reduce", "reducelronplateau"):
            sched = optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="max",
                factor=float(lr_plateau_factor),
                patience=int(lr_plateau_patience),
                min_lr=float(eta_min),
            )
            sched_step_per_batch = False
        else:
            raise ValueError(f"Unknown lr_scheduler={lr_scheduler!r}. Choose from none/cosine/cosine_warmup/onecycle/plateau")
        LOGGER.info("fold=%d stage=scheduler_ready scheduler=%s step_per_batch=%s", int(fold_id), str(sched_name), bool(sched_step_per_batch))

        crit = None
        if bool(use_class_weights):
            cnt_for_w, _, _ = _class_counts_from_indices(records, tr_idx.tolist())
            w = np.asarray(cnt_for_w, dtype=np.float32)
            w = 1.0 / np.maximum(w, 1.0)
            w = w / np.maximum(w.sum(), 1e-12)
            crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
        else:
            crit = nn.CrossEntropyLoss()
        LOGGER.info("fold=%d stage=criterion_ready use_class_weights=%s", int(fold_id), bool(use_class_weights))

        checkpoint_config = {
            "labels_sha256": hashlib.sha256(Path(labels_csv).read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256(Path(split_indices_json).read_bytes()).hexdigest() if split_indices_json else "",
            "exclude_samples_sha256": hashlib.sha256(Path(exclude_samples_txt).read_bytes()).hexdigest() if exclude_samples_txt and Path(exclude_samples_txt).is_file() else "",
            "input_mode": input_mode,
            "max_points": int(max_points),
            "seed": int(seed),
            "img_size": int(img_size),
            "batch_size": int(batch_size),
            "num_workers": int(num_workers),
            "epochs": int(epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "grad_clip_norm": float(grad_clip_norm),
            "lr_scheduler": sched_name,
            "lr_warmup_ratio": float(lr_warmup_ratio),
            "lr_min": float(lr_min),
            "backbone_lr_mult": float(backbone_lr_mult),
            "fusion": fusion,
            "metric_for_best": metric_for_best,
            "val_ratio": float(val_ratio),
            "finetune_backbone": bool(finetune_backbone_effective),
            "use_class_weights": bool(use_class_weights),
            "use_lora": bool(use_lora),
            "lora_backend": str(lora_backend),
            "lora_r": int(lora_r),
            "lora_alpha": float(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "lora_targets": str(lora_targets),
            "chan_proj": str(chan_proj),
            "chan_hidden": int(chan_hidden),
            "chan_norm": str(chan_norm),
            "chan_dropout": float(chan_dropout),
            "npz_norm": str(npz_norm),
            "npz_global_max_log": float(npz_global_max_log),
            "hf_model_id": str(hf_model_id),
            "hf_local_only": bool(hf_local_only),
        }
        if head_mode != "linear":
            checkpoint_config["head_mode"] = str(head_mode)
        config_fingerprint = hashlib.sha256(json.dumps(checkpoint_config, sort_keys=True).encode("utf-8")).hexdigest()

        best_score = -1e9
        best_epoch = -1
        start_epoch = 0
        last_completed_epoch = -1
        best_state_cpu: Optional[Dict[str, Any]] = None
        best_pt_path = fold_dir / "best.pt"
        last_pt_path = fold_dir / "last.pt"
        quick_judge_enabled = bool(quick_judge)
        quick_judge_train_batches_eff = max(1, int(quick_judge_train_batches))
        quick_judge_eval_batches_eff = max(1, int(quick_judge_eval_batches))
        quick_judge_report_path = fold_dir / "quick_judge_report.json"
        quick_judge_ckpt_path = fold_dir / "quick_judge_last.pt"
        if (not bool(quick_judge_enabled)) and (not bool(stability_mode)) and last_pt_path.is_file():
            try:
                resume_payload = torch.load(str(last_pt_path), map_location="cpu", weights_only=False)
            except Exception:
                LOGGER.exception("fold=%d stage=resume_load_failed path=%s", int(fold_id), str(last_pt_path))
                resume_payload = None
            if isinstance(resume_payload, dict):
                saved_fingerprint = str(resume_payload.get("config_fingerprint", ""))
                if saved_fingerprint and saved_fingerprint != config_fingerprint:
                    LOGGER.error("fold=%d stage=resume_config_mismatch saved=%s current=%s", int(fold_id), saved_fingerprint, config_fingerprint)
                    return 2
                if not saved_fingerprint:
                    LOGGER.warning("fold=%d stage=resume_legacy_checkpoint_without_config_fingerprint", int(fold_id))
                ckpt_epoch = int(resume_payload.get("epoch", -1))
                ckpt_input_channels = int(resume_payload.get("input_channels", ds_in_ch))
                ckpt_target_epochs = int(resume_payload.get("epochs", epochs))
                if ckpt_input_channels != int(ds_in_ch):
                    LOGGER.warning(
                        "fold=%d stage=resume_skip reason=input_channels_mismatch checkpoint=%d current=%d path=%s",
                        int(fold_id),
                        int(ckpt_input_channels),
                        int(ds_in_ch),
                        str(last_pt_path),
                    )
                elif ckpt_target_epochs > int(epochs):
                    LOGGER.warning(
                        "fold=%d stage=resume_skip reason=checkpoint_epochs_gt_requested checkpoint=%d requested=%d path=%s",
                        int(fold_id),
                        int(ckpt_target_epochs),
                        int(epochs),
                        str(last_pt_path),
                    )
                else:
                    try:
                        model.load_state_dict(resume_payload["model"])
                        opt.load_state_dict(resume_payload["optimizer"])
                        if sched is not None and resume_payload.get("scheduler") is not None:
                            sched.load_state_dict(resume_payload["scheduler"])
                        rng_state = resume_payload.get("rng_state")
                        if isinstance(rng_state, dict):
                            _restore_training_rng_state(torch, train_loader, rng_state)
                        best_score = float(resume_payload.get("best_score", -1e9))
                        best_epoch = int(resume_payload.get("best_epoch", -1))
                        start_epoch = max(0, int(ckpt_epoch) + 1)
                        LOGGER.info(
                            "fold=%d stage=resume_loaded last_epoch=%d start_epoch=%d best_epoch=%d best_score=%.4f path=%s",
                            int(fold_id),
                            int(ckpt_epoch),
                            int(start_epoch),
                            int(best_epoch),
                            float(best_score),
                            str(last_pt_path),
                        )
                    except Exception:
                        LOGGER.exception("fold=%d stage=resume_restore_failed path=%s", int(fold_id), str(last_pt_path))
                        best_score = -1e9
                        best_epoch = -1
                        start_epoch = 0
        if bool(quick_judge_enabled):
            quick_judge_report: Dict[str, Any] = {
                "status": "running",
                "fold": int(fold_id),
                "input_mode": str(input_mode),
                "epochs_requested": int(epochs),
                "train_batches_requested": int(quick_judge_train_batches_eff),
                "eval_batches_requested": int(quick_judge_eval_batches_eff),
                "train_loader_batches": int(len(train_loader)),
                "val_loader_batches": int(len(val_loader)),
                "test_loader_batches": int(len(test_loader)),
                "device": str(device),
                "input_channels": int(ds_in_ch),
                "run_dir": str(run_dir),
                "fold_dir": str(fold_dir),
            }
            try:
                LOGGER.info(
                    "fold=%d stage=quick_judge_start train_batches=%d eval_batches=%d",
                    int(fold_id),
                    int(quick_judge_train_batches_eff),
                    int(quick_judge_eval_batches_eff),
                )
                model.train(True)
                loss_sum = 0.0
                n = 0
                train_batches_seen = 0
                for batch_idx, ((xc, xd), yy) in enumerate(train_loader):
                    train_batches_seen += 1
                    LOGGER.info(
                        "fold=%d stage=quick_judge_train_batch_loaded batch=%d charge_shape=%s discharge_shape=%s label_shape=%s",
                        int(fold_id),
                        int(batch_idx),
                        list(xc.shape),
                        list(xd.shape),
                        list(yy.shape),
                    )
                    xc = xc.to(device, non_blocking=False)
                    xd = xd.to(device, non_blocking=False)
                    yy = yy.to(device, non_blocking=False)
                    LOGGER.info("fold=%d stage=quick_judge_train_batch_device_done batch=%d", int(fold_id), int(batch_idx))
                    opt.zero_grad(set_to_none=True)
                    logits = model((xc, xd))
                    loss = crit(logits, yy)
                    LOGGER.info(
                        "fold=%d stage=quick_judge_train_batch_forward_done batch=%d loss=%.6f",
                        int(fold_id),
                        int(batch_idx),
                        float(loss.item()),
                    )
                    loss.backward()
                    LOGGER.info("fold=%d stage=quick_judge_train_batch_backward_done batch=%d", int(fold_id), int(batch_idx))
                    opt.step()
                    if sched is not None and bool(sched_step_per_batch):
                        sched.step()
                    LOGGER.info("fold=%d stage=quick_judge_train_batch_step_done batch=%d", int(fold_id), int(batch_idx))
                    bsz = int(yy.size(0))
                    loss_sum += float(loss.item()) * bsz
                    n += bsz
                    if int(train_batches_seen) >= int(quick_judge_train_batches_eff):
                        break

                if input_mode in ("amotf_npz", "amotf") and bool(cache_enabled) and str(npz_cache_scope_eff) == "phase_staged" and (not bool(val_cache_prepared)):
                    fold_npz_cache = _extend_npz_bytes_cache_for_indices(
                        fold_npz_cache,
                        records,
                        va_idx.tolist(),
                        charge_attr="amotf_charge_npz",
                        discharge_attr="amotf_discharge_npz",
                        log_prefix=f"fold={int(fold_id)} stage=quick_judge_npz_phase_cache_val_ready",
                    )
                    ds.npz_bytes_cache = dict(fold_npz_cache or {})
                    val_cache_prepared = True

                yq_true, yq_prob, eval_batches_seen = _eval_probs_limited(
                    model,
                    val_loader,
                    device,
                    max_batches=int(quick_judge_eval_batches_eff),
                )
                mv_quick = _metrics_from_probs(yq_true, yq_prob)
                LOGGER.info(
                    "fold=%d stage=quick_judge_eval_done batches=%d val_acc=%.4f val_macro_f1=%.4f",
                    int(fold_id),
                    int(eval_batches_seen),
                    float(mv_quick.get("acc", 0.0)),
                    float(mv_quick.get("macro_f1", 0.0)),
                )
                _save_torch_checkpoint_atomic(
                    quick_judge_ckpt_path,
                    {
                        "epoch": -1,
                        "epochs": int(epochs),
                        "model": _state_dict_to_cpu(model.state_dict()),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict() if sched is not None else None,
                        "best_epoch": int(best_epoch),
                        "best_score": float(best_score),
                        "input_channels": int(ds_in_ch),
                        "quick_judge": True,
                    },
                )
                probe_payload = torch.load(str(quick_judge_ckpt_path), map_location="cpu", weights_only=False)
                if not isinstance(probe_payload, dict) or not isinstance(probe_payload.get("model"), dict):
                    raise RuntimeError(f"quick_judge checkpoint unreadable: {quick_judge_ckpt_path}")
                quick_judge_report.update(
                    {
                        "status": "pass",
                        "train_batches_seen": int(train_batches_seen),
                        "eval_batches_seen": int(eval_batches_seen),
                        "train_loss": float(loss_sum / max(1, n)),
                        "val_acc": float(mv_quick.get("acc", 0.0)),
                        "val_macro_f1": float(mv_quick.get("macro_f1", 0.0)),
                        "checkpoint_path": str(quick_judge_ckpt_path),
                        "report_path": str(quick_judge_report_path),
                    }
                )
                with open(quick_judge_report_path, "w", encoding="utf-8") as f:
                    json.dump(quick_judge_report, f, ensure_ascii=False, indent=2)
                LOGGER.info(
                    "fold=%d stage=quick_judge_pass report=%s checkpoint=%s",
                    int(fold_id),
                    str(quick_judge_report_path),
                    str(quick_judge_ckpt_path),
                )
                return 0
            except Exception as e:
                quick_judge_report.update(
                    {
                        "status": "fail",
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                        "report_path": str(quick_judge_report_path),
                    }
                )
                try:
                    with open(quick_judge_report_path, "w", encoding="utf-8") as f:
                        json.dump(quick_judge_report, f, ensure_ascii=False, indent=2)
                except Exception:
                    LOGGER.exception("fold=%d stage=quick_judge_report_write_failed path=%s", int(fold_id), str(quick_judge_report_path))
                LOGGER.exception("fold=%d stage=quick_judge_fail report=%s", int(fold_id), str(quick_judge_report_path))
                return 2
        LOGGER.info("fold=%d stage=epoch_loop_start epochs=%d", int(fold_id), int(epochs))

        total_train_batches = int(len(train_loader))
        log_every = int(log_interval_batches)
        if bool(stability_mode) and log_every <= 0:
            log_every = 50

        for ep in range(int(start_epoch), int(epochs)):
            model.train(True)
            loss_sum = 0.0
            n = 0
            for bidx, ((xc, xd), yy) in enumerate(train_loader):
                xc = xc.to(device, non_blocking=False)
                xd = xd.to(device, non_blocking=False)
                yy = yy.to(device, non_blocking=False)
                opt.zero_grad(set_to_none=True)
                logits = model((xc, xd))
                loss = crit(logits, yy)
                loss.backward()
                if float(grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
                opt.step()
                if sched is not None and bool(sched_step_per_batch):
                    sched.step()
                bsz = int(yy.size(0))
                loss_sum += float(loss.item()) * bsz
                n += bsz
                if log_every > 0 and ((bidx + 1) % int(log_every) == 0 or (bidx + 1) == total_train_batches):
                    lrs_mid = [float(pg.get("lr", 0.0)) for pg in opt.param_groups]
                    lr_mid = float(max(lrs_mid)) if lrs_mid else 0.0
                    LOGGER.info(
                        "fold=%d epoch=%d batch=%d/%d train_loss_running=%.6f lr=%.3e",
                        int(fold_id),
                        int(ep),
                        int(bidx + 1),
                        int(total_train_batches),
                        float(loss_sum / max(1, n)),
                        float(lr_mid),
                    )

            if input_mode in ("amotf_npz", "amotf") and bool(cache_enabled) and str(npz_cache_scope_eff) == "phase_staged" and (not bool(val_cache_prepared)):
                fold_npz_cache = _extend_npz_bytes_cache_for_indices(
                    fold_npz_cache,
                    records,
                    va_idx.tolist(),
                    charge_attr="amotf_charge_npz",
                    discharge_attr="amotf_discharge_npz",
                    log_prefix=f"fold={int(fold_id)} stage=npz_phase_cache_val_ready",
                )
                ds.npz_bytes_cache = dict(fold_npz_cache or {})
                val_cache_prepared = True

            yv_true, yv_prob = _eval_probs(model, val_loader, device)
            mv = _metrics_from_probs(yv_true, yv_prob)
            score = float(mv.get(metric_for_best, 0.0))

            if sched is not None and (not bool(sched_step_per_batch)):
                if isinstance(sched, optim.lr_scheduler.ReduceLROnPlateau):
                    sched.step(float(score))
                else:
                    sched.step()

            lrs = [float(pg.get("lr", 0.0)) for pg in opt.param_groups]
            lr_min_cur = float(min(lrs)) if lrs else 0.0
            lr_max_cur = float(max(lrs)) if lrs else 0.0

            LOGGER.info(
                "fold=%d epoch=%d train_loss=%.6f val_acc=%.4f val_macro_f1=%.4f lr=[%.3e,%.3e]",
                fold_id,
                ep,
                (loss_sum / max(1, n)),
                float(mv["acc"]),
                float(mv["macro_f1"]),
                float(lr_min_cur),
                float(lr_max_cur),
            )

            if score > best_score:
                best_score = score
                best_epoch = ep
                best_state_cpu = _state_dict_to_cpu(model.state_dict())
                if str(best_checkpoint_mode_eff) == "immediate":
                    _save_torch_checkpoint_atomic(
                        best_pt_path,
                        {
                            "model": dict(best_state_cpu),
                            "best_epoch": int(best_epoch),
                            "best_score": float(best_score),
                            "epoch": int(ep),
                        },
                    )

            last_completed_epoch = int(ep)
            if str(save_last_mode_eff) == "every_epoch":
                _save_torch_checkpoint_atomic(
                    last_pt_path,
                    {
                        "epoch": int(ep),
                        "epochs": int(epochs),
                        "model": _state_dict_to_cpu(model.state_dict()),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict() if sched is not None else None,
                        "best_epoch": int(best_epoch),
                        "best_score": float(best_score),
                        "input_channels": int(ds_in_ch),
                        "rng_state": _capture_training_rng_state(torch, train_loader),
                        "config_fingerprint": config_fingerprint,
                    },
                )

        if str(save_last_mode_eff) == "final_only" and int(last_completed_epoch) >= 0:
            _save_torch_checkpoint_atomic(
                last_pt_path,
                {
                    "epoch": int(last_completed_epoch),
                    "epochs": int(epochs),
                    "model": _state_dict_to_cpu(model.state_dict()),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict() if sched is not None else None,
                    "best_epoch": int(best_epoch),
                    "best_score": float(best_score),
                    "input_channels": int(ds_in_ch),
                    "rng_state": _capture_training_rng_state(torch, train_loader),
                    "config_fingerprint": config_fingerprint,
                },
            )

        if best_state_cpu is not None:
            model.load_state_dict(best_state_cpu)
        elif best_pt_path.is_file():
            best_payload = torch.load(str(best_pt_path), map_location="cpu", weights_only=False)
            if isinstance(best_payload, dict) and isinstance(best_payload.get("model"), dict):
                model.load_state_dict(best_payload["model"])
                best_epoch = int(best_payload.get("best_epoch", best_epoch))
                best_score = float(best_payload.get("best_score", best_score))
        elif last_pt_path.is_file():
            LOGGER.warning("fold=%d stage=best_checkpoint_missing_using_last path=%s", int(fold_id), str(last_pt_path))
        else:
            LOGGER.warning("fold=%d stage=no_checkpoint_found_using_current_model", int(fold_id))

        if input_mode in ("amotf_npz", "amotf") and bool(cache_enabled) and str(npz_cache_scope_eff) == "phase_staged" and (not bool(test_cache_prepared)):
            fold_npz_cache = _extend_npz_bytes_cache_for_indices(
                fold_npz_cache,
                records,
                test_idx.tolist(),
                charge_attr="amotf_charge_npz",
                discharge_attr="amotf_discharge_npz",
                log_prefix=f"fold={int(fold_id)} stage=npz_phase_cache_test_ready",
            )
            ds.npz_bytes_cache = dict(fold_npz_cache or {})
            test_cache_prepared = True

        yv_true, yv_prob = _eval_probs(model, val_loader, device)
        yt_true, yt_prob = _eval_probs(model, test_loader, device)
        mv = _metrics_from_probs(yv_true, yv_prob)
        mt = _metrics_from_probs(yt_true, yt_prob)
        _save_torch_checkpoint_atomic(
            best_pt_path,
            {"model": _state_dict_to_cpu(model.state_dict()), "best_epoch": int(best_epoch), "best_score": float(best_score)},
        )
        if str(artifact_mode_eff) == "full":
            val_bad = _bad_cases(
                records=records,
                indices=va_idx.tolist(),
                y_true=yv_true,
                y_prob=yv_prob,
                fold_id=fold_id,
                split="val",
                method=input_mode,
                confidence_gap_threshold=float(confidence_gap_threshold),
            )
            test_bad = _bad_cases(
                records=records,
                indices=test_idx.tolist(),
                y_true=yt_true,
                y_prob=yt_prob,
                fold_id=fold_id,
                split="test",
                method=input_mode,
                confidence_gap_threshold=float(confidence_gap_threshold),
            )
            _write_csv(val_bad, fold_dir / "bad_cases_val.csv")
            _write_csv(test_bad, fold_dir / "bad_cases_test.csv")
            all_bad_cases.extend(val_bad)
            all_bad_cases.extend(test_bad)

        fold_rows.append(
            {
                "fold": int(fold_id),
                "method": input_mode,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "n_test": int(len(test_idx)),
                "best_epoch": int(best_epoch),
                "best_score": float(best_score),

                "val_acc": float(mv["acc"]),
                "val_macro_precision": float(mv.get("macro_precision", 0.0)),
                "val_macro_recall": float(mv.get("macro_recall", 0.0)),
                "val_macro_f1": float(mv.get("macro_f1", 0.0)),
                "val_weighted_precision": float(mv.get("weighted_precision", 0.0)),
                "val_weighted_recall": float(mv.get("weighted_recall", 0.0)),
                "val_weighted_f1": float(mv.get("weighted_f1", 0.0)),
                "val_roc_auc_ovr_macro": float(mv.get("roc_auc_ovr_macro", 0.0)),
                "val_roc_auc_ovr_weighted": float(mv.get("roc_auc_ovr_weighted", 0.0)),
                "val_auprc_macro": float(mv.get("auprc_macro", 0.0)),
                "val_auprc_weighted": float(mv.get("auprc_weighted", 0.0)),
                "val_cohen_kappa": float(mv.get("cohen_kappa", 0.0)),
                "val_per_class_precision": json.dumps(mv.get("per_class_precision", [])),
                "val_per_class_recall": json.dumps(mv.get("per_class_recall", [])),
                "val_per_class_f1": json.dumps(mv.get("per_class_f1", [])),
                "val_confusion_matrix": json.dumps(mv.get("confusion_matrix", [])),

                "test_acc": float(mt["acc"]),
                "test_macro_precision": float(mt.get("macro_precision", 0.0)),
                "test_macro_recall": float(mt.get("macro_recall", 0.0)),
                "test_macro_f1": float(mt.get("macro_f1", 0.0)),
                "test_weighted_precision": float(mt.get("weighted_precision", 0.0)),
                "test_weighted_recall": float(mt.get("weighted_recall", 0.0)),
                "test_weighted_f1": float(mt.get("weighted_f1", 0.0)),
                "test_roc_auc_ovr_macro": float(mt.get("roc_auc_ovr_macro", 0.0)),
                "test_roc_auc_ovr_weighted": float(mt.get("roc_auc_ovr_weighted", 0.0)),
                "test_auprc_macro": float(mt.get("auprc_macro", 0.0)),
                "test_auprc_weighted": float(mt.get("auprc_weighted", 0.0)),
                "test_cohen_kappa": float(mt.get("cohen_kappa", 0.0)),
                "test_per_class_precision": json.dumps(mt.get("per_class_precision", [])),
                "test_per_class_recall": json.dumps(mt.get("per_class_recall", [])),
                "test_per_class_f1": json.dumps(mt.get("per_class_f1", [])),
                "test_confusion_matrix": json.dumps(mt.get("confusion_matrix", [])),
            }
        )

    if str(artifact_mode_eff) == "full":
        _write_csv(fold_rows, run_dir / "fold_metrics.csv")
        _write_csv(all_bad_cases, run_dir / "bad_cases_all.csv")

    def _agg(key: str) -> Tuple[float, float]:
        vals = [float(r[key]) for r in fold_rows]
        return float(np.mean(vals)), float(np.std(vals))

    summary = {
        "method": input_mode,
        "kfold": int(1 if split_indices_json else kfold),
        "test_acc_mean": _agg("test_acc")[0],
        "test_acc_std": _agg("test_acc")[1],
        "test_macro_precision_mean": _agg("test_macro_precision")[0],
        "test_macro_precision_std": _agg("test_macro_precision")[1],
        "test_macro_recall_mean": _agg("test_macro_recall")[0],
        "test_macro_recall_std": _agg("test_macro_recall")[1],
        "test_macro_f1_mean": _agg("test_macro_f1")[0],
        "test_macro_f1_std": _agg("test_macro_f1")[1],
        "test_weighted_precision_mean": _agg("test_weighted_precision")[0],
        "test_weighted_precision_std": _agg("test_weighted_precision")[1],
        "test_weighted_recall_mean": _agg("test_weighted_recall")[0],
        "test_weighted_recall_std": _agg("test_weighted_recall")[1],
        "test_weighted_f1_mean": _agg("test_weighted_f1")[0],
        "test_weighted_f1_std": _agg("test_weighted_f1")[1],
        "test_roc_auc_ovr_macro_mean": _agg("test_roc_auc_ovr_macro")[0],
        "test_roc_auc_ovr_macro_std": _agg("test_roc_auc_ovr_macro")[1],
        "test_roc_auc_ovr_weighted_mean": _agg("test_roc_auc_ovr_weighted")[0],
        "test_roc_auc_ovr_weighted_std": _agg("test_roc_auc_ovr_weighted")[1],
        "test_auprc_macro_mean": _agg("test_auprc_macro")[0],
        "test_auprc_macro_std": _agg("test_auprc_macro")[1],
        "test_auprc_weighted_mean": _agg("test_auprc_weighted")[0],
        "test_auprc_weighted_std": _agg("test_auprc_weighted")[1],
        "test_cohen_kappa_mean": _agg("test_cohen_kappa")[0],
        "test_cohen_kappa_std": _agg("test_cohen_kappa")[1],
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if str(artifact_mode_eff) == "full":
        LOGGER.info("Done. fold_metrics=%s", str(run_dir / "fold_metrics.csv"))
        LOGGER.info("Done. bad_cases_all=%s", str(run_dir / "bad_cases_all.csv"))
    LOGGER.info("Summary: %s", summary)
    return 0


def _write_labels_subset(in_labels_csv: str, original_paths_keep: set, out_csv: Path) -> None:
    rows = load_label_rows(in_labels_csv)
    keep_rows: List[Dict[str, Any]] = []
    for r in rows:
        op = remap_known_root(str(r.get("original_path", "")).strip())
        if op in original_paths_keep:
            keep_rows.append(
                {
                    "sample_id": str(r.get("sample_id", "")).strip(),
                    "original_path": _to_portable_original_path(str(r.get("original_path", "")).strip() or op),
                    "matched_cell_id": str(r.get("matched_cell_id", "")).strip(),
                    "assigned_class": str(r.get("assigned_class", "")).strip(),
                }
            )
    _write_csv(keep_rows, out_csv)


def _collect_intersection_original_paths(labels_csv: str, *, max_points: int = 2000) -> Tuple[set, Dict[str, int]]:
    rows = load_label_rows(labels_csv)
    keep: set = set()
    stats: Dict[str, int] = {
        "total": 0,
        "keep": 0,
        "missing_png": 0,
        "missing_amotf": 0,
        "missing_both": 0,
    }
    for r in rows:
        op = remap_known_root(str(r.get("original_path", "")).strip())
        if not op:
            continue
        stats["total"] += 1
        png_ok = _exists(os.path.join(op, "charge.png")) and _exists(os.path.join(op, "discharge.png"))
        c_paths = _amotf_output_paths(op, max_points=int(max_points))
        cma_ok = _is_valid_npz(str(c_paths["c_npz"])) and _is_valid_npz(str(c_paths["d_npz"]))
        if png_ok and cma_ok:
            keep.add(op)
            stats["keep"] += 1
        elif (not png_ok) and (not cma_ok):
            stats["missing_both"] += 1
        elif not png_ok:
            stats["missing_png"] += 1
        else:
            stats["missing_amotf"] += 1
    return keep, stats


def _compare_runs(run_root: Path) -> None:
    cma_sum = run_root / "amotf" / "summary.json"
    png_sum = run_root / "png" / "summary.json"

    def _load_json(p: Path) -> Dict[str, Any]:
        if not p.exists():
            return {}
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    c = _load_json(cma_sum)
    p = _load_json(png_sum)
    out = {
        "amotf": c,
        "png": p,
    }
    with open(run_root / "compare_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    rows: List[Dict[str, Any]] = []
    for method, d in [("amotf", c), ("png", p)]:
        if not d:
            continue
        rows.append(
            {
                "method": method,
                "kfold": d.get("kfold", ""),
                "test_acc_mean": d.get("test_acc_mean", ""),
                "test_acc_std": d.get("test_acc_std", ""),
                "test_macro_f1_mean": d.get("test_macro_f1_mean", ""),
                "test_macro_f1_std": d.get("test_macro_f1_std", ""),
                "test_weighted_f1_mean": d.get("test_weighted_f1_mean", ""),
                "test_weighted_f1_std": d.get("test_weighted_f1_std", ""),
            }
        )
    _write_csv(rows, run_root / "compare_table.csv")

def _parse_spans(s: str) -> List[int]:
    out: List[int] = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return out

def main() -> int:
    ap = argparse.ArgumentParser(
        description="AMOTF construction and capacity-based SOH classification with DINOv3 ConvNeXt-Tiny (relative SOC alignment)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_build = sub.add_parser("build_amotf", help="Build AMOTF images (PNG/NPZ) under each sample dir/amotf/")
    ap_build.add_argument("--labels_csv", type=str, default=_default_labels_csv())
    ap_build.add_argument("--out_size", type=int, default=0)
    ap_build.add_argument("--m", type=int, default=5)
    ap_build.add_argument("--tau", type=int, default=1)
    ap_build.add_argument("--spans", type=str, default="1,2,4,8")
    ap_build.add_argument("--max_points", type=int, default=2000)
    ap_build.add_argument("--field_mode", choices=["legacy", "dense_field_m5", "scalar_span_log"], default="legacy")
    ap_build.add_argument("--overwrite", action="store_true")
    ap_build.add_argument("--num_workers", type=int, default=0)

    ap_train = sub.add_parser("train", help="Train classifier on full data")
    ap_train.add_argument("--labels_csv", type=str, default=_default_labels_csv())
    ap_train.add_argument("--runs_root", type=str, default=_default_runs_root())
    ap_train.add_argument("--run_name", type=str, default="")
    ap_train.add_argument("--input_mode", choices=["amotf", "amotf_npz", "png"], default="amotf_npz")
    ap_train.add_argument("--max_points", type=int, default=2000)
    ap_train.add_argument("--field_mode", choices=["legacy", "dense_field_m5", "scalar_span_log"], default="legacy")
    ap_train.add_argument("--kfold", type=int, default=5)
    ap_train.add_argument("--split_indices_json", type=str, default="")
    ap_train.add_argument("--allow_cell_overlap", action="store_true", help="Only for reproducing historical cycle-level splits")
    ap_train.add_argument("--exclude_samples_txt", type=str, default="")
    ap_train.add_argument("--seed", type=int, default=42)
    ap_train.add_argument("--img_size", type=int, default=224)
    ap_train.add_argument("--batch_size", type=int, default=24)
    ap_train.add_argument("--epoch", "--epochs", dest="epochs", type=int, default=10)
    ap_train.add_argument("--lr", type=float, default=5e-4)
    ap_train.add_argument("--weight_decay", type=float, default=1e-4)
    ap_train.add_argument("--grad_clip_norm", type=float, default=0.0)
    ap_train.add_argument("--lr_scheduler", choices=["none", "cosine", "cosine_warmup", "onecycle", "plateau"], default="none")
    ap_train.add_argument("--lr_warmup_ratio", type=float, default=0.0)
    ap_train.add_argument("--lr_min", type=float, default=0.0)
    ap_train.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap_train.add_argument("--lr_plateau_patience", type=int, default=2)
    ap_train.add_argument("--backbone_lr_mult", type=float, default=1.0)
    ap_train.add_argument("--num_workers", type=int, default=0)
    ap_train.add_argument("--fusion", choices=["concat", "stack"], default="concat")
    ap_train.add_argument("--val_ratio", type=float, default=0.2)
    ap_train.add_argument("--metric_for_best", choices=["macro_f1", "acc"], default="macro_f1")
    ap_train.add_argument("--confidence_gap_threshold", type=float, default=0.3)
    ap_train.add_argument("--chan_proj", choices=["mlp", "linear", "conv_sigmoid"], default="mlp")
    ap_train.add_argument("--head_mode", choices=["linear", "norm_dropout_linear"], default="linear")
    ap_train.add_argument("--chan_hidden", type=int, default=0)
    ap_train.add_argument("--chan_norm", choices=["group", "none"], default="group")
    ap_train.add_argument("--chan_dropout", type=float, default=0.0)
    ap_train.add_argument("--npz_norm", choices=["log1p_minmax", "log1p_then_minmax", "log1p_global", "per_sample_minmax", "none"], default="log1p_minmax")
    ap_train.add_argument("--npz_global_max_log", type=float, default=10.0)
    ap_train.add_argument("--path_check", choices=["fast", "strict"], default="fast")
    ap_train.add_argument("--input_check", choices=["fast", "strict", "off"], default="fast")
    ap_train.add_argument("--finetune_backbone", action="store_true")
    ap_train.add_argument("--use_class_weights", action="store_true")
    ap_train.add_argument("--use_lora", action="store_true")
    ap_train.add_argument("--lora_backend", choices=["auto", "peft", "custom"], default="auto")
    ap_train.add_argument("--lora_r", type=int, default=8)
    ap_train.add_argument("--lora_alpha", type=float, default=16.0)
    ap_train.add_argument("--lora_dropout", type=float, default=0.0)
    ap_train.add_argument("--lora_targets", type=str, default="pwconv,fc,qkv,proj")
    ap_train.add_argument("--allow_fallback_backbone", action="store_true")
    ap_train.add_argument("--hf_model_id", type=str, default="facebook/dinov3-convnext-tiny-pretrain-lvd1689m")
    ap_train.add_argument("--hf_local_only", action="store_true")
    ap_train.add_argument("--quick_judge", action="store_true")
    ap_train.add_argument("--quick_judge_train_batches", type=int, default=1)
    ap_train.add_argument("--quick_judge_eval_batches", type=int, default=1)


    ap_train.add_argument("--npz_cache_mode", choices=["auto", "none", "bytes"], default="none")
    ap_train.add_argument("--npz_cache_scope", choices=["all", "fold_used", "phase_staged"], default="phase_staged")
    ap_train.add_argument("--save_last_mode", choices=["every_epoch", "final_only", "off"], default="every_epoch")
    ap_train.add_argument("--best_checkpoint_mode", choices=["immediate", "final_only"], default="immediate")
    ap_train.add_argument("--artifact_mode", choices=["full", "minimal"], default="full")
    ap_train.add_argument("--stability_mode", action="store_true")
    ap_train.add_argument("--log_interval_batches", type=int, default=0)

    ap_all = sub.add_parser("run_all", help="Build AMOTF then train AMOTF and PNG baseline under one run dir")
    ap_all.add_argument("--labels_csv", type=str, default=_default_labels_csv())
    ap_all.add_argument("--runs_root", type=str, default=_default_runs_root())
    ap_all.add_argument("--run_name", type=str, default="")
    ap_all.add_argument("--out_size", type=int, default=0)
    ap_all.add_argument("--m", type=int, default=5)
    ap_all.add_argument("--tau", type=int, default=1)
    ap_all.add_argument("--spans", type=str, default="1,2,4,8")
    ap_all.add_argument("--max_points", type=int, default=2000)
    ap_all.add_argument("--field_mode", choices=["legacy", "dense_field_m5", "scalar_span_log"], default="legacy")
    ap_all.add_argument("--overwrite", action="store_true")
    ap_all.add_argument("--num_workers_build", type=int, default=0)
    ap_all.add_argument("--kfold", type=int, default=5)
    ap_all.add_argument("--split_indices_json", type=str, default="")
    ap_all.add_argument("--allow_cell_overlap", action="store_true", help="Only for reproducing historical cycle-level splits")
    ap_all.add_argument("--exclude_samples_txt", type=str, default="")
    ap_all.add_argument("--seed", type=int, default=42)
    ap_all.add_argument("--img_size", type=int, default=224)
    ap_all.add_argument("--batch_size", type=int, default=24)
    ap_all.add_argument("--epoch", "--epochs", dest="epochs", type=int, default=10)
    ap_all.add_argument("--lr", type=float, default=5e-4)
    ap_all.add_argument("--weight_decay", type=float, default=1e-4)
    ap_all.add_argument("--grad_clip_norm", type=float, default=0.0)
    ap_all.add_argument("--lr_scheduler", choices=["none", "cosine", "cosine_warmup", "onecycle", "plateau"], default="none")
    ap_all.add_argument("--lr_warmup_ratio", type=float, default=0.0)
    ap_all.add_argument("--lr_min", type=float, default=0.0)
    ap_all.add_argument("--lr_plateau_factor", type=float, default=0.5)
    ap_all.add_argument("--lr_plateau_patience", type=int, default=2)
    ap_all.add_argument("--backbone_lr_mult", type=float, default=1.0)
    ap_all.add_argument("--num_workers", type=int, default=0)
    ap_all.add_argument("--fusion", choices=["concat", "stack"], default="concat")
    ap_all.add_argument("--val_ratio", type=float, default=0.2)
    ap_all.add_argument("--metric_for_best", choices=["macro_f1", "acc"], default="macro_f1")
    ap_all.add_argument("--confidence_gap_threshold", type=float, default=0.3)
    ap_all.add_argument("--chan_proj", choices=["mlp", "linear", "conv_sigmoid"], default="mlp")
    ap_all.add_argument("--head_mode", choices=["linear", "norm_dropout_linear"], default="linear")
    ap_all.add_argument("--chan_hidden", type=int, default=0)
    ap_all.add_argument("--chan_norm", choices=["group", "none"], default="group")
    ap_all.add_argument("--chan_dropout", type=float, default=0.0)
    ap_all.add_argument("--npz_norm", choices=["log1p_minmax", "log1p_then_minmax", "log1p_global", "per_sample_minmax", "none"], default="log1p_minmax")
    ap_all.add_argument("--npz_global_max_log", type=float, default=8.0)
    ap_all.add_argument("--finetune_backbone", action="store_true")
    ap_all.add_argument("--use_class_weights", action="store_true")
    ap_all.add_argument("--use_lora", action="store_true")
    ap_all.add_argument("--lora_backend", choices=["auto", "peft", "custom"], default="auto")
    ap_all.add_argument("--lora_r", type=int, default=8)
    ap_all.add_argument("--lora_alpha", type=float, default=16.0)
    ap_all.add_argument("--lora_dropout", type=float, default=0.0)
    ap_all.add_argument("--lora_targets", type=str, default="pwconv,fc,qkv,proj")
    ap_all.add_argument("--allow_fallback_backbone", action="store_true")
    ap_all.add_argument("--hf_model_id", type=str, default="facebook/dinov3-convnext-tiny-pretrain-lvd1689m")
    ap_all.add_argument("--hf_local_only", action="store_true")

    ap_all.add_argument("--npz_cache_mode", choices=["auto", "none", "bytes"], default="none")
    ap_all.add_argument("--npz_cache_scope", choices=["all", "fold_used", "phase_staged"], default="phase_staged")
    ap_all.add_argument("--save_last_mode", choices=["every_epoch", "final_only", "off"], default="every_epoch")
    ap_all.add_argument("--best_checkpoint_mode", choices=["immediate", "final_only"], default="immediate")
    ap_all.add_argument("--artifact_mode", choices=["full", "minimal"], default="full")
    ap_all.add_argument("--stability_mode", action="store_true")
    ap_all.add_argument("--log_interval_batches", type=int, default=0)

    args = ap.parse_args()
    global AMOTF_FIELD_MODE
    AMOTF_FIELD_MODE = getattr(args, "field_mode", "legacy")
    if hasattr(args, "labels_csv"):
        args.labels_csv = remap_known_root(args.labels_csv)
    if hasattr(args, "runs_root"):
        args.runs_root = remap_known_root(args.runs_root)
    if hasattr(args, "split_indices_json"):
        args.split_indices_json = remap_known_root(getattr(args, "split_indices_json", ""))
    if hasattr(args, "exclude_samples_txt"):
        args.exclude_samples_txt = remap_known_root(getattr(args, "exclude_samples_txt", ""))

    if args.cmd == "build_amotf":
        spans = _parse_spans(args.spans)
        return build_amotf_images_from_csv(
            labels_csv=args.labels_csv,
            out_size=args.out_size,
            m=args.m,
            tau=args.tau,
            spans=spans,
            max_points=args.max_points,
            overwrite=bool(args.overwrite),
            num_workers=int(args.num_workers),
            field_mode=args.field_mode,
        )

    if args.cmd == "train":
        _ensure_sklearn()
        return train_dino_soh_classifier(**vars(args))

    if args.cmd == "run_all":
        _ensure_sklearn()
        spans = _parse_spans(args.spans)
        run_name = str(args.run_name).strip() or _now_run_name()
        run_root = Path(args.runs_root) / run_name
        _ensure_dir(run_root)
        _setup_logging(run_root / "run_all.log")
        with open(run_root / "run_all_manifest.json", "w", encoding="utf-8") as f:
            json.dump(_runtime_manifest(seed=int(args.seed), extra={"args": vars(args), "spans": spans}), f, ensure_ascii=False, indent=2)

        LOGGER.info("run_all run_name=%s", run_name)
        LOGGER.info("step=build_amotf")
        rc = build_amotf_images_from_csv(
            labels_csv=args.labels_csv,
            out_size=int(args.out_size),
            m=int(args.m),
            tau=int(args.tau),
            spans=spans,
            max_points=int(args.max_points),
            overwrite=bool(args.overwrite),
            num_workers=int(args.num_workers_build),
            field_mode=args.field_mode,
        )
        if rc != 0:
            LOGGER.error("build_amotf failed rc=%d", rc)
            return int(rc)

        keep, stats = _collect_intersection_original_paths(args.labels_csv, max_points=int(args.max_points))
        LOGGER.info("intersection_stats=%s", stats)
        if int(stats.get("keep", 0)) < 20:
            LOGGER.error("Too few intersection samples: %s", stats)
            return 2

        subset_csv = run_root / "labels_intersection.csv"
        _write_labels_subset(args.labels_csv, keep, subset_csv)

        LOGGER.info("step=train_amotf_npz")
        rc1 = train_dino_soh_classifier(
            labels_csv=str(subset_csv),
            runs_root=str(args.runs_root),
            run_name=run_name,
            input_mode="amotf_npz",
            max_points=int(args.max_points),
            kfold=int(args.kfold),
            split_indices_json=str(getattr(args, "split_indices_json", "")),
            allow_cell_overlap=bool(getattr(args, "allow_cell_overlap", False)),
            exclude_samples_txt=str(getattr(args, "exclude_samples_txt", "")),
            seed=int(args.seed),
            img_size=int(args.img_size),
            batch_size=int(args.batch_size),
            epochs=int(args.epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            grad_clip_norm=float(getattr(args, "grad_clip_norm", 0.0)),
            log_interval_batches=int(getattr(args, "log_interval_batches", 0)),
            lr_scheduler=str(getattr(args, "lr_scheduler", "none")),
            lr_warmup_ratio=float(getattr(args, "lr_warmup_ratio", 0.0)),
            lr_min=float(getattr(args, "lr_min", 0.0)),
            lr_plateau_factor=float(getattr(args, "lr_plateau_factor", 0.5)),
            lr_plateau_patience=int(getattr(args, "lr_plateau_patience", 2)),
            backbone_lr_mult=float(getattr(args, "backbone_lr_mult", 1.0)),
            num_workers=int(args.num_workers),
            fusion=str(args.fusion),
            val_ratio=float(args.val_ratio),
            metric_for_best=str(args.metric_for_best),
            confidence_gap_threshold=float(args.confidence_gap_threshold),
            finetune_backbone=bool(args.finetune_backbone),
            chan_proj=str(getattr(args, "chan_proj", "mlp")),
            head_mode=str(getattr(args, "head_mode", "linear")),
            chan_hidden=int(getattr(args, "chan_hidden", 0)),
            chan_norm=str(getattr(args, "chan_norm", "group")),
            chan_dropout=float(getattr(args, "chan_dropout", 0.0)),
            npz_norm=str(getattr(args, "npz_norm", "log1p_minmax")),
            npz_global_max_log=float(getattr(args, "npz_global_max_log", 10.0)),
            use_lora=bool(getattr(args, "use_lora", False)),
            use_class_weights=bool(getattr(args, "use_class_weights", False)),
            lora_backend=str(getattr(args, "lora_backend", "auto")),
            lora_r=int(getattr(args, "lora_r", 8)),
            lora_alpha=float(getattr(args, "lora_alpha", 16.0)),
            lora_dropout=float(getattr(args, "lora_dropout", 0.0)),
            lora_targets=str(getattr(args, "lora_targets", "pwconv,fc,qkv,proj")),
            allow_fallback_backbone=bool(args.allow_fallback_backbone),
            hf_model_id=str(args.hf_model_id),
            hf_local_only=bool(args.hf_local_only),
        )
        if rc1 != 0:
            return int(rc1)

        LOGGER.info("step=train_png")
        rc2 = train_dino_soh_classifier(
            labels_csv=str(subset_csv),
            runs_root=str(args.runs_root),
            run_name=run_name,
            input_mode="png",
            max_points=int(args.max_points),
            kfold=int(args.kfold),
            split_indices_json=str(getattr(args, "split_indices_json", "")),
            allow_cell_overlap=bool(getattr(args, "allow_cell_overlap", False)),
            exclude_samples_txt=str(getattr(args, "exclude_samples_txt", "")),
            seed=int(args.seed),
            img_size=int(args.img_size),
            batch_size=int(args.batch_size),
            epochs=int(args.epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            grad_clip_norm=float(getattr(args, "grad_clip_norm", 0.0)),
            log_interval_batches=int(getattr(args, "log_interval_batches", 0)),
            lr_scheduler=str(getattr(args, "lr_scheduler", "none")),
            lr_warmup_ratio=float(getattr(args, "lr_warmup_ratio", 0.0)),
            lr_min=float(getattr(args, "lr_min", 0.0)),
            lr_plateau_factor=float(getattr(args, "lr_plateau_factor", 0.5)),
            lr_plateau_patience=int(getattr(args, "lr_plateau_patience", 2)),
            backbone_lr_mult=float(getattr(args, "backbone_lr_mult", 1.0)),
            num_workers=int(args.num_workers),
            fusion=str(args.fusion),
            val_ratio=float(args.val_ratio),
            metric_for_best=str(args.metric_for_best),
            confidence_gap_threshold=float(args.confidence_gap_threshold),
            finetune_backbone=bool(args.finetune_backbone),
            chan_proj=str(getattr(args, "chan_proj", "mlp")),
            head_mode=str(getattr(args, "head_mode", "linear")),
            chan_hidden=int(getattr(args, "chan_hidden", 0)),
            chan_norm=str(getattr(args, "chan_norm", "group")),
            chan_dropout=float(getattr(args, "chan_dropout", 0.0)),
            npz_norm=str(getattr(args, "npz_norm", "log1p_minmax")),
            npz_global_max_log=float(getattr(args, "npz_global_max_log", 10.0)),
            use_lora=bool(getattr(args, "use_lora", False)),
            use_class_weights=bool(getattr(args, "use_class_weights", False)),
            lora_backend=str(getattr(args, "lora_backend", "auto")),
            lora_r=int(getattr(args, "lora_r", 8)),
            lora_alpha=float(getattr(args, "lora_alpha", 16.0)),
            lora_dropout=float(getattr(args, "lora_dropout", 0.0)),
            lora_targets=str(getattr(args, "lora_targets", "pwconv,fc,qkv,proj")),
            allow_fallback_backbone=bool(args.allow_fallback_backbone),
            hf_model_id=str(args.hf_model_id),
            hf_local_only=bool(args.hf_local_only),
        )
        if rc2 != 0:
            return int(rc2)

        _compare_runs(run_root)
        LOGGER.info("run_all finished. compare_table=%s", str(run_root / "compare_table.csv"))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
