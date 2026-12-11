"""Compare CPU and GPU FC3 operations against unmodified upstream routines."""

import copy
import os
import subprocess
import sys

import numpy as np
import pytest
from phono3py import Phono3py
from phono3py.phonon3 import fc3 as upstream
from phonopy.structure.atoms import PhonopyAtoms

from phono3py_gpu import fc3

REFERENCES = {
    "_get_constrained_fc2": fc3.reference_constrained_fc2,
    "_solve_fc3": fc3.reference_solve_fc3,
    "_cutoff_fc3_for_cutoff_pairs": fc3.reference_cutoff,
    "_set_translational_invariance_fc3_per_index": fc3.reference_translational,
    "get_drift_fc3": fc3.reference_drift,
}


def make_phonon(symmetric, cutoff=None, plusminus=True):
    if symmetric:
        unit = PhonopyAtoms(
            symbols=["Si", "Si"],
            cell=[[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]],
            scaled_positions=[[0, 0, 0], [0.25, 0.25, 0.25]],
        )
        supercell = [2, 1, 1]
    else:
        unit = PhonopyAtoms(
            symbols=["Na", "Cl", "F"],
            cell=[[4.1, 0.2, 0.3], [0, 3.7, 0.4], [0.1, 0, 4.5]],
            scaled_positions=[[0, 0, 0], [0.3, 0.42, 0.51], [0.63, 0.71, 0.23]],
        )
        supercell = [1, 1, 1]
    ph = Phono3py(unit, supercell, primitive_matrix="P")
    ph.generate_displacements(
        distance=0.03,
        is_plusminus=plusminus,
        is_diagonal=False,
        cutoff_pair_distance=cutoff,
    )
    rng = np.random.default_rng(20261211)
    for first in ph.dataset["first_atoms"]:
        first["forces"] = rng.normal(size=(len(ph.supercell), 3))
        for second in first["second_atoms"]:
            second["forces"] = (
                rng.normal(size=(len(ph.supercell), 3))
                if second.get("included", True)
                else np.zeros((len(ph.supercell), 3))
            )
    return ph


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(fc3, "_available_cupy", lambda: None)


@pytest.fixture
def gpu(monkeypatch):
    cp = fc3._available_cupy()
    if cp is None:
        pytest.skip("CUDA device unavailable")
    monkeypatch.setattr(fc3, "_GPU_MIN_BYTES", 0)
    return cp


def calculate(ph, compact, lang):
    ph._lang = lang
    ph.produce_fc3(fc_calculator="traditional", is_compact_fc=compact)
    raw = ph.fc3.copy()
    ph.symmetrize_fc3(options="level=3")
    return (
        ph.fc2.copy(),
        raw,
        ph.fc3.copy(),
        upstream.get_drift_fc3(ph.fc3, ph.primitive),
    )


@pytest.mark.parametrize(
    "symmetric,cutoff,plusminus",
    [
        (False, None, False),
        (False, 2.5, True),
        (True, None, True),
        (True, 3.0, False),
    ],
)
@pytest.mark.parametrize("compact,lang", [(False, "Rust"), (True, "Rust"), (True, "C")])
def test_complete_cpu_path(
    monkeypatch, cpu, symmetric, cutoff, plusminus, compact, lang
):
    ph = make_phonon(symmetric, cutoff, plusminus)
    dataset = copy.deepcopy(ph.dataset)
    with monkeypatch.context() as original:
        for name, function in REFERENCES.items():
            original.setattr(upstream, name, function)
        expected = calculate(ph, compact, lang)
    ph.dataset = dataset
    actual = calculate(ph, compact, lang)
    for value, reference in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_allclose(value, reference, atol=1e-10, rtol=1e-12)
    # After drift removal, roundoff can change the direction of a near-zero maximum.
    np.testing.assert_allclose(actual[3][:3], expected[3][:3], atol=1e-10)


@pytest.mark.parametrize("symmetric", [False, True])
def test_complete_gpu_path(monkeypatch, gpu, symmetric):
    ph = make_phonon(symmetric, cutoff=2.5)
    dataset = copy.deepcopy(ph.dataset)
    with monkeypatch.context() as original:
        for name, function in REFERENCES.items():
            original.setattr(upstream, name, function)
        expected = calculate(ph, compact=True, lang="Rust")
    selected = []
    choose_gpu = fc3._gpu

    def record(size):
        result = choose_gpu(size)
        selected.append(result is not None)
        return result

    monkeypatch.setattr(fc3, "_gpu", record)
    ph.dataset = dataset
    actual = calculate(ph, compact=True, lang="Rust")
    assert selected and all(selected)
    for value, reference in zip(actual[:3], expected[:3], strict=True):
        np.testing.assert_allclose(value, reference, atol=1e-10, rtol=1e-12)


def cutoff_reference(raw, done):
    reference = raw.copy()
    n = len(raw)
    mask = np.broadcast_to(done[:, :, None], (n, n, n))
    for i in range(n):
        for j in range(i, n):
            for k in range(j, n):
                value = upstream._set_permutation_symmetry_fc3_elem_with_cutoff(
                    reference, mask, i, j, k
                )
                upstream._copy_permutation_symmetry_fc3_elem(reference, value, i, j, k)
    return reference


@pytest.mark.parametrize("width", [1, 2, 3, 8])
@pytest.mark.parametrize("empty", [False, True])
def test_cutoff_blocks(width, empty):
    rng = np.random.default_rng(71)
    n = 5
    raw = rng.normal(size=(n, n, n, 3, 3, 3))
    done = rng.integers(0, 2, (n, n), dtype=np.int8)
    if empty:
        done[:] = 0
    expected = cutoff_reference(raw, done)
    fc3._permutation_average_cpu(raw, done, width=width)
    np.testing.assert_allclose(raw, expected, atol=1e-12, rtol=1e-12)


def test_cutoff_gpu_and_insufficient_memory(monkeypatch, gpu):
    rng = np.random.default_rng(57)
    n = 5
    raw = rng.normal(size=(n, n, n, 3, 3, 3))
    done = rng.integers(0, 2, (n, n), dtype=np.int8)
    expected = cutoff_reference(raw, done)
    monkeypatch.setattr(upstream, "_get_fc3_done", lambda *args: done[:, :, None])
    result = raw.copy()
    fc3.cutoff_fc3(result, range(n), None, None)
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
    monkeypatch.setattr(gpu.cuda.runtime, "memGetInfo", lambda: (0, 0))
    monkeypatch.setattr(
        gpu,
        "get_default_memory_pool",
        lambda: type("Pool", (), {"free_bytes": lambda _: 0})(),
    )
    assert fc3._gpu(2**20) is None
    result = raw.copy()
    fc3.cutoff_fc3(result, range(n), None, None)
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)


def test_small_cutoff_does_not_probe_cuda(monkeypatch):
    def unexpected():
        raise AssertionError("Small cutoff should stay on CPU")

    monkeypatch.setattr(fc3, "_available_cupy", unexpected)
    monkeypatch.setattr(
        upstream, "_get_fc3_done", lambda *args: np.ones((3, 3, 1), dtype=np.int8)
    )
    result = np.ones((3, 3, 3, 3, 3, 3))
    fc3.cutoff_fc3(result, range(3), None, None)
    np.testing.assert_array_equal(result, 1)


@pytest.mark.parametrize("layout", ["float32", "strided"])
def test_cutoff_other_layouts_stay_on_cpu(monkeypatch, layout):
    def unexpected():
        raise AssertionError("Unsupported GPU layout should stay on CPU")

    monkeypatch.setattr(fc3, "_GPU_MIN_BYTES", 0)
    monkeypatch.setattr(fc3, "_available_cupy", unexpected)
    done = np.random.default_rng(7).integers(0, 2, (5, 5))
    monkeypatch.setattr(upstream, "_get_fc3_done", lambda *args: done[:, :, None])
    raw = np.random.default_rng(8).normal(size=(5, 5, 5, 3, 3, 3))
    raw = raw.astype("float32") if layout == "float32" else raw.swapaxes(0, 1)
    expected = cutoff_reference(raw, done)
    fc3.cutoff_fc3(raw, range(5), None, None)
    np.testing.assert_allclose(raw, expected, rtol=1e-6, atol=1e-6)


def test_cutoff_releases_memory_and_allocation_failure(monkeypatch, gpu):
    raw = np.random.default_rng(13).normal(size=(5, 5, 5, 3, 3, 3))
    done = np.ones((5, 5), dtype=np.int8)
    monkeypatch.setattr(upstream, "_get_fc3_done", lambda *args: done[:, :, None])
    pool = gpu.get_default_memory_pool()
    pool.free_all_blocks()
    used = pool.used_bytes()
    result = raw.copy()
    fc3.cutoff_fc3(result, range(5), None, None)
    assert pool.used_bytes() == used
    assert pool.free_bytes() == 0

    def out_of_memory(*args, **kwargs):
        raise gpu.cuda.memory.OutOfMemoryError(raw.nbytes, 0)

    monkeypatch.setattr(gpu, "empty", out_of_memory)
    result = raw.copy()
    fc3.cutoff_fc3(result, range(5), None, None)
    np.testing.assert_allclose(result, cutoff_reference(raw, done), atol=1e-12)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("lang", ["C", "Rust"])
def test_drift_and_translation(monkeypatch, compact, lang):
    ph = make_phonon(True)
    n, p = len(ph.supercell), len(ph.primitive)
    shape = (p if compact else n, n, n, 3, 3, 3)
    # Integers avoid summation roundoff and exercise direction selection at ties.
    raw = np.random.default_rng(30).integers(-2, 3, shape).astype(float)
    monkeypatch.setattr(fc3, "_WORK_BYTES", 8 * 27 * n * n)
    expected = fc3.reference_drift(raw, ph.primitive, lang=lang)
    actual = fc3.drift_fc3(raw, ph.primitive, lang=lang)
    assert actual == expected
    before = raw.copy()
    fc3.drift_fc3(raw, ph.primitive, lang=lang)
    np.testing.assert_array_equal(raw, before)
    for axis in range(3):
        result, reference = raw.copy(), raw.copy()
        fc3.reference_translational(reference, axis)
        fc3.translational_invariance(result, axis)
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
    assert fc3.drift_fc3(np.zeros(shape), ph.primitive, lang=lang) == (
        0,
        0,
        0,
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    )


def test_missing_cupy(monkeypatch):
    # Exercise the actual import path without mocking GPU computation.
    monkeypatch.setitem(sys.modules, "cupy", None)
    fc3._available_cupy.cache_clear()
    try:
        assert fc3._available_cupy() is None
    finally:
        fc3._available_cupy.cache_clear()


@pytest.mark.parametrize("status", [35, 100, 803, 804, 700])
def test_driver_probe(monkeypatch, status):
    from types import SimpleNamespace

    class DriverError(RuntimeError):
        def __init__(self, code):
            self.status = code

    def unavailable():
        raise DriverError(status)

    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            runtime=SimpleNamespace(
                getDeviceCount=unavailable,
                CUDARuntimeError=DriverError,
            )
        )
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)
    fc3._available_cupy.cache_clear()
    try:
        if status == 700:
            with pytest.raises(DriverError):
                fc3._available_cupy()
        else:
            assert fc3._available_cupy() is None
    finally:
        fc3._available_cupy.cache_clear()


@pytest.mark.parametrize("force_dtype", ["double", "int64"])
def test_mixed_displacement_counts(cpu, force_dtype):
    ph = make_phonon(False)
    rng = np.random.default_rng(91)
    rows = []
    for atom, count in enumerate((2, 3, 7)):
        for _ in range(count):
            rows.append(
                {
                    "number": atom,
                    "displacement": rng.normal(size=3) * 0.03,
                    "forces": (rng.normal(size=(3, 3)) * 10).astype(force_dtype),
                }
            )
    rng.shuffle(rows)
    args = (
        ph.supercell,
        rows,
        0,
        rng.normal(size=(3, 3)),
        np.eye(3, dtype=int)[None],
        1e-5,
    )
    reference = fc3.reference_constrained_fc2(*args)
    result = fc3.constrained_fc2(*args)
    np.testing.assert_allclose(result, reference, atol=1e-10, rtol=1e-12)


def test_compute_errors_propagate(monkeypatch, gpu):
    def broken(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(fc3, "kernel", broken)
    monkeypatch.setattr(
        upstream, "_get_fc3_done", lambda *args: np.ones((3, 3, 1), dtype=np.int8)
    )
    with pytest.raises(RuntimeError, match="kernel failed"):
        fc3.cutoff_fc3(np.ones((3, 3, 3, 3, 3, 3)), range(3), None, None)


def test_unmodified_process_reference(tmp_path):
    # Disable plugin discovery before importing phono3py for an unmodified baseline.
    program = """
import importlib.metadata
import sys
import numpy as np
if sys.argv[1] == 'reference':
    entries = importlib.metadata.entry_points
    def without_plugin(**kwargs):
        return tuple(e for e in entries(**kwargs) if e.value != 'phono3py_gpu:register')
    importlib.metadata.entry_points = without_plugin
sys.path.insert(0, 'tests')
from test_fc3 import make_phonon
from phono3py.phonon3 import fc3 as upstream
ph = make_phonon(False, 2.5)
ph.produce_fc3(fc_calculator='traditional')
ph.symmetrize_fc3(options='level=3')
np.save(sys.argv[2], ph.fc3)
"""
    paths = [tmp_path / "reference.npy", tmp_path / "plugin.npy"]
    for mode, path in zip(("reference", "plugin"), paths, strict=True):
        subprocess.run(
            [sys.executable, "-c", program, mode, str(path)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            check=True,
        )
    np.testing.assert_allclose(
        np.load(paths[0]), np.load(paths[1]), atol=1e-10, rtol=1e-12
    )
