"""Device arrays and bounded workspaces shared by the transport solvers.

Two backends are available and selected lazily through
``PHONO3PY_GPU_BACKEND`` (``auto`` by default):

``cuda``
    CuPy device arrays and CUDA kernels compiled by CuPy (the original path).
``opencl``
    NumPy host arrays with OpenCL 1.2 kernels executed through PyOpenCL.  The
    arrays live in host memory and each kernel launch transfers its arguments;
    dense linear algebra (eigen-decompositions, matrix products) runs through
    NumPy on the host.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from phono3py_gpu.opencl import OpenCLBackend


class CudaBackend:
    """CuPy arrays and RawKernel launchers on an accessible CUDA device."""

    kind = "cuda"

    def __init__(self):
        try:
            import cupy as cp
        except ModuleNotFoundError as exc:
            if exc.name != "cupy":
                raise
            raise ModuleNotFoundError(
                "CuPy is required for CUDA GPU calculations. Install phono3py-gpu "
                "with one of the cuda11, cuda12, or cuda13 extras, or install a "
                "matching CuPy package separately. Set PHONO3PY_GPU_BACKEND=opencl "
                "to use an OpenCL device instead. See the README installation "
                "instructions."
            ) from exc
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError(
                "phono3py-gpu requires an accessible CUDA GPU; set "
                "PHONO3PY_GPU_BACKEND=opencl to use an OpenCL device instead."
            )
        self.cp = cp

    @property
    def xp(self):
        return self.cp

    @property
    def cuda(self):
        return self.cp

    def host(self, array):
        """Synchronize a device result at the public NumPy API boundary."""
        if isinstance(array, np.ndarray):
            return array
        return self.cp.asnumpy(array)

    def eigh(self, matrix):
        """Diagonalize FP64 real-symmetric or complex-Hermitian device matrices."""
        import cupyx

        with cupyx.errstate(linalg="raise"):
            return self.cp.linalg.eigh(matrix)

    @lru_cache(maxsize=None)
    def _raw_kernel(self, filename, name):
        code = (Path(__file__).parent / "kernels" / filename).read_text()
        return self.cp.RawKernel(code, name, options=("--std=c++11", "--fmad=false"))

    def kernel(self, filename, name):
        """Compile a packaged CUDA kernel, retaining FP64 arithmetic."""
        return self._raw_kernel(filename, name)

    def batch_size(self, bytes_per_item, maximum=128):
        """Bound a temporary batch to one quarter of currently free memory."""
        free, _ = self.cp.cuda.runtime.memGetInfo()
        return max(1, min(maximum, free // 4 // max(1, bytes_per_item)))

    def free_bytes(self):
        return self.cp.cuda.runtime.memGetInfo()[0]

    def report_devices(self, stage, device_ids, note=""):
        runtime = self.cp.cuda.runtime
        labels = []
        for device in device_ids:
            name = runtime.getDeviceProperties(device)["name"].decode()
            labels.append(f"GPU {device} ({name})")
        print(f"phono3py-gpu: {stage}: {', '.join(labels)}{note}", flush=True)

    def device_count(self):
        return self.cp.cuda.runtime.getDeviceCount()

    def current_device(self):
        return self.cp.cuda.runtime.getDevice()

    def use_device(self, device):
        self.cp.cuda.Device(device).use()

    def synchronize(self):
        self.cp.cuda.get_current_stream().synchronize()


_backends = {}


def _make_backend(name):
    if name == "cuda":
        return CudaBackend()
    if name == "opencl":
        return OpenCLBackend()
    raise ValueError("PHONO3PY_GPU_BACKEND must be auto, cuda or opencl.")


def backend():
    """Return the lazily initialized GPU backend selected by the environment."""
    if "current" not in _backends:
        import os

        name = os.environ.get("PHONO3PY_GPU_BACKEND", "auto").strip().lower()
        if name == "auto":
            errors = []
            selected = None
            for candidate in ("cuda", "opencl"):
                try:
                    selected = _make_backend(candidate)
                    break
                except (ImportError, RuntimeError) as exc:
                    errors.append(f"{candidate}: {exc}")
            if selected is None:
                raise RuntimeError(
                    "phono3py-gpu found no usable GPU backend ("
                    + "; ".join(errors)
                    + ")."
                )
        else:
            selected = _make_backend(name)
        _backends["current"] = selected
    return _backends["current"]


def reset_backend():
    """Drop the cached backend (used by tests that change the environment)."""
    _backends.pop("current", None)


def backend_name():
    return backend().kind


def xp():
    """Return the array module of the active backend (CuPy or NumPy)."""
    return backend().xp


def cuda():
    """Return CuPy for CUDA-only code paths."""
    module = backend().cuda
    if module is None:
        raise RuntimeError("This operation requires the CUDA backend.")
    return module


def host(array):
    """Synchronize a device result at the public NumPy API boundary."""
    return backend().host(array)


def eigh(matrix):
    """Diagonalize FP64 real-symmetric or complex-Hermitian matrices."""
    return backend().eigh(matrix)


def kernel(filename, name):
    """Return a launcher for a packaged kernel in the active backend."""
    return backend().kernel(filename, name)


def batch_size(bytes_per_item, maximum=128):
    """Bound a temporary batch to one quarter of currently free memory."""
    return backend().batch_size(bytes_per_item, maximum=maximum)


def free_bytes():
    """Return currently available device memory in bytes."""
    return backend().free_bytes()


def report_devices(stage, device_ids, note=""):
    backend().report_devices(stage, device_ids, note=note)


def devices():
    """Return the visible device indices of the active backend."""
    return list(range(backend().device_count()))


def current_device():
    return backend().current_device()


def use_device(device):
    backend().use_device(device)


def synchronize():
    backend().synchronize()
