"""OpenCL 1.2 backend for the device-agnostic kernels.

Arrays stay in host NumPy memory.  Every kernel launch stages its buffers on
the selected OpenCL device, waits for completion and copies modified outputs
back, so the solvers can share one array-abstraction with the CUDA backend.
Dense linear algebra runs through NumPy.  FP64 (``cl_khr_fp64``) is required.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np


def _split_params(text):
    params, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            params.append(text[start:index].strip())
            start = index + 1
    tail = text[start:].strip()
    if tail:
        params.append(tail)
    return params


class OpenCLBackend:
    """Host NumPy arrays backed by OpenCL 1.2 kernel launches."""

    kind = "opencl"

    def __init__(self):
        try:
            import pyopencl as cl
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "PyOpenCL is required for the OpenCL backend. Install the "
                "optional extra with: pip install 'phono3py-gpu[opencl]'."
            ) from exc
        self.cl = cl
        candidates = []
        try:
            platforms = cl.get_platforms()
        except Exception as exc:
            raise RuntimeError(f"Failed to query OpenCL platforms: {exc}") from exc
        for platform in platforms:
            try:
                devices = platform.get_devices()
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to query OpenCL devices on '{platform.name}': {exc}"
                ) from exc
            for device in devices:
                candidates.append((platform, device))
        if not candidates:
            raise RuntimeError("No OpenCL devices are available.")
        platform, device = self._select_device(candidates)
        if not int(device.double_fp_config):
            raise RuntimeError(
                f"OpenCL device '{device.name}' does not support FP64 "
                "(cl_khr_fp64), which phono3py-gpu requires."
            )
        self.platform = platform
        self.device = device
        self.is_gpu = bool(device.type & cl.device_type.GPU)
        try:
            self.context = cl.Context([device])
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create an OpenCL context on '{device.name}': {exc}"
            ) from exc
        self.queue = cl.CommandQueue(self.context)
        self._programs = {}
        self._launchers = {}
        self._signatures = {}

    def _select_device(self, candidates):
        cl = self.cl
        request = os.environ.get("PHONO3PY_GPU_OPENCL_DEVICE")
        if request:
            request = request.strip()
            if request.isdigit():
                index = int(request)
                if index >= len(candidates):
                    raise RuntimeError(
                        f"PHONO3PY_GPU_OPENCL_DEVICE={index} is out of range; "
                        f"found {len(candidates)} OpenCL device(s)."
                    )
                return candidates[index]
            matches = [
                item for item in candidates if request.lower() in item[1].name.lower()
            ]
            if not matches:
                names = ", ".join(device.name for _, device in candidates)
                raise RuntimeError(
                    f"No OpenCL device matches '{request}'. Available: {names}."
                )
            return matches[0]
        ordered = sorted(
            candidates,
            key=lambda item: (
                not bool(item[1].double_fp_config),
                not bool(item[1].type & cl.device_type.GPU),
            ),
        )
        return ordered[0]

    @property
    def xp(self):
        return np

    @property
    def cuda(self):
        return None

    def host(self, array):
        return array

    def eigh(self, matrix):
        return np.linalg.eigh(matrix)

    def _source_path(self, filename):
        return (
            Path(__file__).parent / "kernels" / "opencl" / (Path(filename).stem + ".cl")
        )

    def _source(self, filename):
        path = self._source_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"OpenCL kernel source not found: {path}")
        return path.read_text()

    def _signature(self, filename, name):
        key = (filename, name)
        if key not in self._signatures:
            source = self._source(filename)
            match = re.search(
                r"\b__kernel\s+void\s+" + re.escape(name) + r"\s*\((.*?)\)",
                source,
                re.S,
            )
            if match is None:
                raise KeyError(f"OpenCL kernel '{name}' was not found in {filename}.")
            params = []
            for param in _split_params(match.group(1)):
                pointer = "*" in param
                const = pointer and re.search(r"\bconst\b", param) is not None
                params.append((pointer, const))
            self._signatures[key] = params
        return self._signatures[key]

    def _program(self, filename):
        if filename not in self._programs:
            source = self._source(filename)
            program = self.cl.Program(self.context, source)
            program.build(options=["-cl-std=CL1.2"])
            self._programs[filename] = program
        return self._programs[filename]

    def kernel(self, filename, name):
        """Return a launcher accepting (grid, block, args) with 1D sizes."""
        key = (filename, name)
        if key in self._launchers:
            return self._launchers[key]
        signature = self._signature(filename, name)
        program = self._program(filename)
        try:
            function = getattr(program, name)
        except (KeyError, AttributeError) as exc:
            raise KeyError(
                f"OpenCL kernel '{name}' was not found in {filename}."
            ) from exc

        def launch(grid, block, args):
            self._launch(function, signature, filename, name, grid, block, args)

        self._launchers[key] = launch
        return launch

    @staticmethod
    def _null_pointer(arg):
        if arg is None:
            return True
        if isinstance(arg, np.generic):
            if np.issubdtype(arg.dtype, np.integer) and int(arg) == 0:
                return True
        if isinstance(arg, int) and not isinstance(arg, bool) and arg == 0:
            return True
        return False

    @staticmethod
    def _scalar(arg):
        if isinstance(arg, np.generic):
            return arg
        if isinstance(arg, bool):
            return np.bool_(arg)
        if isinstance(arg, int):
            return np.int64(arg)
        if isinstance(arg, float):
            return np.float64(arg)
        raise TypeError(f"Unsupported OpenCL kernel scalar argument: {type(arg)}")

    def _launch(self, function, signature, filename, name, grid, block, args):
        if len(grid) != 1 or len(block) != 1:
            raise ValueError(
                "The OpenCL backend only supports one-dimensional kernel launches."
            )
        grid, block = int(grid[0]), int(block[0])
        if grid < 1 or block < 1:
            raise ValueError("Kernel grid and block sizes must be positive.")
        if len(args) != len(signature):
            raise ValueError(
                f"OpenCL kernel {name!r} ({filename}) expects {len(signature)} "
                f"arguments, got {len(args)}."
            )
        buffers, order, prepared = {}, [], []
        for (pointer, const), arg in zip(signature, args):
            if not pointer:
                prepared.append(self._scalar(arg))
                continue
            if self._null_pointer(arg):
                prepared.append(None)
                continue
            if not isinstance(arg, np.ndarray):
                raise TypeError(
                    f"OpenCL kernel {name!r} argument must be a NumPy array or "
                    f"NULL pointer, got {type(arg)}."
                )
            entry = buffers.get(id(arg))
            if entry is None:
                contiguous = np.ascontiguousarray(arg)
                buffer = self.cl.Buffer(
                    self.context,
                    self.cl.mem_flags.READ_WRITE | self.cl.mem_flags.COPY_HOST_PTR,
                    hostbuf=contiguous,
                )
                entry = [arg, buffer, not const]
                buffers[id(arg)] = entry
                order.append(entry)
            elif not const:
                entry[2] = True
            prepared.append(entry[1])
        function(self.queue, (grid * block,), (block,), *prepared)
        self.queue.finish()
        for original, buffer, write in order:
            if not write:
                continue
            if not original.flags.writeable:
                raise ValueError(
                    f"OpenCL kernel {name!r} writes to a read-only NumPy array."
                )
            result = np.empty(original.shape, dtype=original.dtype)
            self.cl.enqueue_copy(self.queue, result, buffer)
            self.queue.finish()
            original[...] = result

    def batch_size(self, bytes_per_item, maximum=128):
        return max(
            1, min(maximum, self.free_bytes() // 4 // max(1, int(bytes_per_item)))
        )

    def free_bytes(self):
        return int(self.device.global_mem_size)

    def report_devices(self, stage, device_ids, note=""):
        label = "GPU" if self.is_gpu else "CPU"
        labels = [f"{label} {device} ({self.device.name})" for device in device_ids]
        print(f"phono3py-gpu: {stage}: {', '.join(labels)}{note}", flush=True)

    def device_count(self):
        return 1

    def current_device(self):
        return 0

    def use_device(self, device):
        if device != 0:
            raise RuntimeError("The OpenCL backend uses a single device.")

    def synchronize(self):
        self.queue.finish()
