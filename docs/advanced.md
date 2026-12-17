# Troubleshooting and advanced usage

[English README](../README.md) | [中文 README](../README_CN.md)

## GPU not detected

CUDA runtime libraries, including NVRTC, must match the selected CuPy package and be available to the Python process. On a cluster, load the appropriate CUDA environment before starting a calculation. Check that CuPy can see your allocated GPUs:

```bash
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
```

The OpenCL backend requires PyOpenCL and a device with FP64 (`cl_khr_fp64`). Check that PyOpenCL finds an FP64 device:

```bash
python -c "import pyopencl as cl; print([(d.name, bool(d.double_fp_config)) for p in cl.get_platforms() for d in p.get_devices()])"
```

The active backend is selected by `PHONO3PY_GPU_BACKEND`: `auto` (default) tries CUDA and then OpenCL, `cuda` requires CUDA, and `opencl` requires OpenCL.

If `GPU` or `WTE-GPU` is not recognized, confirm that the CLI and Python use the environment where the plugin is installed. Calling the following explicitly reports registration errors:

```python
import phono3py_gpu

phono3py_gpu.register()
```

## Why is only one GPU doing the work?

With CUDA, the following settings use only the primary GPU for scattering, even when several GPUs are selected. A message is shown when logging is enabled:

- RTA: `read_gamma`, full/average/constant-average interaction strengths, reading or writing interaction strengths, and detailed gamma output.
- LBTE: full interaction strengths, reading interaction strengths, and per-q callbacks, including collision or interaction-strength output.
- Both: an explicit NAC q direction.

The worker count is also limited to the number of q-point task groups. A single
group runs directly on the primary GPU without starting workers.

## OpenCL backend

The OpenCL backend runs all four transport methods on one OpenCL 1.2 device
with FP64 support. Device arrays are NumPy host arrays. Each kernel launch
stages its buffers on the device and copies modified outputs back, and dense
linear algebra (eigendecompositions and matrix products) runs through NumPy on
the host. Scripts that work with the CUDA backend can select OpenCL with:

```bash
PHONO3PY_GPU_BACKEND=opencl phono3py --br --tt GPU --mesh 9 9 9 --ts 300
```

Set `PHONO3PY_GPU_OPENCL_DEVICE` to a device index or a substring of its name to
pick a device; without it, an FP64 GPU is preferred, then an FP64 CPU.

The OpenCL backend always uses a single device. The multi-GPU worker processes,
the distributed `mg` LBTE solver, and the optional FC3 cutoff fast path require
CUDA. For large LBTE collision matrices, the OpenCL backend diagonalizes on the
host with NumPy, so the matrix and its eigenvectors must fit in host memory.

## Out of memory

For CUDA, each GPU worker uses a fresh Python process and its own CUDA context.
Large host arrays share a temporary snapshot through copy-on-write memory
mappings; changes to phonon or q-point state remain private. Each GPU still
needs a full device copy of the packed force constants, so adding GPUs does not
reduce per-device FC3 storage. The snapshot is removed after workers exit,
including on failure.

If you increased the [batch sizes](#performance-tuning), reduce them first. This reduces batch memory use, but does not remove the storage requirements for force constants or the LBTE collision matrix.

### LBTE memory and the optional multi-GPU solver (CUDA)

The default global LBTE solve runs on the primary GPU, even when scattering uses several GPUs. The dense collision matrix must fit in host memory, and the device also needs solver workspace.

To distribute the global LBTE solve across two GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
PHONO3PY_GPU_LBTE_SOLVER=mg \
phono3py --lbte --tt GPU --mesh 9 9 9 --ts 300
```

This requires the CUDA 12 `libcusolverMg.so.11` library to be available to the dynamic linker. Matrix storage is distributed, but each GPU also needs the workspace requested by the solver. Available memory therefore cannot be estimated by dividing the matrix size by the GPU count. Allocation failures are reported; the solver does not automatically switch to CPU execution.

The `mg` solver is optional and can be slower for small matrices. Use `PHONO3PY_GPU_LBTE_SOLVER=single` for the default solver.

Large primitive cells (at least 192 phonon branches) use triplet batches when the available GPU memory, after reserving packed force constants and phases, accommodates at least two triplets. Otherwise, the default Fourier method processes one triplet in tiles of initial branches. The available GPU memory sets the tile width. Each tile includes every final-branch pair. Explicit q symmetrization uses the full projection.

## Performance tuning

The defaults are suitable for getting started. Set these environment variables before starting a calculation:

| Variable | Default | Purpose |
|---|---|---|
| `PHONO3PY_GPU_BACKEND` | `auto` | Backend selection: `auto` (CUDA, then OpenCL), `cuda`, or `opencl`. |
| `PHONO3PY_GPU_OPENCL_DEVICE` | auto-selected | OpenCL device index or a substring of its name. |
| `PHONO3PY_GPU_Q_BATCH_SIZE` | `32` for at most 12 branches on one GPU; otherwise `1` | Maximum initial q points processed together in each worker. |
| `PHONO3PY_GPU_TRIPLET_BATCH_SIZE` | `1024` for at most 12 branches; otherwise `64` | Maximum triplets per interaction batch; available memory may reduce it. |
| `PHONO3PY_GPU_RETAIN_PP` | `0` | Set to `1` to retain the final requested q point’s interaction strengths and zero mask in host memory after GPU LBTE or WTE-LBTE. Per-q callbacks and `--write-pp` receive PP for every requested q point in either mode. |

The default saves host memory and can shorten conductivity-only runs. After GPU LBTE or WTE-LBTE, `ph3.phph_interaction.interaction_strength` and `zero_value_positions` are `None` unless retention is enabled.

Increasing batch sizes raises memory use and may not improve runtime. To try larger batches:

```bash
PHONO3PY_GPU_Q_BATCH_SIZE=8 \
PHONO3PY_GPU_TRIPLET_BATCH_SIZE=256 \
phono3py --br --tt GPU --mesh 9 9 9 --ts 300
```

## Installation and compatibility

Package version requirements are listed in [pyproject.toml](../pyproject.toml). For CuPy setup, see the [installation guide](https://docs.cupy.dev/en/stable/install.html). The OpenCL backend is installed with the `opencl` extra (`pip3 install 'phono3py-gpu[opencl]'`).

## Development

From the repository root, install the editable package and test dependencies:

```bash
pip3 install -e '.[cuda12,test]'
CUDA_VISIBLE_DEVICES=0 python -m pytest tests -q -ra
CUDA_VISIBLE_DEVICES=0,1 python -m pytest tests -q -ra
```

To test the OpenCL backend on a machine with an FP64 OpenCL device:

```bash
pip3 install -e '.[opencl,test]'
PHONO3PY_GPU_BACKEND=opencl python -m pytest tests -q -ra
```

CUDA-only tests (multiple GPUs, the distributed eigensolver, and in-place
cuSOLVER diagonalization) are skipped when CUDA is not selected.
