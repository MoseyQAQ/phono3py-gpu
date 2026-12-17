# phono3py-gpu

[English](README.md) | 简体中文

- **phono3py 插件**，可直接沿用现有的 phono3py 工作流。
- 提供 **CUDA (CuPy) 与 OpenCL (PyOpenCL) 两种后端**，用于晶格热导率计算。
- 在 NVIDIA GPU 上通过 CUDA 支持**单卡和多卡并行**。
- **部分基准算例加速约 10–50 倍**。

## 安装

### CUDA（NVIDIA GPU）

环境要求：

- Python >=3.11
- phono3py >=4.11.0
- phonopy >=4.11.0
- phonors >=0.9.0
- CuPy >=13.6（CUDA 11：<14）
- NVIDIA GPU 及兼容的驱动
- 与 CuPy 安装包匹配的 CUDA Toolkit

先根据 CUDA 环境选择**一个**安装选项：

| CUDA Toolkit | 安装选项 |
|---|---|
| 11.2–11.8 | `cuda11` |
| 12.x | `cuda12` |
| 13.x | `cuda13` |

以下以 **CUDA 12** 为例，其他版本请替换 `cuda12`：

```bash
pip3 install 'phono3py-gpu[cuda12]'
```

若已有兼容的 CuPy，使用 `pip3 install phono3py-gpu` 即可。

也可以从源码安装：

```bash
git clone https://github.com/MoseyQAQ/phono3py-gpu.git
cd phono3py-gpu
pip3 install '.[cuda12]'
```

### OpenCL

环境要求：

- Python >=3.11
- phono3py >=4.11.0
- phonopy >=4.11.0
- phonors >=0.9.0
- PyOpenCL >=2024.1
- 支持 FP64（`cl_khr_fp64`）的 OpenCL 1.2 设备

```bash
pip3 install 'phono3py-gpu[opencl]'
```

通过 `PHONO3PY_GPU_BACKEND` 选择后端（默认为 `auto`：先尝试 CUDA，再尝试
OpenCL）。设置 `PHONO3PY_GPU_OPENCL_DEVICE` 为设备索引或设备名的一部分可指定
OpenCL 设备。OpenCL 后端只使用单个设备，数组保存在主机内存中；详见
[OpenCL 说明](docs/advanced.md#opencl-backend)。

## 快速开始

### CLI

```bash
# 在计算目录中运行，需准备好相互匹配的输入文件：
# phono3py_params.yaml：结构和超胞
# fc2.hdf5：二阶力常数
# fc3.hdf5：三阶力常数
# 输入准备方法：https://phonopy.github.io/phono3py/

# 在 300 K 下使用 GPU 运行 BTE-RTA 计算
phono3py --br --tt GPU --mesh 9 9 9 --ts 300
```

结果写入计算目录中的 `kappa-*.hdf5` 文件。

### API

```python
import phono3py

ph3 = phono3py.load(
    "phono3py_params.yaml",
    fc2_filename="fc2.hdf5",
    fc3_filename="fc3.hdf5",
)
ph3.mesh_numbers = [9, 9, 9]
ph3.init_phph_interaction()
ph3.run_thermal_conductivity(
    temperatures=[300],
    transport_type="GPU", # 关键参数
    write_kappa=True,
)
print(ph3.thermal_conductivity.kappa)
```

在已有 Python 计算中，通过 `transport_type="GPU"` 或 `"WTE-GPU"` 选择本插件。

## 支持的输运方法

| 方法 | Python `transport_type` | Python `is_LBTE` | 命令行参数 |
|---|---|---|---|
| BTE-RTA | `"GPU"` | `False`（默认） | `--br --tt GPU` |
| LBTE | `"GPU"` | `True` | `--lbte --tt GPU` |
| WTE-RTA | `"WTE-GPU"` | `False`（默认） | `--br --tt WTE-GPU` |
| WTE-LBTE | `"WTE-GPU"` | `True` | `--lbte --tt WTE-GPU` |

插件已包含 WTE 功能，无需另外安装 phono3py-wte。

两种后端均支持上表全部方法。多卡运行和分布式 `mg` LBTE 求解器仅支持 CUDA。

如果需要在 GPU LBTE 或 WTE-LBTE 结束后用 Python 读取末 q 点的三声子相互作用强度，请设置 `PHONO3PY_GPU_RETAIN_PP=1`，详见[进阶文档](docs/advanced.md#performance-tuning)。

## 使用多张 GPU

CUDA 计算使用同一台机器上所有可见的 GPU。如需指定设备，在启动前设置 `CUDA_VISIBLE_DEVICES`；例如使用 GPU 0 和 1：

```bash
CUDA_VISIBLE_DEVICES=0,1 phono3py --br --tt GPU --mesh 9 9 9 --ts 300 \
  --average-degenerate-weights --exclude-gamma-acoustic
```

只用一张卡时设置 `CUDA_VISIBLE_DEVICES=0`。同一设置也适用于 Python 脚本。LBTE 的全局求解默认仍使用一张 GPU，详见[内存要求与求解器选项](docs/advanced.md#out-of-memory)。

## 性能

CPU：AMD Ryzen Threadripper PRO 5995WX（8 线程）；GPU：NVIDIA Tesla V100（16 GB）。耗时单位为秒。

| 算例 | 声子分支 | mesh | CPU | 1 GPU | 2 GPU | 4 GPU |
|---|---:|---|---:|---:|---:|---:|
| Si · BTE-RTA | 24 | 19³ | 178.8 | 26.9 | 15.7 | 9.7 |
| AlN · BTE-RTA | 12 | 25×25×17 | 286.8 | 39.0 | 25.1 | 16.8 |
| ABO · LBTE | 60 | 6×6×5 | 301.8 | 11.9 | 10.1 | 9.3 |
| ABO · WTE-RTA | 60 | 6×6×5 | 266.2 | 9.1 | 7.5 | 6.6 |

[论文](https://arxiv.org/abs/2612.25708)中有更加详细的测试。

## 帮助与贡献

- [问题排查与进阶用法](docs/advanced.md)：GPU 识别、多卡、内存和调参。
- [phono3py 文档](https://phonopy.github.io/phono3py/)：输入准备和输运计算参数。
- [GitHub Issues](https://github.com/MoseyQAQ/phono3py-gpu/issues)：提问、报告问题或提出功能建议。

欢迎贡献代码。安装与测试方法见[开发说明](docs/advanced.md#development)。

## 引用

如果 `phono3py-gpu` 对你的研究有帮助，可以引用[我们的论文](https://arxiv.org/abs/2612.25708)。

```bibtex
@misc{li2026phono3pygpu,
  title         = {{phono3py-gpu}: {GPU}-accelerated phonon thermal
                   transport for materials screening and complex crystals},
  author        = {Denan Li and Shi Liu},
  year          = {2026},
  eprint        = {2612.25708},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  url           = {https://arxiv.org/abs/2612.25708}
}
```

## 许可与致谢

本项目采用 [BSD 3-Clause 许可证](LICENSE)。

项目基于 [phono3py](https://github.com/phonopy/phono3py)、[phonopy](https://github.com/phonopy/phonopy) 和 [phono3py-wte](https://github.com/MSimoncelli/phono3py-wte)。相应声明保存在 [LICENSE.phono3py](LICENSE.phono3py)、[LICENSE.phonopy](LICENSE.phonopy) 和 [LICENSE.wte](LICENSE.wte) 中。
