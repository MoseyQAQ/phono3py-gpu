"""GPU transport plugin; registration does not initialize CUDA."""

from importlib.metadata import version

__version__ = version("phono3py-gpu")


def register():
    """Register GPU calculators and the CPU-only geometry initialization hook."""
    from phono3py.conductivity.factory import _REGISTRY

    from phono3py_gpu.factory import make_lbte, make_rta
    from phono3py_gpu.initialization import install

    install()
    _REGISTRY["gpu-rta"] = make_rta
    _REGISTRY["gpu-lbte"] = make_lbte
    _REGISTRY["wte-gpu-rta"] = lambda pp, config: make_rta(pp, config, wte=True)
    _REGISTRY["wte-gpu-lbte"] = lambda pp, config: make_lbte(pp, config, wte=True)
