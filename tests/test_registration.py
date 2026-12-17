"""Importing the plugin must not import a device runtime or acquire a context."""

import os
import subprocess
import sys


def test_registration_without_gpu():
    code = """
import sys
from phono3py.conductivity.factory import _REGISTRY
from phono3py.phonon3.interaction import Interaction
import phono3py_gpu
from phono3py_gpu.initialization import all_shortest, reference_all_shortest
from phono3py_gpu.fc3 import drift_fc3, reference_drift, constrained_fc2
from phono3py.phonon3 import fc3
from phono3py.phonon3.fc3 import get_drift_fc3
assert {"gpu-rta", "gpu-lbte", "wte-gpu-rta", "wte-gpu-lbte"} <= _REGISTRY.keys()
phono3py_gpu.register()
phono3py_gpu.register()
assert Interaction._get_all_shortest is all_shortest
assert reference_all_shortest is not all_shortest
assert fc3._get_constrained_fc2 is constrained_fc2
assert fc3.get_drift_fc3 is get_drift_fc3 is drift_fc3
assert reference_drift is not drift_fc3
assert "cupy" not in sys.modules
assert "pyopencl" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
