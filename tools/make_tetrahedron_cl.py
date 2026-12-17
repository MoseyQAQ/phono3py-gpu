import re
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "src" / "phono3py_gpu" / "kernels"
source = (root / "tetrahedron.cu").read_text()
marker = "// One warp shares vertex sorting for a final-band pair across initial bands."
source = source.split(marker)[0]
source = source.replace("static __device__", "static")
source = source.replace('extern "C" __global__', "__kernel")
source = re.sub(
    r"\(long long\)blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x",
    "get_global_id(0)",
    source,
)
source = re.sub(
    r"blockIdx\.x\s*\*\s*\(long long\)blockDim\.x\s*\+\s*threadIdx\.x",
    "get_global_id(0)",
    source,
)


def add_global(match):
    head, params, tail = match.group(1), match.group(2), match.group(3)
    fixed = []
    for param in params.split(","):
        param = param.strip()
        if "*" in param and "__global" not in param and "__local" not in param:
            param = "__global " + param
        fixed.append(param)
    return head + ", ".join(fixed) + tail


source = re.sub(r"(__kernel\s+void\s+\w+\s*\()([^)]*)(\)\s*\{)", add_global, source)
source = source.replace(
    "const long long* first = vertices", "const __global long* first = vertices"
)
# Intel IGC's 64-bit integer legalization crashes on these kernels; every
# buffer touched here is bounded by device memory, so 32-bit indices suffice.
source = source.replace("long long pairs", "int pairs")
source = source.replace("long long pair", "int pair")
source = source.replace("long long size", "int size")
source = re.sub(r"long long ([ac]) = vertices\[", r"int \1 = (int)vertices[", source)
source = source.replace("(long long)", "")
source = source.replace(
    "long long idx = get_global_id(0);", "int idx = (int)get_global_id(0);"
)
source = source.replace(
    "long long index = get_global_id(0);", "int index = (int)get_global_id(0);"
)
# Intel IGC crashes code-generating a 64-bit return here; the result is only
# ever used as an int (region/center index in 0..5).
source = source.replace(
    "static int64_t sort_omegas(double v[4])", "static int sort_omegas(double v[4])"
)
source = source.replace("    int64_t i;", "    int i;")
source = source.replace("typedef long long int64_t;\n", "")
source = source.replace("int64_t", "int")
# This Intel OpenCL compiler misreads long long buffers (it loads 32-bit
# lanes); OpenCL's long is 64-bit, so use that for the 64-bit buffers.
source = source.replace("long long", "long")
lines = source.splitlines()
out = []
for line in lines:
    out.append(line)
    if line.strip() == "* Phonopy tetrahedron formulas, ported to CUDA; see LICENSE.phonopy. */":
        out.append("#pragma OPENCL EXTENSION cl_khr_fp64 : enable")
        out.append("#pragma OPENCL FP_CONTRACT OFF")
text = "\n".join(out).rstrip() + "\n"
for token in ("__device__", "__global__", "__shared__", "__syncthreads", "__shfl", "__any_sync"):
    assert token not in text, token
(root / "opencl" / "tetrahedron.cl").write_text(text, newline="\n")
print("wrote", root / "opencl" / "tetrahedron.cl", len(text), "bytes")
