// FP64 three-phonon reductions in the upstream band and channel order.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void linewidth(
    __global double* out, __global const double* strength,
    __global const double* g, __global const double* freq,
    __global const double* occupation, __global const long* triplets,
    int nt, int nb0, int nb, double cutoff, double unit) {
    long index = (long)get_global_id(0);
    long size = (long)nt * nb0 * nb * nb;
    if (index >= size) return;
    int k = (int)(index % nb), j = (int)((index / nb) % nb);
    int t = (int)(index / (nb0 * nb * nb));
    long q1 = triplets[3 * t + 1] * nb + j, q2 = triplets[3 * t + 2] * nb + k;
    double value = 0;
    if (freq[q1] > cutoff && freq[q2] > cutoff) {
        double n1 = occupation[q1], n2 = occupation[q2];
        value = strength[index] * ((n1 + n2 + 1) * g[index] +
                                   (n1 - n2) * g[size + index]) * unit;
    }
    out[index] = value;
}

// Reduce both q1/q2 orientations once per irreducible triplet. The symmetry
// rotations reuse these values instead of replicating a four-index tensor.
__kernel void collision_reduce(
    __global double* out, __global const double* strength,
    __global const double* g, __global const double* inv_sinh,
    __global const long* triplets, int nt, int nb0, int nb, double unit) {
    long index = (long)get_global_id(0);
    long size = (long)nt * nb0 * nb;
    if (index >= 2 * size) return;
    int j = (int)(index % nb), b = (int)((index / nb) % nb0);
    int t = (int)((index / (nb * nb0)) % nt);
    int swapped = (int)(index / size);
    long partner = triplets[3 * t + (swapped ? 1 : 2)];
    long base = ((long)t * nb0 + b) * nb * nb;
    double value = 0;
    for (int k = 0; k < nb; ++k) {
        long p = base + (swapped ? k * nb + j : j * nb + k);
        value += strength[p] * g[p] * inv_sinh[partner * nb + k];
    }
    out[index] = value * unit;
}

// One work item owns each output element: no atomics or duplicated rotations.
__kernel void collision_rows(
    __global double* row, __global const double* reduced,
    __global const long* triplet_index, __global const char* swapped,
    __global const double* rotations, int nt, int nb0, int nb, int ni,
    int nr, int start, int nc, int nq) {
    long index = (long)get_global_id(0);
    long size = (long)nq * nb0 * nc * ni * nb * nc;
    if (index >= size) return;
    long rest = index;
    int c = (int)(rest % nc); rest /= nc;
    int j = (int)(rest % nb); rest /= nb;
    int i = (int)(rest % ni); rest /= ni;
    int a = (int)(rest % nc), b = (int)((rest / nc) % nb0);
    int q = (int)(rest / (nc * nb0));
    double value = 0;
    for (int r = 0; r < nr; ++r) {
        long target = ((long)q * ni + i) * nr + r;
        long t = triplet_index[target] - start;
        if (t < 0 || t >= nt) continue;
        long p = (((long)swapped[target] * nt + t) * nb0 + b) * nb + j;
        value += reduced[p] * (nc == 1 ? 1.0 : rotations[r * 9 + a * 3 + c]);
    }
    row[index] += value;
}

// Each q and initial branch owns its sum; interleaved triplets retain their
// original order within q. No floating-point atomics are needed.
__kernel void sum_by_q(
    __global double* out, __global const double* values,
    __global const long* multiplicity, __global const long* owner,
    __global const char* normal, int nt, int nb0, int nq, int channels) {
    int index = (int)get_global_id(0);
    if (index >= channels * nq * nb0) return;
    int b = index % nb0, q = (index / nb0) % nq;
    int channel = index / (nb0 * nq);
    double value = 0;
    for (int t = 0; t < nt; ++t) {
        if (owner[t] != q) continue;
        if (channel == 1 && !normal[t]) continue;
        if (channel == 2 && normal[t]) continue;
        value += values[(long)t * nb0 + b] * multiplicity[t];
    }
    out[index] += value;
}
