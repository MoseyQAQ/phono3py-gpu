// FP64 projections for the three-phonon interaction engine.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// Compact final-band rows that have at least one nonzero integration weight.
__kernel void pack_active_bands(
    __global int* selected, __global int* pair_map,
    __global const uchar* active, int nb0, int nb) {
    int a = (int)get_global_id(0);
    if (a >= nb0) return;
    int count = 0;
    for (int b = 0; b < nb; ++b) {
        pair_map[a * nb + b] = -1;
        if (active[a * nb + b]) {
            selected[a * nb + count] = b;
            pair_map[a * nb + b] = count++;
        }
    }
    for (int b = count; b < nb; ++b) selected[a * nb + b] = -1;
}

__kernel void gather_second_leg(
    __global double2* out, __global const double2* eigenvectors,
    __global const int* selected, int nb0, int nb, int width) {
    long index = (long)get_global_id(0);
    if (index >= (long)nb0 * nb * width) return;
    int a = (int)(index / (nb * width)), j = (int)((index / width) % nb);
    int b = selected[a * nb + (int)(index % width)];
    if (b < 0) {
        out[index] = (double2)(0., 0.);
    } else {
        out[index] = eigenvectors[j * nb + b];
    }
}

__kernel void packed_projection(
    __global double* out, __global const double2* partial,
    __global const double2* eigenvectors, __global const double* freq,
    __global const long* triplet, __global const long* bands,
    __global const char* zero, __global const int* pair_map,
    int nb0, int nb, int width, double cutoff) {
    long index = (long)get_global_id(0);
    if (index >= (long)nb0 * nb * nb) return;
    int c = (int)(index % nb), b = (int)((index / nb) % nb);
    int a = (int)(index / (nb * nb));
    out[index] = 0.;
    if (zero[index]) return;
    long q0 = triplet[0], q1 = triplet[1], q2 = triplet[2];
    double f0 = freq[q0 * nb + bands[a]], f1 = freq[q1 * nb + b];
    double f2 = freq[q2 * nb + c];
    if (f0 <= cutoff || f1 <= cutoff || f2 <= cutoff) return;
    long base = ((long)a * width + pair_map[a * nb + b]) * nb;
    double re = 0., im = 0.;
    for (int k = 0; k < nb; ++k) {
        double2 x = partial[base + k];
        double2 y = eigenvectors[(q2 * nb + k) * nb + c];
        re += x.s0 * y.s0 - x.s1 * y.s1;
        im += x.s0 * y.s1 + x.s1 * y.s0;
    }
    out[index] = (re * re + im * im) / (f0 * f1 * f2);
}

// Last mode contraction: exact integration zeros never need an amplitude.
__kernel void masked_projection(
    __global double* out, __global const double2* partial,
    __global const double2* eigenvectors, __global const double* freq,
    __global const long* triplets, __global const long* bands,
    __global const char* zero, int nt, int nb0, int nb, double cutoff,
    long s0, long s1, long s2, long s3) {
    long index = (long)get_global_id(0);
    if (index >= (long)nt * nb0 * nb * nb) return;
    int c = (int)(index % nb), b = (int)((index / nb) % nb);
    int a = (int)((index / (nb * nb)) % nb0);
    int t = (int)(index / (nb0 * nb * nb));
    out[index] = 0;
    if (zero[index]) return;
    long q0 = triplets[t * 3], q1 = triplets[t * 3 + 1];
    long q2 = triplets[t * 3 + 2];
    double f0 = freq[q0 * nb + bands[a]], f1 = freq[q1 * nb + b];
    double f2 = freq[q2 * nb + c];
    if (f0 <= cutoff || f1 <= cutoff || f2 <= cutoff) return;
    long base = t * s0 + a * s1 + b * s2;
    double re = 0, im = 0;
    for (int k = 0; k < nb; ++k) {
        double2 x = partial[base + k * s3];
        double2 y = eigenvectors[(q2 * nb + k) * nb + c];
        re += x.s0 * y.s0 - x.s1 * y.s1;
        im += x.s0 * y.s1 + x.s1 * y.s0;
    }
    out[index] = (re * re + im * im) / (f0 * f1 * f2);
}

__kernel void amplitude_squared(
    __global double* out, __global const double2* amplitude,
    __global const char* zero, __global const double* f0,
    __global const double* f1, __global const double* f2,
    __global const long* bands, int nb, long size, double cutoff) {
    long i = (long)get_global_id(0);
    if (i >= size) return;
    double x = f0[bands[i / (nb * nb)]], y = f1[(i / nb) % nb];
    double z = f2[i % nb];
    if ((zero && zero[i]) || x <= cutoff || y <= cutoff || z <= cutoff) {
        out[i] = 0.;
    } else {
        double2 v = amplitude[i];
        out[i] = (v.s0 * v.s0 + v.s1 * v.s1) / (x * y * z);
    }
}
