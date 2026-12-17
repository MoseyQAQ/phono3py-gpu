// FP64 FC3 Fourier transform kernels for OpenCL 1.2.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void phases(
    __global const double* q, __global const double* sv,
    __global const long* multi, __global double2* out,
    int na, int ns, int nq) {
    int index = (int)get_global_id(0);
    if (index >= nq * na * ns) return;
    int s = index % ns, a = (index / ns) % na, g = index / (ns * na);
    long count = multi[(s * na + a) * 2];
    long start = multi[(s * na + a) * 2 + 1];
    double re = 0., im = 0.;
    for (long v = start; v < start + count; ++v) {
        double angle = 6.2831853071795864769 *
            (q[g * 3] * sv[v * 3] + q[g * 3 + 1] * sv[v * 3 + 1] +
             q[g * 3 + 2] * sv[v * 3 + 2]);
        re += cos(angle);
        im += sin(angle);
    }
    out[index] = (double2)(re / count, im / count);
}

__kernel void transform(
    __global const double* fc, __global const long* offsets,
    __global const int* pairs, __global const char* shortest,
    __global const double2* phase, __global const long* triplets,
    __global double2* out, int na, int ns, int batch, int average, int legs) {
    long index = (long)get_global_id(0);
    long blocks = (long)na * na * na;
    long total = (long)legs * batch * blocks * 27;
    if (index >= total) return;
    int cart = (int)(index % 27);
    long atom = (index / 27) % blocks;
    long t = (index / (27 * blocks)) % batch;
    int leg = (int)(index / (27 * blocks * batch));
    int anchor = (int)(atom / (na * na));
    int qa = leg == 1 ? 0 : 1, qb = leg == 2 ? 0 : 2;
    long p1 = (triplets[t * 3 + qa] * na + anchor) * ns;
    long p2 = (triplets[t * 3 + qb] * na + anchor) * ns;
    double re = 0., im = 0.;
    for (long p = offsets[atom]; p < offsets[atom + 1]; ++p) {
        if (average && leg > 0 && shortest[p]) continue;
        double2 x = phase[p1 + pairs[p * 2]];
        double2 y = phase[p2 + pairs[p * 2 + 1]];
        double weight = (average && leg == 0 && shortest[p]) ? 3. : 1.;
        double f = fc[p * 32 + cart];
        re += ((x.s0 * y.s0 - x.s1 * y.s1) * weight) * f;
        im += ((x.s0 * y.s1 + x.s1 * y.s0) * weight) * f;
    }
    out[((long)leg * batch + t) * blocks * 27 + atom * 27 + cart] =
        (double2)(re, im);
}

inline double2 premultiply(
    double2 x, __global const double* q, __global const double* origin,
    __global const long* triplet, int a) {
    double angle = 0.;
    for (int d = 0; d < 3; ++d)
        angle += origin[a * 3 + d] *
            (q[triplet[0] * 3 + d] + q[triplet[1] * 3 + d] +
             q[triplet[2] * 3 + d]);
    double si = sin(angle * 6.2831853071795864769);
    double co = cos(angle * 6.2831853071795864769);
    return (double2)(x.s0 * co - x.s1 * si, x.s0 * si + x.s1 * co);
}

__kernel void assemble(
    __global const double2* legs, __global const double* q,
    __global const double* origin, __global const long* triplets,
    __global double2* out, int na, int batch, int average) {
    long index = (long)get_global_id(0);
    long size = (long)na * na * na * 27;
    if (index >= (long)batch * size) return;
    long t = index / size, elem = index % size, atom = elem / 27;
    int i = (int)(atom / (na * na)), j = (int)((atom / na) % na);
    int k = (int)(atom % na);
    int cart = (int)(elem % 27), l = cart / 9, m = (cart / 3) % 3;
    int n = cart % 3;
    double2 v = premultiply(legs[index], q, origin, triplets + t * 3, i);
    if (average) {
        long stride = (long)batch * size;
        double2 w = premultiply(
            legs[stride + t * size + ((j * na + i) * na + k) * 27 +
                 m * 9 + l * 3 + n],
            q, origin, triplets + t * 3, j);
        double2 z = premultiply(
            legs[2 * stride + t * size + ((k * na + j) * na + i) * 27 +
                 n * 9 + m * 3 + l],
            q, origin, triplets + t * 3, k);
        v = (double2)(((v.s0 + w.s0) + z.s0) / 3.,
                      ((v.s1 + w.s1) + z.s1) / 3.);
    }
    out[index] = v;
}

// Evaluate each requested r0 permutation directly in the final component layout.
inline double2 component_leg(
    __global const double* fc, __global const long* offsets,
    __global const int* pairs, __global const char* shortest,
    __global const double2* phase, double2 pre, int na, int ns, int i,
    int j, int k, int cart, int qj, int qk, int leg, int average) {
    long atom = ((long)i * na + j) * na + k;
    __global const double2* pj = phase + ((long)qj * na + i) * ns;
    __global const double2* pk = phase + ((long)qk * na + i) * ns;
    double re = 0., im = 0.;
    for (long p = offsets[atom]; p < offsets[atom + 1]; ++p) {
        if (average && leg && shortest[p]) continue;
        double2 x = pj[pairs[2 * p]], y = pk[pairs[2 * p + 1]];
        double w = (average && !leg && shortest[p]) ? 3. : 1.;
        double v = fc[p * 32 + cart];
        re += ((x.s0 * y.s0 - x.s1 * y.s1) * w) * v;
        im += ((x.s0 * y.s1 + x.s1 * y.s0) * w) * v;
    }
    return (double2)(re * pre.s0 - im * pre.s1,
                     re * pre.s1 + im * pre.s0);
}

__kernel void transform_components(
    __global const double* fc, __global const long* offsets,
    __global const int* pairs, __global const char* shortest,
    __global const double2* phase, __global const long* tp,
    __global const double2* pre, __global double2* out,
    int na, int ns, int average) {
    long index = (long)get_global_id(0);
    int nb = 3 * na;
    long atom = index / 32;
    int cart = (int)(index % 32);
    if (atom >= (long)na * na * na || cart >= 27) return;
    int i = (int)(atom / (na * na)), j = (int)((atom / na) % na);
    int k = (int)(atom % na);
    int l = cart / 9, m = (cart / 3) % 3, n = cart % 3;
    index = ((long)(3 * i + l) * nb + 3 * j + m) * nb + 3 * k + n;
    double2 v = component_leg(fc, offsets, pairs, shortest, phase, pre[i],
                              na, ns, i, j, k, 9 * l + 3 * m + n, tp[1],
                              tp[2], 0, average);
    if (average) {
        double2 w = component_leg(
            fc, offsets, pairs, shortest, phase, pre[j], na, ns, j, i, k,
            9 * m + 3 * l + n, tp[0], tp[2], 1, 1);
        double2 u = component_leg(
            fc, offsets, pairs, shortest, phase, pre[k], na, ns, k, j, i,
            9 * n + 3 * m + l, tp[1], tp[0], 2, 1);
        v = (double2)(((v.s0 + w.s0) + u.s0) / 3.,
                      ((v.s1 + w.s1) + u.s1) / 3.);
    }
    out[index] = v;
}

// Reuse each FC3 block across triplets; phase products are the right GEMM operand.
__kernel void phase_products(
    __global const int* pairs, __global const char* shortest,
    __global const double2* phase, __global const long* triplets,
    __global double* real, __global double* imag,
    int na, int ns, int npair, int tile, int start, int count,
    int leg, int average) {
    long index = (long)get_global_id(0);
    long size = (long)na * na * na * npair * tile;
    if (index >= size) return;
    int t = (int)(index % tile);
    long p = index / tile;
    int atom = (int)(p / npair), anchor = atom / (na * na);
    real[index] = imag[index] = 0.;
    if (t >= count || (average && leg > 0 && shortest[p])) return;
    int qa = leg == 1 ? 0 : 1, qb = leg == 2 ? 0 : 2;
    long p1 = (triplets[(start + t) * 3 + qa] * na + anchor) * ns;
    long p2 = (triplets[(start + t) * 3 + qb] * na + anchor) * ns;
    double2 x = phase[p1 + pairs[p * 2]];
    double2 y = phase[p2 + pairs[p * 2 + 1]];
    double w = average && leg == 0 && shortest[p] ? 3. : 1.;
    real[index] = (x.s0 * y.s0 - x.s1 * y.s1) * w;
    imag[index] = (x.s0 * y.s1 + x.s1 * y.s0) * w;
}

__kernel void store_gemm(
    __global const double* real, __global const double* imag,
    __global double2* legs, int atoms, int batch, int tile, int start,
    int count, int leg) {
    long index = (long)get_global_id(0);
    if (index >= (long)atoms * 27 * count) return;
    int t = (int)(index % count), cart = (int)((index / count) % 27);
    int atom = (int)(index / (count * 27));
    long src = ((long)atom * 32 + cart) * tile + t;
    long dst = (((long)leg * batch + start + t) * atoms + atom) * 27 + cart;
    legs[dst] = (double2)(real[src], imag[src]);
}
