// Each work item owns all six permutations of one unordered (atom, direction) triplet.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

inline long fc3_index(int a, int b, int c, int i, int j, int k, int n) {
    return (((long)a * n + b) * n + c) * 27 + (i * 3 + j) * 3 + k;
}

__kernel void cutoff_average(
    __global double* fc3, __global const char* done, int n, long size) {
    long t = (long)get_global_id(0);
    if (t >= size) return;
    int k = (int)(t % 3), j = (int)(t / 3 % 3), i = (int)(t / 9 % 3);
    int c = (int)(t / 27 % n), b = (int)(t / (27L * n) % n);
    int a = (int)(t / (27L * n * n));
    if (3 * a + i > 3 * b + j || 3 * b + j > 3 * c + k) return;
    long indices[6] = {
        fc3_index(a, b, c, i, j, k, n), fc3_index(c, a, b, k, i, j, n),
        fc3_index(b, c, a, j, k, i, n), fc3_index(a, c, b, i, k, j, n),
        fc3_index(b, a, c, j, i, k, n), fc3_index(c, b, a, k, j, i, n)};
    long pairs[6] = {
        (long)a * n + b, (long)c * n + a, (long)b * n + c,
        (long)a * n + c, (long)b * n + a, (long)c * n + b};
    double value = 0.0;
    int count = 0;
    for (int p = 0; p < 6; ++p) {
        int weight = done[pairs[p]];
        value += fc3[indices[p]] * weight;
        count += weight;
    }
    value = count ? value / count : 0.0;
    for (int p = 0; p < 6; ++p) fc3[indices[p]] = value;
}
