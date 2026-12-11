// Each thread owns all six permutations of one unordered (atom, direction) triplet.
__device__ long long fc3_index(int a, int b, int c, int i, int j, int k, int n) {
    return (((long long)a * n + b) * n + c) * 27 + (i * 3 + j) * 3 + k;
}

extern "C" __global__ void cutoff_average(
    double* fc3, const signed char* done, int n, long long size) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= size) return;
    int k = t % 3, j = t / 3 % 3, i = t / 9 % 3;
    int c = t / 27 % n, b = t / (27LL * n) % n, a = t / (27LL * n * n);
    if (3 * a + i > 3 * b + j || 3 * b + j > 3 * c + k) return;
    long long indices[6] = {
        fc3_index(a, b, c, i, j, k, n), fc3_index(c, a, b, k, i, j, n),
        fc3_index(b, c, a, j, k, i, n), fc3_index(a, c, b, i, k, j, n),
        fc3_index(b, a, c, j, i, k, n), fc3_index(c, b, a, k, j, i, n)};
    long long pairs[6] = {
        (long long)a * n + b, (long long)c * n + a, (long long)b * n + c,
        (long long)a * n + c, (long long)b * n + a, (long long)c * n + b};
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
