// Only the first band owns each group, so in-place reduction has no write races.
template <typename T, bool minimum>
__device__ void reduce_groups(T* values, const long long* ids, long long size,
                              int nb, long long inner, long long batch_stride,
                              int batches) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;
    int band = (index / inner) % nb;
    int batch = (index / batch_stride) % batches;
    const long long* groups = ids + (long long)batch * nb;
    if (groups[band] != band) return;
    int end = band + 1;
    while (end < nb && groups[end] == band) ++end;
    if (end == band + 1) return;
    T result = values[index];
    for (int b = band + 1; b < end; ++b) {
        T value = values[index + (b - band) * inner];
        if (minimum) result = value < result ? value : result;
        else result += value;
    }
    if (!minimum) result /= end - band;
    for (int b = band; b < end; ++b)
        values[index + (b - band) * inner] = result;
}

extern "C" __global__ void average_groups(
    double* values, const long long* ids, long long size, int nb,
    long long inner, long long batch_stride, int batches) {
    reduce_groups<double, false>(values, ids, size, nb, inner, batch_stride, batches);
}

extern "C" __global__ void minimum_groups(
    signed char* values, const long long* ids, long long size, int nb,
    long long inner, long long batch_stride, int batches) {
    reduce_groups<signed char, true>(values, ids, size, nb, inner, batch_stride, batches);
}
