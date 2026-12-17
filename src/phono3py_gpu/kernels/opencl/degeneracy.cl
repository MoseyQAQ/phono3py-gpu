// Only the first band owns each group, so in-place reduction has no write races.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void average_groups(
    __global double* values, __global const long* ids, long size, int nb,
    long inner, long batch_stride, int batches) {
    long index = (long)get_global_id(0);
    if (index >= size) return;
    int band = (int)((index / inner) % nb);
    int batch = (int)((index / batch_stride) % batches);
    __global const long* groups = ids + (long)batch * nb;
    if (groups[band] != band) return;
    int end = band + 1;
    while (end < nb && groups[end] == band) ++end;
    if (end == band + 1) return;
    double result = values[index];
    for (int b = band + 1; b < end; ++b) {
        double value = values[index + (b - band) * inner];
        result += value;
    }
    result /= end - band;
    for (int b = band; b < end; ++b)
        values[index + (b - band) * inner] = result;
}

__kernel void minimum_groups(
    __global char* values, __global const long* ids, long size, int nb,
    long inner, long batch_stride, int batches) {
    long index = (long)get_global_id(0);
    if (index >= size) return;
    int band = (int)((index / inner) % nb);
    int batch = (int)((index / batch_stride) % batches);
    __global const long* groups = ids + (long)batch * nb;
    if (groups[band] != band) return;
    int end = band + 1;
    while (end < nb && groups[end] == band) ++end;
    if (end == band + 1) return;
    char result = values[index];
    for (int b = band + 1; b < end; ++b) {
        char value = values[index + (b - band) * inner];
        result = value < result ? value : result;
    }
    for (int b = band; b < end; ++b)
        values[index + (b - band) * inner] = result;
}
