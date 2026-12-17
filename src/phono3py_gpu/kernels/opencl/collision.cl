// Each work item owns one symmetric pair in either row- or column-major storage.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void symmetrize_collision(__global double* matrix, int n) {
    long index = (long)get_global_id(0);
    if (index >= (long)n * n) return;
    int row = (int)(index / n), column = (int)(index % n);
    if (row >= column) return;
    long transposed = (long)column * n + row;
    double mean = (matrix[index] + matrix[transposed]) / 2;
    matrix[index] = mean;
    matrix[transposed] = mean;
}
