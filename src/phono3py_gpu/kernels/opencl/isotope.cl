// Accumulate Tamura overlaps only at nonzero integration weights.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

__kernel void weighted_overlap(
    __global double* weights, __global const double2* e0,
    __global const double2* eigenvectors, __global const double* frequencies,
    __global const long* grid_points, __global const double* mass_variances,
    int nq, int nb0, int nb, double cutoff) {
    long index = (long)get_global_id(0);
    if (index >= (long)nq * nb0 * nb) return;
    int b = (int)(index % nb), a = (int)((index / nb) % nb0);
    long q = grid_points[index / (nb0 * nb)];
    double weight = weights[index];
    weights[index] = 0.;
    if (weight == 0. || frequencies[q * nb + b] < cutoff) return;
    double strength = 0.;
    for (int atom = 0; atom < nb / 3; ++atom) {
        double variance = mass_variances[atom];
        if (variance == 0.) continue;
        double re = 0., im = 0.;
        for (int cart = 0; cart < 3; ++cart) {
            int row = atom * 3 + cart;
            double2 x = e0[row * nb0 + a];
            double2 y = eigenvectors[(q * nb + row) * nb + b];
            re += x.s0 * y.s0 + x.s1 * y.s1;
            im += x.s0 * y.s1 - x.s1 * y.s0;
        }
        strength += variance * (re * re + im * im);
    }
    weights[index] = weight * strength;
}
