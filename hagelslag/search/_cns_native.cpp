// Faithful, OpenMP-parallel port of the CompactNSearch grid query (Ihmsen et al. 2011):
// uniform grid with cell size = search radius, 27-cell stencil, exact pair list built in
// resizable per-thread vectors (so it can never overflow). Returns every unordered pair
// once. Compiled to a shared library and called from Python via ctypes; the result is
// converted to JAX arrays by the caller.
#include <vector>
#include <cmath>
#include <cstdlib>
#include <omp.h>

extern "C" {

// Builds the pair list for `n` points (row-major xyz in `pos`) within radius `h`.
// Allocates and returns the i/j/displacement/dist2 buffers via the out-pointers; the
// return value is the pair count. Caller copies them out and calls cns_free on each.
long cns_build_pairs(const double* pos, long n, double h,
                     int** out_i, int** out_j, double** out_disp, double** out_dist2) {
    *out_i = nullptr; *out_j = nullptr; *out_disp = nullptr; *out_dist2 = nullptr;
    if (n <= 0) return 0;
    const double h2 = h * h;

    double mn[3] = {1e300, 1e300, 1e300};
    for (long p = 0; p < n; ++p)
        for (int d = 0; d < 3; ++d) { double v = pos[3 * p + d]; if (v < mn[d]) mn[d] = v; }
    const double inv = 1.0 / h;

    std::vector<int> cx(n), cy(n), cz(n);
    int dimx = 1, dimy = 1, dimz = 1;
    for (long p = 0; p < n; ++p) {
        int a = (int)std::floor((pos[3 * p + 0] - mn[0]) * inv);
        int b = (int)std::floor((pos[3 * p + 1] - mn[1]) * inv);
        int c = (int)std::floor((pos[3 * p + 2] - mn[2]) * inv);
        cx[p] = a; cy[p] = b; cz[p] = c;
        if (a + 1 > dimx) dimx = a + 1;
        if (b + 1 > dimy) dimy = b + 1;
        if (c + 1 > dimz) dimz = c + 1;
    }
    const long ncell = (long)dimx * dimy * dimz;

    // Counting sort of particle ids into per-cell CSR runs (the paper's index sort).
    std::vector<long> cell_start(ncell + 1, 0);
    std::vector<long> cid(n);
    for (long p = 0; p < n; ++p) {
        long c = (long)cx[p] + (long)dimx * ((long)cy[p] + (long)dimy * cz[p]);
        cid[p] = c; cell_start[c + 1]++;
    }
    for (long c = 0; c < ncell; ++c) cell_start[c + 1] += cell_start[c];
    std::vector<int> sorted(n);
    { std::vector<long> cur(cell_start.begin(), cell_start.end());
      for (long p = 0; p < n; ++p) sorted[cur[cid[p]]++] = (int)p; }

    const int nth = omp_get_max_threads();
    std::vector<std::vector<int>> ti(nth), tj(nth);
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        std::vector<int>& vi = ti[t];
        std::vector<int>& vj = tj[t];
        vi.reserve((size_t)(n / nth) * 16 + 64);
        vj.reserve((size_t)(n / nth) * 16 + 64);
        #pragma omp for schedule(dynamic, 2048)
        for (long p = 0; p < n; ++p) {
            const int ax = cx[p], ay = cy[p], az = cz[p];
            const double px = pos[3 * p], py = pos[3 * p + 1], pz = pos[3 * p + 2];
            for (int dz = -1; dz <= 1; ++dz) { int bz = az + dz; if (bz < 0 || bz >= dimz) continue;
            for (int dy = -1; dy <= 1; ++dy) { int by = ay + dy; if (by < 0 || by >= dimy) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                long lin = (long)dx + (long)dimx * ((long)dy + (long)dimy * dz);
                if (lin < 0) continue;                       // forward half of the stencil
                int bx = ax + dx; if (bx < 0 || bx >= dimx) continue;
                long c = (long)bx + (long)dimx * ((long)by + (long)dimy * bz);
                for (long s = cell_start[c]; s < cell_start[c + 1]; ++s) {
                    int q = sorted[s];
                    if (lin == 0 && q <= (int)p) continue;   // self cell: keep p<q only
                    double rx = px - pos[3 * q], ry = py - pos[3 * q + 1], rz = pz - pos[3 * q + 2];
                    double d2 = rx * rx + ry * ry + rz * rz;
                    if (d2 < h2) { vi.push_back((int)p); vj.push_back(q); }
                }
            }}}
        }
    }

    std::vector<long> toff(nth + 1, 0);
    for (int t = 0; t < nth; ++t) toff[t + 1] = toff[t] + (long)ti[t].size();
    const long total = toff[nth];
    int* I = (int*)malloc(sizeof(int) * (size_t)total);
    int* J = (int*)malloc(sizeof(int) * (size_t)total);
    double* D = (double*)malloc(sizeof(double) * 3 * (size_t)total);
    double* DD = (double*)malloc(sizeof(double) * (size_t)total);
    // Parallel merge: each thread owns a contiguous output block, and the displacement
    // is computed here (not in the query loop) so the hot loop only pushes indices.
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        long o = toff[t];
        const long m = (long)ti[t].size();
        for (long k = 0; k < m; ++k, ++o) {
            int a = ti[t][k], b = tj[t][k];
            I[o] = a; J[o] = b;
            double rx = pos[3 * a] - pos[3 * b], ry = pos[3 * a + 1] - pos[3 * b + 1], rz = pos[3 * a + 2] - pos[3 * b + 2];
            D[3 * o] = rx; D[3 * o + 1] = ry; D[3 * o + 2] = rz; DD[o] = rx * rx + ry * ry + rz * rz;
        }
    }
    *out_i = I; *out_j = J; *out_disp = D; *out_dist2 = DD;
    return total;
}

void cns_free(void* p) { free(p); }

}
