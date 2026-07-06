// ctypes wrapper around the real CompactNSearch library (extern/CompactNSearch).
//
// Exposes a *persistent* NeighborhoodSearch handle so the grid is reused across steps
// (CompactNSearch exploits temporal coherence -- only the few particles that changed
// cell are reprocessed), then extracts the unique (i<j) pair list with OpenMP. Positions
// arrive as `Real` (float unless USE_DOUBLE); the JAX side recomputes displacements and
// dist2 in its own precision, so the search only decides pair membership.
#include "CompactNSearch.h"
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <omp.h>

using namespace CompactNSearch;

namespace {
struct Handle {
    NeighborhoodSearch search;
    bool initialised = false;
    std::vector<long> counts, offsets;
    double last_find_seconds = 0.0;
    double last_extract_seconds = 0.0;
    explicit Handle(Real r) : search(r) {}
};
}

extern "C" {

void* cns_create(Real radius) { return new Handle(radius); }
void cns_destroy(void* h) { delete static_cast<Handle*>(h); }
void cns_free(void* p) { free(p); }
int cns_max_threads() { return omp_get_max_threads(); }
double cns_last_find_seconds(void* h) { return static_cast<Handle*>(h)->last_find_seconds; }
double cns_last_extract_seconds(void* h) { return static_cast<Handle*>(h)->last_extract_seconds; }

// Update point positions (reusing the grid after the first call), run the neighbourhood
// query, and return the malloc'd unique pair arrays. Return value is the pair count.
long cns_query_pairs(void* handle, const Real* pos, long n, int** out_i, int** out_j) {
    *out_i = nullptr; *out_j = nullptr;
    Handle* H = static_cast<Handle*>(handle);
    if (n <= 0) return 0;

    if (!H->initialised) {
        H->search.add_point_set(pos, static_cast<std::size_t>(n));
        H->initialised = true;
    } else {
        H->search.resize_point_set(0, pos, static_cast<std::size_t>(n));
    }
    const double t_find0 = omp_get_wtime();
    H->search.find_neighbors();
    const double t_find1 = omp_get_wtime();
    H->last_find_seconds = t_find1 - t_find0;
    PointSet const& d = H->search.point_set(0);

    const int nth = omp_get_max_threads();
    if (static_cast<int>(H->counts.size()) != nth) {
        H->counts.assign(nth, 0);
        H->offsets.assign(nth + 1, 0);
    } else {
        std::fill(H->counts.begin(), H->counts.end(), 0);
        std::fill(H->offsets.begin(), H->offsets.end(), 0);
    }

    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        long local_count = 0;
        #pragma omp for schedule(static)
        for (long i = 0; i < n; ++i) {
            const std::size_t cnt = d.n_neighbors(0, static_cast<unsigned int>(i));
            for (std::size_t k = 0; k < cnt; ++k) {
                unsigned int j = d.neighbor(0, static_cast<unsigned int>(i), static_cast<unsigned int>(k));
                local_count += static_cast<long>(j) > i;
            }
        }
        H->counts[t] = local_count;
    }

    for (int t = 0; t < nth; ++t) H->offsets[t + 1] = H->offsets[t] + H->counts[t];
    const long total = H->offsets[nth];
    if (total <= 0) {
        H->last_extract_seconds = omp_get_wtime() - t_find1;
        return 0;
    }

    int* I = (int*)malloc(sizeof(int) * static_cast<size_t>(total));
    int* J = (int*)malloc(sizeof(int) * static_cast<size_t>(total));
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        long o = H->offsets[t];
        #pragma omp for schedule(static)
        for (long i = 0; i < n; ++i) {
            const std::size_t cnt = d.n_neighbors(0, static_cast<unsigned int>(i));
            for (std::size_t k = 0; k < cnt; ++k) {
                unsigned int j = d.neighbor(0, static_cast<unsigned int>(i), static_cast<unsigned int>(k));
                if (static_cast<long>(j) > i) {
                    I[o] = static_cast<int>(i);
                    J[o] = static_cast<int>(j);
                    ++o;
                }
            }
        }
    }
    *out_i = I; *out_j = J;
    H->last_extract_seconds = omp_get_wtime() - t_find1;
    return total;
}

}
