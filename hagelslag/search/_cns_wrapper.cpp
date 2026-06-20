// ctypes wrapper around the real CompactNSearch library (extern/CompactNSearch).
//
// Exposes a *persistent* NeighborhoodSearch handle so the grid is reused across steps
// (CompactNSearch exploits temporal coherence -- only the few particles that changed
// cell are reprocessed), then extracts the unique (i<j) pair list with OpenMP. Positions
// arrive as `Real` (float unless USE_DOUBLE); the JAX side recomputes displacements and
// dist2 in its own precision, so the search only decides pair membership.
#include "CompactNSearch.h"
#include <vector>
#include <cstdlib>
#include <omp.h>

using namespace CompactNSearch;

namespace {
struct Handle {
    NeighborhoodSearch search;
    bool initialised = false;
    std::vector<std::vector<int>> ti, tj;  // reused per-thread scratch
    explicit Handle(Real r) : search(r) {}
};
}

extern "C" {

void* cns_create(Real radius) { return new Handle(radius); }
void cns_destroy(void* h) { delete static_cast<Handle*>(h); }
void cns_free(void* p) { free(p); }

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
    H->search.find_neighbors();
    PointSet const& d = H->search.point_set(0);

    const int nth = omp_get_max_threads();
    if (static_cast<int>(H->ti.size()) != nth) { H->ti.assign(nth, {}); H->tj.assign(nth, {}); }
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        std::vector<int>& vi = H->ti[t]; vi.clear();
        std::vector<int>& vj = H->tj[t]; vj.clear();
        #pragma omp for schedule(dynamic, 2048)
        for (long i = 0; i < n; ++i) {
            const std::size_t cnt = d.n_neighbors(0, static_cast<unsigned int>(i));
            for (std::size_t k = 0; k < cnt; ++k) {
                unsigned int j = d.neighbor(0, static_cast<unsigned int>(i), static_cast<unsigned int>(k));
                if (static_cast<long>(j) > i) { vi.push_back(static_cast<int>(i)); vj.push_back(static_cast<int>(j)); }
            }
        }
    }

    std::vector<long> toff(nth + 1, 0);
    for (int t = 0; t < nth; ++t) toff[t + 1] = toff[t] + static_cast<long>(H->ti[t].size());
    const long total = toff[nth];
    int* I = (int*)malloc(sizeof(int) * static_cast<size_t>(total));
    int* J = (int*)malloc(sizeof(int) * static_cast<size_t>(total));
    #pragma omp parallel
    {
        const int t = omp_get_thread_num();
        long o = toff[t];
        const long m = static_cast<long>(H->ti[t].size());
        for (long k = 0; k < m; ++k, ++o) { I[o] = H->ti[t][k]; J[o] = H->tj[t][k]; }
    }
    *out_i = I; *out_j = J;
    return total;
}

}
