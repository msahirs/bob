
#include <CompactNSearch>
#include "../extern/libmorton/libmorton/include/morton.h"

#include <iostream>
#include <numeric>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <algorithm>
#include <parallel/algorithm>
#include <omp.h>


namespace CompactNSearch
{
namespace
{
// Determines Morten value according to z-curve.
inline uint_fast64_t
z_value(HashKey const& key)
{
	return morton3D_64_encode(
			static_cast<uint_fast32_t>(static_cast<int64_t>(key.k[0]) -
									  (std::numeric_limits<int>::lowest() + 1)),
			static_cast<uint_fast32_t>(static_cast<int64_t>(key.k[1]) -
									  (std::numeric_limits<int>::lowest() + 1)),
			static_cast<uint_fast32_t>(static_cast<int64_t>(key.k[2]) -
									  (std::numeric_limits<int>::lowest() + 1))
	);
}
}


NeighborhoodSearch::NeighborhoodSearch(Real r, bool erase_empty_cells)
	: m_r2(r * r), m_inv_cell_size(static_cast<Real>(1.0 / r))
	, m_erase_empty_cells(erase_empty_cells)
	, m_initialized(false)
{
	if (r <=  0.0)
	{
		std::cerr << "WARNING: Neighborhood search may not be initialized with a zero or negative"
			<< " search radius. This may lead to unexpected behavior." << std::endl;
	}
}

// Computes triple index to a world space position x.
HashKey
NeighborhoodSearch::cell_index(Real const* x) const
{
	HashKey ret;
	for (unsigned int i = 0; i < 3; ++i)
	{
		if (x[i] >= 0.0) ret.k[i] = static_cast<int>(m_inv_cell_size * x[i]);
		else ret.k[i] = static_cast<int>(m_inv_cell_size * x[i]) - 1;
	}
	return ret;
}

// Determines permutation table for point array.
void
NeighborhoodSearch::z_sort()
{
	for (PointSet& d : m_point_sets)
	{
		d.m_sort_table.resize(d.n_points());
		#pragma omp parallel for schedule(static)
		for (std::size_t i = 0; i < d.m_sort_table.size(); ++i)
			d.m_sort_table[i] = static_cast<unsigned int>(i);

		__gnu_parallel::sort(d.m_sort_table.begin(), d.m_sort_table.end(),
			[&](unsigned int a, unsigned int b)
		{
			return z_value(cell_index(d.point(a))) < z_value(cell_index(d.point(b)));
		});
	}
	m_initialized = false;
}


// Build hash table and entry array from scratch.
void
NeighborhoodSearch::init()
{
	m_entries.clear();
	m_map.clear();

	// Determine existing entries.
	std::vector<HashKey> temp_keys;
	for (unsigned int j = 0; j < m_point_sets.size(); ++j)
	{
		PointSet& d = m_point_sets[j];
		d.m_locks.resize(m_point_sets.size());
		for (auto& l : d.m_locks)
			l.resize(d.n_points());
		for (unsigned int i = 0; i < d.n_points(); i++)
		{
			HashKey const& key = cell_index(d.point(i));
			d.m_keys[i] = d.m_old_keys[i] = key;

			auto it = m_map.find(key);
			if (it == m_map.end())
			{
				m_entries.push_back({{ j, i }});
				if (m_activation_table.is_searching_neighbors(j))
					m_entries.back().n_searching_points++;
				temp_keys.push_back(key);
				m_map[key] = static_cast<unsigned int>(m_entries.size() - 1);
			}
			else
			{
				m_entries[it->second].add({j, i});
				if (m_activation_table.is_searching_neighbors(j))
					m_entries[it->second].n_searching_points++;
			}
		}
	}

	m_map.clear();
	for (unsigned int i = 0; i < m_entries.size(); ++i)
	{
		m_map.emplace(temp_keys[i], i);
	}

	m_initialized = true;
}


void
NeighborhoodSearch::resize_point_set(unsigned int index, Real const* x, std::size_t size)
{
	PointSet& point_set = m_point_sets[index];
	std::size_t old_size = point_set.n_points();

	if (!m_initialized)
	{
		throw NeighborhoodSearchNotInitialized{};
	}

	// Delete old entries. (Shrink)
	if (old_size > size)
	{
		std::vector<unsigned int> to_delete;
		if (m_erase_empty_cells)
		{
			to_delete.reserve(m_entries.size());
		}

		for (unsigned int i = static_cast<unsigned int>(size); i < old_size; i++)
		{
			HashKey const& key = point_set.m_keys[i];
			auto it = m_map.find(key);
			m_entries[it->second].erase({ index, i });
			if (m_activation_table.is_searching_neighbors(index))
				m_entries[it->second].n_searching_points--;
			if (m_erase_empty_cells)
			{
				if (m_entries[it->second].n_indices() == 0)
				{
					to_delete.push_back(it->second);
				}
			}
		}
		if (m_erase_empty_cells)
		{
			erase_empty_entries(to_delete);
		}
	}

	point_set.resize(x, size);

	// Insert new entries. (Grow)
	for (unsigned int i = static_cast<unsigned int>(old_size); i < point_set.n_points(); i++)
	{
		HashKey key = cell_index(point_set.point(i));
		point_set.m_keys[i] = point_set.m_old_keys[i] = key;
		auto it = m_map.find(key);
		if (it == m_map.end())
		{
			m_entries.push_back({ { index, i } });
			if (m_activation_table.is_searching_neighbors(index))
				m_entries.back().n_searching_points++;
			m_map[key] = static_cast<unsigned int>(m_entries.size() - 1);
		}
		else
		{
			m_entries[it->second].add({ index, i });
			if (m_activation_table.is_searching_neighbors(index))
				m_entries.back().n_searching_points++;
		}
	}

	// Resize spinlock arrays.
	for (auto& l : point_set.m_locks)
		l.resize(point_set.n_points());

}

void
NeighborhoodSearch::update_activation_table()
{
	if (m_activation_table != m_old_activation_table)
	{
		for (auto& entry : m_entries)
		{
			auto& n = entry.n_searching_points;
			n = 0u;
			for (auto const& idx : entry.indices)
			{
				if (m_activation_table.is_searching_neighbors(idx.point_set_id))
				{
					++n;
				}
			}
		}
		m_old_activation_table = m_activation_table;
	}
}

void
NeighborhoodSearch::find_neighbors(bool points_changed_)
{
	static const bool debug_timing = std::getenv("HAGELSLAG_DEBUG_SEARCH_TIMING") != nullptr;
	double t0 = debug_timing ? omp_get_wtime() : 0.0;
	if (points_changed_)
	{
		update_point_sets();
	}
	double t1 = debug_timing ? omp_get_wtime() : 0.0;
	update_activation_table();
	double t2 = debug_timing ? omp_get_wtime() : 0.0;
	query();
	if (debug_timing)
	{
		double t3 = omp_get_wtime();
		std::fprintf(stderr, "search: update_point_sets=%.2fms activation=%.2fms query=%.2fms\n",
			1000.0 * (t1 - t0), 1000.0 * (t2 - t1), 1000.0 * (t3 - t2));
	}
}

void
NeighborhoodSearch::update_point_sets()
{
	if (!m_initialized)
	{
		init();
		m_initialized = true;
	}

	// Precompute cell indices. Parallelize over points, not point sets: there
	// are typically only one or two sets, so a per-set parallel loop left all
	// per-point work on a single thread.
	for (int j = 0; j < static_cast<int>(m_point_sets.size()); j++){
		PointSet& d = m_point_sets[j];
		if (d.is_dynamic())
		{
			d.m_keys.swap(d.m_old_keys);
			#pragma omp parallel for schedule(static)
			for (std::int64_t i = 0; i < static_cast<std::int64_t>(d.n_points()); ++i)
			{
				d.m_keys[i] = cell_index(d.point(i));
			}
		}
	}

	std::vector<unsigned int> to_delete;
	if (m_erase_empty_cells)
	{
		to_delete.reserve(m_entries.size());
	}
	update_hash_table(to_delete);
	if (m_erase_empty_cells)
	{
		erase_empty_entries(to_delete);
	}
}

void
NeighborhoodSearch::find_neighbors(unsigned int point_set_id, unsigned int point_index, std::vector<std::vector<unsigned int>> &neighbors)
{
	query(point_set_id, point_index, neighbors);
}

void
NeighborhoodSearch::find_neighbors(Real const* x, std::vector<std::vector<unsigned int>> &neighbors)
{
	query(x, neighbors);
}

void
NeighborhoodSearch::erase_empty_entries(std::vector<unsigned int> const& to_delete)
{
	if (to_delete.empty())
		return;

	// Indicated empty cells.
	m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(), [](HashEntry const& entry)
	{
		return entry.indices.empty();
	}), m_entries.end());

	{
		auto it = m_map.begin();
		while (it != m_map.end())
		{
			auto& kvp = *it;

			if (kvp.second <= to_delete.front() && kvp.second >= to_delete.back() &&
				std::binary_search(to_delete.rbegin(), to_delete.rend(), kvp.second))
			{
				it = m_map.erase(it);
			}
			else
			{
				++it;
			}
		}
	}

	std::vector<std::pair<HashKey const, unsigned int>*> kvps(m_map.size());
	std::transform(m_map.begin(), m_map.end(), kvps.begin(),
	[](std::pair<HashKey const, unsigned int>& kvp)
	{
		return &kvp;
	});

	// Perform neighborhood search.
#pragma omp parallel for
	for (int j =0; j < kvps.size(); j++){
		std::pair<HashKey const, unsigned int>* kvp_ = kvps[j];
		auto& kvp = *kvp_;

		for (unsigned int i = 0; i < to_delete.size(); ++i)
		{
			if (kvp.second >= to_delete[i])
			{
				kvp.second -= static_cast<unsigned int>(to_delete.size() - i);
				break;
			}
		}
	}
}

void
NeighborhoodSearch::update_hash_table(std::vector<unsigned int>& to_delete)
{
	// Hash mutation must remain serial because entries and the unordered map are
	// shared, but discovering movers does not. Compact the usually small set of
	// particles that crossed a cell boundary in parallel, in point-set/index
	// order, then mutate the hash table for only those particles.
	m_moved_points.clear();
	for (unsigned int j = 0; j < m_point_sets.size(); ++j)
	{
		PointSet& d = m_point_sets[j];
		const std::int64_t point_count = static_cast<std::int64_t>(d.n_points());
		const int thread_count = std::max(1, omp_get_max_threads());
		m_thread_offsets.assign(static_cast<std::size_t>(thread_count + 1), 0);
		const std::size_t moved_base = m_moved_points.size();
		#pragma omp parallel num_threads(thread_count)
		{
			const int thread = omp_get_thread_num();
			const int team_size = omp_get_num_threads();
			const std::int64_t begin = point_count * thread / team_size;
			const std::int64_t end = point_count * (thread + 1) / team_size;
			std::size_t count = 0;
			for (std::int64_t i = begin; i < end; ++i)
				count += d.m_keys[i] != d.m_old_keys[i];
			m_thread_offsets[static_cast<std::size_t>(thread + 1)] = count;
			#pragma omp barrier
			#pragma omp single
			{
				for (int t = 0; t < team_size; ++t)
					m_thread_offsets[static_cast<std::size_t>(t + 1)] +=
						m_thread_offsets[static_cast<std::size_t>(t)];
				m_moved_points.resize(moved_base +
					m_thread_offsets[static_cast<std::size_t>(team_size)]);
			}
			#pragma omp barrier
			std::size_t output = moved_base +
				m_thread_offsets[static_cast<std::size_t>(thread)];
			for (std::int64_t i = begin; i < end; ++i)
			{
				if (d.m_keys[i] != d.m_old_keys[i])
					m_moved_points[output++] = {j, static_cast<unsigned int>(i)};
			}
		}
	}

	for (PointID const& moved : m_moved_points)
	{
		const unsigned int j = moved.point_set_id;
		const unsigned int i = moved.point_id;
		PointSet& d = m_point_sets[j];
		HashKey const& key = d.m_keys[i];
			auto it = m_map.find(key);
			if (it == m_map.end())
			{
				m_entries.push_back({{j, i}});
				if (m_activation_table.is_searching_neighbors(j))
					m_entries.back().n_searching_points++;
				m_map.insert({ key, static_cast<unsigned int>(m_entries.size() - 1) });
			}
			else
			{
				HashEntry& entry = m_entries[it->second];
				entry.add({j, i});
				if (m_activation_table.is_searching_neighbors(j))
					entry.n_searching_points++;
			}

			unsigned int entry_index = m_map[d.m_old_keys[i]];
			m_entries[entry_index].erase({j, i});
			if (m_activation_table.is_searching_neighbors(j))
				m_entries[entry_index].n_searching_points--;
			if (m_erase_empty_cells)
			{
				if (m_entries[entry_index].n_indices() == 0)
				{
					to_delete.push_back(entry_index);
				}
			}
	}

	to_delete.erase(std::remove_if(to_delete.begin(), to_delete.end(),
	[&](unsigned int index)
	{
		return m_entries[index].n_indices() != 0;
	}), to_delete.end());
	std::sort(to_delete.begin(), to_delete.end(), std::greater<unsigned int>());
}

void
NeighborhoodSearch::query()
{
	for (unsigned int i = 0; i < m_point_sets.size(); i++)
	{
		PointSet &d = m_point_sets[i];
		d.m_neighbors.resize(m_point_sets.size());
		for (unsigned int j = 0; j < d.m_neighbors.size(); j++)
		{
			auto &n = d.m_neighbors[j];
			n.resize(d.n_points());
			#pragma omp parallel for schedule(static)
			for (std::size_t point = 0; point < n.size(); ++point)
			{
				auto& n_ = n[point];
				n_.clear();
				if (m_activation_table.is_active(i, j))
					n_.reserve(INITIAL_NUMBER_OF_NEIGHBORS);
			}
	}
	}

	// Lock-free gather. The previous implementation enumerated occupied-cell
	// pairs and scattered every accepted pair into both endpoints' neighbor
	// lists behind per-point spinlocks; the lock traffic serialised the threads
	// and made the neighbor order depend on thread timing. Instead, resolve
	// each occupied cell's 27-cell neighborhood to entry ids once (read-only
	// hash lookups, parallel over cells), resolve each searching point's own
	// entry id, then gather per point: every thread writes only the lists of
	// points it owns, so no synchronisation is needed and the neighbor order
	// is deterministic. The accepted pairs are identical (same l2 < r^2 test
	// over the same 27-cell stencil).
	std::vector<std::pair<HashKey const, unsigned int> const*> kvps(m_map.size());
	std::transform(m_map.begin(), m_map.end(), kvps.begin(),
	[](std::pair<HashKey const, unsigned int> const& kvp)
	{
		return &kvp;
	});

	constexpr unsigned int kNoEntry = std::numeric_limits<unsigned int>::max();
	m_entry_neighbors.resize(m_entries.size());
	#pragma omp parallel for schedule(static)
	for (std::int64_t _i = 0; _i < static_cast<std::int64_t>(kvps.size()); ++_i)
	{
		HashKey const& key = kvps[_i]->first;
		std::array<unsigned int, 27>& cells = m_entry_neighbors[kvps[_i]->second];
		unsigned int slot = 0;
		for (int dj = -1; dj <= 1; dj++)
		for (int dk = -1; dk <= 1; dk++)
		for (int dl = -1; dl <= 1; dl++)
		{
			auto it = m_map.find({ key.k[0] + dj, key.k[1] + dk, key.k[2] + dl });
			cells[slot++] = (it == m_map.end()) ? kNoEntry : it->second;
		}
	}

	// Flatten every cell's candidates (position + identity) into contiguous
	// per-cell runs. The gather then streams sequential memory instead of
	// dereferencing each entry's index vector and loading scattered points.
	m_flat_offsets.resize(m_entries.size() + 1);
	m_flat_offsets[0] = 0u;
	for (std::size_t e = 0; e < m_entries.size(); ++e)
	{
		m_flat_offsets[e + 1] = m_flat_offsets[e] + m_entries[e].n_indices();
	}
	const unsigned int total_candidates = m_flat_offsets[m_entries.size()];
	m_flat_positions.resize(3u * static_cast<std::size_t>(total_candidates));
	m_flat_sets.resize(total_candidates);
	m_flat_ids.resize(total_candidates);
	#pragma omp parallel for schedule(static)
	for (std::int64_t e = 0; e < static_cast<std::int64_t>(m_entries.size()); ++e)
	{
		HashEntry const& entry = m_entries[e];
		unsigned int out = m_flat_offsets[e];
		for (unsigned int b = 0; b < entry.n_indices(); ++b, ++out)
		{
			PointID const& vb = entry.indices[b];
			Real const* xb = m_point_sets[vb.point_set_id].point(vb.point_id);
			m_flat_positions[3u * out + 0u] = xb[0];
			m_flat_positions[3u * out + 1u] = xb[1];
			m_flat_positions[3u * out + 2u] = xb[2];
			m_flat_sets[out] = vb.point_set_id;
			m_flat_ids[out] = vb.point_id;
		}
	}

	const unsigned int n_sets = static_cast<unsigned int>(m_point_sets.size());
	std::vector<unsigned char> searching(n_sets);
	std::vector<unsigned char> active_rows(
		static_cast<std::size_t>(n_sets) * n_sets);
	for (unsigned int a = 0; a < n_sets; ++a)
	{
		searching[a] = m_activation_table.is_searching_neighbors(a) ? 1u : 0u;
		for (unsigned int b = 0; b < n_sets; ++b)
			active_rows[static_cast<std::size_t>(a) * n_sets + b] =
				m_activation_table.is_active(a, b) ? 1u : 0u;
	}

	// An occupied entry already owns every point for which the previous code
	// performed a hash lookup. Parallelising over those entries removes all N
	// redundant lookups, keeps the 27 candidate runs hot for the entry's points,
	// and remains lock-free because each point belongs to exactly one entry.
	#pragma omp parallel for schedule(dynamic)
	for (std::int64_t entry_index = 0;
		 entry_index < static_cast<std::int64_t>(m_entries.size()); ++entry_index)
	{
		HashEntry const& entry = m_entries[static_cast<std::size_t>(entry_index)];
		std::array<unsigned int, 27> const& cells =
			m_entry_neighbors[static_cast<std::size_t>(entry_index)];
		for (PointID const& va : entry.indices)
		{
			const unsigned int a = va.point_set_id;
			if (!searching[a])
				continue;
			PointSet& da = m_point_sets[a];
			const std::int64_t i = static_cast<std::int64_t>(va.point_id);
			unsigned char const* active_row =
				active_rows.data() + static_cast<std::size_t>(a) * n_sets;
			Real const* xa = da.point(i);
			const Real xax = xa[0], xay = xa[1], xaz = xa[2];
			for (unsigned int c = 0; c < 27; ++c)
			{
				if (cells[c] == kNoEntry)
					continue;
				const unsigned int begin = m_flat_offsets[cells[c]];
				const unsigned int end = m_flat_offsets[cells[c] + 1u];
				for (unsigned int b = begin; b < end; ++b)
				{
					Real tmp = xax - m_flat_positions[3u * b + 0u];
					Real l2 = tmp * tmp;
					tmp = xay - m_flat_positions[3u * b + 1u];
					l2 += tmp * tmp;
					tmp = xaz - m_flat_positions[3u * b + 2u];
					l2 += tmp * tmp;
					if (l2 >= m_r2)
						continue;
					const unsigned int set_b = m_flat_sets[b];
					const unsigned int id_b = m_flat_ids[b];
					if (!active_row[set_b])
						continue;
					if (set_b == a && id_b == static_cast<unsigned int>(i))
						continue;
					da.m_neighbors[set_b][i].push_back(id_b);
				}
			}
		}
	}
}


void
NeighborhoodSearch::query(unsigned int point_set_id, unsigned int point_index, std::vector<std::vector<unsigned int>> &neighbors)
{
	neighbors.resize(m_point_sets.size());
	PointSet &d = m_point_sets[point_set_id];
	for (unsigned int j = 0; j < m_point_sets.size(); j++)
	{
		auto &n = neighbors[j];
		n.clear();
		if (m_activation_table.is_active(point_set_id, j))
			n.reserve(INITIAL_NUMBER_OF_NEIGHBORS);
	}

	Real const* xa = d.point(point_index);
	HashKey hash_key = cell_index(xa);
	auto it = m_map.find(hash_key);
	std::pair<HashKey const, unsigned int> &kvp = *it;
	HashEntry const& entry = m_entries[kvp.second];

	// Perform neighborhood search.
	for (unsigned int b = 0; b < entry.n_indices(); ++b)
	{
		PointID const& vb = entry.indices[b];
		if ((point_set_id != vb.point_set_id) || (point_index != vb.point_id))
		{
			if (!m_activation_table.is_active(point_set_id, vb.point_set_id))
			{
				continue;
			}

			PointSet& db = m_point_sets[vb.point_set_id];
			Real const* xb = db.point(vb.point_id);
			Real tmp = xa[0] - xb[0];
			Real l2 = tmp * tmp;
			tmp = xa[1] - xb[1];
			l2 += tmp * tmp;
			tmp = xa[2] - xb[2];
			l2 += tmp * tmp;

			if (l2 < m_r2)
			{
				neighbors[vb.point_set_id].push_back(vb.point_id);
			}
		}
	}

	for (int dj = -1; dj <= 1; dj++)
	{
		for (int dk = -1; dk <= 1; dk++)
		{
			for (int dl = -1; dl <= 1; dl++)
			{
				int l_ind = 9 * (dj + 1) + 3 * (dk + 1) + (dl + 1);
				if (l_ind == 13)
				{
					continue;
				}

				auto it = m_map.find({ hash_key.k[0] + dj, hash_key.k[1] + dk, hash_key.k[2] + dl });
				if (it == m_map.end())
					continue;

				std::array<unsigned int, 2> entry_ids{ { kvp.second, it->second } };
				if (entry_ids[0] > entry_ids[1])
					std::swap(entry_ids[0], entry_ids[1]);

				HashEntry const& entry_ = m_entries[it->second];
				unsigned int n_ind = entry_.n_indices();
				for (unsigned int j = 0; j < n_ind; ++j)
				{
					PointID const& vb = entry_.indices[j];
					if (!m_activation_table.is_active(point_set_id, vb.point_set_id))
					{
						continue;
					}
					PointSet& db = m_point_sets[vb.point_set_id];

					Real const* xb = db.point(vb.point_id);
					Real tmp = xa[0] - xb[0];
					Real l2 = tmp * tmp;
					tmp = xa[1] - xb[1];
					l2 += tmp * tmp;
					tmp = xa[2] - xb[2];
					l2 += tmp * tmp;

					if (l2 < m_r2)
					{
						neighbors[vb.point_set_id].push_back(vb.point_id);
					}
				}
			}
		}
	}
}

void
NeighborhoodSearch::query(Real const* xa, std::vector<std::vector<unsigned int>> &neighbors)
{
	neighbors.resize(m_point_sets.size());
	for (unsigned int j = 0; j < m_point_sets.size(); j++)
	{
		auto &n = neighbors[j];
		n.clear();
		n.reserve(INITIAL_NUMBER_OF_NEIGHBORS);
	}

	HashKey hash_key = cell_index(xa);
	auto it = m_map.find(hash_key);
	if (it != m_map.end())
	{
		std::pair<HashKey const, unsigned int> &kvp = *it;
		HashEntry const& entry = m_entries[kvp.second];

		// Perform neighborhood search.
		for (unsigned int b = 0; b < entry.n_indices(); ++b)
		{
			PointID const& vb = entry.indices[b];
			PointSet& db = m_point_sets[vb.point_set_id];
			Real const* xb = db.point(vb.point_id);
			Real tmp = xa[0] - xb[0];
			Real l2 = tmp * tmp;
			tmp = xa[1] - xb[1];
			l2 += tmp * tmp;
			tmp = xa[2] - xb[2];
			l2 += tmp * tmp;

			if (l2 < m_r2)
			{
				neighbors[vb.point_set_id].push_back(vb.point_id);
			}
		}
	}

	for (int dj = -1; dj <= 1; dj++)
	{
		for (int dk = -1; dk <= 1; dk++)
		{
			for (int dl = -1; dl <= 1; dl++)
			{
				int l_ind = 9 * (dj + 1) + 3 * (dk + 1) + (dl + 1);
				if (l_ind == 13)
				{
					continue;
				}

				auto it = m_map.find({ hash_key.k[0] + dj, hash_key.k[1] + dk, hash_key.k[2] + dl });
				if (it == m_map.end())
					continue;

				HashEntry const& entry_ = m_entries[it->second];
				unsigned int n_ind = entry_.n_indices();
				for (unsigned int j = 0; j < n_ind; ++j)
				{
					PointID const& vb = entry_.indices[j];
					PointSet& db = m_point_sets[vb.point_set_id];

					Real const* xb = db.point(vb.point_id);
					Real tmp = xa[0] - xb[0];
					Real l2 = tmp * tmp;
					tmp = xa[1] - xb[1];
					l2 += tmp * tmp;
					tmp = xa[2] - xb[2];
					l2 += tmp * tmp;

					if (l2 < m_r2)
					{
						neighbors[vb.point_set_id].push_back(vb.point_id);
					}
				}
			}
		}
	}
}


}
