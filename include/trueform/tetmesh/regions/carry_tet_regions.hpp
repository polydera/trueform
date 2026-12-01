/*
 * Copyright (c) 2026 XLAB
 * All rights reserved.
 *
 * This file is part of trueform (trueform.polydera.com)
 *
 * Licensed for noncommercial use under the PolyForm Noncommercial
 * License 1.0.0.
 * Commercial licensing available via info@polydera.com.
 *
 * Author: Žiga Sajovic
 */
#pragma once
#include "../../core/algorithm/parallel_for_each.hpp"
#include "../../core/algorithm/reduce.hpp"
#include "../../core/algorithm/sequenced_generate.hpp"
#include "../../core/buffer.hpp"
#include "../../core/checked.hpp"
#include "../../core/views/sequence_range.hpp"
#include "../../topology/cdt/dt3/compact_tetrahedralization.hpp"
#include "../../topology/cdt/dt3/tet_facet_is_protected.hpp"
#include "../../topology/cdt/dt3/tet_state.hpp"
#include "./tet_regions.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace tf::tetmesh {

/// The winding of a row no closure has reached yet.
inline constexpr int unknown_winding = std::numeric_limits<int>::min();

/// Carry the winding of `regions` across the writes since it was stated, then
/// publish the complex and compact the winding with it. THE PUBLISH IS THE
/// CALLER'S STATEMENT: `Canonical` ranks the rows by their cells, which a
/// later decision reading the complex in row order needs; without it the
/// compaction keeps the rows' relative order and the cells stand in one order
/// at every worker count — the rows a round writes being a function of the
/// complex — without paying the rank, which is what a publish only the
/// emission reads asks for. A row whose winding is stated
/// keeps it, an infinite row reads the unbounded region's zero, and the closure
/// reaches only the rows past the stated lane: a write crosses no protected
/// facet, so such a row lies in the region of every cell it meets on an
/// unprotected facet and takes its winding from the first stated one the
/// closure over those facets reaches. A caller whose writes state the winding
/// of every row they make (the refinement's rounds) leaves the closure nothing
/// to reach; the restoration states only the finite cells it started from.
/// Returns the live rows no closure reaches, those of a region every stated row
/// of which the writes replaced. The labels are the labeling's own and are not
/// carried.
///
/// Every flip writes into at least two of the rows it reads, and only the 3-2
/// flip retires one, so a region keeps a stated row unless a cascade of those
/// retired its every original, and the region labeling states the winding again
/// where one does.
template <bool Canonical = true, typename Owner>
auto carry_tet_regions(Owner &owner,
                       tet_regions<typename Owner::index_type> &regions)
    -> std::size_t {
  using Index = typename Owner::index_type;
  using tf::topology::cdt::dt3::tet_state;
  const std::size_t rows = owner._corners.size();
  const std::size_t stated = std::min(rows, regions.winding.size());
  auto &winding = regions.winding;
  winding.reallocate(rows);
  const auto known = [&owner, stated](std::size_t row) {
    return row < stated || owner._corners[row][3] == Owner::infinite;
  };
  tf::parallel_for_each(
      tf::make_sequence_range(stated, rows),
      [&owner, &winding](std::size_t row) {
        winding[row] =
            owner._corners[row][3] == Owner::infinite ? 0 : unknown_winding;
      },
      tf::checked);
  // the rows past the stated lane meeting a known row seed the closure, in
  // row order; the closure itself is a walk
  tf::buffer<Index> queue;
  tf::sequenced_generate(
      tf::make_sequence_range(stated, rows), queue,
      [&owner, &winding, &known](std::size_t row, auto &out) {
        if (owner._states[row] == tet_state::dead ||
            winding[row] != unknown_winding)
          return;
        for (std::size_t slot = 0; slot < 4; ++slot) {
          const auto beyond = std::size_t(owner._neighbors[row][slot]);
          if (!known(beyond) || tf::topology::cdt::dt3::tet_facet_is_protected(
                                    owner, Index(row), slot))
            continue;
          winding[row] = winding[beyond];
          out.push_back(Index(row));
          return;
        }
      },
      tf::checked);
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const auto row = std::size_t(queue[head]);
    for (std::size_t slot = 0; slot < 4; ++slot) {
      const auto beyond = std::size_t(owner._neighbors[row][slot]);
      if (beyond < stated || beyond >= rows ||
          winding[beyond] != unknown_winding ||
          tf::topology::cdt::dt3::tet_facet_is_protected(owner, Index(row),
                                                         slot))
        continue;
      winding[beyond] = winding[row];
      queue.push_back(Index(beyond));
    }
  }
  using count_t = std::array<std::size_t, 1>;
  const std::size_t unreached = tf::reduce(
      tf::make_sequence_range(stated, rows),
      [&owner, &winding](count_t sum, const auto &at) {
        if constexpr (std::is_same_v<std::decay_t<decltype(at)>, count_t>)
          sum[0] += at[0];
        else
          sum[0] += owner._states[std::size_t(at)] == tet_state::live &&
                    winding[std::size_t(at)] == unknown_winding;
        return sum;
      },
      count_t{0}, tf::checked)[0];
  tf::topology::cdt::dt3::compact_tetrahedralization<true, Canonical>(owner);
  const std::size_t n_kept = owner._n_finite;
  tf::buffer<int> compacted;
  compacted.allocate(n_kept);
  tf::parallel_for_each(
      tf::make_sequence_range(rows),
      [&owner, &winding, &compacted, n_kept](std::size_t row) {
        const Index to = owner._compaction[row];
        if (to != Owner::none && std::size_t(to) < n_kept)
          compacted[std::size_t(to)] = winding[row];
      },
      tf::checked);
  std::swap(regions.winding, compacted);
  regions.regions.clear();
  return unreached;
}

} // namespace tf::tetmesh
