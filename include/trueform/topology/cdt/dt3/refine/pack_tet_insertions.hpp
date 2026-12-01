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
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../sort_tet_corner_key.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_band_key.hpp"
#include "../tet_execution_tuning.hpp"
#include "./tet_insertion_proposal.hpp"
#include "./tet_position_distance2.hpp"
#include "./tet_refinement_priority.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tbb/parallel_sort.h>

namespace tf::topology::cdt::dt3 {

/// THE PACK: the `proposals` on `curve`, a key's ties broken by the larger
/// spacing and then by the proposing cell's corners ascending (@ref
/// sort_tet_corner_key — two live cells never share them, so the order is
/// total and is a function of the cells, not of the rows they stand in),
/// thinned in runs of
/// @ref tet_execution_tuning::band_thinning_chunk along the curve: a proposal
/// within half the sum of its spacing and the run's last kept point's of that
/// point is filtered, and spent (`dead`). `keyed` holds the kept in curve
/// order; `sorted` and `filtered` are the caller's scratch. O(P log P).
template <typename Owner, typename Index, typename Coord>
auto pack_tet_insertions(
    const Owner &owner,
    const tf::buffer<tet_insertion_proposal<Index, Coord>> &proposals,
    const tet_band_curve<Coord> &curve, tf::buffer<char> &dead,
    tf::buffer<tet_band_key<Index>> &sorted, tf::buffer<char> &filtered,
    tf::buffer<tet_band_key<Index>> &keyed) -> void {
  const std::size_t n = proposals.size();
  sorted.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t p) {
        sorted[p] = {curve.key(proposals[p].point.floor), Index(p)};
      },
      tf::checked);
  const auto corner_key = [&owner](Index cell) {
    const auto corners = owner._corners[std::size_t(cell)];
    std::array<Index, 4> key{Index(corners[0]), Index(corners[1]),
                             Index(corners[2]), Index(corners[3])};
    sort_tet_corner_key(key);
    return key;
  };
  tbb::parallel_sort(sorted.begin(), sorted.end(),
                     [&proposals, &corner_key](const tet_band_key<Index> &x,
                                               const tet_band_key<Index> &y) {
                       if (x.key != y.key)
                         return x.key < y.key;
                       const auto &a = proposals[std::size_t(x.p)];
                       const auto &b = proposals[std::size_t(y.p)];
                       const auto ra = tet_largest_first_rank(a.spacing),
                                  rb = tet_largest_first_rank(b.spacing);
                       return ra != rb
                                  ? ra < rb
                                  : corner_key(a.cell) < corner_key(b.cell);
                     });
  const std::size_t chunk = tet_execution_tuning::band_thinning_chunk;
  filtered.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range((n + chunk - 1) / chunk),
      [&](std::size_t c) {
        const std::size_t from = c * chunk, to = std::min(n, from + chunk);
        std::size_t last = from;
        filtered[from] = 0;
        for (std::size_t i = from + 1; i < to; ++i) {
          const auto &x = proposals[std::size_t(sorted[i].p)];
          const auto &y = proposals[std::size_t(sorted[last].p)];
          const double h = 0.5 * (x.spacing + y.spacing);
          filtered[i] = char(tet_position_distance2(x.point, y.point) < h * h);
          if (!filtered[i])
            last = i;
        }
      },
      // a chunk is proposals enough to carry itself, so the serial kernel is
      // the one-chunk round alone
      tf::checked(2));
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t i) {
        if (filtered[i])
          dead[std::size_t(sorted[i].p)] = 1;
      },
      tf::checked);
  keyed.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(n), keyed,
      [&](std::size_t i, auto &out) {
        if (!filtered[i])
          out.push_back(sorted[i]);
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
