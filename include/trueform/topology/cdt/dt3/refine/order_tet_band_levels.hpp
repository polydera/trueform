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
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../tet_band_key.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_site_level.hpp"
#include "../tet_site_priority.hpp"
#include "./tet_insertion_proposal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE ORDER of a round's kept proposals: their insertion level descending
/// and their position ascending within a level, into `by_level` as positions
/// of `kept`. The level is the point's — @ref tet_site_priority folded over the
/// depth, the floor and the residual of its position — so the ladder and
/// the product are independent of the order the judge walked the rows. A level
/// is one of @ref tet_site_levels values, so the positions are counted per
/// level in chunks of
/// @ref tet_execution_tuning::band_level_chunk, one prefix over the levels
/// from the last and over the chunks within a level gives each chunk its
/// write base, and the chunks scatter into disjoint runs. `counts` is the
/// caller's scratch, a count then a base per chunk and level. O(K).
template <typename Index, typename Coord>
auto order_tet_band_levels(
    const tf::buffer<tet_band_key<Index>> &kept,
    const tf::buffer<tet_insertion_proposal<Index, Coord>> &proposals,
    tf::buffer<std::size_t> &counts, tf::buffer<std::size_t> &by_level)
    -> void {
  const std::size_t n = kept.size();
  by_level.allocate(n);
  if (!n)
    return;
  const std::size_t chunk = tet_execution_tuning::band_level_chunk;
  const std::size_t chunks = (n + chunk - 1) / chunk;
  counts.allocate(chunks * tet_site_levels);
  const auto level_of = [&kept, &proposals](std::size_t j) {
    const auto &point = proposals[std::size_t(kept[j].p)].point;
    std::uint64_t h = tet_site_priority(std::uint64_t(point.depth));
    for (std::size_t k = 0; k < 3; ++k)
      h = tet_site_priority(h ^ std::uint64_t(std::int64_t(point.floor[k])));
    if (point.depth)
      for (std::size_t k = 0; k < 3; ++k)
        h = tet_site_priority(h ^ std::uint64_t(point.residual[k]));
    return tet_site_level(h);
  };
  tf::parallel_for_each(
      tf::make_sequence_range(chunks),
      [&](std::size_t c) {
        std::size_t held[tet_site_levels] = {};
        const std::size_t to = std::min(n, (c + 1) * chunk);
        for (std::size_t j = c * chunk; j < to; ++j)
          ++held[level_of(j)];
        for (std::size_t l = 0; l < tet_site_levels; ++l)
          counts[c * tet_site_levels + l] = held[l];
      },
      // a chunk is keys enough to carry itself, so the serial kernel is
      // the one-chunk round alone
      tf::checked(2));
  std::size_t at = 0;
  for (std::size_t l = tet_site_levels; l-- > 0;)
    for (std::size_t c = 0; c < chunks; ++c) {
      auto &slot = counts[c * tet_site_levels + l];
      const std::size_t held = slot;
      slot = at;
      at += held;
    }
  tf::parallel_for_each(
      tf::make_sequence_range(chunks),
      [&](std::size_t c) {
        std::size_t base[tet_site_levels];
        for (std::size_t l = 0; l < tet_site_levels; ++l)
          base[l] = counts[c * tet_site_levels + l];
        const std::size_t to = std::min(n, (c + 1) * chunk);
        for (std::size_t j = c * chunk; j < to; ++j)
          by_level[base[level_of(j)]++] = j;
      },
      tf::checked(2));
}

} // namespace tf::topology::cdt::dt3
