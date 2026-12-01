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
#include "../../../../core/grain.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "./tet_band_workspace.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The barrier of a pass: every stream's untaken pool rows return to the
/// band's free rows, laid side by side by counts and one prefix. Returns the
/// pool rows the stars took. The cavity rows a star left dead wait for the
/// round's end (@ref free_tet_band_dying_rows): a later pass's stream may
/// still read such a row through a point's judged cell or start, and a dead
/// row no star rewrites reads the same at any worker count.
template <typename Index, typename Coord>
auto return_tet_band_rows(tet_band_workspace<Index, Coord> &band,
                          std::size_t base, std::size_t ranges) -> std::size_t {
  auto &at = band.offsets;
  at.allocate(ranges + 1);
  at[0] = band.free_rows.size();
  std::size_t taken = 0;
  for (std::size_t r = 0; r < ranges; ++r) {
    const auto &stream = band.streams[base + r];
    taken += stream.next_row - stream.pool_begin;
    at[r + 1] = at[r] + (stream.end_row - stream.next_row);
  }
  band.free_rows.reallocate(at[ranges]);
  tf::parallel_for_each(
      tf::make_sequence_range(ranges),
      [&](std::size_t r) {
        auto &stream = band.streams[base + r];
        std::copy(band.pool.begin() + std::ptrdiff_t(stream.next_row),
                  band.pool.begin() + std::ptrdiff_t(stream.end_row),
                  band.free_rows.begin() + std::ptrdiff_t(at[r]));
      },
      tf::grain(1));
  return taken;
}

} // namespace tf::topology::cdt::dt3
