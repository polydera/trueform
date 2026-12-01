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

/// The round's end for the cavity rows its stars left dead: every stream's
/// join the band's free rows, laid side by side by counts and one prefix,
/// for the next round's pools. Returns how many.
template <typename Index, typename Coord>
auto free_tet_band_dying_rows(tet_band_workspace<Index, Coord> &band)
    -> std::size_t {
  const std::size_t n = band.streams.size();
  auto &at = band.offsets;
  at.allocate(n + 1);
  at[0] = band.free_rows.size();
  for (std::size_t r = 0; r < n; ++r)
    at[r + 1] = at[r] + band.streams[r].freed.size();
  band.free_rows.reallocate(at[n]);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t r) {
        auto &freed = band.streams[r].freed;
        std::copy(freed.begin(), freed.end(),
                  band.free_rows.begin() + std::ptrdiff_t(at[r]));
        freed.clear();
      },
      tf::grain(1));
  return at[n] - at[0];
}

} // namespace tf::topology::cdt::dt3
