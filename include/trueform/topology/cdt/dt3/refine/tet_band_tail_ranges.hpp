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
#include "../tet_execution_tuning.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// THE TAIL: the range count of a pass over a round's `pending` leftovers
/// after a pass of `last` ranges. The count falls by
/// @ref tet_execution_tuning::band_tail_fall, holds the ranges
/// @ref tet_execution_tuning::band_range_proposals wide while the leftovers
/// fill them, and stays strictly below `last`, so the passes reach one range
/// and the round ends with nothing pending.
inline auto tet_band_tail_ranges(std::size_t pending, std::size_t last)
    -> std::size_t {
  using Tuning = tet_execution_tuning;
  std::size_t ranges = std::max<std::size_t>(
      1, std::max(last / Tuning::band_tail_fall,
                  pending / Tuning::band_range_proposals));
  if (last > 1)
    ranges = std::min(ranges, last - 1);
  return ranges;
}

} // namespace tf::topology::cdt::dt3
