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
#include "../../../../core/buffer.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Whether piece `k` of `recovery` ends at `site` where its segment ends and
/// a facet turns acutely there, `acute` per segment end
/// (@ref state_tet_acute_segment_ends): a piece inside its segment ends at
/// no acute corner.
template <typename Index, typename Coord>
auto tet_piece_acute_end(const tet_segment_recovery<Index, Coord> &recovery,
                         const tf::buffer<char> &acute, Index k, Index site)
    -> bool {
  const auto &row = recovery.subsegments[std::size_t(k)];
  const auto s = std::size_t(row.segment);
  if (recovery.first[s] == k && row.a == site)
    return bool(acute[2 * s]);
  if (recovery.last[s] == k && row.b == site)
    return bool(acute[2 * s + 1]);
  return false;
}

} // namespace tf::topology::cdt::dt3
