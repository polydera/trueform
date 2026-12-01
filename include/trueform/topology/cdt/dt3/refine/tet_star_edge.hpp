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
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// An edge of a cavity's boundary as one of its facets holds it: its corners
/// `lo` below `hi`, the `facet` and the `slot` of the facet's corner it lies
/// opposite. Sorted by corners, the two facets holding each edge stand
/// beside each other, which pairs a star's cells across their side walls.
template <typename Index> struct tet_star_edge {
  Index lo;
  Index hi;
  Index facet;
  Index slot;
};

template <typename Index>
auto operator<(const tet_star_edge<Index> &x, const tet_star_edge<Index> &y)
    -> bool {
  return std::tie(x.lo, x.hi, x.facet, x.slot) <
         std::tie(y.lo, y.hi, y.facet, y.slot);
}

} // namespace tf::topology::cdt::dt3
