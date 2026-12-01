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
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// A piece of the rim of a region of a face's plane — the face's own, or
/// what its cover leaves of it — between the site slots `lo` < `hi`, and the
/// side of the line from `lo` to `hi` the region lies on: the orient2d sign,
/// on the face's projection, of a point of its plane inside it beside the
/// piece.
template <typename Index> struct tet_rim_piece {
  Index lo;
  Index hi;
  int side;
};

/// The order a rim is searched in, by its edge: `lo`, then `hi`.
template <typename Index>
auto operator<(const tet_rim_piece<Index> &a, const tet_rim_piece<Index> &b)
    -> bool {
  return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
}

/// The order a rim is stored in: its edge, then `side`, so the two pieces of
/// a slit — a segment its region lies on both sides of — stand in one order,
/// and a search by the edge finds both.
template <typename Index>
auto tet_rim_piece_precedes(const tet_rim_piece<Index> &a,
                            const tet_rim_piece<Index> &b) -> bool {
  return a < b || (!(b < a) && a.side < b.side);
}

/// Whether the sorted `rim` encloses no area: every piece it runs one way it
/// runs the other way as well, so each side is a slit and the face a line.
template <typename Rim> auto tet_rim_cancels(const Rim &rim) -> bool {
  const std::size_t n = rim.size();
  if (n % 2)
    return false;
  for (std::size_t i = 0; i < n; i += 2)
    if (rim[i].lo != rim[i + 1].lo || rim[i].hi != rim[i + 1].hi ||
        rim[i].side != -rim[i + 1].side)
      return false;
  return true;
}

} // namespace tf::topology::cdt::dt3
