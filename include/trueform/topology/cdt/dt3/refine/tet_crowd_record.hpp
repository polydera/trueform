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
#include <cstdint>
#include <limits>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// The level of a proposal that states no spacing: it crowds nothing and
/// nothing crowds it, so it stands in no cell of the grid.
inline constexpr std::int32_t tet_crowd_no_level =
    std::numeric_limits<std::int32_t>::min();

/// The levels one round's grid may span: a proposal stands in its own level
/// and in every coarser one, so the records themselves bound the span.
inline constexpr std::size_t tet_crowd_levels = 64;

/// The box of one level's records: the least and the greatest cell it stands
/// in on each axis, empty where no record stands.
struct tet_crowd_box {
  std::int32_t low[3] = {std::numeric_limits<std::int32_t>::max(),
                         std::numeric_limits<std::int32_t>::max(),
                         std::numeric_limits<std::int32_t>::max()};
  std::int32_t high[3] = {std::numeric_limits<std::int32_t>::min(),
                          std::numeric_limits<std::int32_t>::min(),
                          std::numeric_limits<std::int32_t>::min()};
};

/// The boxes of a round's levels, one slot per level above the finest: what
/// the reduce over the records accumulates.
struct tet_crowd_boxes {
  tet_crowd_box level[tet_crowd_levels];
};

/// A packed proposal in one cell of one level of the crowding grid: the
/// level, the cell at it, the proposal's position in the packed order, and
/// the two facts the crowding test reads of it — its point and its spacing —
/// so a candidate is the run's own next record and the test reaches nothing
/// else. Sorted by level, then by the cell read z, y, x — the x of a run of
/// cells being its least part, so the cells of one row lie together.
template <typename Index> struct tet_crowd_record {
  std::int32_t cell[3];
  std::int32_t level;
  Index p;
  double at[3];
  double spacing;
};

template <typename Index>
auto operator<(const tet_crowd_record<Index> &a,
               const tet_crowd_record<Index> &b) -> bool {
  return std::tie(a.level, a.cell[2], a.cell[1], a.cell[0], a.p) <
         std::tie(b.level, b.cell[2], b.cell[1], b.cell[0], b.p);
}

/// A conflicting pair of one round's proposals, named by the keys of its
/// two sides: `high` is the one the packing may spend, `low` the one whose
/// own verdict decides that. Grouped by `high`, so one forward sweep over
/// the proposals reads each one's lower partners.
template <typename Index> struct tet_crowd_pair {
  Index high;
  Index low;
};

/// THE DENSE CELLS of one level of the crowding grid: the box its records
/// stand in, a margin of one cell either side, and where that level's
/// offsets begin. A cell's offset is read by index — `at + x + dims[0] * (y
/// + dims[1] * z)` of the low corner — so the 27 cells about a proposal are
/// nine runs of three, each one range of records and no search.
template <typename Index> struct tet_crowd_level {
  std::int32_t low[3];
  std::int32_t dims[3];
  std::int32_t level;
  std::size_t at;
};

} // namespace tf::topology::cdt::dt3
