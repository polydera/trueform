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
#include <cstdint>
#include <cstring>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// The order a round elects and inserts its proposals in, the least first:
/// the `level` of the feature a proposal splits — segments, facets, cells,
/// ascending, so a lower feature preempts a higher — its `rank`, the larger
/// feature ranking lower, and the `name` of the feature. The order is total
/// and reads the complex alone, so what a round admits is a function of the
/// complex.
template <typename Index> struct tet_refinement_priority {
  std::uint32_t level;
  std::uint64_t rank;
  Index name;
};

template <typename Index>
auto operator<(const tet_refinement_priority<Index> &a,
               const tet_refinement_priority<Index> &b) -> bool {
  return std::tie(a.level, a.rank, a.name) < std::tie(b.level, b.rank, b.name);
}

template <typename Index>
auto operator==(const tet_refinement_priority<Index> &a,
                const tet_refinement_priority<Index> &b) -> bool {
  return a.level == b.level && a.rank == b.rank && a.name == b.name;
}

/// The level of a cell, above the segments' and the facets'.
inline constexpr std::uint32_t tet_cell_level = 2;

/// The rank of a non-negative `size`, the larger ranking lower: the bits of
/// a non-negative double ascend with its value, so their complement is the
/// order reversed, exactly.
inline auto tet_largest_first_rank(double size) -> std::uint64_t {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &size, sizeof(bits));
  return ~bits;
}

} // namespace tf::topology::cdt::dt3
