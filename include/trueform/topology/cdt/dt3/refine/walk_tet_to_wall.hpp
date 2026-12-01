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
#include "../exit_straight_tet.hpp"
#include "../tet_facet_is_protected.hpp"
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The first protected facet the straight walk from the finite cell `from`
/// toward `target` leaves through (@ref exit_straight_tet), as its ticket
/// `4 * cell + slot` from the side the walk arrives on, `-1` where the walk
/// ends in a cell holding the target or reaches the hull first.
template <typename Owner, typename Target>
auto walk_tet_to_wall(const Owner &owner, const Target &target,
                      typename Owner::index_type from) ->
    typename Owner::index_type {
  using Index = typename Owner::index_type;
  const auto row = owner._corners[std::size_t(from)];
  const std::array<Index, 4> start{row[0], row[1], row[2], row[3]};
  for (Index tet = from;;) {
    if (owner._corners[std::size_t(tet)][3] == Owner::infinite)
      return Index(-1);
    const int exit = exit_straight_tet(owner, start, tet, target);
    if (exit < 0)
      return Index(-1);
    if (tet_facet_is_protected(owner, tet, std::size_t(exit)))
      return Index(4 * std::size_t(tet) + std::size_t(exit));
    tet = owner._neighbors[std::size_t(tet)][std::size_t(exit)];
  }
}

} // namespace tf::topology::cdt::dt3
