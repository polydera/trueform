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
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_orient3d_sites.hpp"
#include "./enter_tet_site_star.hpp"
#include "./gather_tet_star.hpp"
#include "./open_tet_star_stamps.hpp"
#include "./tet_segment_recovery.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Whether the row `k` of `recovery` lies in the plane of a protected facet
/// one of its ends holds: a facet of the end's star with the end a corner and
/// the other end not, whose plane holds the other end exactly. Each star is
/// gathered into the flips' own star; costs the two stars.
template <typename DT, typename Index, typename Coord>
auto tet_subsegment_on_protected_plane(
    const DT &dt, Index k, tet_segment_recovery<Index, Coord> &recovery)
    -> bool {
  const auto &row = recovery.subsegments[std::size_t(k)];
  const auto &owner = dt.owner();
  const auto cells = dt.tets();
  auto &star = recovery.flips.star.cells;
  const auto on_plane = [&](Index end, Index other) {
    star.clear();
    auto &stamps = open_tet_star_stamps(dt);
    bool ticketed = false;
    gather_tet_star(dt, end, enter_tet_site_star(dt, end, row.hint, ticketed),
                    stamps, star);
    for (auto cell : star) {
      const auto corners = cells[std::size_t(cell)];
      for (std::size_t slot = 0; slot < 4; ++slot) {
        if (corners[slot] == end || !tet_facet_is_protected(owner, cell, slot))
          continue;
        const auto facet = tet_facet(corners, slot);
        if (facet[0] != other && facet[1] != other && facet[2] != other &&
            tet_orient3d_sites(owner, facet[0], facet[1], facet[2], other) == 0)
          return true;
      }
    }
    return false;
  };
  return row.a != row.b && (on_plane(row.a, row.b) || on_plane(row.b, row.a));
}

} // namespace tf::topology::cdt::dt3
