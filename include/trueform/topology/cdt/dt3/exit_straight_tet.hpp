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
#include "../../../exact/meta.hpp"
#include "../../../exact/orient3d.hpp"
#include "./tet_deepest_of.hpp"
#include "./tet_facets.hpp"
#include "./tet_orient3d_sign.hpp"
#include "./tet_position.hpp"
#include "./tet_with_sites.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The slot of the finite cell `tet` through which the straight walk from
/// the corners `start` toward the target leaves it (@ref walk_straight_tet),
/// `-1` where the cell holds the target, its facets included.
template <typename Owner, typename Target>
auto exit_straight_tet(const Owner &owner,
                       const std::array<typename Owner::index_type, 4> &start,
                       typename Owner::index_type tet, const Target &target)
    -> int {
  using Index = typename Owner::index_type;
  const auto corners = owner._corners[std::size_t(tet)];
  int target_depth = 0;
  if constexpr (std::is_integral_v<Target>)
    target_depth = tet_deepest_of(owner, Index(target));
  else
    target_depth = target.depth;
  const int depth =
      std::max(target_depth,
               tet_deepest_of(owner, start[0], start[1], start[2], start[3],
                              corners[0], corners[1], corners[2], corners[3]));
  return tet_with_sites(owner, depth, [&](const auto &sites) {
    using lattice = typename std::decay_t<decltype(sites)>::int_type;
    using T2 = typename tf::exact::meta<lattice>::T2;
    const auto q = [&] {
      if constexpr (std::is_integral_v<Target>)
        return sites[std::size_t(target)].pt;
      else
        return sites.point(target);
    }();
    const auto at = [&sites](Index slot) {
      return sites[std::size_t(slot)].pt;
    };
    const auto value = [&](std::size_t k, Index a, Index b) {
      return tf::exact::orient3d_value_scaled<lattice>(at(start[k]), q, at(a),
                                                       at(b));
    };
    // the side of the plane through the segment's line and the edge a b
    // the moved start lies on
    const auto side = [&](Index a, Index b) {
      T2 v = value(0, a, b);
      if (v == T2(0))
        v = value(1, a, b) + value(2, a, b) + value(3, a, b);
      for (std::size_t k = 1; k < 3 && v == T2(0); ++k)
        v = value(k, a, b);
      return v > T2(0) ? 1 : v < T2(0) ? -1 : 0;
    };
    for (std::size_t slot = 0; slot < 4; ++slot) {
      const auto facet = tet_facet(corners, slot);
      if (tet_orient3d_sign<lattice>(at(facet[0]), at(facet[1]), at(facet[2]),
                                     q) <= 0)
        continue;
      const int ab = side(facet[0], facet[1]);
      const int bc = side(facet[1], facet[2]);
      const int ca = side(facet[2], facet[0]);
      if ((ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0))
        return int(slot);
    }
    return -1;
  });
}

} // namespace tf::topology::cdt::dt3
