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
#include "../recovery/tet_piece_row.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_facets.hpp"
#include "../tet_position.hpp"
#include "./tet_feature_encroached.hpp"
#include "./tet_refinement_feature.hpp"
#include <algorithm>
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The feature `point` encroaches among the protected facets
/// `walls` names, as tickets `4 * cell + slot`: the walls a cavity met, or
/// the one a walk crossed. A lower level preempts a higher: a segment's piece
/// — an edge of a wall a row of `recovery` runs along — whose diametral ball
/// holds the point first, else a wall whose equatorial ball holds it
/// (@ref tet_feature_encroached); among one level the least key, so the
/// feature is a function of the walls as a set. Returns whether one is.
template <typename Owner, typename Coord, typename Walls>
auto find_tet_encroached_feature(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const tet_position<typename Owner::coord_type> &point, const Walls &walls,
    tet_refinement_feature<typename Owner::index_type,
                           typename Owner::coord_type> &feature) -> bool {
  using Index = typename Owner::index_type;
  feature = {};
  const auto offer = [&feature, &point](std::uint8_t level,
                                        const std::array<Index, 3> &key) {
    if (feature.level == tet_no_feature || level < feature.level ||
        (level == feature.level && key < feature.key))
      feature = {level, key, point};
  };
  for (const auto ticket : walls) {
    const auto corners = tet_facet(owner._corners[std::size_t(ticket) / 4],
                                   std::size_t(ticket) % 4);
    for (std::size_t e = 0; e < 3; ++e) {
      const Index x = corners[e], y = corners[(e + 1) % 3];
      if (tet_segment_encroached(owner, x, y, point) &&
          tet_piece_row(recovery, x, y) != Index(-1))
        offer(tet_segment_level, {std::min(x, y), std::max(x, y), Index(-1)});
    }
  }
  if (feature.level != tet_no_feature)
    return true;
  for (const auto ticket : walls) {
    auto key = tet_facet(owner._corners[std::size_t(ticket) / 4],
                         std::size_t(ticket) % 4);
    if (tet_facet_encroached(owner, key[0], key[1], key[2], point)) {
      std::sort(key.begin(), key.end());
      offer(tet_facet_level, key);
    }
  }
  return feature.level != tet_no_feature;
}

} // namespace tf::topology::cdt::dt3
