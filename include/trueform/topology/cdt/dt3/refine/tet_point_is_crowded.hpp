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
#include "../tet_position.hpp"
#include "../tet_site_position.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_position_distance2.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// What holds a point a placement reads: nothing, a site's insertion radius,
/// or a corner's protecting ball.
enum class tet_crowding : std::uint8_t { none, radius, ball };

/// THE TERMINATION BOUND: what holds `point`, to stand on `kind` and
/// `carrier` — a segment's point with the segment's input ends `ends` —
/// among the radii of `sites`, the sites of the cells a placement reads
/// (@ref tet_insertion_radius). A site on a boundary carrier other than the
/// point's bars nothing; a corner's protecting ball bars an interior point
/// and a point of a segment the corner ends, every other short edge at a
/// corner being the input's. `nearest2` receives the squared distance to the
/// nearest of them. One reading for every placement: the flood, the alone
/// insertion and a feature split.
template <typename Owner, typename Sites>
auto tet_point_is_crowded(
    const Owner &owner,
    const tf::buffer<tet_insertion_radius<typename Owner::index_type>> &radii,
    const Sites &sites, const tet_position<typename Owner::coord_type> &point,
    tet_site_carrier kind, typename Owner::index_type carrier,
    const std::array<typename Owner::index_type, 2> &ends, double &nearest2)
    -> tet_crowding {
  auto crowded = tet_crowding::none;
  for (const auto site : sites) {
    if (site < 0 || site == Owner::infinite)
      continue;
    const double d2 =
        tet_position_distance2(point, tet_site_position(owner, site));
    if (d2 < nearest2)
      nearest2 = d2;
    if (std::size_t(site) >= radii.size())
      continue;
    const auto &own = radii[std::size_t(site)];
    if (!(own.radius > 0) || d2 >= own.radius * own.radius)
      continue;
    if (own.kind == tet_site_carrier::corner) {
      if (kind == tet_site_carrier::interior ||
          (kind == tet_site_carrier::segment &&
           (site == ends[0] || site == ends[1])))
        crowded = tet_crowding::ball;
      continue;
    }
    const bool other_carrier = kind != tet_site_carrier::interior &&
                               own.kind != tet_site_carrier::interior &&
                               (own.kind != kind || own.carrier != carrier);
    if (!other_carrier && crowded == tet_crowding::none)
      crowded = tet_crowding::radius;
  }
  return crowded;
}

} // namespace tf::topology::cdt::dt3
