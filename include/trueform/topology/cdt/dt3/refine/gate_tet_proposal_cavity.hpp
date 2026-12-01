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
#include "../tet_site_position.hpp"
#include "./find_tet_encroached_feature.hpp"
#include "./tet_flood_verdict.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_point_is_crowded.hpp"
#include "./tet_position_distance2.hpp"
#include "./tet_refinement_feature.hpp"
#include "./tet_refinement_proposal.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace tf::topology::cdt::dt3 {

/// What a proposal's cavity states before its star is written, the one
/// policy the election and the alone insertion read: `crowded` where its
/// point lies inside the insertion radius of a site of the cavity, `sites`
/// its sites in groups, a site free to stand in more than one
/// (@ref tet_point_is_crowded), `encroached` where a wall among `walls` —
/// protected facets as tickets `4 * cell + slot`, the cavity's or the one its
/// point lies beyond — holds a feature it encroaches
/// (@ref find_tet_encroached_feature), the feature in `feature`, and `small`
/// otherwise. `radius` receives the radius the point would be inserted
/// with: the shorter of its judged cell's shortest edge and its distance to
/// the nearest site of the cavity.
template <typename Owner, typename Coord, typename Sites, typename Walls>
auto gate_tet_proposal_cavity(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const tf::buffer<tet_insertion_radius<typename Owner::index_type>> &radii,
    const tet_refinement_proposal<typename Owner::index_type,
                                  typename Owner::coord_type> &proposal,
    const Sites &sites, const Walls &walls,
    tet_refinement_feature<typename Owner::index_type,
                           typename Owner::coord_type> &feature,
    double &radius) -> tet_flood_verdict {
  using Index = typename Owner::index_type;
  double nearest2 = std::numeric_limits<double>::infinity();
  for (const auto &group : sites)
    if (tet_point_is_crowded(owner, radii, group, proposal.point,
                             tet_site_carrier::interior, Index(-1),
                             std::array<Index, 2>{Index(-1), Index(-1)},
                             nearest2) != tet_crowding::none)
      return tet_flood_verdict::crowded;
  {
    const auto row = owner._corners[std::size_t(proposal.cell)];
    double shortest2 = nearest2;
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = i + 1; j < 4; ++j)
        if (row[i] != Owner::infinite && row[j] != Owner::infinite)
          shortest2 = std::min(
              shortest2,
              tet_position_distance2(tet_site_position(owner, row[i]),
                                     tet_site_position(owner, row[j])));
    radius = std::sqrt(shortest2);
  }
  feature = {};
  if (!walls.size() || !find_tet_encroached_feature(
                           owner, recovery, proposal.point, walls, feature))
    return tet_flood_verdict::small;
  return tet_flood_verdict::encroached;
}

} // namespace tf::topology::cdt::dt3
