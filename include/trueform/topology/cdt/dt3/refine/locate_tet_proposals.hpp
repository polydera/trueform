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
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../tet_site_position.hpp"
#include "../walk_straight_tet.hpp"
#include "./tet_refinement_proposal.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Locate every proposal's point in the standing complex `owner`, in
/// parallel: `seeds[p]` the cell holding it, walked to from the proposal's
/// cell (@ref walk_straight_tet), `-1` where no cell `winding` keeps holds
/// it — the point lies beyond a wall — or a site already stands at it. O(the
/// walks).
template <typename Owner>
auto locate_tet_proposals(
    const Owner &owner,
    const tf::buffer<tet_refinement_proposal<
        typename Owner::index_type, typename Owner::coord_type>> &proposals,
    const tf::buffer<int> &winding,
    tf::buffer<typename Owner::index_type> &seeds) -> void {
  using Index = typename Owner::index_type;
  const std::size_t n = proposals.size();
  seeds.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&owner, &proposals, &winding, &seeds](std::size_t p) {
        const auto &point = proposals[p].point;
        const Index seed = walk_straight_tet(owner, point, proposals[p].cell);
        bool kept = std::size_t(seed) < winding.size() &&
                    winding[std::size_t(seed)] > 0;
        for (std::size_t k = 0; kept && k < 4; ++k)
          kept = !(tet_site_position(
                       owner, owner._corners[std::size_t(seed)][k]) == point);
        seeds[p] = kept ? seed : Index(-1);
      },
      tf::checked(64));
}

} // namespace tf::topology::cdt::dt3
