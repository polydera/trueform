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
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_site_position.hpp"
#include "./tet_position_distance2.hpp"
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The share of a corner's shortest incident segment its protecting ball
/// spans.
inline constexpr double tet_corner_ball_share = 0.95;

/// Into `balls`, per site of `owner` as the refinement starts, the radius
/// of the protecting ball a corner takes once a split is placed on a shell
/// about it: @ref tet_corner_ball_share of the shortest input segment of
/// `recovery` it ends, `0` for a site that ends none, read over the site's
/// run of segment ends. A once-stated fact of the input, measured in
/// doubles. O(sites + segments).
template <typename Owner, typename Coord>
auto state_tet_corner_balls(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    tf::buffer<double> &balls) -> void {
  balls.allocate(tet_site_count(owner));
  const auto &rows = recovery.subsegments;
  const auto &runs = recovery.end_runs;
  tf::parallel_for_each(
      tf::make_sequence_range(balls.size()),
      [&](std::size_t site) {
        double ball = 0;
        if (site + 1 < runs.size())
          for (auto i = std::size_t(runs[site]);
               i < std::size_t(runs[site + 1]); ++i) {
            const auto s = std::size_t(recovery.ends[i].segment);
            const double length = std::sqrt(tet_position_distance2(
                tet_site_position(owner,
                                  rows[std::size_t(recovery.first[s])].a),
                tet_site_position(owner,
                                  rows[std::size_t(recovery.last[s])].b)));
            if (ball == 0 || tet_corner_ball_share * length < ball)
              ball = tet_corner_ball_share * length;
          }
        balls[site] = ball;
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
