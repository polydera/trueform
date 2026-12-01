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
#include "../locate_tet_facet.hpp"
#include "../recovery/tet_piece_row.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_edge_ref.hpp"
#include "../tet_edge_star.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_site_position.hpp"
#include "./tet_position_point.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The steps a walk to a facet's split point takes before it gives up.
inline constexpr std::size_t tet_facet_walk_steps = 64;

/// The subface of the facet of the protected triangle `key` (corner slots
/// ascending) whose triangle holds `aim` in the facet's plane, walked from
/// `key` across the in-facet edge `aim` lies farthest beyond, each step to
/// the subface the facet's owner holds across it: into `host`, slots
/// ascending. A walk that meets a segment's piece names it in `rim` and
/// stops there. A criterion, measured in doubles over the sites' positions;
/// the walk is bounded by @ref tet_facet_walk_steps. Returns whether it
/// ended in a subface or at a piece.
template <typename Owner, typename Coord>
auto walk_tet_facet_target(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const std::array<typename Owner::index_type, 3> &key,
    const std::array<double, 3> &aim,
    tet_edge_star<typename Owner::index_type> &star,
    std::array<typename Owner::index_type, 3> &host,
    std::array<typename Owner::index_type, 2> &rim) -> bool {
  using Index = typename Owner::index_type;
  const auto at = [&owner](Index site) {
    return tet_position_point(tet_site_position(owner, site));
  };
  host = key;
  rim = {Index(-1), Index(-1)};
  for (std::size_t step = 0; step < tet_facet_walk_steps; ++step) {
    const auto p0 = at(host[0]), p1 = at(host[1]), p2 = at(host[2]);
    const std::array<std::array<double, 3>, 3> p{p0, p1, p2};
    double u[3], v[3];
    for (std::size_t k = 0; k < 3; ++k) {
      u[k] = p1[k] - p0[k];
      v[k] = p2[k] - p0[k];
    }
    const double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]};
    // the weight of the corner opposite edge `e`, over twice the area
    std::size_t beyond = 3;
    double least = 0;
    for (std::size_t e = 0; e < 3; ++e) {
      const auto &x = p[e];
      const auto &y = p[(e + 1) % 3];
      double a[3], b[3];
      for (std::size_t k = 0; k < 3; ++k) {
        a[k] = y[k] - x[k];
        b[k] = aim[k] - x[k];
      }
      const double c[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                           a[0] * b[1] - a[1] * b[0]};
      const double w = c[0] * n[0] + c[1] * n[1] + c[2] * n[2];
      if (w < least) {
        least = w;
        beyond = e;
      }
    }
    if (beyond == 3)
      return true;
    const Index x = host[beyond], y = host[(beyond + 1) % 3];
    if (tet_piece_row(recovery, x, y) != Index(-1)) {
      rim = {x, y};
      return true;
    }
    const Index ticket = locate_tet_facet(owner, host, star);
    if (ticket == Owner::none)
      return false;
    const Index cell = Index(std::size_t(ticket) / 4);
    const Index face = owner._owners[std::size_t(ticket)];
    const Index z = host[(beyond + 2) % 3];
    // the subface across x y the same owner holds
    const auto edge = tet_edge_of(owner, cell, x, y);
    Index next = Owner::none;
    auto spin = edge;
    do {
      const auto c = tet_edge_corners(owner, spin);
      const std::size_t oppo = tet_edge_oppo(spin);
      if (c[2] != z && c[2] != Owner::infinite &&
          tet_facet_is_protected(owner, spin.cell, oppo) &&
          owner._owners[4 * std::size_t(spin.cell) + oppo] == face)
        next = c[2];
      spin = tet_edge_next(owner, spin);
    } while (spin.cell != edge.cell && next == Owner::none);
    if (next == Owner::none)
      return false;
    host = {x, y, next};
    std::sort(host.begin(), host.end());
  }
  return false;
}

} // namespace tf::topology::cdt::dt3
