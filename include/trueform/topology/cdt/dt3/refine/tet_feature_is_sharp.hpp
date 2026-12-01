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
#include "../../../../core/constants.hpp"
#include "../find_tet_edge.hpp"
#include "../recovery/tet_piece_row.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_edge_ref.hpp"
#include "../tet_edge_star.hpp"
#include "../tet_site_position.hpp"
#include "./tet_position_point.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The wedge below which a segment's piece is sharp, in degrees.
inline constexpr double tet_sharp_dihedral = 72.0;

/// Whether the segment's piece from site `a` to site `b` stands at a sharp
/// corner of the domain `winding` keeps: the wedge the kept cells about its
/// edge close, the sum of their dihedral angles there, is under
/// @ref tet_sharp_dihedral. The angle is a criterion, measured in doubles
/// over the sites' positions. An edge no cell holds is not sharp; an acute
/// corner between two pieces is the shells' (@ref tet_segment_split_point),
/// never a refusal.
template <typename Owner>
auto tet_segment_is_sharp(const Owner &owner, const tf::buffer<int> &winding,
                          typename Owner::index_type a,
                          typename Owner::index_type b,
                          tet_edge_star<typename Owner::index_type> &star)
    -> bool {
  using Index = typename Owner::index_type;
  tet_edge_ref<Index> edge{};
  if (!find_tet_edge(owner, a, b, edge, star))
    return false;
  const auto at = [&owner](Index site) {
    return tet_position_point(tet_site_position(owner, site));
  };
  const auto minus = [](const std::array<double, 3> &x,
                        const std::array<double, 3> &y) {
    return std::array<double, 3>{x[0] - y[0], x[1] - y[1], x[2] - y[2]};
  };
  const auto dot = [](const std::array<double, 3> &x,
                      const std::array<double, 3> &y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const auto angle = [&dot](const std::array<double, 3> &x,
                            const std::array<double, 3> &y) {
    const double c = dot(x, y) / std::sqrt(dot(x, x) * dot(y, y));
    return std::acos(std::max(-1.0, std::min(1.0, c))) * 180.0 / tf::pi<double>;
  };
  const auto pa = at(a), pb = at(b);
  const auto axis = minus(pb, pa);
  // a vector across the edge toward `x`, normal to the edge
  const auto across = [&](const std::array<double, 3> &x) {
    const auto r = minus(x, pa);
    const double t = dot(r, axis) / dot(axis, axis);
    return std::array<double, 3>{r[0] - t * axis[0], r[1] - t * axis[1],
                                 r[2] - t * axis[2]};
  };
  double wedge = 0.0;
  auto spin = edge;
  do {
    const auto corners = tet_edge_corners(owner, spin);
    if (corners[2] != Owner::infinite && corners[3] != Owner::infinite) {
      const auto pc = at(corners[2]), pd = at(corners[3]);
      if (std::size_t(spin.cell) < winding.size() &&
          winding[std::size_t(spin.cell)] > 0)
        wedge += angle(across(pc), across(pd));
    }
    spin = tet_edge_next(owner, spin);
  } while (spin.cell != edge.cell);
  return wedge < tet_sharp_dihedral;
}

/// Whether the protected facet of the sites `key` stands at a sharp corner:
/// an edge of it a segment's piece runs along is sharp
/// (@ref tet_segment_is_sharp).
template <typename Owner, typename Coord>
auto tet_facet_is_sharp(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const tf::buffer<int> &winding,
    const std::array<typename Owner::index_type, 3> &key,
    tet_edge_star<typename Owner::index_type> &star) -> bool {
  using Index = typename Owner::index_type;
  for (std::size_t e = 0; e < 3; ++e) {
    const Index x = key[e], y = key[(e + 1) % 3];
    if (tet_piece_row(recovery, x, y) != Index(-1) &&
        tet_segment_is_sharp(owner, winding, x, y, star))
      return true;
  }
  return false;
}

} // namespace tf::topology::cdt::dt3
