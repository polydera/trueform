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
#include "./exit_straight_tet.hpp"
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Walk the segment from a point inside `hint` to the target, the site
/// `target` or a free position, to the finite cell holding it, its facets
/// included, or the hull cell whose base the segment leaves the complex
/// through. The segment starts at the hint's corner zero moved symbolically
/// into the hint, toward its barycenter and then toward its corners one and
/// two by infinitesimals of rising order (orient3d is affine in each point,
/// so the start's side of a plane is the first nonzero of corner zero's, the
/// three other corners' sum, corner one's and corner two's), so it meets no
/// edge and no vertex of the complex before the target: each
/// cell it crosses is left through the one facet the target lies strictly
/// beyond and the segment passes through, a convex cell is crossed once,
/// and the walk ends in any triangulation, Delaunay or not, after the cells
/// the segment crosses. A target on a facet, an edge or a vertex ends in
/// the first cell holding it the segment reaches. A hint that is a hull cell
/// starts from the finite cell across its base.
template <typename Owner, typename Target>
auto walk_straight_tet(const Owner &owner, const Target &target,
                       typename Owner::index_type hint) ->
    typename Owner::index_type {
  using Index = typename Owner::index_type;
  if (owner._corners[std::size_t(hint)][3] == Owner::infinite)
    hint = owner._neighbors[std::size_t(hint)][3];
  const auto row = owner._corners[std::size_t(hint)];
  const std::array<Index, 4> start{row[0], row[1], row[2], row[3]};
  for (auto tet = hint;;) {
    const auto corners = owner._corners[std::size_t(tet)];
    if (corners[3] == Owner::infinite)
      return tet;
    const int exit = exit_straight_tet(owner, start, tet, target);
    if (exit < 0)
      return tet;
    tet = owner._neighbors[std::size_t(tet)][std::size_t(exit)];
  }
}

} // namespace tf::topology::cdt::dt3
