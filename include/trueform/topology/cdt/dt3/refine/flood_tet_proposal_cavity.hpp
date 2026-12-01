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
#include "../tet_cavity_sides.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_flood_marks.hpp"
#include "../tet_insphere_conflict_sites.hpp"
#include "../tet_orient3d_sites.hpp"
#include "../tet_position.hpp"
#include "./tet_boundary_facet.hpp"
#include "./tet_flood_verdict.hpp"
#include "./tet_proposal_flood_scratch.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// The conflict cavity of `point`, ranked by `name` as its site would be,
/// grown from `seed` over the standing complex, which it reads and never
/// writes: the barred flood and the visibility shrink of
/// @ref flood_tet_cavity under the protected lane, its marks the scratch's
/// own. A hull cell never joins it, the walls closing the kept region it
/// floods. A cavity whose corner no boundary facet holds would drop that
/// site with the star, and is given back as a wrapped one is. THE FLOOD IS
/// BOUNDED: it stops as `big` once its cavity would hold more than `cap`
/// cells, so a flood costs at most its cap whatever its cavity would be. A
/// `small` cavity is left whole in `scratch`, its cells and its boundary,
/// and whether the shrink gave any cell back (`shrunk`).
template <typename Owner>
auto flood_tet_proposal_cavity(
    const Owner &owner, typename Owner::index_type seed,
    typename Owner::index_type name,
    const tet_position<typename Owner::coord_type> &point, std::size_t cap,
    tet_proposal_flood_scratch<typename Owner::index_type> &scratch)
    -> tet_flood_verdict {
  using Index = typename Owner::index_type;
  auto &marks = scratch.marks;
  auto &cavity = scratch.cavity;
  auto &entered = scratch.entered;
  auto &boundary = scratch.boundary;
  open_tet_flood_marks(marks);
  scratch.shrunk = false;
  cavity.clear();
  entered.clear();
  boundary.clear();
  const auto finite = [&owner](Index cell) {
    return owner._corners[std::size_t(cell)][3] != Owner::infinite;
  };
  const auto conflicts = [&owner, name, &point](Index cell) {
    const auto c = owner._corners[std::size_t(cell)];
    return tet_insphere_conflict_toward(owner, c[0], c[1], c[2], c[3], name,
                                        point);
  };
  const auto inside = [&marks](Index cell) {
    return tet_flood_bits(marks, cell) == tet_flood_taken;
  };
  const auto mate_of = [&owner](Index side, Index cell) {
    const auto sides = owner._neighbors[std::size_t(side)];
    return Index(std::size_t(sides[1] == cell) +
                 2 * std::size_t(sides[2] == cell) +
                 3 * std::size_t(sides[3] == cell));
  };
  if (!finite(seed) || !conflicts(seed))
    return tet_flood_verdict::died;
  mark_tet_flood(marks, seed, tet_flood_taken);
  cavity.push_back(seed);
  entered.push_back(std::uint8_t(tet_cavity_seed_entrance));
  bool wrapped = false;
  for (std::size_t head = 0; head < cavity.size(); ++head) {
    const Index cell = cavity[head];
    const std::size_t entrance = entered[head];
    const auto *asked = tet_cavity_sides[entrance];
    const std::size_t n_asked =
        3 + std::size_t(entrance == tet_cavity_seed_entrance);
    for (std::size_t k = 0; k < n_asked; ++k) {
      const std::size_t slot = asked[k];
      const Index side = owner._neighbors[std::size_t(cell)][slot];
      const bool wall = tet_facet_is_protected(owner, cell, slot);
      if (tet_flood_bits(marks, side) & tet_flood_taken) {
        wrapped = wrapped || wall;
        continue;
      }
      const Index mate = mate_of(side, cell);
      if (!wall && finite(side) && conflicts(side)) {
        if (cavity.size() == cap)
          return tet_flood_verdict::big;
        mark_tet_flood(marks, side, tet_flood_taken);
        cavity.push_back(side);
        entered.push_back(std::uint8_t(mate));
        continue;
      }
      boundary.push_back({side, mate});
    }
  }
  for (;;) {
    bool shrunk = false;
    for (const auto &facet : boundary) {
      if (inside(facet.cell)) {
        wrapped = true;
        continue;
      }
      if (!finite(facet.cell) && facet.slot != 3)
        continue;
      const auto corners = tet_facet(owner._corners[std::size_t(facet.cell)],
                                     std::size_t(facet.slot));
      if (tet_orient3d_toward(owner, corners[0], corners[1], corners[2],
                              point) > 0)
        continue;
      if (tet_facet_is_protected(owner, facet.cell, std::size_t(facet.slot))) {
        wrapped = true;
        continue;
      }
      mark_tet_flood(
          marks,
          owner._neighbors[std::size_t(facet.cell)][std::size_t(facet.slot)],
          tet_flood_left);
      shrunk = true;
    }
    if (wrapped || !shrunk)
      break;
    scratch.shrunk = true;
    std::size_t kept = 0;
    for (auto cell : cavity)
      if (!(tet_flood_bits(marks, cell) & tet_flood_left))
        cavity[kept++] = cell;
    cavity.erase_till_end(cavity.begin() + std::ptrdiff_t(kept));
    if (!cavity.size()) {
      wrapped = true;
      break;
    }
    boundary.clear();
    for (auto cell : cavity)
      for (std::size_t slot = 0; slot < 4; ++slot) {
        const Index side = owner._neighbors[std::size_t(cell)][slot];
        if (!inside(side))
          boundary.push_back({side, mate_of(side, cell)});
      }
  }
  if (wrapped)
    return tet_flood_verdict::died;
  // every corner of the cavity's cells stands on its rim, or the star would
  // drop a site
  auto &rim = scratch.rim;
  open_tet_flood_marks(rim);
  for (const auto &facet : boundary)
    for (auto corner : tet_facet(owner._corners[std::size_t(facet.cell)],
                                 std::size_t(facet.slot)))
      mark_tet_flood(rim, corner, tet_flood_taken);
  for (auto cell : cavity)
    for (auto corner : owner._corners[std::size_t(cell)])
      if (!tet_flood_bits(rim, corner))
        return tet_flood_verdict::died;
  return tet_flood_verdict::small;
}

} // namespace tf::topology::cdt::dt3
