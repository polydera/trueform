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
#include "../../../exact/insphere.hpp"
#include "./tet_deep_lattice.hpp"
#include "./tet_deepest_of.hpp"
#include "./tet_site_position.hpp"
#include "./tet_site_width.hpp"
#include "./tet_with_sites.hpp"
#include "./tetrahedralization_owner.hpp"
#include <cstddef>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The exact sign, with no symbolic tie-break, of the site `e` against the
/// circumsphere of the positively oriented cell `c0 c1 c2 c3`: `+1` inside,
/// `0` on it, `-1` outside, on their floors while every site stands on the
/// frame, else read at the deepest depth among the five.
template <typename Index, typename Coord, typename Int>
auto tet_insphere_sign_sites(
    const tetrahedralization_owner<Index, Coord, Int> &owner,
    typename tetrahedralization_owner<Index, Coord, Int>::index_type c0,
    typename tetrahedralization_owner<Index, Coord, Int>::index_type c1,
    typename tetrahedralization_owner<Index, Coord, Int>::index_type c2,
    typename tetrahedralization_owner<Index, Coord, Int>::index_type c3,
    typename tetrahedralization_owner<Index, Coord, Int>::index_type e) -> int {
  const auto lanes = tet_site_lanes_of(owner);
  if constexpr (tet_deep_lattice<Int, Coord>::cap > 0)
    if (lanes.deepest)
      return tet_with_sites(
          owner, tet_deepest_of(owner, c0, c1, c2, c3, e),
          [&](const auto &sites) {
            using lattice = typename std::decay_t<decltype(sites)>::int_type;
            return tf::exact::insphere_sign_scaled<lattice>(
                sites[std::size_t(c0)].pt, sites[std::size_t(c1)].pt,
                sites[std::size_t(c2)].pt, sites[std::size_t(c3)].pt,
                sites[std::size_t(e)].pt);
          });
  constexpr bool exact_images = tet_site_width<Int, Coord>::value <= 52;
  return tf::exact::insphere_sign_scaled<Int, exact_images>(
      lanes.shallow(c0).pt, lanes.shallow(c1).pt, lanes.shallow(c2).pt,
      lanes.shallow(c3).pt, lanes.shallow(e).pt);
}

} // namespace tf::topology::cdt::dt3
