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
#include "../../../core/buffer.hpp"
#include "../../../core/none.hpp"
#include "./close_tet_cavity_links.hpp"
#include "./open_tet_cavity_links.hpp"
#include "./state_tet_cavity_facet.hpp"
#include "./tet_cavity_links.hpp"
#include "./tet_cavity_sides.hpp"
#include "./tet_conflicts.hpp"
#include "./tet_facets.hpp"
#include "./tet_site_position.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// How a cavity's discovery ended.
enum class tet_discovery { found, refused, killed, wrapped };

/// Flood the conflict cavity of `site` from `seed` under the ownership `own`,
/// stating its boundary as tickets `4 * cell + slot`. A barred flood states
/// no facet of `links`: its caller states them on the boundary it writes,
/// which a shrinking cavity leaves elsewhere, and reads the pinch there.
/// A side is entered as `own` admits it, and keeps the verdict
/// `own` records for it, so it is asked once. A side `bar(cell, slot)` names
/// is boundary without being asked, and one already inside wraps the cavity;
/// a cell `kill(cell, entrance)` names as it is taken ends the flood, its
/// entrance the slot it was entered through, `tet_cavity_seed_entrance` for
/// the seed: only the corner opposite it is new to the flood, so a test of
/// the cavity's vertices asks each at most once per cell bringing it. Both
/// compile out where given `tf::none`. `refused` where the ownership refuses
/// a cell.
template <typename Owner, typename Ownership, typename Bar = tf::none_t,
          typename Kill = tf::none_t>
auto discover_owned_tet_cavity(
    const Owner &owner, const Ownership &own, typename Owner::index_type site,
    typename Owner::index_type seed,
    tf::buffer<typename Owner::index_type> &cavity,
    tf::buffer<std::uint8_t> &entered,
    tf::buffer<typename Owner::index_type> &boundary,
    tet_cavity_links<typename Owner::index_type> &links, const Bar &bar = {},
    const Kill &kill = {}) -> tet_discovery {
  using Index = typename Owner::index_type;
  constexpr bool bars = !std::is_same_v<Bar, tf::none_t>;
  constexpr bool kills = !std::is_same_v<Kill, tf::none_t>;
  cavity.clear();
  entered.clear();
  boundary.clear();
  open_tet_cavity_links(links, tet_site_count(owner));
  cavity.push_back(seed);
  entered.push_back(std::uint8_t(tet_cavity_seed_entrance));
  own.seed(seed);
  if constexpr (kills)
    if (kill(seed, tet_cavity_seed_entrance))
      return tet_discovery::killed;
  const auto hold = [&own](Index mate) { return own.hold(mate); };
  // The side a cell was entered through is its cavity's own and is not asked.
  for (std::size_t head = 0; head < cavity.size(); ++head) {
    const auto cell = cavity[head];
    const std::size_t entrance = entered[head];
    const auto *asked = tet_cavity_sides[entrance];
    const std::size_t n_asked =
        3 + std::size_t(entrance == tet_cavity_seed_entrance);
    for (std::size_t k = 0; k < n_asked; ++k) {
      const std::size_t slot = asked[k];
      const auto side = owner._neighbors[std::size_t(cell)][slot];
      int verdict = own.enter(side);
      if (verdict < 0)
        return tet_discovery::refused;
      const auto sides = owner._neighbors[std::size_t(side)];
      const std::size_t mate = std::size_t(sides[1] == cell) +
                               2 * std::size_t(sides[2] == cell) +
                               3 * std::size_t(sides[3] == cell);
      bool barred = false;
      if constexpr (bars)
        barred = bar(cell, slot);
      if (barred) {
        if (verdict == 2)
          return tet_discovery::wrapped;
      } else if (!verdict) {
        const int inside = tet_conflicts(owner, side, site, hold);
        if (inside < 0) {
          own.refuse(side);
          return tet_discovery::refused;
        }
        if (!own.classify(side, inside))
          return tet_discovery::refused;
        verdict = inside ? 2 : 1;
        if (inside) {
          cavity.push_back(side);
          entered.push_back(std::uint8_t(mate));
          if constexpr (kills)
            if (kill(side, mate))
              return tet_discovery::killed;
        }
      }
      if (barred || verdict == 1) {
        boundary.push_back(Index(4 * std::size_t(side) + mate));
        if constexpr (!bars)
          state_tet_cavity_facet(links, tet_facet(owner._corners[side], mate));
      }
    }
  }
  // a barred side the flood entered later stands inside its own boundary
  if constexpr (bars)
    for (const auto ticket : boundary)
      if (own.enter(Index(std::size_t(ticket) / 4)) == 2)
        return tet_discovery::wrapped;
  if constexpr (!bars)
    close_tet_cavity_links(links);
  return tet_discovery::found;
}

} // namespace tf::topology::cdt::dt3
