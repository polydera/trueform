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
#include "../close_tet_cavity_links.hpp"
#include "../discover_owned_tet_cavity.hpp"
#include "../locate_owned_tet.hpp"
#include "../open_tet_cavity_links.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../state_tet_cavity_facet.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_cavity_links.hpp"
#include "../tet_cavity_sides.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_flood_marks.hpp"
#include "../tet_insphere_conflict_sites.hpp"
#include "../tet_orient3d_sites.hpp"
#include "../tet_range_ownership.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "../write_tet_cavity.hpp"
#include "./find_tet_encroached_feature.hpp"
#include "./tet_band_stream.hpp"
#include "./tet_band_workspace.hpp"
#include "./tet_position_distance2.hpp"
#include "./tet_refinement_feature.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE STREAM of one range of a band's pass, its points in the pass's order,
/// each staged at `first` plus its kept position, on the range ownership of
/// `[low, high)` on the pass's curve. A point walks from its start, else from
/// the stream's last star where its judged cell died this round; its cavity
/// is the kernel's discovery, barred by the walls and killed at the first
/// cavity vertex within half the sum of its spacing and the vertex's size,
/// asked as the cell bringing it is taken; the cavity shrinks to what the point
/// sees, and a cavity that wraps a wall or leaves a vertex off its rim dies.
/// Where `refines_surface`, a point beyond a wall's feature dies and states
/// the feature, whose split is its recourse; a preserved surface has no
/// recourse and no such death — its point stands in the cavity the walls
/// bound. The star is
/// written by the kernel's write into the cavity's rows and the stream's pool,
/// its rows stamped with the stream's `name`. A point the range cannot finish —
/// a foreign cell on its walk or in its cavity, a start it cannot read, the
/// pool spent — is deferred, keeping where it stood. One stream writes only
/// cells its range owns, so the streams of a pass run beside each other and
/// the pass is the same at any worker count.
template <typename Owner, typename RecoveryCoord>
auto stream_tet_band_range(
    Owner &owner, tf::buffer<int> &winding,
    const tet_segment_recovery<typename Owner::index_type, RecoveryCoord>
        &recovery,
    bool refines_surface,
    tet_band_workspace<typename Owner::index_type, typename Owner::coord_type>
        &band,
    tf::buffer<char> &dead, tf::buffer<std::uint32_t> &killed,
    tf::buffer<std::uint32_t> &seeded, std::size_t first, std::uint32_t round,
    const tet_band_curve<typename Owner::coord_type> &curve, std::uint64_t pass,
    std::uint64_t low, std::uint64_t high, std::uint32_t name,
    tet_band_stream<typename Owner::index_type, typename Owner::coord_type>
        &stream,
    tet_band_star_scratch<typename Owner::index_type> &star) -> void {
  using Index = typename Owner::index_type;
  auto &scratch = stream.flood;
  auto &marks = scratch.marks;
  auto &cavity = scratch.cavity;
  auto &entered = scratch.entered;
  auto &boundary = star.tickets;
  auto &links = star.links;
  const tet_range_ownership<Owner> own{owner, band.keys, curve, pass,
                                       low,   high,      marks};
  const auto finite = [&owner](Index c) {
    return owner._corners[std::size_t(c)][3] != Owner::infinite;
  };
  const auto inside = [&marks](Index c) {
    return tet_flood_bits(marks, c) == tet_flood_taken;
  };
  const auto mate_of = [&owner](Index side, Index c) {
    const auto sides = owner._neighbors[std::size_t(side)];
    return std::size_t(sides[1] == c) + 2 * std::size_t(sides[2] == c) +
           3 * std::size_t(sides[3] == c);
  };
  const auto bar = [&owner](Index c, std::size_t slot) {
    return tet_facet_is_protected(owner, c, slot);
  };
  for (std::size_t i = stream.begin; i < stream.end; ++i) {
    const std::size_t j = std::size_t(band.order[i].p);
    const std::size_t p = std::size_t(band.kept[j].p);
    const auto &proposal = band.proposals[p];
    const Index apex = Index(first + j);
    Index cell = band.start[j];
    const auto defer = [&] {
      band.deferred_at[i] = 1;
      band.start[j] = cell;
    };
    const auto die = [&] {
      ++stream.died;
      dead[p] = 1;
    };
    // only a stream that can read the judged cell can have killed it, so its
    // stamp is read where no other stream writes it
    if (own.readable(proposal.cell) &&
        killed[std::size_t(proposal.cell)] == round &&
        own.standing(stream.hint))
      cell = stream.hint;
    if (stream.stopped) {
      defer();
      continue;
    }
    if (cell < 0) {
      die();
      continue;
    }
    if (!own.standing(cell)) {
      if (!own.standing(stream.hint)) {
        defer();
        continue;
      }
      cell = stream.hint;
    }
    {
      const Index found = locate_owned_tet(owner, own, apex, cell);
      if (found < 0) {
        defer();
        continue;
      }
      cell = found;
    }
    if (!finite(cell) || std::size_t(cell) >= winding.size() ||
        winding[std::size_t(cell)] <= 0) {
      die();
      continue;
    }
    {
      bool stands = false;
      for (std::size_t k = 0; k < 4 && !stands; ++k)
        stands =
            tet_site_position(owner, owner._corners[std::size_t(cell)][k]) ==
            proposal.point;
      if (stands) {
        die();
        continue;
      }
    }
    {
      const auto x = owner._corners[std::size_t(cell)];
      if (!tet_insphere_conflict_sites(owner, x[0], x[1], x[2], x[3], apex)) {
        die();
        continue;
      }
    }
    if (!own.owned(cell)) {
      defer();
      continue;
    }
    const auto ball = [&](Index v) {
      if (v == Owner::infinite)
        return false;
      const double h = 0.5 * (proposal.spacing + band.sizes[std::size_t(v)]);
      return tet_position_distance2(tet_site_position(owner, v),
                                    proposal.point) < h * h;
    };
    const auto kill = [&](Index c, std::size_t entrance) {
      const auto corners = owner._corners[std::size_t(c)];
      if (entrance != tet_cavity_seed_entrance)
        return ball(corners[entrance]);
      return ball(corners[0]) || ball(corners[1]) || ball(corners[2]) ||
             ball(corners[3]);
    };
    const auto found = discover_owned_tet_cavity(
        owner, own, apex, cell, cavity, entered, boundary, links, bar, kill);
    if (found == tet_discovery::killed) {
      ++stream.crowded;
      die();
      continue;
    }
    if (found == tet_discovery::refused) {
      defer();
      continue;
    }
    bool wrapped = found == tet_discovery::wrapped;
    // the cavity shrinks to the facets the point sees
    scratch.shrunk = false;
    for (; !wrapped;) {
      bool shrunk = false;
      for (const auto ticket : boundary) {
        const Index c = Index(std::size_t(ticket) / 4);
        const std::size_t slot = std::size_t(ticket) % 4;
        if (!finite(c) && slot != 3)
          continue;
        const auto corners = tet_facet(owner._corners[std::size_t(c)], slot);
        if (tet_orient3d_sites(owner, corners[0], corners[1], corners[2],
                               apex) > 0)
          continue;
        if (tet_facet_is_protected(owner, c, slot)) {
          wrapped = true;
          break;
        }
        mark_tet_flood(marks, owner._neighbors[std::size_t(c)][slot],
                       tet_flood_left);
        shrunk = true;
      }
      if (wrapped || !shrunk)
        break;
      scratch.shrunk = true;
      std::size_t kept = 0;
      for (auto c : cavity)
        if (!(tet_flood_bits(marks, c) & tet_flood_left))
          cavity[kept++] = c;
      cavity.erase_till_end(cavity.begin() + std::ptrdiff_t(kept));
      if (!cavity.size()) {
        wrapped = true;
        break;
      }
      boundary.clear();
      for (auto c : cavity)
        for (std::size_t slot = 0; slot < 4; ++slot) {
          const Index side = owner._neighbors[std::size_t(c)][slot];
          if (!inside(side))
            boundary.push_back(Index(4 * std::size_t(side) + mate_of(side, c)));
        }
    }
    if (wrapped) {
      die();
      continue;
    }
    // the links are stated once, on the boundary the star writes, which a
    // shrinking cavity leaves elsewhere; a boundary that pinches is no star
    {
      open_tet_cavity_links(links, tet_site_count(owner));
      for (const auto ticket : boundary)
        state_tet_cavity_facet(
            links, tet_facet(owner._corners[std::size_t(ticket) / 4],
                             std::size_t(ticket) % 4));
      if (!close_tet_cavity_links(links, true)) {
        die();
        continue;
      }
    }
    // every cavity vertex stands on the rim: it holds a local id of the links
    if (links.overflowed) {
      auto &rim = scratch.rim;
      open_tet_flood_marks(rim);
      for (std::size_t f = 0; f < links.n_facets; ++f)
        for (auto corner : links.facets[f])
          mark_tet_flood(rim, corner, tet_flood_taken);
      for (auto c : cavity)
        for (auto corner : owner._corners[std::size_t(c)])
          wrapped = wrapped || !tet_flood_bits(rim, corner);
    } else
      for (auto c : cavity)
        for (auto corner : owner._corners[std::size_t(c)]) {
          const std::size_t local =
              links.local_of_site[tet_cavity_stamp_slot(corner)];
          wrapped = wrapped || local >= links.n_local ||
                    links.site_of_local[local] != corner;
        }
    if (wrapped) {
      die();
      continue;
    }
    // the walls' features, which only a refinable surface can answer
    if (refines_surface) {
      auto &walls = stream.walls;
      walls.clear();
      for (const auto ticket : boundary)
        if (tet_facet_is_protected(owner, Index(std::size_t(ticket) / 4),
                                   std::size_t(ticket) % 4))
          walls.push_back(ticket);
      tet_refinement_feature<Index, typename Owner::coord_type> feature{};
      if (walls.size() &&
          find_tet_encroached_feature(owner, recovery, proposal.point, walls,
                                      feature)) {
        feature.proposal = Index(p);
        stream.features.push_back(feature);
        ++stream.encroached;
        die();
        continue;
      }
    }
    // the star, into the cavity's rows and the stream's pool
    const std::size_t b = boundary.size(), kk = cavity.size();
    const std::size_t fresh = b > kk ? b - kk : 0;
    if (stream.next_row + fresh > stream.end_row) {
      stream.stopped = true;
      defer();
      continue;
    }
    const std::size_t pool_at = stream.next_row;
    stream.next_row += fresh;
    int wound = winding[std::size_t(cavity[0])];
    for (const Index c : cavity)
      wound = std::max(wound, winding[std::size_t(c)]);
    auto &rows = star.rows;
    rows.allocate(b);
    for (std::size_t q = 0; q < b; ++q)
      rows[q] = q < kk ? cavity[q] : band.pool[pool_at + q - kk];
    for (const Index c : cavity)
      killed[std::size_t(c)] = round;
    for (std::size_t q = b; q < kk; ++q) {
      owner._states[std::size_t(cavity[q])] = tet_state::dead;
      stream.freed.push_back(cavity[q]);
      ++stream.dying;
    }
    write_tet_cavity(owner, apex, rows, boundary, links);
    for (std::size_t q = 0; q < b; ++q) {
      winding[std::size_t(rows[q])] = wound;
      if (scratch.shrunk)
        seeded[std::size_t(rows[q])] = round;
      band.writer[std::size_t(rows[q])] = name;
      stream.written.push_back(rows[q]);
    }
    stream.hint = rows[0];
    band.placed[j] = 1;
    ++stream.placed;
    stream.cavity_cells += kk;
  }
}

} // namespace tf::topology::cdt::dt3
