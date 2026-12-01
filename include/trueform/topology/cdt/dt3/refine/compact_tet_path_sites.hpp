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
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../../../../core/views/take.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./tet_band_workspace.hpp"
#include "./tet_insertion_radius.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Close up the slots the size path staged and nothing holds, ONCE for the
/// whole path: the sites `band.admitted` keeps take the slots a prefix over
/// it states, every corner at or above `band.first` is renamed onto them,
/// the lanes a site carries — its floor, its size, its cell, the input it
/// names, its patch among the restoration's blocks and its insertion radius
/// — move with it, a dropped slot's input naming no site, and `identities`
/// seats every identity the path minted at the slot its site took, an
/// unplaced one at none. The remap is monotone, so the sites stand in the
/// order they were staged and every lane moves in place. Returns the sites
/// the path placed. O(rows + staged).
template <typename Owner, typename Identities>
auto compact_tet_path_sites(
    Owner &owner,
    tet_band_workspace<typename Owner::index_type, typename Owner::coord_type>
        &band,
    tf::buffer<typename Owner::index_type> &patches,
    tf::buffer<tet_insertion_radius<typename Owner::index_type>> &radii,
    Identities &identities) -> std::size_t {
  using Index = typename Owner::index_type;
  const std::size_t first = band.first;
  const std::size_t extent = tet_site_count(owner);
  const std::size_t staged = extent - first;
  auto &slot_of = band.slot_of;
  slot_of.allocate(staged + 1);
  slot_of[0] = Index(0);
  for (std::size_t j = 0; j < staged; ++j)
    slot_of[j + 1] =
        Index(std::size_t(slot_of[j]) + std::size_t(band.admitted[j]));
  const std::size_t placed = std::size_t(slot_of[staged]);
  auto &seats = band.seats;
  seats.allocate(staged);
  tf::parallel_for_each(
      tf::make_sequence_range(staged),
      [&band, &slot_of, &seats, first](std::size_t j) {
        seats[j] = band.admitted[j] ? Index(first + std::size_t(slot_of[j]))
                                    : Owner::none;
      },
      tf::checked);
  for (const auto &mint : band.minted)
    identities.seat(mint.id,
                    tf::take(tf::drop(seats, std::size_t(mint.slot) - first),
                             std::size_t(mint.n)));
  if (placed != staged) {
    const Index from = Index(first);
    tf::parallel_for_each(
        tf::make_sequence_range(owner._corners.size()),
        [&owner, &seats, from, first](std::size_t cell) {
          // a dead row's corners name no site and are never read
          if (owner._states[cell] == tet_state::dead)
            return;
          for (auto &corner : owner._corners[cell])
            if (corner >= from)
              corner = seats[std::size_t(corner) - first];
        },
        tf::checked);
    const bool cells = owner._record_site_cells;
    const bool patched = patches.size() == extent;
    const bool radiused = radii.size() >= extent;
    auto &f = owner._index_map.f();
    auto &kept_ids = owner._index_map.kept_ids();
    for (std::size_t j = 0; j < staged; ++j) {
      const std::size_t slot = first + j;
      const std::size_t input = std::size_t(kept_ids[slot]);
      if (seats[j] == Owner::none) {
        f[input] = Owner::none;
        continue;
      }
      const std::size_t to = std::size_t(seats[j]);
      owner._floors[to] = owner._floors[slot];
      band.sizes[to] = band.sizes[slot];
      if (cells)
        owner._site_cells.store(to, owner._site_cells.load(slot));
      if (patched)
        patches[to] = patches[slot];
      if (radiused)
        radii[to] = radii[slot];
      f[input] = Index(to);
      kept_ids[to] = Index(input);
    }
  }
  owner._floors.allocate(first + placed);
  band.sizes.allocate(first + placed);
  band.keys.allocate(first + placed);
  owner._index_map.kept_ids().allocate(first + placed);
  if (owner._record_site_cells)
    owner._site_cells.resize(first + placed, Owner::none);
  if (patches.size() == extent)
    patches.allocate(first + placed);
  if (radii.size() >= extent)
    radii.allocate(first + placed);
  band.admitted.allocate(0);
  band.minted.clear();
  band.dropped = 0;
  return placed;
}

} // namespace tf::topology::cdt::dt3
