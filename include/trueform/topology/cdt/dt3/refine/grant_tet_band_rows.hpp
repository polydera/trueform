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
#include "../../../../core/algorithm/parallel_copy.hpp"
#include "../../../../core/algorithm/parallel_fill.hpp"
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../../../../core/views/take.hpp"
#include "../reserve_tet_protection.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_state.hpp"
#include "./tet_band_workspace.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE POOL LAW of a pass: each of its `ranges` streams, from `base` on,
/// asks for its points at the complex's live rows per site (`density`) times
/// @ref tet_execution_tuning::asked_rows_margin, plus
/// @ref tet_execution_tuning::asked_rows_floor; the band's free rows are
/// given first and the lanes grow by the rest, every grown row dead. A grown
/// row's lanes (`winding`, `killed`, `seeded`, the writer) start empty.
/// `grown` the rows appended; false where the cell space cannot hold them.
template <typename Owner, typename Coord>
auto grant_tet_band_rows(
    Owner &owner, tf::buffer<int> &winding, tf::buffer<std::uint32_t> &killed,
    tf::buffer<std::uint32_t> &seeded,
    tet_band_workspace<typename Owner::index_type, Coord> &band,
    std::size_t base, std::size_t ranges, double density, std::size_t &grown)
    -> bool {
  using Index = typename Owner::index_type;
  using Tuning = tet_execution_tuning;
  std::size_t asked = 0;
  for (std::size_t r = 0; r < ranges; ++r) {
    auto &stream = band.streams[base + r];
    stream.pool_begin = asked;
    stream.next_row = asked;
    asked += std::size_t(std::ceil(Tuning::asked_rows_margin * density *
                                   double(stream.end - stream.begin))) +
             Tuning::asked_rows_floor;
    stream.end_row = asked;
  }
  auto &free_rows = band.free_rows;
  const std::size_t given = std::min(asked, free_rows.size());
  const std::size_t rows = owner._corners.size();
  grown = asked - given;
  if (rows + grown > std::size_t(Owner::max_tets))
    return false;
  auto &pool = band.pool;
  pool.allocate(asked);
  tf::parallel_copy(tf::drop(free_rows, free_rows.size() - given),
                    tf::take(pool, given));
  free_rows.erase_till_end(free_rows.end() - std::ptrdiff_t(given));
  tf::parallel_for_each(
      tf::make_sequence_range(grown),
      [&](std::size_t i) { pool[given + i] = Index(rows + i); }, tf::checked);
  const std::size_t total = rows + grown;
  owner._corners.reallocate(total);
  owner._neighbors.reallocate(total);
  owner._states.reallocate(total);
  tf::parallel_fill(tf::drop(owner._states, rows), tet_state::dead);
  if (owner._protected_slots.size())
    reserve_tet_protection(owner);
  const auto grow = [total](auto &lane, auto empty) {
    const std::size_t known = lane.size();
    if (known >= total)
      return;
    lane.reallocate(total);
    tf::parallel_fill(tf::drop(lane, known), empty);
  };
  grow(winding, 0);
  grow(killed, std::uint32_t(0));
  grow(seeded, std::uint32_t(0));
  grow(band.writer, std::uint32_t(0));
  return true;
}

} // namespace tf::topology::cdt::dt3
