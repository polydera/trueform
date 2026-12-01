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
#include "../../../../core/algorithm/parallel_fill.hpp"
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Record the distinct `rows` into the owner's written record, as
/// @ref record_tet_written_row records one: a row the record holds since its
/// mark counts the write, the rest are appended in `rows` order by counts
/// and one prefix (`fresh`, `slot` the caller's scratch).
template <typename Owner>
auto record_tet_band_written_rows(
    Owner &owner,
    const tf::range<const typename Owner::index_type *, tf::dynamic_size> &rows,
    tf::buffer<char> &fresh, tf::buffer<typename Owner::index_type> &slot)
    -> void {
  using Index = typename Owner::index_type;
  auto &written = owner._written;
  auto &at = owner._written_at;
  const std::size_t n_rows = owner._corners.size();
  if (at.size() < n_rows) {
    const std::size_t known = at.size();
    at.reallocate(n_rows);
    tf::parallel_fill(tf::drop(at, known), Owner::none);
  }
  const std::size_t floor = owner._written_floor;
  const std::size_t recorded = written.size();
  const std::size_t n = rows.size();
  fresh.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t i) {
        const Index row = rows[i];
        const Index k = at[std::size_t(row)];
        const bool held = k != Owner::none && std::size_t(k) >= floor &&
                          std::size_t(k) < recorded &&
                          written[std::size_t(k)].row == row;
        if (held)
          ++written[std::size_t(k)].writes;
        fresh[i] = char(!held);
      },
      tf::checked);
  slot.allocate(n + 1);
  slot[0] = 0;
  for (std::size_t i = 0; i < n; ++i)
    slot[i + 1] = slot[i] + Index(fresh[i]);
  written.reallocate(recorded + std::size_t(slot[n]));
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t i) {
        if (!fresh[i])
          return;
        const std::size_t to = recorded + std::size_t(slot[i]);
        written[to] = {rows[i], 1u};
        at[std::size_t(rows[i])] = Index(to);
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
