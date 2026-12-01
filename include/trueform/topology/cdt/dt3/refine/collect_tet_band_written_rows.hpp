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
#include "../../../../core/grain.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "./tet_band_workspace.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE WRITTEN SET of a round's band, every row once, into the head of
/// `carrier` — the next round's carrier, which the close reads from there
/// (@ref close_tet_refinement_round) and `band.written` measures: a row is
/// kept by the stream whose name it still carries, at the first of that
/// stream's writes of it, and the stamp leaves the row there, so the
/// streams' lists are disjoint and lie side by side by counts and one
/// prefix. Every stream of the round takes its name from `named`, which then
/// moves past them. O(rows the streams wrote).
template <typename Index, typename Coord>
auto collect_tet_band_written_rows(tet_band_workspace<Index, Coord> &band,
                                   tf::buffer<Index> &carrier) -> void {
  auto &streams = band.streams;
  const std::size_t n = streams.size();
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t r) {
        auto &written = streams[r].written;
        const std::uint32_t name = std::uint32_t(band.named + r + 1);
        std::size_t kept = 0;
        for (const Index row : written)
          if (band.writer[std::size_t(row)] == name) {
            band.writer[std::size_t(row)] = 0;
            written[kept++] = row;
          }
        written.erase_till_end(written.begin() + std::ptrdiff_t(kept));
      },
      tf::grain(1));
  band.named += n;
  auto &at = band.offsets;
  at.allocate(n + 1);
  at[0] = 0;
  for (std::size_t r = 0; r < n; ++r)
    at[r + 1] = at[r] + streams[r].written.size();
  band.written = at[n];
  carrier.allocate(band.written);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t r) {
        std::copy(streams[r].written.begin(), streams[r].written.end(),
                  carrier.begin() + std::ptrdiff_t(at[r]));
      },
      tf::grain(1));
}

} // namespace tf::topology::cdt::dt3
