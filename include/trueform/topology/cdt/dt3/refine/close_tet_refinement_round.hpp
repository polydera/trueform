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
#include "../../../../core/algorithm/reduce.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/config/verify.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/mapped_range.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../../../../core/views/take.hpp"
#include "../clear_tet_written_rows.hpp"
#include "../recovery/restore_tet_delaunay.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_state.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include "./wind_tet_appended_rows.hpp"
#include <cstddef>
#include <cstdint>
#include <utility>

namespace tf::topology::cdt::dt3 {

/// The close of a round that `admitted` sites: the complex restored to
/// Delaunay once wherever flips reach from the stars a shrink cut and those
/// inserted alone — a star its whole cavity states stands Delaunay — the
/// segments of `recovery` barred, the rows the flips appended taking their
/// winding, and — where `restores` — the Delaunay property of the stars the
/// round wrote, and the next round's carrier `work.dirty`: every row the
/// round wrote and the cells its `n_proposals` proposals (`cell_of`, `dead`)
/// and `work.unplaced` name, each once. ITS HEAD IS WRITTEN WHERE IT IS
/// MADE: `carried` rows of it stand there already, the band's own (@ref
/// collect_tet_band_written_rows), which the close stamps and keeps; the
/// record's rows follow, each at its first stand — the record names a row
/// once per restoration mark, so a row the restoration rewrote after the
/// band wrote it stands twice — and the proposals' cells and
/// `work.unplaced` follow those, both holding one row each. A dead row in
/// the carrier is no judge's cell (@ref judge_tet_cells), so the head is
/// kept as the band wrote it. A cell whose point died and that no write
/// reached stands as it was, so it is `work.spent`, counted bad and judged
/// again only once written. The written record is cleared. The round states the
/// bad cells it leaves
/// (`census.refused`): those standing before it, those the judge proposed no
/// point for, and — where it admitted nothing, the round that ends the path —
/// its own deaths, which no later round will revisit.
template <typename Owner, typename Coord, typename CellOf>
auto close_tet_refinement_round(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work,
    tet_refinement_census &census, std::uint32_t round, std::size_t admitted,
    std::size_t carried, std::size_t n_proposals, const CellOf &cell_of,
    const tf::buffer<char> &dead, bool restores) -> void {
  using Index = typename Owner::index_type;
  work.encroached.clear();
  if (admitted) {
    ++census.rounds;
    census.admitted += admitted;
    const std::size_t known = winding.size();
    const int *wound = winding.begin();
    // a star its whole cavity states stands Delaunay; the restoration reads
    // the stars a shrink cut and those inserted alone
    const auto &seeded = work.seeded;
    if (restores)
      restore_tet_delaunay(owner, recovery, [&](Index row) {
        return std::size_t(row) < known && wound[std::size_t(row)] > 0 &&
               std::size_t(row) < seeded.size() &&
               seeded[std::size_t(row)] == round;
      });
    wind_tet_appended_rows(owner, winding, known, work.queue);
    // THE ROUND'S WRITTEN ROWS: the band's stand in the carrier's head and
    // the record's follow them, so one claim per row states both the rows
    // the round wrote and the rows the carrier holds
    auto &claimed = work.claimed;
    const std::size_t rows = std::size_t(owner._corners.size());
    if (std::size_t(claimed.size()) < rows) {
      const std::size_t held = std::size_t(claimed.size());
      claimed.reallocate(rows);
      tf::parallel_fill(tf::drop(claimed, held), std::uint32_t(0));
    }
    const std::uint32_t dirty_claim = 3 * (round + 1);
    const auto hold = [&claimed, dirty_claim](Index row) {
      claimed[std::size_t(row)] = dirty_claim;
    };
    const auto held = [&claimed, dirty_claim](Index row) {
      return claimed[std::size_t(row)] == dirty_claim;
    };
    const auto live = [&owner](Index row) {
      return owner._states[std::size_t(row)] == tet_state::live;
    };
    auto &dirty = work.dirty;
    dirty.allocate(carried);
    tf::parallel_for_each(tf::take(dirty, carried), hold, tf::checked);
    // THE RECORD keeps a row once per restoration mark (@ref
    // record_tet_written_row), so a row the restoration rewrote after the
    // band wrote it stands twice: its rows are kept at their first stand,
    // which is where the carrier's order needs them
    for (const auto &record : owner._written)
      if (live(record.row) && !held(record.row)) {
        hold(record.row);
        dirty.push_back(record.row);
      }
    // a cell whose point died stands as it was unless the round wrote it:
    // it is spent, counted bad and judged again only once written — and a
    // cell the list holds was not written, so no judge read it and no
    // proposal of this round names it
    const auto unwritten = [&held](Index row) { return !held(row); };
    auto &spent = work.spent;
    auto &kept = work.kept_spent;
    kept.clear();
    tf::sequenced_generate(
        tf::make_sequence_range(spent.size() + n_proposals), kept,
        [&](std::size_t i, auto &out) {
          const Index cell =
              i < spent.size() ? spent[i] : cell_of(i - spent.size());
          if (i >= spent.size() && !dead[i - spent.size()])
            return;
          if (live(cell) && unwritten(cell))
            out.push_back(cell);
        },
        tf::checked);
    std::swap(spent, kept);
    tf::sequenced_generate(
        tf::make_sequence_range(n_proposals + work.unplaced.size()), dirty,
        [&](std::size_t i, auto &into) {
          if (i < n_proposals) {
            if (dead[i])
              return;
            const Index cell = cell_of(i);
            if (!held(cell))
              into.push_back(cell);
          } else {
            const Index row = work.unplaced[i - n_proposals];
            if (!held(row))
              into.push_back(row);
          }
        },
        tf::checked);
    if constexpr (tf::core::verification) {
      // the spent list, the proposals' cells and `work.unplaced` hold one
      // row each and no row twice, which is what the carrier's filter stands
      // on; the record is the one source that may name a row twice. The
      // claim is read no more, so the check states its own.
      const std::uint32_t once = dirty_claim + 1;
      const auto first = [&claimed, once](Index row) {
        const bool fresh = claimed[std::size_t(row)] != once;
        claimed[std::size_t(row)] = once;
        return fresh;
      };
      for (const Index row : spent)
        tf::core::verify(first(row), "a spent cell stands once");
      for (std::size_t p = 0; p < n_proposals; ++p)
        if (!dead[p])
          tf::core::verify(first(cell_of(p)), "a proposal's cell stands once");
      for (const Index row : work.unplaced)
        tf::core::verify(first(row), "an unplaced cell stands once");
    }
  }
  census.refused = work.spent.size() + work.unplaced.size();
  if (!admitted)
    census.refused += tf::reduce(
        tf::make_mapped_range(tf::take(dead, n_proposals),
                              [](char died) { return std::size_t(died != 0); }),
        [](std::size_t x, std::size_t y) { return x + y; }, std::size_t(0),
        tf::checked);
  owner._record_written = false;
  clear_tet_written_rows(owner);
}

} // namespace tf::topology::cdt::dt3
