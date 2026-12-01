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
#include "../../../../core/algorithm/generic_generate.hpp"
#include "../../../../core/algorithm/parallel_fill.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/scatter_tet_records_by_key.hpp"
#include "../tet_band_key.hpp"
#include "./tet_crowd_record.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace tf::topology::cdt::dt3 {

/// THE PAIRS one round's proposals make: two stand too close where they lie
/// within half the sum of their spacings. They are read off the crowding
/// grid (@ref state_tet_crowd_grid) at each proposal's own level, whose cell
/// edge covers that half-sum, so the 27 cells about it hold every partner of
/// its level or finer and a coarser partner holds it in its own search; the
/// cells of one row lie together, so the 27 are read as 9 runs. A pair is
/// named by its two keys — the positions the pack gave them — the higher
/// being the one the packing may spend. A pair both sides read is
/// named twice, which the sweep reads once. O(P x the proposals its cells
/// hold).
template <typename Index>
auto gather_tet_crowd_pairs(const tf::buffer<std::int32_t> &levels,
                            const tf::buffer<tet_crowd_record<Index>> &records,
                            const tf::buffer<tet_crowd_level<Index>> &cells,
                            const tf::buffer<Index> &offsets,
                            tf::buffer<Index> &runs,
                            tf::buffer<tet_crowd_pair<Index>> &pairs) -> void {
  // THE RUNS the grid holds: the records of one cell lie together, and so do
  // the cells of one row, so the 27 cells about a proposal are nine runs
  // found ONCE for every proposal standing in the same cell
  runs.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(records.size()), runs,
      [&records](std::size_t i, auto &out) {
        if (!i || records[i].level != records[i - 1].level ||
            records[i].cell[2] != records[i - 1].cell[2] ||
            records[i].cell[1] != records[i - 1].cell[1] ||
            records[i].cell[0] != records[i - 1].cell[0])
          out.push_back(Index(i));
      },
      tf::checked);
  pairs.clear();
  tf::generic_generate(
      tf::make_sequence_range(runs.size()), pairs,
      [&](std::size_t run, auto &out) {
        const std::size_t from = std::size_t(runs[run]);
        const std::size_t to =
            run + 1 < runs.size() ? std::size_t(runs[run + 1]) : records.size();
        const std::int32_t level = records[from].level;
        const std::int32_t home[3] = {records[from].cell[0],
                                      records[from].cell[1],
                                      records[from].cell[2]};
        // the nine rows of three cells about this one: an index into the
        // dense cells where they hold, else a lower bound and a scan
        std::size_t begins[9], ends[9];
        std::size_t rows = 0;
        const tet_crowd_level<Index> *dense = nullptr;
        for (const auto &held : cells)
          if (held.level == level)
            dense = &held;
        for (std::int32_t dz = -1; dz <= 1; ++dz)
          for (std::int32_t dy = -1; dy <= 1; ++dy) {
            const std::int32_t y = home[1] + dy, z = home[2] + dz;
            if (dense) {
              const auto &held = *dense;
              const std::size_t at = held.at +
                                     std::size_t(home[0] - 1 - held.low[0]) +
                                     std::size_t(held.dims[0]) *
                                         (std::size_t(y - held.low[1]) +
                                          std::size_t(held.dims[1]) *
                                              std::size_t(z - held.low[2]));
              const std::size_t begin = std::size_t(offsets[at]);
              const std::size_t end = std::size_t(offsets[at + 3]);
              if (begin != end) {
                begins[rows] = begin;
                ends[rows] = end;
                ++rows;
              }
              continue;
            }
            const tet_crowd_record<Index> low{
                {home[0] - 1, y, z}, level, Index(0), {}, 0};
            auto it = std::lower_bound(records.begin(), records.end(), low);
            auto end = it;
            for (; end != records.end(); ++end)
              if (end->level != level || end->cell[2] != z ||
                  end->cell[1] != y || end->cell[0] > home[0] + 1)
                break;
            if (it != end) {
              begins[rows] = std::size_t(it - records.begin());
              ends[rows] = std::size_t(end - records.begin());
              ++rows;
            }
          }
        for (std::size_t r = from; r < to; ++r) {
          const auto &mine = records[r];
          const std::size_t j = std::size_t(mine.p);
          if (levels[j] != level)
            continue;
          for (std::size_t x = 0; x < rows; ++x)
            for (std::size_t y = begins[x]; y < ends[x]; ++y) {
              const auto &other = records[y];
              const std::size_t k = std::size_t(other.p);
              if (k == j)
                continue;
              const double h = 0.5 * (mine.spacing + other.spacing);
              double d = 0;
              for (std::size_t c = 0; c < 3; ++c)
                d += (mine.at[c] - other.at[c]) * (mine.at[c] - other.at[c]);
              if (d < h * h)
                out.push_back({Index(std::max(j, k)), Index(std::min(j, k))});
            }
        }
      },
      // one run is a cell's records read against the twenty-seven cells
      // about them, which carries itself
      tf::checked(2));
}

/// THE SAME-ROUND PACKING, the one producer of "two of this round's points
/// stand too close": THE GREEDY SET of the pairs in key order — a proposal
/// stands where no partner of a LOWER key stands, and a partner the packing
/// spent holds nothing against it, so a run of crowded proposals keeps every
/// other one, as the insertion's own ball would. One forward sweep over the
/// pairs states it: a proposal's partners are decided before it is read,
/// their keys being the lower. The kept keep their order in `kept`; the
/// dropped are spent in `dead`. A function of the proposals alone, so one
/// round's set is the same at any worker count. O(P + the pairs).
template <typename Index>
auto drop_tet_crowded_proposals(
    const tf::buffer<std::int32_t> &levels,
    const tf::buffer<tet_crowd_record<Index>> &records,
    const tf::buffer<tet_crowd_level<Index>> &cells,
    const tf::buffer<Index> &offsets, tf::buffer<Index> &runs,
    tf::buffer<tet_crowd_pair<Index>> &pairs,
    tf::buffer<tet_crowd_pair<Index>> &pair_staged,
    tf::buffer<Index> &pair_offsets, tf::buffer<Index> &pair_counts,
    tf::buffer<Index> &pair_lows, tf::buffer<tet_band_key<Index>> &kept,
    tf::buffer<tet_band_key<Index>> &standing, tf::buffer<char> &crowded,
    tf::buffer<char> &dead) -> void {
  const std::size_t n = kept.size();
  if (!n)
    return;
  gather_tet_crowd_pairs(levels, records, cells, offsets, runs, pairs);
  // the pairs by their higher key, whose space is the proposals' own: the
  // sweep reads a key's partners as a set, so the groups are the whole
  // statement and a group's own order is nothing
  scatter_tet_records_by_key(
      pairs.size(), n,
      [&pairs](std::size_t at, const auto &emit) { emit(pairs[at]); },
      [](const tet_crowd_pair<Index> &pair) { return pair.high; },
      [](const tet_crowd_pair<Index> &pair) { return pair.low; }, pair_offsets,
      pair_staged, pair_counts, pair_lows);
  crowded.allocate(n);
  tf::parallel_fill(crowded, char(0));
  for (std::size_t j = 0; j < n; ++j) {
    bool spent = false;
    for (auto at = std::size_t(pair_offsets[j]);
         at != std::size_t(pair_offsets[j + 1]); ++at)
      spent = spent || !crowded[std::size_t(pair_lows[at])];
    crowded[j] = char(spent);
  }
  standing.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(n), standing,
      [&kept, &crowded, &dead](std::size_t j, auto &out) {
        if (crowded[j])
          dead[std::size_t(kept[j].p)] = 1;
        else
          out.push_back(kept[j]);
      },
      tf::checked);
  std::swap(kept, standing);
}

} // namespace tf::topology::cdt::dt3
