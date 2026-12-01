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
#include "../../../../core/algorithm/block_reduce.hpp"
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/algorithm/reduce.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/scatter_tet_records_by_key.hpp"
#include "../tet_band_key.hpp"
#include "../tet_execution_tuning.hpp"
#include "./tet_crowd_record.hpp"
#include "./tet_insertion_proposal.hpp"
#include "./tet_position_point.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tbb/parallel_sort.h>

namespace tf::topology::cdt::dt3 {

/// THE DENSE CELL SPACE of a round's grid: per level, the box its records
/// stand in with a margin of one cell, and the cells those boxes ask, which
/// is where the level's offsets begin. A level's slot is its distance above
/// the finest, and every level between the finest and the coarsest holds
/// records, so the boxes are ONE reduce over the records and each level is
/// read by index. Returns the cells asked, `0` where the round states no
/// dense reading — a level span past @ref tet_crowd_levels or boxes past
/// @ref tet_execution_tuning::crowd_dense_cells — and the gather then
/// searches the records. O(records + levels).
template <typename Index>
auto state_tet_crowd_cells(const tf::buffer<tet_crowd_record<Index>> &records,
                           std::int32_t finest, std::int32_t coarsest,
                           tf::buffer<tet_crowd_level<Index>> &cells)
    -> std::size_t {
  cells.clear();
  if (!records.size() || std::size_t(coarsest - finest) >= tet_crowd_levels)
    return 0;
  tet_crowd_boxes boxes;
  tf::blocked_reduce(
      records, boxes, tet_crowd_boxes{},
      [finest](const auto &block, tet_crowd_boxes &local) {
        for (const auto &record : block) {
          auto &box = local.level[std::size_t(record.level - finest)];
          for (std::size_t k = 0; k < 3; ++k) {
            box.low[k] = std::min(box.low[k], record.cell[k]);
            box.high[k] = std::max(box.high[k], record.cell[k]);
          }
        }
      },
      [](const tet_crowd_boxes &local, tet_crowd_boxes &into) {
        for (std::size_t l = 0; l < tet_crowd_levels; ++l)
          for (std::size_t k = 0; k < 3; ++k) {
            into.level[l].low[k] =
                std::min(into.level[l].low[k], local.level[l].low[k]);
            into.level[l].high[k] =
                std::max(into.level[l].high[k], local.level[l].high[k]);
          }
      },
      tf::checked);
  std::size_t at = 0;
  for (std::int32_t level = finest; level <= coarsest; ++level) {
    const auto &box = boxes.level[std::size_t(level - finest)];
    tet_crowd_level<Index> held{{}, {}, level, at};
    for (std::size_t k = 0; k < 3; ++k) {
      held.low[k] = box.low[k] - 1;
      held.dims[k] = box.high[k] - box.low[k] + 3;
    }
    const std::size_t count = std::size_t(held.dims[0]) *
                              std::size_t(held.dims[1]) *
                              std::size_t(held.dims[2]);
    if (at + count > tet_execution_tuning::crowd_dense_cells) {
      cells.clear();
      return 0;
    }
    cells.push_back(held);
    at += count + 1;
  }
  return at;
}

/// THE CROWDING GRID of one round's packed proposals, the structure the
/// same-round packing reads: a proposal's LEVEL is `floor(log2 spacing)` and
/// a level's cell is the cube of edge `2 ^ (level + 1)`, which is at least
/// any spacing of that level, so the 27 cells about a point cover every
/// point within its own spacing of it. A proposal stands in its own level
/// and in every coarser one up to the round's coarsest, so a search at one
/// level meets every proposal of that level and finer — and a pair is then
/// seen by its coarser side, whose cells are the wider: no pair is missed at
/// any ratio of sizes. `levels` holds each proposal's own level; the grid's
/// order IS its dense cell index — the levels in their blocks and a block's
/// cells read z, y, x — so ONE grouping by that index states `records` in
/// order AND `offsets`, its dense reading, with `cells` the per-level boxes
/// (@ref state_tet_crowd_cells). A round the dense space refuses is sorted
/// instead and read by search. `staged` and `counts` are the caller's
/// scratch. O(P x levels + cells).
template <typename Index, typename Coord>
auto state_tet_crowd_grid(
    const tf::buffer<tet_insertion_proposal<Index, Coord>> &proposals,
    const tf::buffer<tet_band_key<Index>> &kept,
    tf::buffer<std::int32_t> &levels,
    tf::buffer<tet_crowd_record<Index>> &records,
    tf::buffer<tet_crowd_record<Index>> &staged, tf::buffer<Index> &counts,
    tf::buffer<tet_crowd_level<Index>> &cells, tf::buffer<Index> &offsets)
    -> void {
  const std::size_t n = kept.size();
  levels.allocate(n);
  if (!n) {
    records.allocate(0);
    cells.allocate(0);
    offsets.allocate(0);
    return;
  }
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&levels, &kept, &proposals](std::size_t j) {
        const double spacing = proposals[std::size_t(kept[j].p)].spacing;
        // a proposal of no spacing crowds nothing and is crowded by nothing
        levels[j] = spacing > 0 ? std::int32_t(std::ilogb(spacing))
                                : tet_crowd_no_level;
      },
      tf::checked);
  const std::int32_t coarsest = tf::reduce(
      levels, [](std::int32_t x, std::int32_t y) { return x > y ? x : y; },
      tet_crowd_no_level);
  const std::int32_t finest = tf::reduce(
      levels,
      [](std::int32_t x, std::int32_t y) {
        return y == tet_crowd_no_level || x < y ? x : y;
      },
      std::numeric_limits<std::int32_t>::max());
  records.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(n), records,
      [&levels, &kept, &proposals, coarsest](std::size_t j, auto &out) {
        if (levels[j] == tet_crowd_no_level)
          return;
        const auto &proposal = proposals[std::size_t(kept[j].p)];
        const auto at = tet_position_point(proposal.point);
        for (std::int32_t level = levels[j]; level <= coarsest; ++level) {
          const double edge = std::ldexp(1.0, int(level) + 1);
          tet_crowd_record<Index> record{
              {}, level, Index(j), {}, proposal.spacing};
          for (std::size_t k = 0; k < 3; ++k) {
            record.at[k] = double(at[k]);
            record.cell[k] = std::int32_t(std::floor(record.at[k] / edge));
          }
          out.push_back(record);
        }
      },
      tf::checked);
  const std::size_t at =
      state_tet_crowd_cells(records, finest, coarsest, cells);
  if (!at) {
    offsets.allocate(0);
    tbb::parallel_sort(records.begin(), records.end());
    return;
  }
  // a record's cell in the offsets' own space, which is the whole order the
  // grid stands in: a level's block, then the cell within its box
  scatter_tet_records_by_key(
      records.size(), at,
      [&records](std::size_t r, const auto &emit) { emit(records[r]); },
      [&cells, finest](const tet_crowd_record<Index> &record) {
        const auto &held = cells[std::size_t(record.level - finest)];
        return held.at + std::size_t(record.cell[0] - held.low[0]) +
               std::size_t(held.dims[0]) *
                   (std::size_t(record.cell[1] - held.low[1]) +
                    std::size_t(held.dims[1]) *
                        std::size_t(record.cell[2] - held.low[2]));
      },
      [](const tet_crowd_record<Index> &record)
          -> const tet_crowd_record<Index> & { return record; },
      offsets, staged, counts, records);
}

} // namespace tf::topology::cdt::dt3
