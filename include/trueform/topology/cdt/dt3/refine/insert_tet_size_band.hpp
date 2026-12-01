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
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/grain.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./collect_tet_band_written_rows.hpp"
#include "./count_tet_band_placed.hpp"
#include "./cut_tet_band_ranges.hpp"
#include "./drop_tet_crowded_proposals.hpp"
#include "./free_tet_band_dying_rows.hpp"
#include "./grant_tet_band_rows.hpp"
#include "./make_tet_band_ladder.hpp"
#include "./order_tet_band_levels.hpp"
#include "./pack_tet_insertions.hpp"
#include "./record_tet_band_written_rows.hpp"
#include "./return_tet_band_rows.hpp"
#include "./rewalk_tet_band_deferred.hpp"
#include "./state_tet_crowd_grid.hpp"
#include "./state_tet_site_blocks.hpp"
#include "./stream_tet_band_range.hpp"
#include "./tet_admitted_site_count.hpp"
#include "./tet_band_stream.hpp"
#include "./tet_band_tail_ranges.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace tf::topology::cdt::dt3 {

/// THE BAND: the size path's insertion of one round's proposals into the
/// cells `winding` keeps. The proposals are packed (@ref pack_tet_insertions)
/// and the kept staged as sites past the complex's, in their biased random
/// order (@ref order_tet_band_levels) cut by the ladder into bands (@ref
/// make_tet_band_ladder). A pass takes the next band and what the last left,
/// partitions them by its own curve into ranges (@ref cut_tet_band_ranges)
/// with their rows (@ref grant_tet_band_rows), and runs each range's stream
/// beside the others (@ref stream_tet_band_range); its barrier returns the
/// rows left (@ref return_tet_band_rows) and walks the deferred on (@ref
/// rewalk_tet_band_deferred). After the ladder the leftovers pass on, the
/// range count falling (@ref tet_band_tail_ranges), until nothing is pending;
/// one range that places nothing ends the round. The round's written rows
/// are collected into the head of the next round's carrier (@ref
/// collect_tet_band_written_rows), where the record reads them (@ref
/// record_tet_band_written_rows); its staged slots stand as the path's
/// (@ref count_tet_band_placed) until the path closes up what it dropped
/// and seats what it placed (@ref compact_tet_path_sites), and the widest
/// pass states whether the next round enters dense. A pass is a function of its
/// points and the complex, so the round is the same at any worker count.
/// Returns the sites placed; `inserted` false where the cell space cannot hold
/// a pass's rows.
template <typename Owner, typename RecoveryCoord, typename Identities>
auto insert_tet_size_band(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, RecoveryCoord> &recovery,
    std::size_t site_budget,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work,
    Identities &identities, std::uint32_t round, tet_refinement_census &census,
    bool &inserted) -> std::size_t {
  using Index = typename Owner::index_type;
  using Tuning = tet_execution_tuning;
  auto &band = work.band;
  const auto &proposals = band.proposals;
  inserted = true;
  const std::size_t first = tet_site_count(owner);
  const std::size_t sites = tet_admitted_site_count(owner, band);
  if (!proposals.size() || sites >= site_budget)
    return 0;
  auto curve = band.curve;
  curve.shift_to(round, 0);
  pack_tet_insertions(owner, proposals, curve, work.dead, band.sorted,
                      band.filtered, band.kept);
  state_tet_crowd_grid(proposals, band.kept, band.size_levels, band.records,
                       band.crowd_staged, band.crowd_counts, band.cells,
                       band.cell_offsets);
  drop_tet_crowded_proposals(
      band.size_levels, band.records, band.cells, band.cell_offsets, band.runs,
      band.pairs, band.pair_staged, band.pair_offsets, band.pair_counts,
      band.pair_lows, band.kept, band.standing, band.crowded, work.dead);
  auto &kept = band.kept;
  if (kept.size() > site_budget - sites)
    kept.erase_till_end(kept.begin() + std::ptrdiff_t(site_budget - sites));
  const std::size_t n = kept.size();
  census.floods += n;
  // EVERY KEPT POINT IS AN IDENTITY FROM ITS STAGING: the authority mints
  // the round's n in its staged order and the path seats the placed ones at
  // its end (@ref compact_tet_path_sites). The kernel names its own site
  // rows, so a staged point is `next + j` here and `id + j` there, the two
  // spaces joined by the seat. The slot `first + j` is the point's until
  // then.
  const std::size_t next = owner._next_name;
  const std::size_t input = owner._index_map.f().size();
  const bool patched = recovery.site_patches.size() == first;
  band.minted.push_back({identities.mint(n), Index(first), Index(n)});
  owner._floors.reallocate(first + n);
  band.sizes.reallocate(first + n);
  owner._index_map.f().reallocate(input + n);
  owner._index_map.kept_ids().reallocate(first + n);
  if (patched)
    recovery.site_patches.reallocate(first + n);
  {
    const std::size_t known = band.admitted.size();
    band.admitted.reallocate(first + n - band.first);
    tf::parallel_fill(tf::drop(band.admitted, known), char(1));
  }
  // the key lane reaches the staged sites, stated by no pass yet
  {
    const std::size_t known = band.keys.size();
    band.keys.reallocate(first + n);
    if (known < first + n)
      tf::parallel_fill(tf::drop(band.keys, known), std::uint64_t(0));
  }
  band.start.allocate(n);
  band.placed.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t j) {
        const auto &proposal = proposals[std::size_t(kept[j].p)];
        owner._floors[first + j] = {Index(next + j), proposal.point.floor};
        band.sizes[first + j] = proposal.spacing;
        band.start[j] = proposal.cell;
        band.placed[j] = 0;
        owner._index_map.f()[input + j] = Index(first + j);
        owner._index_map.kept_ids()[first + j] = Index(input + j);
        if (patched)
          recovery.site_patches[first + j] =
              work.blocks.nodes.size()
                  ? tet_site_block_of(work.blocks, proposal.point.floor)
                  : Index(-1);
      },
      tf::checked);
  // the deep points, few, staged in kept order
  band.deep.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(n), band.deep,
      [&](std::size_t j, auto &out) {
        if (proposals[std::size_t(kept[j].p)].point.depth)
          out.push_back(j);
      },
      tf::checked);
  if (band.deep.size()) {
    auto &at = owner._deep_at;
    if (at.size() < next + n) {
      const std::size_t known = at.size();
      at.reallocate(next + n);
      tf::parallel_fill(tf::drop(at, known), Owner::none);
    }
    for (const std::size_t j : band.deep) {
      const auto &point = proposals[std::size_t(kept[j].p)].point;
      at[next + j] = Index(owner._deep.size());
      owner._deep.push_back({Index(next + j), point.depth, point.residual});
      owner._deepest = std::max(owner._deepest, point.depth);
    }
  }
  owner._next_name = next + n;
  if (owner._record_site_cells)
    owner._site_cells.resize(first + n, Owner::none);
  order_tet_band_levels(kept, proposals, band.level_counts, band.by_level);
  make_tet_band_ladder(n, band.dense, band.bands);
  const auto &bands = band.bands;
  const std::size_t standing = owner._corners.size();
  const double density = double(standing - owner._n_dead) / double(sites);
  // the stars store their corners' cells as they write, a star's corners
  // being its range's; the written rows are recorded at the barrier
  const bool records_written = owner._record_written;
  owner._record_written = false;
  band.streams.clear();
  band.pending.clear();
  std::size_t appended = 0, taken = 0, last = 0;
  std::size_t wide_ranges = 0, wide_placed = 0, wide_cavity = 0;
  for (std::size_t pass = 0;
       pass + 1 < bands.size() || band.pending.size() != 0; ++pass) {
    const bool laddered = pass + 1 < bands.size();
    if (laddered) {
      const std::size_t carried = band.pending.size();
      band.pending.reallocate(carried + bands[pass + 1] - bands[pass]);
      for (std::size_t b = bands[pass]; b < bands[pass + 1]; ++b)
        band.pending[carried + b - bands[pass]] = band.by_level[b];
    }
    const std::size_t m = band.pending.size();
    std::size_t width =
        pass == 0 && !band.dense ? n : Tuning::band_range_proposals;
    if (!laddered) {
      const std::size_t ranges = tet_band_tail_ranges(m, last);
      width = (m + ranges - 1) / ranges;
    }
    curve.shift_to(round, pass);
    if (band.passes + 1 ==
        std::uint64_t(1)
            << (64 - tet_band_curve<typename Owner::coord_type>::pass_bits)) {
      tf::parallel_fill(band.keys, std::uint64_t(0));
      band.passes = 0;
    }
    const std::uint64_t named_pass = ++band.passes;
    cut_tet_band_ranges(owner, first, band.pending, curve, named_pass,
                        band.keys, width, band.order, band.starts, band.lows);
    const std::size_t ranges = band.starts.size();
    last = ranges;
    const std::size_t base = band.streams.size();
    band.streams.resize(base + ranges);
    for (std::size_t r = 0; r < ranges; ++r) {
      auto &stream = band.streams[base + r];
      stream.begin = band.starts[r];
      stream.end = r + 1 < ranges ? band.starts[r + 1] : m;
    }
    std::size_t grown = 0;
    if (!grant_tet_band_rows(owner, winding, work.killed, work.seeded, band,
                             base, ranges, density, grown)) {
      inserted = false;
      break;
    }
    appended += grown;
    band.deferred_at.allocate(m);
    tf::parallel_fill(band.deferred_at, char(0));
    tf::parallel_for_each(
        tf::make_sequence_range(ranges),
        [&](std::size_t r, tet_band_star_scratch<Index> &star) {
          stream_tet_band_range(owner, winding, recovery, work.refines_surface,
                                band, work.dead, work.killed, work.seeded,
                                first, round, curve, named_pass, band.lows[r],
                                band.lows[r + 1],
                                std::uint32_t(band.named + base + r + 1),
                                band.streams[base + r], star);
        },
        tet_band_star_scratch<Index>{}, tf::grain(1));
    taken += return_tet_band_rows(band, base, ranges);
    rewalk_tet_band_deferred(owner, band, first, base);
    std::size_t placed = 0, cavity = 0;
    for (std::size_t r = base; r < base + ranges; ++r) {
      placed += band.streams[r].placed;
      cavity += band.streams[r].cavity_cells;
    }
    if (ranges > wide_ranges ||
        (ranges == wide_ranges && placed > wide_placed)) {
      wide_ranges = ranges;
      wide_placed = placed;
      wide_cavity = cavity;
    }
    std::swap(band.pending, band.deferred);
    if (!laddered && ranges <= 1 && band.pending.size() == m)
      break;
  }
  owner._record_written = records_written;
  free_tet_band_dying_rows(band);
  collect_tet_band_written_rows(band, work.dirty);
  // the rows the band wrote stand in the carrier's head, which the rename,
  // the record and the close all read from there
  const tf::buffer<Index> &carrier = work.dirty;
  const auto written =
      tf::make_range(carrier.begin(), carrier.begin() + band.written);
  const std::size_t placed = count_tet_band_placed(band, first, n);
  std::size_t dying = 0;
  for (const auto &stream : band.streams) {
    dying += stream.dying;
    census.died += stream.died;
    census.crowded += stream.crowded;
    census.encroached += stream.encroached;
    for (const auto &feature : stream.features)
      work.encroached.push_back(feature);
  }
  ++census.waves;
  owner._n_dead += appended + dying - taken;
  owner._canonical = false;
  for (const auto &stream : band.streams)
    if (stream.hint >= 0 &&
        owner._states[std::size_t(stream.hint)] == tet_state::live) {
      owner._hint = stream.hint;
      break;
    }
  // the record is the restoration's carrier: the round states it where it
  // restores, and the close reads the band's own list either way
  if (owner._record_written && work.restores)
    record_tet_band_written_rows(owner, written, band.fresh, band.fresh_slots);
  band.dense =
      wide_placed && wide_cavity <= Tuning::band_dense_cavity * wide_placed;
  return placed;
}

} // namespace tf::topology::cdt::dt3
