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
#include "../../../../core/memory.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_band_key.hpp"
#include "./tet_band_stream.hpp"
#include "./tet_crowd_record.hpp"
#include "./tet_insertion_proposal.hpp"
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// One round's mint: the identities `[id, id + n)` the authority staged for
/// it, the first standing at site `slot`.
template <typename Index> struct tet_band_mint {
  Index id;
  Index slot;
  Index n;
};

/// The tables the size path's rounds walk on, constructed by the refinement's
/// owner and reused round to round. The lanes, per site and standing across
/// rounds: every site's `sizes` and the `gradation` they blend by, with the
/// refinement's `curve` over the sites it starts from and every site's key
/// on a pass's curve under that pass's name (`keys`, the passes named by
/// `passes`); per row, the stream that
/// wrote it last (`writer`, a stream named once over every round by
/// `named`), and the band's dead rows (`free_rows`). The tables of one
/// round, at its own size: the judge's `proposals`, the pack's curve order
/// (`sorted`), what it `filtered` and the `kept` in curve order, the kept
/// standing below the frame (`deep`); their insertion order by level
/// (`by_level`, counted on `level_counts`) and the band bounds (`bands`); the
/// passes' `pending` and what a pass `deferred`, its `order`, the range
/// `starts` and their arcs (`lows`), where each kept point's walk starts
/// (`start`), which `placed` and which a pass `deferred_at`; the pass's
/// `streams` and its row `pool`; how many rows the round wrote, each once,
/// into the head of the next round's carrier (`written`), the record's
/// scratch (`fresh`, `fresh_slots`); and whether the last round's widest
/// pass found the complex `dense`. The path's own lanes, standing across
/// its rounds: its first site (`first`), what each round `minted`, whether
/// each slot it staged from `first` on holds a site (`admitted`, `dropped`
/// counting those it does not), and at its end the slots the sites close up
/// into (`slot_of`) and the seat of every identity it staged (`seats`).
template <typename Index, typename Coord> struct tet_band_workspace {
  tf::buffer<tet_insertion_proposal<Index, Coord>> proposals;
  tf::buffer<double> sizes;
  double gradation = 0;
  tet_band_curve<Coord> curve;
  tf::buffer<std::uint64_t> keys;
  std::uint64_t passes = 0;
  tf::buffer<tet_band_key<Index>> sorted;
  tf::buffer<char> filtered;
  tf::buffer<tet_band_key<Index>> kept;
  tf::buffer<tet_band_key<Index>> standing;
  tf::buffer<char> crowded;
  tf::buffer<std::int32_t> size_levels;
  tf::buffer<tet_crowd_record<Index>> records;
  tf::buffer<tet_crowd_record<Index>> crowd_staged;
  tf::buffer<Index> crowd_counts;
  tf::buffer<tet_crowd_level<Index>> cells;
  tf::buffer<Index> cell_offsets;
  tf::buffer<Index> runs;
  tf::buffer<tet_crowd_pair<Index>> pairs;
  tf::buffer<tet_crowd_pair<Index>> pair_staged;
  tf::buffer<Index> pair_offsets;
  tf::buffer<Index> pair_counts;
  tf::buffer<Index> pair_lows;
  tf::buffer<std::size_t> deep;
  tf::buffer<std::size_t> level_counts;
  tf::buffer<std::size_t> by_level;
  tf::buffer<std::size_t> bands;
  tf::buffer<std::size_t> pending;
  tf::buffer<std::size_t> deferred;
  tf::buffer<tet_band_key<Index>> order;
  tf::buffer<std::size_t> starts;
  tf::buffer<std::uint64_t> lows;
  tf::buffer<Index> start;
  tf::buffer<char> placed;
  tf::buffer<char> deferred_at;
  tf::core::std_vector<tet_band_stream<Index, Coord>> streams;
  tf::buffer<Index> pool;
  tf::buffer<Index> free_rows;
  tf::buffer<std::size_t> offsets;
  tf::buffer<std::uint32_t> writer;
  std::size_t named = 0;
  std::size_t written = 0;
  std::size_t first = 0;
  tf::buffer<tet_band_mint<Index>> minted;
  tf::buffer<char> admitted;
  std::size_t dropped = 0;
  tf::buffer<Index> slot_of;
  tf::buffer<Index> seats;
  tf::buffer<char> fresh;
  tf::buffer<Index> fresh_slots;
  bool dense = false;
};

} // namespace tf::topology::cdt::dt3
