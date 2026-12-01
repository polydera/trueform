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
#include "../tet_cavity_links.hpp"
#include "./tet_proposal_flood_scratch.hpp"
#include "./tet_refinement_feature.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// One range of a band's pass, the state its stream carries: its positions
/// `[begin, end)` of the pass's order, its rows `[pool_begin, end_row)` of
/// the pass's pool with `next_row` the first not taken, whether it ran out of
/// them (`stopped`), the cell its last star wrote (`hint`), every row it
/// wrote (`written`), the cavity rows its stars left dead (`freed`), the
/// features its points encroached, and its counts.
template <typename Index, typename Coord> struct tet_band_stream {
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t pool_begin = 0;
  std::size_t next_row = 0;
  std::size_t end_row = 0;
  bool stopped = false;
  Index hint = -1;
  tf::buffer<Index> written;
  tf::buffer<Index> freed;
  tf::buffer<tet_refinement_feature<Index, Coord>> features;
  std::size_t placed = 0;
  std::size_t died = 0;
  std::size_t crowded = 0;
  std::size_t encroached = 0;
  std::size_t dying = 0;
  std::size_t cavity_cells = 0;
  tet_proposal_flood_scratch<Index> flood;
  tf::buffer<Index> walls;
};

/// What one stream links and writes a star on, carried by its task: the
/// cavity's links, its rows and its boundary tickets.
template <typename Index> struct tet_band_star_scratch {
  tet_cavity_links<Index> links;
  tf::buffer<Index> rows;
  tf::buffer<Index> tickets;
};

} // namespace tf::topology::cdt::dt3
