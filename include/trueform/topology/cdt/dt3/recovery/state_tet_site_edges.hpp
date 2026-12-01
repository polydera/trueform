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
#include "../../../../core/algorithm/generate_offset_blocks.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/offset_block_buffer.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// An edge of the complex read from one end: the `other` end and the lowest
/// finite `cell` holding both (@ref state_tet_site_edges).
template <typename Index> struct tet_site_edge {
  Index other;
  Index cell;
};

/// State the edges of every site of `sites` from its cells in `site_cells`,
/// stated for those ascending `sites` (@ref state_tet_site_cells): block `i`
/// is the edges `sites[i]` stands on, one per other end, ascending by it, so
/// an edge from an asked site is one binary search
/// (@ref find_tet_site_edge). The table is the complex's as it stood when the
/// cells were read and answers only while no row is written. O(the stars).
template <typename DT, typename Index>
auto state_tet_site_edges(
    const DT &dt, const tf::buffer<Index> &sites,
    const tf::offset_block_buffer<Index, Index> &site_cells,
    tf::offset_block_buffer<Index, tet_site_edge<Index>> &site_edges) -> void {
  const auto cells = dt.tets();
  site_edges.data_buffer().clear();
  tf::generate_offset_blocks(
      tf::make_sequence_range(sites.size()), site_edges,
      [&sites, &site_cells, &cells](std::size_t i, auto &edges) {
        const Index site = sites[i];
        const std::size_t from = edges.size();
        for (const auto cell : site_cells[i])
          for (const auto corner : cells[std::size_t(cell)])
            if (corner != site)
              edges.push_back(tet_site_edge<Index>{Index(corner), cell});
        const auto first = edges.begin() + std::ptrdiff_t(from);
        std::sort(
            first, edges.end(),
            [](const tet_site_edge<Index> &x, const tet_site_edge<Index> &y) {
              return x.other < y.other ||
                     (x.other == y.other && x.cell < y.cell);
            });
        edges.erase_till_end(std::unique(
            first, edges.end(),
            [](const tet_site_edge<Index> &x, const tet_site_edge<Index> &y) {
              return x.other == y.other;
            }));
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
