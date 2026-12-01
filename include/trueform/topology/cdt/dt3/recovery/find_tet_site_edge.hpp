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
#include "../../../../core/offset_block_buffer.hpp"
#include "../tet_edge_ref.hpp"
#include "./state_tet_site_edges.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// What @ref find_tet_site_edge knows of an edge: it stands, it does not,
/// or neither end has edges in the table and it cannot say.
enum class tet_site_edge_answer { stands, absent, unasked };

/// The edge from `u` to `v` read off `site_edges`, stated for the ascending
/// `sites` (@ref state_tet_site_edges) from whichever end is asked: one
/// binary search for the end, one among its edges. Where it stands, `edge`
/// is a handle with `u` its org.
template <typename Owner, typename Index>
auto find_tet_site_edge(
    const Owner &owner, const tf::buffer<Index> &sites,
    const tf::offset_block_buffer<Index, tet_site_edge<Index>> &site_edges,
    Index u, Index v, tet_edge_ref<Index> &edge) -> tet_site_edge_answer {
  const auto read = [&sites, &site_edges](Index from, Index to, Index &cell) {
    const auto at = std::lower_bound(sites.begin(), sites.end(), from);
    if (at == sites.end() || *at != from)
      return tet_site_edge_answer::unasked;
    const auto block = site_edges[std::size_t(at - sites.begin())];
    // a dense table names every site and leaves the unasked ones empty
    if (!block.size())
      return tet_site_edge_answer::unasked;
    const auto found = std::lower_bound(
        block.begin(), block.end(), to,
        [](const tet_site_edge<Index> &x, Index y) { return x.other < y; });
    if (found == block.end() || found->other != to)
      return tet_site_edge_answer::absent;
    cell = found->cell;
    return tet_site_edge_answer::stands;
  };
  Index cell = Index(-1);
  auto answer = read(u, v, cell);
  if (answer == tet_site_edge_answer::unasked)
    answer = read(v, u, cell);
  if (answer == tet_site_edge_answer::stands)
    edge = tet_edge_of(owner, cell, u, v);
  return answer;
}

} // namespace tf::topology::cdt::dt3
