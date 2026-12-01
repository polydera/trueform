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
#include "../../../../core/algorithm/parallel_iota.hpp"
#include "../../../../core/buffer.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_site_position.hpp"
#include "./tet_site_blocks.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <tbb/parallel_invoke.h>
#include <thread>

namespace tf::topology::cdt::dt3 {

namespace detail {

/// Split the sites `ids[begin, end)` into `parts` blocks numbered from
/// `block`, writing their tree from node `at` in preorder: the median along
/// the longest axis of the range's box, the lower `parts / 2` blocks taking
/// their share of the sites below it. Equal coordinates break by slot, so
/// the split is a function of the sites.
template <typename Owner, typename Index, typename Coord>
auto split_tet_site_blocks(const Owner &owner, Index *begin, Index *end,
                           std::size_t parts, Index block, std::size_t at,
                           tet_site_blocks<Index, Coord> &blocks,
                           tf::buffer<Index> &patches) -> void {
  if (parts == 1) {
    blocks.nodes[at] = {std::int8_t(-1), Coord{}, block};
    for (auto it = begin; it != end; ++it)
      patches[std::size_t(*it)] = block;
    return;
  }
  std::array<Coord, 3> low{}, high{};
  for (std::size_t k = 0; k < 3; ++k)
    low[k] = high[k] = owner._floors[std::size_t(*begin)].pt[k];
  for (auto it = begin; it != end; ++it)
    for (std::size_t k = 0; k < 3; ++k) {
      const Coord x = owner._floors[std::size_t(*it)].pt[k];
      low[k] = std::min(low[k], x);
      high[k] = std::max(high[k], x);
    }
  std::size_t axis = 0;
  for (std::size_t k = 1; k < 3; ++k)
    if (high[k] - low[k] > high[axis] - low[axis])
      axis = k;
  const std::size_t lower = parts / 2;
  const auto mid =
      begin + std::ptrdiff_t(std::size_t(end - begin) * lower / parts);
  std::nth_element(begin, mid, end, [&owner, axis](Index a, Index b) {
    const Coord x = owner._floors[std::size_t(a)].pt[axis];
    const Coord y = owner._floors[std::size_t(b)].pt[axis];
    return x < y || (x == y && a < b);
  });
  const std::size_t upper = at + 2 * lower;
  blocks.nodes[at] = {std::int8_t(axis),
                      owner._floors[std::size_t(*mid)].pt[axis], Index(upper)};
  const auto below = [&] {
    split_tet_site_blocks(owner, begin, mid, lower, block, at + 1, blocks,
                          patches);
  };
  const auto above = [&] {
    split_tet_site_blocks(owner, mid, end, parts - lower,
                          Index(std::size_t(block) + lower), upper, blocks,
                          patches);
  };
  if (end - begin > 1000)
    tbb::parallel_invoke(below, above);
  else {
    below();
    above();
  }
}

} // namespace detail

/// State the regions a refinement's rounds divide their work by, by
/// position over the sites of `owner`: the sites' lattice box split at the
/// median along its longest axis, recursively, into
/// @ref tet_execution_tuning::refinement_regions_per_thread blocks per
/// hardware thread, each site's block written into `recovery.site_patches`
/// as the row admission reads it and their count into `recovery.n_regions`.
/// The tree stays in `blocks`, so a site minted later takes the block its
/// position falls in (@ref tet_site_block_of). The blocks are a function of
/// the sites and the hardware's thread count. `ids` is scratch.
/// O(sites times the tree's depth).
template <typename Owner, typename Recovery>
auto state_tet_site_blocks(const Owner &owner, Recovery &recovery,
                           tet_site_blocks<typename Owner::index_type,
                                           typename Owner::coord_type> &blocks,
                           tf::buffer<typename Owner::index_type> &ids)
    -> void {
  using Index = typename Owner::index_type;
  const std::size_t sites = tet_site_count(owner);
  const std::size_t parts = std::max<std::size_t>(
      1,
      std::min(sites,
               std::max<std::size_t>(1, std::thread::hardware_concurrency()) *
                   tet_execution_tuning::refinement_regions_per_thread));
  auto &patches = recovery.site_patches;
  patches.allocate(sites);
  recovery.n_regions = parts;
  blocks.nodes.allocate(2 * parts - 1);
  ids.allocate(sites);
  tf::parallel_iota(ids, Index(0));
  if (!sites)
    return;
  detail::split_tet_site_blocks(owner, ids.begin(), ids.end(), parts, Index(0),
                                0, blocks, patches);
}

} // namespace tf::topology::cdt::dt3
