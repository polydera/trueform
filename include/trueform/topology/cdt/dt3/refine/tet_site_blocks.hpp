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
#include "../../../../exact/vertex.hpp"
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// One node of the blocks' split tree: an inner node's `axis` and the
/// `value` its lower side stands below, its upper child at `upper` and its
/// lower child the next node; a leaf's `axis` is `-1` and `upper` its block.
template <typename Index, typename Coord> struct tet_site_block_node {
  std::int8_t axis = -1;
  Coord value{};
  Index upper = -1;
};

/// The blocks a refinement's regions are: the sites' lattice box split by
/// position, its tree in preorder (@ref state_tet_site_blocks).
template <typename Index, typename Coord> struct tet_site_blocks {
  tf::buffer<tet_site_block_node<Index, Coord>> nodes;
};

/// The block the lattice point `floor` falls in.
template <typename Index, typename Coord>
auto tet_site_block_of(const tet_site_blocks<Index, Coord> &blocks,
                       const tf::exact::pt3<Coord> &floor) -> Index {
  std::size_t at = 0;
  while (blocks.nodes[at].axis >= 0) {
    const auto &node = blocks.nodes[at];
    at = floor[std::size_t(node.axis)] < node.value ? at + 1
                                                    : std::size_t(node.upper);
  }
  return blocks.nodes[at].upper;
}

} // namespace tf::topology::cdt::dt3
