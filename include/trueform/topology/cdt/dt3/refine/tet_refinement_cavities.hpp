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
#include "../../../../core/offset_block_buffer.hpp"
#include "./tet_boundary_facet.hpp"

namespace tf::topology::cdt::dt3 {

/// The conflict cavities of a round's proposals, block `p` proposal `p`'s:
/// its `cells`, and the `facets` of its boundary, one star cell each. A
/// proposal whose cavity does not stand holds two empty blocks.
template <typename Index> struct tet_refinement_cavities {
  tf::offset_block_buffer<Index, Index> cells;
  tf::offset_block_buffer<Index, tet_boundary_facet<Index>> facets;
};

} // namespace tf::topology::cdt::dt3
