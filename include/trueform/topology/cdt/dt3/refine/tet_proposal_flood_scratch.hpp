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
#include "../tet_flood_marks.hpp"
#include "./tet_boundary_facet.hpp"
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// What one flood of a proposal's cavity walks on, in place of the marks the
/// serial flood writes into the complex: the cells it has taken and those
/// the shrink gave back (`marks`), the cavity in flood order with the slot each
/// cell was `entered` through, its `boundary`, the sites its `rim` holds,
/// and whether the shrink gave a cell back (`shrunk`). Carried by the parallel
/// step's chunk and cleared per proposal, so floods run beside each other on a
/// complex none writes.
template <typename Index> struct tet_proposal_flood_scratch {
  tet_flood_marks<Index> marks;
  tf::buffer<Index> cavity;
  tf::buffer<std::uint8_t> entered;
  tf::buffer<tet_boundary_facet<Index>> boundary;
  tet_flood_marks<Index> rim;
  bool shrunk = false;
};

} // namespace tf::topology::cdt::dt3
