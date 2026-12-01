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
#include "../tet_position.hpp"
#include "./tet_refinement_priority.hpp"

namespace tf::topology::cdt::dt3 {

/// What the judge proposes for one bad `cell`: the lattice `point` its
/// policy places, read at the cell's depth, and the `priority` it is elected
/// by.
template <typename Index, typename Coord> struct tet_refinement_proposal {
  Index cell;
  tet_position<Coord> point;
  tet_refinement_priority<Index> priority;
};

} // namespace tf::topology::cdt::dt3
