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

namespace tf::topology::cdt::dt3 {

/// What the size judge proposes for one `cell`: the lattice `point` it
/// places, read at the cell's depth, and the size the point carries
/// (`spacing`).
template <typename Index, typename Coord> struct tet_insertion_proposal {
  tet_position<Coord> point;
  double spacing;
  Index cell;
};

} // namespace tf::topology::cdt::dt3
