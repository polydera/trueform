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
#include <array>

namespace tf::topology::cdt::dt3 {

/// A protected facet the facet sweep is to read: the ticket `4 * cell +
/// slot` it stood at when queued and its corners, ascending, by which it is
/// found again where a flip rewrote that row in place.
template <typename Index> struct tet_facet_visit {
  Index ticket;
  std::array<Index, 3> key;
};

} // namespace tf::topology::cdt::dt3
