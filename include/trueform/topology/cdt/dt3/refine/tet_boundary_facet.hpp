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

namespace tf::topology::cdt::dt3 {

/// A facet of a cavity's boundary, named from outside: the live `cell`
/// across it and the `slot` of that cell opposite the facet. Read from that
/// cell the facet winds so that the cavity lies on its positive side, so the
/// star cell over it is the facet's corners and the apex, in that order.
template <typename Index> struct tet_boundary_facet {
  Index cell;
  Index slot;
};

} // namespace tf::topology::cdt::dt3
