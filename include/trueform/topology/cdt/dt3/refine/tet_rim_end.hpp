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

/// One end of a facet's rim edge: the site it stands on and the edge's entry
/// among the facet rims, sorted by site so a facet's rim at a corner is one
/// run.
template <typename Index> struct tet_rim_end {
  Index site;
  Index entry;
};

} // namespace tf::topology::cdt::dt3
