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

/// What @ref flip_tet_facet_edge did to an in-facet edge: `kept` where the
/// edge stands by right — a segment, two facets or two stacks apart, locally
/// Delaunay in the facet's plane or not the diagonal of a strictly convex
/// quad — `flipped` where the facet's other diagonal replaced it, the rows
/// holding the two new subfaces in `rows`, and `refused` where it should go
/// and the cells about it admit no rewrite: nothing was written.
enum class tet_facet_edge_verdict { kept, flipped, refused };

template <typename Index> struct tet_facet_edge_flip {
  tet_facet_edge_verdict verdict = tet_facet_edge_verdict::kept;
  std::array<Index, 2> rows{};
};

} // namespace tf::topology::cdt::dt3
