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
#include <cstdint>

namespace tf {

/// What the quality refinement of @ref tf::make_tet_mesh may do to the
/// recovered surface.
enum class tet_mesh_surface : std::uint8_t {
  preserved, ///< The surface stays as recovered: no point is placed on it,
             ///< and a cell whose point would cross it is left as it is.
  refinable  ///< A segment or facet a point encroaches is split first,
             ///< the input's own pieces read against the points standing
             ///< before any round, and every restoration keeps the
             ///< subfaces Delaunay in their facets.
};

} // namespace tf
