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

namespace tf::topology::cdt::dt3 {

/// What a refinement site carries: an interior point, a point on a segment,
/// a point on a facet, or an input corner holding a protecting ball.
enum class tet_site_carrier : std::uint8_t { interior, segment, facet, corner };

/// THE INSERTION RADIUS of a refinement site: the ball about it within which
/// no later point is placed (`radius`, `0` for none), and the `carrier` it
/// stands on — its segment or the face owning its facet, `-1` inside — so a
/// point on another carrier is not barred by it: a short edge between two
/// carriers is the input's. A criterion, measured in doubles.
template <typename Index> struct tet_insertion_radius {
  double radius = 0;
  Index carrier = Index(-1);
  tet_site_carrier kind = tet_site_carrier::interior;
};

} // namespace tf::topology::cdt::dt3
