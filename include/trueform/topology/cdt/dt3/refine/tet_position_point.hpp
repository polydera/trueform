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
#include <array>
#include <cmath>

namespace tf::topology::cdt::dt3 {

/// A position read in doubles on the frame, its residual scaled by the one
/// power of two its depth states: a criterion's reading, never a decision's.
template <typename Coord>
auto tet_position_point(const tet_position<Coord> &p) -> std::array<double, 3> {
  const double scale = p.depth ? std::ldexp(1.0, -p.depth) : 1.0;
  return {double(p.floor[0]) + double(p.residual[0]) * scale,
          double(p.floor[1]) + double(p.residual[1]) * scale,
          double(p.floor[2]) + double(p.residual[2]) * scale};
}

} // namespace tf::topology::cdt::dt3
