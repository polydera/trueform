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
#include "./tet_position_point.hpp"
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The squared distance between two positions, measured in doubles on the
/// frame: a criterion's reading, never a decision's.
template <typename Coord>
auto tet_position_distance2(const tet_position<Coord> &x,
                            const tet_position<Coord> &y) -> double {
  const auto a = tet_position_point(x), b = tet_position_point(y);
  double d = 0;
  for (std::size_t k = 0; k < 3; ++k)
    d += (a[k] - b[k]) * (a[k] - b[k]);
  return d;
}

} // namespace tf::topology::cdt::dt3
