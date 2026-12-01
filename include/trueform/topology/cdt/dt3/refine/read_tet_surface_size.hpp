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
#include "../../../../core/buffer.hpp"
#include "../../../../spatial/neighbor_search.hpp"
#include <array>
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The size the surface states at `point`, read by one nearest query on the
/// tree-tagged `surface`, whose triangles name their sites by slot: the
/// sizes of the nearest triangle's corners blended at the nearest point's
/// barycentric weights.
template <typename Surface, typename Point>
auto read_tet_surface_size(const Surface &surface,
                           const tf::buffer<double> &sizes, const Point &point)
    -> double {
  const auto nearest = tf::neighbor_search(surface, point);
  double size = 0;
  if (!nearest)
    return size;
  const auto face = surface.faces()[std::size_t(nearest.element)];
  const auto triangle = surface[std::size_t(nearest.element)];
  const auto &q = nearest.info.point;
  std::array<double, 3> weight{};
  const auto area = [&q](const auto &a, const auto &b) {
    const double u[3] = {double(a[0]) - q[0], double(a[1]) - q[1],
                         double(a[2]) - q[2]};
    const double v[3] = {double(b[0]) - q[0], double(b[1]) - q[1],
                         double(b[2]) - q[2]};
    const double c[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]};
    return std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
  };
  double total = 0;
  for (std::size_t k = 0; k < 3; ++k) {
    weight[k] = area(triangle[(k + 1) % 3], triangle[(k + 2) % 3]);
    total += weight[k];
  }
  for (std::size_t k = 0; k < 3; ++k)
    size +=
        (total > 0 ? weight[k] / total : 1.0 / 3) * sizes[std::size_t(face[k])];
  return size;
}

} // namespace tf::topology::cdt::dt3
