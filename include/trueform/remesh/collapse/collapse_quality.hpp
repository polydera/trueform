/*
 * Copyright (c) 2025 XLAB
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

#include <algorithm>
#include <limits>

#include "../../core/cross.hpp"
#include "../../core/dot.hpp"
#include "../../core/points.hpp"
#include "../../core/sqrt.hpp"
#include "../../core/unsafe.hpp"
#include "../../core/vector.hpp"
#include "../../topology/half_edges.hpp"

namespace tf::remesh {

/// @ingroup remesh
/// @brief The quality a collapse is judged by: twice the inradius over the
/// circumradius, 1 for an equilateral triangle and 0 for a degenerate one,
/// from the squared cross product of two sides and the three squared sides.
inline auto collapse_quality(double cross2, double a2, double b2, double c2)
    -> double {
  double a = tf::sqrt(std::max(a2, 0.0));
  double b = tf::sqrt(std::max(b2, 0.0));
  double c = tf::sqrt(std::max(c2, 0.0));
  double den = (a + b + c) * a * b * c;
  if (!(den > 0))
    return 0;
  return std::min(1.0, 4 * std::max(cross2, 0.0) / den);
}

/// @ingroup remesh
/// @brief The worst collapse quality among the faces around either endpoint of
/// a collapsing edge, the two faces the collapse removes included.
template <typename Index, typename PointsPolicy>
auto worst_old_star_quality(const tf::half_edges<Index> &he,
                            const tf::points<PointsPolicy> &points,
                            tf::half_edge_handle<Index> heh) -> double {
  auto v0 = he.start_vertex_handle(tf::unsafe, heh).id();
  auto v1 = he.end_vertex_handle(tf::unsafe, heh).id();
  auto dvec = [&](Index a, Index b) {
    return tf::vector<double, 3>{double(points[a][0]) - double(points[b][0]),
                                 double(points[a][1]) - double(points[b][1]),
                                 double(points[a][2]) - double(points[b][2])};
  };
  double worst = std::numeric_limits<double>::max();
  auto ring = [&](tf::half_edge_handle<Index> outgoing, Index center,
                  Index skip) {
    auto cur = outgoing;
    do {
      if (he.is_simple(tf::unsafe, cur)) {
        auto a = he.end_vertex_handle(tf::unsafe, cur).id();
        auto b =
            he.end_vertex_handle(tf::unsafe, he.next(tf::unsafe, cur)).id();
        if (a != skip && b != skip) {
          auto ea = dvec(a, center);
          auto eb = dvec(b, center);
          auto ec = dvec(b, a);
          worst = std::min(worst, collapse_quality(tf::cross(ea, eb).length2(),
                                                   tf::dot(ea, ea),
                                                   tf::dot(eb, eb),
                                                   tf::dot(ec, ec)));
        }
      }
      cur = he.rotated(cur);
    } while (cur.is_valid() && cur != outgoing);
  };
  ring(heh, v0, Index(-1));
  ring(he.opposite(tf::unsafe, heh), v1, v0);
  return worst;
}

/// @ingroup remesh
/// @brief Whether a collapse whose worst new face has quality @p worst_new is
/// admitted under @p floor: it reaches the floor, or it is no worse than the
/// worst face of the old star, read only where the floor is missed.
template <typename Index, typename PointsPolicy>
auto collapse_quality_admits(const tf::half_edges<Index> &he,
                             const tf::points<PointsPolicy> &points,
                             tf::half_edge_handle<Index> heh, double worst_new,
                             double floor) -> bool {
  return worst_new >= floor ||
         worst_new >= worst_old_star_quality(he, points, heh);
}

} // namespace tf::remesh
