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
#include "../../../../exact/vertex.hpp"
#include "../../../../exact/wide_from_double.hpp"
#include "../tet_deepest_of.hpp"
#include "../tet_position.hpp"
#include "../tet_site_position.hpp"
#include "../tet_site_width.hpp"
#include "../tet_with_sites.hpp"
#include "./tet_cell_verdict.hpp"
#include "./tet_refinement_priority.hpp"
#include "./tet_refinement_proposal.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The quality policy: a cell is bad where its circumradius over its
/// shortest edge passes `bound`, and its point is its circumcentre rounded
/// to the lattice at the cell's depth, read as every decision reads its
/// sites (@ref tet_with_sites). The ratio is a criterion, not a predicate,
/// and is measured in doubles over the exact differences of the corners. A
/// flat cell is bad, and it and a bad cell whose centre stands past the
/// lattice, or rounds onto one of its own corners, have no point to split
/// them by. A larger circumradius, read on the frame, is proposed first. A
/// bound of zero asks for nothing: every cell is good.
struct tet_quality_policy {
  double bound;

  template <typename Owner>
  auto
  judge(const Owner &owner, typename Owner::index_type cell,
        tet_refinement_proposal<typename Owner::index_type,
                                typename Owner::coord_type> &proposal) const
      -> tet_cell_verdict {
    using Index = typename Owner::index_type;
    using Coord = typename Owner::coord_type;
    using Int = typename Owner::int_type;
    if (!(bound > 0))
      return tet_cell_verdict::good;
    const auto corners = owner._corners[std::size_t(cell)];
    const Index c0 = corners[0], c1 = corners[1], c2 = corners[2],
                c3 = corners[3];
    const int depth = tet_deepest_of(owner, c0, c1, c2, c3);
    const double reach =
        std::ldexp(1.0, tet_site_width<Int, Coord>::value + depth);
    return tet_with_sites(owner, depth, [&](const auto &sites) {
      using Wide = typename std::decay_t<decltype(sites)>::coord_type;
      const auto a = sites[std::size_t(c0)].pt;
      const auto b = sites[std::size_t(c1)].pt;
      const auto c = sites[std::size_t(c2)].pt;
      const auto d = sites[std::size_t(c3)].pt;
      double e[3][3];
      for (std::size_t k = 0; k < 3; ++k) {
        e[0][k] = double(Wide(b[k] - a[k]));
        e[1][k] = double(Wide(c[k] - a[k]));
        e[2][k] = double(Wide(d[k] - a[k]));
      }
      const auto dot = [](const double *x, const double *y) {
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      };
      const auto cross = [](const double *x, const double *y, double *out) {
        out[0] = x[1] * y[2] - x[2] * y[1];
        out[1] = x[2] * y[0] - x[0] * y[2];
        out[2] = x[0] * y[1] - x[1] * y[0];
      };
      double shortest =
          std::min({dot(e[0], e[0]), dot(e[1], e[1]), dot(e[2], e[2])});
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = i + 1; j < 3; ++j) {
          const double f[3] = {e[j][0] - e[i][0], e[j][1] - e[i][1],
                               e[j][2] - e[i][2]};
          shortest = std::min(shortest, dot(f, f));
        }
      double vw[3], wu[3], uv[3];
      cross(e[1], e[2], vw);
      cross(e[2], e[0], wu);
      cross(e[0], e[1], uv);
      const double det = 2.0 * dot(e[0], vw);
      const double l0 = dot(e[0], e[0]), l1 = dot(e[1], e[1]),
                   l2 = dot(e[2], e[2]);
      double offset[3];
      for (std::size_t k = 0; k < 3; ++k)
        offset[k] = (l0 * vw[k] + l1 * wu[k] + l2 * uv[k]) / det;
      const double ratio = std::sqrt(dot(offset, offset) / shortest);
      if (!std::isfinite(ratio))
        return tet_cell_verdict::bad;
      if (!(ratio > bound))
        return tet_cell_verdict::good;
      tf::exact::pt3<Wide> at;
      for (std::size_t k = 0; k < 3; ++k) {
        const double x = double(a[k]) + offset[k];
        if (!(std::abs(x) < reach))
          return tet_cell_verdict::bad;
        at[k] = Wide(a[k]) +
                tf::exact::wide_from_double<Wide>(std::nearbyint(offset[k]));
      }
      proposal.cell = cell;
      proposal.point = tet_minted_position<Coord>(at, 0, depth);
      proposal.priority = {tet_cell_level,
                           tet_largest_first_rank(std::ldexp(
                               std::sqrt(dot(offset, offset)), -depth)),
                           cell};
      for (const Index corner : {c0, c1, c2, c3})
        if (tet_site_position(owner, corner) == proposal.point)
          return tet_cell_verdict::bad;
      return tet_cell_verdict::proposed;
    });
  }
};

} // namespace tf::topology::cdt::dt3
