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
#include "../../../../core/config/verify.hpp"
#include "../../../../exact/wide_from_double.hpp"
#include "../sort_tet_corner_key.hpp"
#include "../tet_deepest_of.hpp"
#include "../tet_position.hpp"
#include "../tet_site_width.hpp"
#include "../tet_with_sites.hpp"
#include "./tet_cell_verdict.hpp"
#include "./tet_insertion_proposal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The size at `p` of a cell whose corners hold `sizes`, at the barycentrics
/// `bary` and the distances `d`: the graded blend, at `gradation` zero
/// exactly the barycentric interpolation of the corners' sizes. The one
/// place the law lives.
inline auto tet_size_at(const double *bary, const double *sizes,
                        const double *d, double gradation) -> double {
  double s = 0;
  for (std::size_t i = 0; i < 4; ++i)
    s += bary[i] * (sizes[i] + gradation * d[i]);
  return s;
}

/// THE SIZE PROPOSER: every cell proposes one point inside it, the metric
/// circumcentre where its barycentrics are positive and it stands clear of
/// the corners, else the half centroid half isotomic incentre conjugate of
/// the metric tet; a point clears a corner of size `s_i` when it stands at
/// least `(s_i + s_p) / 2` from it, `s_p` the size at the point. A cell no
/// point inside can clear proposes nothing (THE JUNG BOUND): for `x` in the
/// cell, `c` and `R` the centre and radius of its corners' smallest
/// enclosing ball, `sum l_i |x - v_i|^2 = sum l_i |v_i - c|^2 - |x - c|^2 <=
/// R^2`, so some corner stands within `R` of `x`, and Jung's theorem bounds
/// `R^2` by `3/8` of the squared diameter; clearing needs every corner
/// `min s` away at least, so a cell whose `3/8 D^2` is below `(min s)^2`
/// holds no clearing point. A fallback point too close, or past the lattice's
/// reach, proposes nothing either; one the rounding takes out of its cell is
/// found by the insertion's walk from the cell. Sizes are per site in frame
/// units, the proposal's spacing the size at its point. THE CANONICAL
/// READING: a cell is read from its corners ascending (@ref
/// sort_tet_corner_key), the smallest the arithmetic origin, so the proposal
/// is a function of the cell and not of the order a row stores it in.
template <typename Sizes> struct tet_size_policy {
  Sizes sizes;
  double gradation;

  template <typename Owner>
  auto judge(const Owner &owner, typename Owner::index_type cell,
             tet_insertion_proposal<typename Owner::index_type,
                                    typename Owner::coord_type> &proposal) const
      -> tet_cell_verdict {
    using Index = typename Owner::index_type;
    using Coord = typename Owner::coord_type;
    using Int = typename Owner::int_type;
    const auto corners = owner._corners[std::size_t(cell)];
    std::array<Index, 4> c{Index(corners[0]), Index(corners[1]),
                           Index(corners[2]), Index(corners[3])};
    sort_tet_corner_key(c);
    double s[4];
    for (std::size_t i = 0; i < 4; ++i) {
      s[i] = sizes[std::size_t(c[i])];
      if constexpr (tf::core::verification)
        tf::core::verify(s[i] > 0, "every site a judged cell holds is sized");
    }
    const int depth = tet_deepest_of(owner, c[0], c[1], c[2], c[3]);
    const double reach =
        std::ldexp(1.0, tet_site_width<Int, Coord>::value + depth);
    const double unit = std::ldexp(1.0, -depth);
    return tet_with_sites(owner, depth, [&](const auto &sites) {
      using Wide = typename std::decay_t<decltype(sites)>::coord_type;
      const auto a = sites[std::size_t(c[0])].pt;
      // the corners from the first, in frame units
      double v[4][3]{};
      for (std::size_t i = 1; i < 4; ++i) {
        const auto b = sites[std::size_t(c[i])].pt;
        for (std::size_t k = 0; k < 3; ++k)
          v[i][k] = double(Wide(b[k] - a[k])) * unit;
      }
      const auto d2 = [&](std::size_t i, std::size_t j) {
        double x = 0;
        for (std::size_t k = 0; k < 3; ++k)
          x += (v[i][k] - v[j][k]) * (v[i][k] - v[j][k]);
        return x;
      };
      double longest = 0, smallest = std::min({s[0], s[1], s[2], s[3]});
      double l[4][4]{};
      for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = i + 1; j < 4; ++j) {
          l[i][j] = l[j][i] = d2(i, j);
          longest = std::max(longest, l[i][j]);
        }
      if (0.375 * longest < smallest * smallest)
        return tet_cell_verdict::good;
      // the metric tet: each edge over the mean size of its ends, read
      // through its Gram matrix at the first corner, so no square root or
      // embedding stands on the circumcentre's path
      double m[4][4]{};
      for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = i + 1; j < 4; ++j) {
          const double h = 0.5 * (s[i] + s[j]);
          m[i][j] = m[j][i] = l[i][j] / (h * h);
        }
      double g[3][3];
      for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
          g[i][j] = 0.5 * (m[0][i + 1] + m[0][j + 1] - m[i + 1][j + 1]);
      const double minor01 = g[0][0] * g[1][1] - g[0][1] * g[0][1];
      const double adj[3][3] = {{g[1][1] * g[2][2] - g[1][2] * g[1][2],
                                 g[0][2] * g[1][2] - g[0][1] * g[2][2],
                                 g[0][1] * g[1][2] - g[0][2] * g[1][1]},
                                {g[0][2] * g[1][2] - g[0][1] * g[2][2],
                                 g[0][0] * g[2][2] - g[0][2] * g[0][2],
                                 g[0][1] * g[0][2] - g[0][0] * g[1][2]},
                                {g[0][1] * g[1][2] - g[0][2] * g[1][1],
                                 g[0][1] * g[0][2] - g[0][0] * g[1][2],
                                 minor01}};
      const double det =
          g[0][0] * adj[0][0] + g[0][1] * adj[1][0] + g[0][2] * adj[2][0];
      // the point at `bary`, its size and its distances to the corners
      double bary[4], dist[4], spacing = 0, off[3]{};
      const auto at = [&] {
        for (std::size_t k = 0; k < 3; ++k)
          off[k] = bary[1] * v[1][k] + bary[2] * v[2][k] + bary[3] * v[3][k];
        for (std::size_t i = 0; i < 4; ++i) {
          double x = 0;
          for (std::size_t k = 0; k < 3; ++k)
            x += (off[k] - v[i][k]) * (off[k] - v[i][k]);
          dist[i] = std::sqrt(x);
        }
        spacing = tet_size_at(bary, s, dist, gradation);
      };
      const auto clear = [&] {
        for (std::size_t i = 0; i < 4; ++i)
          if (!(dist[i] >= 0.5 * (s[i] + spacing)))
            return false;
        return true;
      };
      // the point's cell is where the insertion's walk finds it, starting
      // here: rounding it is the only exact step the judge takes
      const auto mint = [&](tet_position<Coord> &q) {
        tf::exact::pt3<Wide> pt;
        for (std::size_t k = 0; k < 3; ++k) {
          const double o = off[k] / unit;
          if (!(std::abs(double(a[k]) + o) < reach))
            return false;
          pt[k] =
              Wide(a[k]) + tf::exact::wide_from_double<Wide>(std::nearbyint(o));
        }
        q = tet_minted_position<Coord>(pt, 0, depth);
        return true;
      };
      bool placed = false;
      // the metric tet stands in space iff its Gram matrix is positive
      // definite; its circumcentre is `sum mu_j e_j` with `G mu = diag(G) /
      // 2`, the weights on the right corners
      if (g[0][0] > 0 && minor01 > 0 && det > 0 && std::isfinite(det)) {
        const double r[3] = {0.5 * g[0][0], 0.5 * g[1][1], 0.5 * g[2][2]};
        const double inv = 1 / det;
        for (std::size_t i = 0; i < 3; ++i)
          bary[i + 1] =
              (adj[i][0] * r[0] + adj[i][1] * r[1] + adj[i][2] * r[2]) * inv;
        bary[0] = 1 - bary[1] - bary[2] - bary[3];
        bool positive = true;
        for (const double x : bary)
          positive = positive && x > 0 && std::isfinite(x);
        if (positive) {
          at();
          placed = clear() && mint(proposal.point);
        }
      }
      if (!placed) {
        // half centroid, half the isotomic conjugate of the incentre, on the
        // metric tet's faces, each face's area from its squared sides
        const auto area = [&](std::size_t p, std::size_t q, std::size_t t) {
          const double a = m[p][q], b = m[p][t], e = 0.5 * (a + b - m[q][t]);
          return std::sqrt(a * b - e * e);
        };
        const double areas[4] = {area(1, 2, 3), area(0, 2, 3), area(0, 1, 3),
                                 area(0, 1, 2)};
        double inverse = 0;
        for (const double x : areas)
          inverse += 1 / x;
        for (std::size_t i = 0; i < 4; ++i)
          bary[i] = 0.125 + 0.5 * (1 / areas[i]) / inverse;
        bool finite = true;
        for (const double x : bary)
          finite = finite && std::isfinite(x);
        if (!finite)
          for (auto &x : bary)
            x = 0.25;
        at();
        if (!clear() || !mint(proposal.point))
          return tet_cell_verdict::good;
      }
      proposal.cell = cell;
      proposal.spacing = spacing;
      return tet_cell_verdict::proposed;
    });
  }
};

} // namespace tf::topology::cdt::dt3
