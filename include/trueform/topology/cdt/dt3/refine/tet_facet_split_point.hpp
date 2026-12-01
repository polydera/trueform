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
#include "../../../../exact/meta.hpp"
#include "../../../../exact/projection_axes.hpp"
#include "../../../../exact/wide_from_double.hpp"
#include "../recovery/tet_plane_lattice_point.hpp"
#include "../recovery/tet_plane_normal.hpp"
#include "../tet_deep_lattice.hpp"
#include "../tet_deepest_of.hpp"
#include "../tet_position.hpp"
#include "../tet_with_sites.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// A facet's split point stands within the shortest edge over this of its
/// target.
inline constexpr double tet_facet_split_reach = 8.0;
/// The lattice lines either side of the target's a facet's split point is
/// sought on at one depth: a point farther misses the reach, and the next
/// depth's lines are twice as dense.
inline constexpr std::int64_t tet_facet_split_lines = 64;

/// Where the protected facet of the sites `key` splits for the encroacher at
/// `point`: an interior encroacher's (`project` false) at the triangle's
/// circumcentre; an existing site's at its projection onto the
/// facet's plane where it falls inside the triangle and no nearer a corner
/// than the encroacher stands to the plane, else the triangle's circumcentre
/// — taken as the target of the plane's lattice, the point strictly inside
/// the triangle nearest it at the shallowest depth below the frame that
/// holds one within @ref tet_facet_split_reach of it
/// (@ref tet_plane_lattice_point_near). A circumcentre outside the triangle
/// names in `beyond` the edge `key[e]`, `key[e + 1]` it lies farthest
/// beyond, `-1` otherwise, and `aim` its position, the facet's subface that
/// holds it splitting in the triangle's place (@ref walk_tet_facet_target):
/// the target is then `given`, read in the plane of the triangle that holds
/// it. The target is a criterion measured in doubles; the point is exact on
/// the plane. Returns whether a depth the deep lattice admits holds one.
template <typename Owner>
auto tet_facet_split_point(
    const Owner &owner, const std::array<typename Owner::index_type, 3> &key,
    const tet_position<typename Owner::coord_type> &point,
    tet_position<typename Owner::coord_type> &out, int &beyond,
    std::array<double, 3> &aim, bool project,
    const std::array<double, 3> *given = nullptr) -> bool {
  using Index = typename Owner::index_type;
  using Coord = typename Owner::coord_type;
  using Int = typename Owner::int_type;
  const std::array<std::array<Index, 3>, 1> facet{key};
  const int shallowest = tet_deepest_of(owner, key[0], key[1], key[2]);
  beyond = -1;
  const int deepest = std::max(shallowest, tet_deep_lattice<Int, Coord>::cap);
  for (int depth = shallowest; depth <= deepest; ++depth) {
    const int decision = std::max(depth, point.depth);
    bool found = false;
    tet_with_sites(owner, decision, [&](const auto &sites) {
      using sites_t = std::decay_t<decltype(sites)>;
      using lattice = typename sites_t::int_type;
      using Wide = typename sites_t::coord_type;
      using T2 = typename tf::exact::meta<lattice>::T2;
      using T3 = typename tf::exact::meta<lattice>::T3;
      const auto pa = sites[std::size_t(key[0])].pt;
      const auto pb = sites[std::size_t(key[1])].pt;
      const auto pc = sites[std::size_t(key[2])].pt;
      const auto pq = sites.point(point);
      double u[3], v[3], q[3];
      for (std::size_t k = 0; k < 3; ++k) {
        u[k] = double(Wide(pb[k] - pa[k]));
        v[k] = double(Wide(pc[k] - pa[k]));
        q[k] = double(Wide(pq[k] - pa[k]));
      }
      const auto dot = [](const double *x, const double *y) {
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
      };
      const double n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                           u[0] * v[1] - u[1] * v[0]};
      const double nn = dot(n, n);
      if (!(nn > 0))
        return;
      const double rise = dot(q, n) / nn;
      double target[3] = {q[0] - rise * n[0], q[1] - rise * n[1],
                          q[2] - rise * n[2]};
      // barycentric coordinates of the projection, each over twice the area
      const auto area = [&n](const double *x, const double *y) {
        const double c[3] = {x[1] * y[2] - x[2] * y[1],
                             x[2] * y[0] - x[0] * y[2],
                             x[0] * y[1] - x[1] * y[0]};
        return c[0] * n[0] + c[1] * n[1] + c[2] * n[2];
      };
      const double to_b[3] = {u[0] - target[0], u[1] - target[1],
                              u[2] - target[2]};
      const double to_c[3] = {v[0] - target[0], v[1] - target[1],
                              v[2] - target[2]};
      const double minus[3] = {-target[0], -target[1], -target[2]};
      bool inside = area(to_b, to_c) > 0 && area(to_c, minus) > 0 &&
                    area(minus, to_b) > 0;
      // the barycentric weight of each corner, read against the edge
      // opposite it: corner `a` faces edge 1, `b` edge 2, `c` edge 0
      const auto outside = [&](const double *x) {
        const double ub[3] = {u[0] - x[0], u[1] - x[1], u[2] - x[2]};
        const double vc[3] = {v[0] - x[0], v[1] - x[1], v[2] - x[2]};
        const double ox[3] = {-x[0], -x[1], -x[2]};
        const double w[3] = {area(ox, ub), area(ub, vc), area(vc, ox)};
        int e = -1;
        for (int k = 0; k < 3; ++k)
          if (w[k] < 0 && (e < 0 || w[k] < w[e]))
            e = k;
        return e;
      };
      const double height = std::abs(rise) * std::sqrt(nn);
      const auto distance = [](const double *x, const double *y) {
        double d = 0;
        for (std::size_t k = 0; k < 3; ++k)
          d += (x[k] - y[k]) * (x[k] - y[k]);
        return std::sqrt(d);
      };
      if (given) {
        for (std::size_t k = 0; k < 3; ++k)
          target[k] = std::ldexp((*given)[k], decision) - double(pa[k]);
        inside = true;
      }
      const double zero[3] = {0, 0, 0};
      const double nearest = std::min(
          {distance(target, zero), distance(target, u), distance(target, v)});
      if (!given && (!project || !inside || nearest < height)) {
        const double uu = dot(u, u), vv = dot(v, v);
        const double vn[3] = {v[1] * n[2] - v[2] * n[1],
                              v[2] * n[0] - v[0] * n[2],
                              v[0] * n[1] - v[1] * n[0]};
        const double nu[3] = {n[1] * u[2] - n[2] * u[1],
                              n[2] * u[0] - n[0] * u[2],
                              n[0] * u[1] - n[1] * u[0]};
        for (std::size_t k = 0; k < 3; ++k)
          target[k] = (uu * vn[k] + vv * nu[k]) / (2 * nn);
        beyond = outside(target);
        if (beyond >= 0) {
          for (std::size_t k = 0; k < 3; ++k)
            aim[k] = std::ldexp(double(pa[k]) + target[k], -decision);
          return;
        }
      }
      std::array<T3, 3> num{};
      for (std::size_t k = 0; k < 3; ++k) {
        if (!std::isfinite(target[k]))
          return;
        num[k] = tf::exact::wide_from_double<T3>(std::nearbyint(target[k]));
      }
      const auto axes = tf::exact::projection_axes<lattice>(
          tet_plane_normal<lattice>(pa, pb, pc));
      tf::exact::pt3<Wide> at;
      if (!tet_plane_lattice_point_near(sites, facet, axes, num, T2(1), at,
                                        decision - depth,
                                        tet_facet_split_lines))
        return;
      // the plane's lattice at this depth must name a point near the target
      // on the triangle's own scale, or the split is read deeper
      double miss = 0;
      for (std::size_t k = 0; k < 3; ++k) {
        const double d = double(Wide(at[k] - pa[k])) - target[k];
        miss += d * d;
      }
      const double w[3] = {v[0] - u[0], v[1] - u[1], v[2] - u[2]};
      const double shortest = std::min({dot(u, u), dot(v, v), dot(w, w)});
      if (miss * tet_facet_split_reach * tet_facet_split_reach > shortest)
        return;
      out = tet_minted_position<Coord>(at, 0, decision);
      found = true;
    });
    if (found)
      return true;
    if (beyond >= 0)
      return false;
  }
  return false;
}

} // namespace tf::topology::cdt::dt3
