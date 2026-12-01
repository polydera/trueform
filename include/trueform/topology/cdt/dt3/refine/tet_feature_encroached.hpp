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
#include "../tet_deepest_of.hpp"
#include "../tet_position.hpp"
#include "../tet_site_position.hpp"
#include "../tet_with_sites.hpp"
#include "./tet_position_point.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The relative bound a ball test read in doubles stands within: a reading
/// is three roundings off its position (the floor's conversion, which rounds
/// once a floor passes 2^53, the residual's and the sum), within six of the
/// magnitude `|x| + 1` since the residual lies in a frame unit, and the
/// longest path of either test then holds seventeen roundings (the facet's
/// six in a leaf, its difference, two for each cross product, the squared
/// lengths' three, the products and sums of its reach and the closing
/// difference; the segment's ten), each its own `(1 + eps)` factor on the
/// same expression read over magnitudes, so the error is below
/// `17 eps (1 + 34 eps)` of that magnitude, inside this bound, and a sign
/// past it is the exact one.
inline constexpr double tet_ball_filter_bound = 64 * 0x1p-53;

/// A position read in doubles, and the magnitude its reading is bounded by:
/// a frame unit past its own, for the residual below the frame.
template <typename Coord>
auto tet_ball_filter_point(const tet_position<Coord> &p)
    -> std::array<std::array<double, 3>, 2> {
  const auto x = tet_position_point(p);
  return {x, {std::abs(x[0]) + 1, std::abs(x[1]) + 1, std::abs(x[2]) + 1}};
}

/// Whether the position `p` stands strictly inside the diametral ball of the
/// segment from site `a` to site `b`: `(p - a) . (p - b) < 0`, read in
/// doubles where that reading is beyond its bound
/// (@ref tet_ball_filter_bound), else exact on the lattice every point is
/// read at, the deepest of the three.
template <typename Owner>
auto tet_segment_encroached(const Owner &owner, typename Owner::index_type a,
                            typename Owner::index_type b,
                            const tet_position<typename Owner::coord_type> &p)
    -> bool {
  {
    const auto [x, mx] = tet_ball_filter_point(p);
    const auto [y, my] = tet_ball_filter_point(tet_site_position(owner, a));
    const auto [z, mz] = tet_ball_filter_point(tet_site_position(owner, b));
    double dot = 0, magnitude = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      dot += (x[k] - y[k]) * (x[k] - z[k]);
      magnitude += (mx[k] + my[k]) * (mx[k] + mz[k]);
    }
    const double bound = tet_ball_filter_bound * magnitude;
    if (dot < -bound)
      return true;
    if (dot > bound)
      return false;
  }
  return tet_with_sites(
      owner, std::max(tet_deepest_of(owner, a, b), p.depth),
      [&](const auto &sites) {
        using lattice = typename std::decay_t<decltype(sites)>::int_type;
        using T1 = typename tf::exact::meta<lattice>::T1;
        using T2 = typename tf::exact::meta<lattice>::T2;
        const auto q = sites.point(p);
        const auto pa = sites[std::size_t(a)].pt;
        const auto pb = sites[std::size_t(b)].pt;
        T2 dot(0);
        for (std::size_t k = 0; k < 3; ++k)
          dot = dot + T2(T1(q[k]) - T1(pa[k])) * T2(T1(q[k]) - T1(pb[k]));
        return dot < T2(0);
      });
}

/// Whether the position `p` stands strictly inside the equatorial ball of
/// the triangle of the sites `a`, `b`, `c`: the ball centred at the
/// triangle's circumcentre through its corners. With `u = b - a`,
/// `v = c - a`, `q = p - a` and `n = u x v`, the circumcentre stands at
/// `a + o`, `o = (|u|^2 (v x n) + |v|^2 (n x u)) / (2 |n|^2)`, and the ball
/// holds `p` where `|q|^2 |n|^2 < q . (|u|^2 (v x n) + |v|^2 (n x u))`,
/// read in doubles where that reading is beyond its bound
/// (@ref tet_ball_filter_bound), else exact on the lattice every point is
/// read at, the deepest of the four.
template <typename Owner>
auto tet_facet_encroached(const Owner &owner, typename Owner::index_type a,
                          typename Owner::index_type b,
                          typename Owner::index_type c,
                          const tet_position<typename Owner::coord_type> &p)
    -> bool {
  {
    using vec_t = std::array<double, 3>;
    const auto [x, mx] = tet_ball_filter_point(p);
    const auto [pa, ma] = tet_ball_filter_point(tet_site_position(owner, a));
    const auto [pb, mb] = tet_ball_filter_point(tet_site_position(owner, b));
    const auto [pc, mc] = tet_ball_filter_point(tet_site_position(owner, c));
    vec_t u{}, v{}, w{}, mu{}, mv{}, mw{};
    for (std::size_t k = 0; k < 3; ++k) {
      u[k] = pb[k] - pa[k];
      v[k] = pc[k] - pa[k];
      w[k] = x[k] - pa[k];
      mu[k] = mb[k] + ma[k];
      mv[k] = mc[k] + ma[k];
      mw[k] = mx[k] + ma[k];
    }
    // each value beside its magnitude, the same expression over magnitudes
    const auto cross = [](const vec_t &s, const vec_t &t) {
      return vec_t{s[1] * t[2] - s[2] * t[1], s[2] * t[0] - s[0] * t[2],
                   s[0] * t[1] - s[1] * t[0]};
    };
    const auto spread = [](const vec_t &s, const vec_t &t) {
      return vec_t{s[1] * t[2] + s[2] * t[1], s[2] * t[0] + s[0] * t[2],
                   s[0] * t[1] + s[1] * t[0]};
    };
    const auto dot = [](const vec_t &s, const vec_t &t) {
      return s[0] * t[0] + s[1] * t[1] + s[2] * t[2];
    };
    const auto n = cross(u, v), mn = spread(mu, mv);
    const auto vn = cross(v, n), mvn = spread(mv, mn);
    const auto nu = cross(n, u), mnu = spread(mn, mu);
    const double uu = dot(u, u), vv = dot(v, v), muu = dot(mu, mu),
                 mvv = dot(mv, mv);
    double reach = 0, mreach = 0;
    for (std::size_t k = 0; k < 3; ++k) {
      reach += w[k] * (uu * vn[k] + vv * nu[k]);
      mreach += mw[k] * (muu * mvn[k] + mvv * mnu[k]);
    }
    const double held = reach - dot(w, w) * dot(n, n);
    const double bound =
        tet_ball_filter_bound * (mreach + dot(mw, mw) * dot(mn, mn));
    if (held > bound)
      return true;
    if (held < -bound)
      return false;
  }
  return tet_with_sites(
      owner, std::max(tet_deepest_of(owner, a, b, c), p.depth),
      [&](const auto &sites) {
        using lattice = typename std::decay_t<decltype(sites)>::int_type;
        using T1 = typename tf::exact::meta<lattice>::T1;
        using T2 = typename tf::exact::meta<lattice>::T2;
        using T3 = typename tf::exact::meta<lattice>::T3;
        const auto q = sites.point(p);
        const auto pa = sites[std::size_t(a)].pt;
        const auto pb = sites[std::size_t(b)].pt;
        const auto pc = sites[std::size_t(c)].pt;
        std::array<T1, 3> u{}, v{}, w{};
        for (std::size_t k = 0; k < 3; ++k) {
          u[k] = T1(pb[k]) - T1(pa[k]);
          v[k] = T1(pc[k]) - T1(pa[k]);
          w[k] = T1(q[k]) - T1(pa[k]);
        }
        const std::array<T2, 3> n{T2(u[1]) * T2(v[2]) - T2(u[2]) * T2(v[1]),
                                  T2(u[2]) * T2(v[0]) - T2(u[0]) * T2(v[2]),
                                  T2(u[0]) * T2(v[1]) - T2(u[1]) * T2(v[0])};
        const auto square = [](const std::array<T1, 3> &x) {
          return T2(x[0]) * T2(x[0]) + T2(x[1]) * T2(x[1]) +
                 T2(x[2]) * T2(x[2]);
        };
        const T3 nn =
            T3(n[0]) * T3(n[0]) + T3(n[1]) * T3(n[1]) + T3(n[2]) * T3(n[2]);
        const T3 uu(square(u)), vv(square(v)), ww(square(w));
        // v x n and n x u, each a T3 vector
        const std::array<T3, 3> vn{T3(v[1]) * T3(n[2]) - T3(v[2]) * T3(n[1]),
                                   T3(v[2]) * T3(n[0]) - T3(v[0]) * T3(n[2]),
                                   T3(v[0]) * T3(n[1]) - T3(v[1]) * T3(n[0])};
        const std::array<T3, 3> nu{T3(n[1]) * T3(u[2]) - T3(n[2]) * T3(u[1]),
                                   T3(n[2]) * T3(u[0]) - T3(n[0]) * T3(u[2]),
                                   T3(n[0]) * T3(u[1]) - T3(n[1]) * T3(u[0])};
        T3 reach(0);
        for (std::size_t k = 0; k < 3; ++k)
          reach = reach + T3(w[k]) * (uu * vn[k] + vv * nu[k]);
        return ww * nn < reach;
      });
}

} // namespace tf::topology::cdt::dt3
