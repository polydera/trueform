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
#include "worker_ladder.hpp"
#include <catch2/catch_test_macros.hpp>
#include <tetmesh_builders.hpp>
#include <trueform/core/points_buffer.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/geometry/make_box_mesh.hpp>
#include <trueform/tetmesh/tet_mesh_status.hpp>

#include <tbb/task_arena.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

namespace {

using ts_mesh = tf::polygons_buffer<int, float, 3, 3>;

/// Six times the signed volume of the tetrahedron `a, b, c, d`, in double.
template <typename P>
auto ts_volume6(const P &a, const P &b, const P &c, const P &d) -> double {
  const double u[3] = {double(b[0]) - a[0], double(b[1]) - a[1],
                       double(b[2]) - a[2]};
  const double v[3] = {double(c[0]) - a[0], double(c[1]) - a[1],
                       double(c[2]) - a[2]};
  const double w[3] = {double(d[0]) - a[0], double(d[1]) - a[1],
                       double(d[2]) - a[2]};
  return u[0] * (v[1] * w[2] - v[2] * w[1]) -
         u[1] * (v[0] * w[2] - v[2] * w[0]) +
         u[2] * (v[0] * w[1] - v[1] * w[0]);
}

/// Whether point `p` of `points` stands at `(x, y, z)`.
template <typename Points>
auto ts_at(const Points &points, std::size_t p, double x, double y, double z)
    -> bool {
  const auto &q = points[p];
  return std::abs(q[0] - x) < 1e-6 && std::abs(q[1] - y) < 1e-6 &&
         std::abs(q[2] - z) < 1e-6;
}

/// The sites `(x, y, z)` in order.
auto ts_sites(std::initializer_list<std::array<float, 3>> at)
    -> tf::points_buffer<float, 3> {
  tf::points_buffer<float, 3> sites;
  for (const auto &p : at)
    sites.push_back({p[0], p[1], p[2]});
  return sites;
}

/// The tets' volume, in double.
template <typename Tets> auto ts_volume(const Tets &tets) -> double {
  double volume = 0;
  for (const auto &tet : tets.tetrahedra())
    volume += ts_volume6(tet[0], tet[1], tet[2], tet[3]) / 6;
  return volume;
}

} // namespace

TEST_CASE("make_tet_mesh: interior sites are points at their index",
          "[tetmesh][sites]") {
  const ts_mesh cube = tf::make_box_mesh<int>(1.0f, 1.0f, 1.0f);
  tf::points_buffer<float, 3> sites;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        sites.push_back({0.25f * float(i - 1), 0.25f * float(j - 1),
                         0.25f * float(k - 1)});
  const std::size_t n_surface = cube.points().size();
  const auto plain = tf::test::build_tet_mesh_double(cube);
  REQUIRE(std::get<1>(plain).status == tf::tet_mesh_status::meshed);
  const std::size_t workers = tf::test::machine_workers();
  std::vector<std::array<int, 4>> first_cells;
  std::vector<std::array<double, 3>> first_points;
  for (const std::size_t width : tf::test::worker_ladder({1, 16, workers})) {
    tbb::task_arena arena(static_cast<int>(width));
    const auto result = arena.execute(
        [&] { return tf::test::build_tet_mesh_with_sites(cube, sites); });
    const auto &tets = std::get<0>(result);
    const auto &report = std::get<1>(result);
    const auto &map = std::get<2>(result);
    REQUIRE(report.status == tf::tet_mesh_status::meshed);
    CHECK(report.sites_welded == 0);
    CHECK(report.sites_outside == 0);
    const auto points = tets.points();
    REQUIRE(points.size() == n_surface + sites.size());
    for (std::size_t p = 0; p < n_surface; ++p)
      CHECK(std::abs(std::abs(points[p][0]) - 0.5) < 1e-6);
    REQUIRE(map.sites.size() == sites.size());
    for (std::size_t i = 0; i < sites.size(); ++i) {
      REQUIRE(map.sites[i] >= 0);
      CHECK(ts_at(points, std::size_t(map.sites[i]), sites[i][0], sites[i][1],
                  sites[i][2]));
    }
    CHECK(tets.tetras().size() > std::get<0>(plain).tetras().size());
    CHECK(std::abs(ts_volume(tets) - 1.0) < 1e-9);
    std::vector<std::array<int, 4>> cells;
    for (const auto &tet : tets.tetras())
      cells.push_back({tet[0], tet[1], tet[2], tet[3]});
    std::vector<std::array<double, 3>> at;
    for (const auto &p : points)
      at.push_back({p[0], p[1], p[2]});
    if (first_cells.empty()) {
      first_cells = cells;
      first_points = at;
      continue;
    }
    CHECK(cells == first_cells);
    CHECK(at == first_points);
  }
}

TEST_CASE("make_tet_mesh: a site on an edge of the surface splits the edge",
          "[tetmesh][sites]") {
  const ts_mesh cube = tf::make_box_mesh<int>(1.0f, 1.0f, 1.0f);
  const auto sites = ts_sites({{0.0f, -0.5f, -0.5f}});
  const auto [tets, report, map] =
      tf::test::build_tet_mesh_with_sites(cube, sites);
  REQUIRE(report.status == tf::tet_mesh_status::meshed);
  CHECK(report.sites_welded == 0);
  CHECK(report.sites_outside == 0);
  const auto points = tets.points();
  REQUIRE(map.sites.size() == 1);
  REQUIRE(map.sites[0] >= 0);
  const auto site = std::size_t(map.sites[0]);
  REQUIRE(ts_at(points, site, 0.0, -0.5, -0.5));
  CHECK(std::abs(ts_volume(tets) - 1.0) < 1e-9);
  // the edge's two facets each meet the site, and no boundary triangle
  // keeps the whole edge as a side
  bool on_y = false, on_z = false, whole = false;
  for (const auto &facet : map.facet_triangles)
    for (const auto &triangle : facet) {
      bool holds = false, a = false, b = false;
      for (std::size_t k = 0; k < 3; ++k) {
        const auto p = std::size_t(triangle[k]);
        holds |= p == site;
        a |= ts_at(points, p, -0.5, -0.5, -0.5);
        b |= ts_at(points, p, 0.5, -0.5, -0.5);
      }
      whole |= a && b;
      if (!holds)
        continue;
      bool all_y = true, all_z = true;
      for (std::size_t k = 0; k < 3; ++k) {
        const auto &q = points[std::size_t(triangle[k])];
        all_y &= std::abs(q[1] + 0.5) < 1e-6;
        all_z &= std::abs(q[2] + 0.5) < 1e-6;
      }
      on_y |= all_y;
      on_z |= all_z;
    }
  CHECK(on_y);
  CHECK(on_z);
  CHECK_FALSE(whole);
}

TEST_CASE("make_tet_mesh: a site inside a face of the surface is in its cover",
          "[tetmesh][sites]") {
  const ts_mesh cube = tf::make_box_mesh<int>(1.0f, 1.0f, 1.0f);
  const auto sites = ts_sites({{0.125f, 0.25f, 0.5f}});
  const auto [tets, report, map] =
      tf::test::build_tet_mesh_with_sites(cube, sites);
  REQUIRE(report.status == tf::tet_mesh_status::meshed);
  CHECK(report.sites_welded == 0);
  CHECK(report.sites_outside == 0);
  const auto points = tets.points();
  REQUIRE(map.sites.size() == 1);
  REQUIRE(map.sites[0] >= 0);
  const auto site = std::size_t(map.sites[0]);
  REQUIRE(ts_at(points, site, 0.125, 0.25, 0.5));
  CHECK(std::abs(ts_volume(tets) - 1.0) < 1e-9);
  bool covered = false;
  for (const auto &facet : map.facet_triangles)
    for (const auto &triangle : facet) {
      bool top = true, holds = false;
      for (std::size_t k = 0; k < 3; ++k) {
        const auto p = std::size_t(triangle[k]);
        top &= std::abs(points[p][2] - 0.5) < 1e-6;
        holds |= p == site;
      }
      covered |= top && holds;
    }
  CHECK(covered);
}

TEST_CASE("make_tet_mesh: a welded site and a site outside are counted, not "
          "points",
          "[tetmesh][sites]") {
  const ts_mesh cube = tf::make_box_mesh<int>(1.0f, 1.0f, 1.0f);
  const auto sites = ts_sites({{0.5f, 0.5f, 0.5f},
                               {0.0f, 0.0f, 0.0f},
                               {0.0f, 0.0f, 0.0f},
                               {0.75f, 0.0f, 0.0f}});
  const auto [tets, report, map] =
      tf::test::build_tet_mesh_with_sites(cube, sites);
  REQUIRE(report.status == tf::tet_mesh_status::meshed);
  CHECK(report.sites_welded == 2);
  CHECK(report.sites_outside == 1);
  const auto points = tets.points();
  REQUIRE(points.size() == cube.points().size() + 1);
  REQUIRE(map.sites.size() == 4);
  CHECK(map.sites[0] == -1);
  REQUIRE(map.sites[1] >= 0);
  CHECK(ts_at(points, std::size_t(map.sites[1]), 0.0, 0.0, 0.0));
  CHECK(map.sites[2] == -1);
  CHECK(map.sites[3] == -1);
  CHECK(std::abs(ts_volume(tets) - 1.0) < 1e-9);
}
