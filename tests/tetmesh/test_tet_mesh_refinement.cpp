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
#include <tbb/task_arena.h>
#include <tetmesh_builders.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/tetrahedra_buffer.hpp>
#include <trueform/geometry/make_box_mesh.hpp>
#include <trueform/geometry/make_sphere_mesh.hpp>
#include <trueform/tetmesh/tet_mesh_config.hpp>
#include <trueform/tetmesh/tet_mesh_status.hpp>
#include <trueform/tetmesh/tet_mesh_surface.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using refine_point = std::array<double, 3>;
using refine_face = std::array<refine_point, 3>;

struct refine_run {
  tf::tetrahedra_buffer<int, double> tets;
  tf::tet_mesh_report report;
  double ms;
};

auto refine_mesh(const tf::polygons_buffer<int, float, 3, 3> &surface,
                 double quality, std::size_t workers, double size_factor = 0,
                 tf::tet_mesh_surface mode = tf::tet_mesh_surface::preserved,
                 double gradation = tf::tet_mesh_config{}.gradation)
    -> refine_run {
  tf::tet_mesh_config config;
  config.quality = quality;
  config.size_factor = size_factor;
  config.gradation = gradation;
  config.surface = mode;
  tbb::task_arena arena(static_cast<int>(workers));
  return arena.execute([&] {
    const auto start = std::chrono::steady_clock::now();
    auto [tets, report, map] = tf::test::build_tet_mesh_double(surface, config);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    return refine_run{std::move(tets), report, ms};
  });
}

auto refine_digest(const tf::tetrahedra_buffer<int, double> &tets)
    -> std::uint64_t {
  std::uint64_t h = 1469598103934665603ull;
  const auto mix = [&h](const void *p, std::size_t n) {
    const auto *bytes = static_cast<const unsigned char *>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= bytes[i];
      h *= 1099511628211ull;
    }
  };
  for (const auto corner : tets.tetras_buffer().data_buffer())
    mix(&corner, sizeof(corner));
  for (const auto x : tets.points_buffer().data_buffer())
    mix(&x, sizeof(x));
  return h;
}

/// Circumradius over shortest edge of every cell, and the cell volumes.
auto refine_ratios(const tf::tetrahedra_buffer<int, double> &tets,
                   double &volume) -> std::vector<double> {
  std::vector<double> ratios;
  volume = 0;
  for (const auto &tet : tets.tetrahedra()) {
    double p[4][3];
    for (int i = 0; i < 4; ++i)
      for (int k = 0; k < 3; ++k)
        p[i][k] = tet[i][k];
    double e[3][3];
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k)
        e[i][k] = p[i + 1][k] - p[0][k];
    const auto dot = [](const double *x, const double *y) {
      return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    };
    const auto cross = [](const double *x, const double *y, double *out) {
      out[0] = x[1] * y[2] - x[2] * y[1];
      out[1] = x[2] * y[0] - x[0] * y[2];
      out[2] = x[0] * y[1] - x[1] * y[0];
    };
    double vw[3], wu[3], uv[3];
    cross(e[1], e[2], vw);
    cross(e[2], e[0], wu);
    cross(e[0], e[1], uv);
    const double det = 2 * dot(e[0], vw);
    volume += det / 12;
    double offset[3];
    for (int k = 0; k < 3; ++k)
      offset[k] = (dot(e[0], e[0]) * vw[k] + dot(e[1], e[1]) * wu[k] +
                   dot(e[2], e[2]) * uv[k]) /
                  det;
    double shortest = 1e300;
    for (int i = 0; i < 4; ++i)
      for (int j = i + 1; j < 4; ++j) {
        const double d[3] = {p[j][0] - p[i][0], p[j][1] - p[i][1],
                             p[j][2] - p[i][2]};
        shortest = std::min(shortest, dot(d, d));
      }
    ratios.push_back(std::sqrt(dot(offset, offset) / shortest));
  }
  return ratios;
}

/// The triangles one cell alone holds, each by its sorted corner positions,
/// sorted.
auto refine_boundary(const tf::tetrahedra_buffer<int, double> &tets)
    -> std::vector<refine_face> {
  std::vector<std::array<int, 3>> faces;
  for (const auto &tet : tets.tetras_buffer())
    for (int skip = 0; skip < 4; ++skip) {
      std::array<int, 3> face{};
      int at = 0;
      for (int k = 0; k < 4; ++k)
        if (k != skip)
          face[std::size_t(at++)] = tet[std::size_t(k)];
      std::sort(face.begin(), face.end());
      faces.push_back(face);
    }
  std::sort(faces.begin(), faces.end());
  std::vector<refine_face> boundary;
  const auto &points = tets.points_buffer();
  for (std::size_t i = 0; i < faces.size();) {
    std::size_t j = i;
    while (j < faces.size() && faces[j] == faces[i])
      ++j;
    if (j - i == 1) {
      refine_face face{};
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t a = 0; a < 3; ++a)
          face[k][a] = points[std::size_t(faces[i][k])][a];
      std::sort(face.begin(), face.end());
      boundary.push_back(face);
    }
    i = j;
  }
  std::sort(boundary.begin(), boundary.end());
  return boundary;
}

/// Whether `refined` is `plain` split only at points on it: every triangle
/// of it lies on one triangle of `plain`, and the two cover one area.
auto refine_boundary_splits(const std::vector<refine_face> &plain,
                            const std::vector<refine_face> &refined) -> bool {
  const auto minus = [](const refine_point &x, const refine_point &y) {
    return refine_point{x[0] - y[0], x[1] - y[1], x[2] - y[2]};
  };
  const auto cross = [](const refine_point &x, const refine_point &y) {
    return refine_point{x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                        x[0] * y[1] - x[1] * y[0]};
  };
  const auto dot = [](const refine_point &x, const refine_point &y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const auto area = [&](const refine_face &f) {
    const auto n = cross(minus(f[1], f[0]), minus(f[2], f[0]));
    return std::sqrt(dot(n, n)) / 2;
  };
  // whether `x` lies on the triangle `f`, within `slack` of its plane and
  // its sides
  const auto on = [&](const refine_face &f, const refine_point &x) {
    const auto n = cross(minus(f[1], f[0]), minus(f[2], f[0]));
    const double length = std::sqrt(dot(n, n));
    const double slack = 1e-6 * std::sqrt(length);
    if (std::abs(dot(minus(x, f[0]), n)) > slack * length)
      return false;
    for (std::size_t e = 0; e < 3; ++e)
      if (dot(cross(minus(f[(e + 1) % 3], f[e]), minus(x, f[e])), n) <
          -slack * length * std::sqrt(length))
        return false;
    return true;
  };
  double total = 0, covered = 0;
  for (const auto &f : plain)
    total += area(f);
  for (const auto &g : refined) {
    covered += area(g);
    if (std::none_of(plain.begin(), plain.end(), [&](const refine_face &f) {
          return on(f, g[0]) && on(f, g[1]) && on(f, g[2]);
        }))
      return false;
  }
  return std::abs(total - covered) <= 1e-9 * total;
}

auto refine_holds(const tf::polygons_buffer<int, float, 3, 3> &surface,
                  const char *name, double quality, double size_factor = 0,
                  double gradation = tf::tet_mesh_config{}.gradation) -> void {
  const auto plain = refine_mesh(surface, 0, 1);
  REQUIRE(plain.report.status == tf::tet_mesh_status::meshed);
  CHECK(plain.report.refinement.rounds == 0);
  CHECK(plain.report.refinement.proposals == 0);
  double plain_volume = 0;
  refine_ratios(plain.tets, plain_volume);
  const auto plain_boundary = refine_boundary(plain.tets);
  for (const auto mode :
       {tf::tet_mesh_surface::preserved, tf::tet_mesh_surface::refinable}) {
    const bool preserved = mode == tf::tet_mesh_surface::preserved;
    std::uint64_t digest = 0;
    for (const std::size_t workers : tf::test::worker_ladder({1, 16})) {
      const auto refined =
          refine_mesh(surface, quality, workers, size_factor, mode, gradation);
      REQUIRE(refined.report.status == tf::tet_mesh_status::meshed);
      const auto &census = refined.report.refinement;
      // the sizing inserts points the unsized refinement does not
      if (size_factor > 0) {
        const auto unsized = refine_mesh(surface, quality, workers, 0, mode);
        REQUIRE(unsized.report.status == tf::tet_mesh_status::meshed);
        CHECK(census.admitted > unsized.report.refinement.admitted);
        CHECK(refined.tets.points_buffer().size() >
              unsized.tets.points_buffer().size());
      }
      double volume = 0;
      const auto ratios = refine_ratios(refined.tets, volume);
      const auto over = [&ratios](double bound) {
        return std::size_t(
            std::count_if(ratios.begin(), ratios.end(),
                          [bound](double r) { return r > bound; }));
      };
      // every kept cell meets the bound or is counted as refused, read in the
      // output's coordinates at a margin either side of the bound
      CHECK(over(quality * (1 + 1e-6)) <= census.refused);
      CHECK(census.refused <= over(quality * (1 - 1e-6)));
      CHECK(census.admitted > 0);
      CHECK(std::size_t(refined.tets.points_buffer().size()) ==
            std::size_t(plain.tets.points_buffer().size()) + census.admitted);
      // a preserved surface is the recovered one; a refinable one is split
      // only at points on it
      const auto boundary = refine_boundary(refined.tets);
      if (preserved)
        CHECK(boundary == plain_boundary);
      else
        CHECK(refine_boundary_splits(plain_boundary, boundary));
      CHECK(std::abs(volume - plain_volume) <= 1e-9 * std::abs(plain_volume));
      const std::uint64_t at = refine_digest(refined.tets);
      if (workers == 1)
        digest = at;
      CHECK(at == digest);
      std::printf("refinement %s %s q=%g workers=%zu: digest=%016llx cells=%zu "
                  "sites added=%zu rounds=%zu proposals=%zu "
                  "waves=%zu floods=%zu skipped=%zu "
                  "serial=%zu elected=%zu died=%zu refused=%zu ms=%.1f "
                  "(unrefined %.1f)\n",
                  name, preserved ? "preserved" : "refinable", quality, workers,
                  static_cast<unsigned long long>(at),
                  std::size_t(refined.tets.size()), census.admitted,
                  census.rounds, census.proposals, census.waves, census.floods,
                  census.skipped, census.serial,
                  census.admitted - census.serial, census.died, census.refused,
                  refined.ms, plain.ms);
    }
  }
}

} // namespace

TEST_CASE("make_tet_mesh: quality refinement bounds the radius-edge ratio of "
          "a sphere",
          "[tetmesh][refine]") {
  refine_holds(tf::make_sphere_mesh<int>(1.f, 32, 32), "sphere", 2.0);
}

TEST_CASE("make_tet_mesh: quality refinement bounds the radius-edge ratio of "
          "a cube",
          "[tetmesh][refine]") {
  refine_holds(tf::make_box_mesh<int>(1.f, 1.f, 1.f, 8, 8, 8), "cube", 2.0);
}

TEST_CASE("make_tet_mesh: a sizing refines the interior before the quality "
          "refinement of a sphere",
          "[tetmesh][refine]") {
  // the size path measured at gradation zero, the pure blend
  refine_holds(tf::make_sphere_mesh<int>(1.f, 32, 32), "sized sphere", 2.0, 2.0,
               0.0);
}
