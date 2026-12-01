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
#include "uniform_draw.hpp"
#include "worker_ladder.hpp"
#include <catch2/catch_test_macros.hpp>
#include <tbb/task_arena.h>
#include <tetmesh_builders.hpp>
#include <trueform/core/points_buffer.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/core/range.hpp>
#include <trueform/geometry/make_box_mesh.hpp>
#include <trueform/reindex/concatenated.hpp>
#include <trueform/tetmesh/tet_mesh_status.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using ts_mesh = tf::polygons_buffer<int, float, 3, 3>;

auto ts_moved(ts_mesh mesh, float dz) -> ts_mesh {
  for (auto point : mesh.points())
    point[2] += dz;
  return mesh;
}

auto ts_joined(std::vector<ts_mesh> &meshes) -> ts_mesh {
  using view_t = decltype(meshes[0].polygons());
  std::vector<view_t> views;
  for (auto &mesh : meshes)
    views.push_back(mesh.polygons());
  return tf::concatenated(
      tf::make_range(views.data(), views.data() + views.size()));
}

/// Two plates whose tops are one plane on one grid: the inner plate's `n`
/// by `n` squares lie on the outer's, a stack of 2 n^2 triangles.
auto ts_stacked_plates(int n) -> ts_mesh {
  std::vector<ts_mesh> meshes;
  meshes.push_back(
      tf::make_box_mesh<int>(float(n + 8), float(n + 8), 1.f, n + 8, n + 8, 1));
  meshes.push_back(ts_moved(
      tf::make_box_mesh<int>(float(n), float(n), 0.5f, n, n, 1), 0.25f));
  return ts_joined(meshes);
}

/// A cone of `n` sides over the unit circle: its apex and its base centre
/// each hold `n` edges and `n` faces.
auto ts_cone(int n) -> ts_mesh {
  ts_mesh mesh;
  auto &points = mesh.points_buffer();
  auto &faces = mesh.faces_buffer();
  points.allocate(std::size_t(n) + 2);
  faces.allocate(2 * std::size_t(n));
  const double pi = 3.14159265358979323846;
  for (int i = 0; i < n; ++i) {
    points[i][0] = float(std::cos(2 * pi * i / n));
    points[i][1] = float(std::sin(2 * pi * i / n));
    points[i][2] = 0.f;
  }
  points[n][0] = 0.f, points[n][1] = 0.f, points[n][2] = 1.f;
  points[n + 1][0] = 0.f, points[n + 1][1] = 0.f, points[n + 1][2] = 0.f;
  for (int i = 0; i < n; ++i) {
    const int j = (i + 1) % n;
    faces[2 * i][0] = i, faces[2 * i][1] = j, faces[2 * i][2] = n;
    faces[2 * i + 1][0] = j, faces[2 * i + 1][1] = i,
                  faces[2 * i + 1][2] = n + 1;
  }
  return mesh;
}

/// `n` boxes of sides in [0.1, 0.3) about centres in [0.2, 0.8)^3, each
/// rotated generically and on a grid of its own, three, five, seven and
/// eleven squares a side in turn.
auto ts_rotated_boxes(int n, std::uint64_t seed) -> ts_mesh {
  std::mt19937_64 rng(seed);
  const int ticks[4] = {3, 5, 7, 11};
  std::vector<ts_mesh> meshes;
  for (int i = 0; i < n; ++i) {
    double size[3], center[3], q[4], norm = 0;
    for (auto &s : size)
      s = 0.1 + 0.2 * tf::test::uniform_real(rng, 0.0, 1.0);
    for (auto &c : center)
      c = 0.2 + 0.6 * tf::test::uniform_real(rng, 0.0, 1.0);
    for (auto &x : q) {
      x = tf::test::normal_real(rng, 0.0, 1.0);
      norm += x * x;
    }
    norm = std::sqrt(norm);
    const double w = q[0] / norm, x = q[1] / norm, y = q[2] / norm,
                 z = q[3] / norm;
    const double r[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                         2 * (x * z + w * y),     2 * (x * y + w * z),
                         1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y),     2 * (y * z + w * x),
                         1 - 2 * (x * x + y * y)};
    const int t = ticks[i % 4];
    auto box = tf::make_box_mesh<int>(1.f, 1.f, 1.f, t, t, t);
    for (auto point : box.points()) {
      const double local[3] = {point[0] * size[0], point[1] * size[1],
                               point[2] * size[2]};
      for (std::size_t k = 0; k < 3; ++k)
        point[k] = float(r[3 * k] * local[0] + r[3 * k + 1] * local[1] +
                         r[3 * k + 2] * local[2] + center[k]);
    }
    meshes.push_back(std::move(box));
  }
  return ts_joined(meshes);
}

auto ts_digest(const tf::tetrahedra_buffer<int, double> &tets)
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

/// The scene meshed at one worker and at the machine's: meshed, nothing
/// refused, the same cells at both counts. The clause it breaks, empty
/// where it holds; the machine's time is printed beside `name`.
template <typename Build>
auto ts_meshes_alike(const char *name, const Build &build) -> std::string {
  std::vector<std::uint64_t> digests;
  for (const std::size_t width :
       tf::test::worker_ladder({1, tf::test::machine_workers()})) {
    tbb::task_arena arena(static_cast<int>(width));
    const auto start = std::chrono::steady_clock::now();
    const auto [tets, report, map] = arena.execute(build);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start)
                          .count();
    std::printf("stress %s workers=%zu cells=%zu drains=%zu ms=%.1f\n", name,
                width, std::size_t(tets.size()), report.drains, ms);
    const std::string at = " at " + std::to_string(width) + " workers";
    if (report.status != tf::tet_mesh_status::meshed || !tets.size())
      return "not meshed" + at;
    if (report.refused_segments || report.refused_faces ||
        report.pairs_unresolved || report.failed_triangles)
      return "refused or unresolved" + at;
    digests.push_back(ts_digest(tets));
  }
  for (auto digest : digests)
    if (digest != digests[0])
      return "cells differ across worker counts";
  return {};
}

} // namespace

TEST_CASE("make_tet_mesh stress: two plates stacking their tops, 125,000 "
          "coplanar triangles",
          "[tetmesh][stress]") {
  // the shared facets' table holds a row per stacked triangle
  const auto surface = ts_stacked_plates(250);
  CHECK(ts_meshes_alike("stacks", [&surface] {
          return tf::test::build_tet_mesh_double(surface);
        }) == "");
}

TEST_CASE("make_tet_mesh stress: a cone whose apex holds 10,000 edges",
          "[tetmesh][stress]") {
  const auto surface = ts_cone(10000);
  CHECK(ts_meshes_alike("hub", [&surface] {
          return tf::test::build_tet_mesh_double(surface);
        }) == "");
}

TEST_CASE("make_tet_mesh stress: a plate whose top is one facet of 20,000 "
          "triangles with sites on and under it",
          "[tetmesh][stress]") {
  const auto surface = tf::make_box_mesh<int>(100.f, 100.f, 1.f, 100, 100, 1);
  const float at[6][3] = {{0.37f, 0.41f, 0.5f}, {-3.3f, 2.7f, 0.5f},
                          {5.1f, -4.9f, 0.5f},  {0.1f, 0.2f, 0.f},
                          {-2.f, 3.3f, 0.1f},   {4.4f, 1.1f, -0.2f}};
  tf::points_buffer<float, 3> sites;
  sites.allocate(6);
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t k = 0; k < 3; ++k)
      sites[i][k] = at[i][k];
  CHECK(ts_meshes_alike("facet", [&surface, &sites] {
          return tf::test::build_tet_mesh_with_sites(surface, sites);
        }) == "");
}

TEST_CASE("make_tet_mesh stress: forty-eight rotated boxes on grids of their "
          "own drain twice",
          "[tetmesh][stress]") {
  const auto surface = ts_rotated_boxes(48, 20261108u + 48u);
  CHECK(ts_meshes_alike("drains", [&surface] {
          return tf::test::build_tet_mesh_double(surface);
        }) == "");
}
