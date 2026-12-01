/**
 * @file test_csg_carve_stack.cpp
 * @brief The carve re-seats a plane, not a face: a coincident stack whose
 *        one member is fanned off its plane fans its partners with it.
 *
 * Two adjacent solids from one subdivision share a wall face for face, and
 * every wall face is an exact twin of the other solid's, wound against it.
 * The second solid carries a needle ribbon from the wall: two of its own
 * edges, a few ulps apart, pierce its own wall face and the twin of that
 * face, the first solid's, at two points the lattice fuses onto one position
 * off the wall's plane. A run without `within` states the piercing of the
 * twin only, so the carve's records name that face alone; fanned off the
 * plane without its partner it parts the stack, the wall carries one form
 * and the flood names the first solid's inside inside the second. With the
 * partner fanned through the same survivor the stack stands: the solids
 * meet in nothing, and each minus the other is itself.
 *
 * Copyright (c) 2026 Ziga Sajovic, XLAB
 */

#include <catch2/catch_test_macros.hpp>
#include <trueform/arrangement/arrangement_config.hpp>
#include <trueform/core/polygons_buffer.hpp>
#include <trueform/csg/expression/difference.hpp>
#include <trueform/csg/expression/intersection.hpp>
#include <trueform/csg/graph/census_conviction.hpp>
#include <trueform/topology/is_closed.hpp>
#include <trueform/topology/triangulation_type.hpp>

#include "csg_builders.hpp"
#include "csg_readers.hpp"
#include "tagged_operand.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

template <std::size_t P, std::size_t F>
auto carve_stack_mesh(const std::array<std::array<double, 3>, P> &points,
                      const std::array<std::array<std::int64_t, 3>, F> &faces)
    -> tf::polygons_buffer<std::int64_t, double, 3, 3> {
  tf::polygons_buffer<std::int64_t, double, 3, 3> mesh;
  for (const auto &p : points)
    mesh.points_buffer().emplace_back(p[0], p[1], p[2]);
  for (const auto &f : faces)
    mesh.faces_buffer().emplace_back(f[0], f[1], f[2]);
  return mesh;
}

/// The enclosed volume about the first corner: the solids stand a million
/// units from the origin, where the origin's own sum cancels to nothing.
template <typename Polygons> auto carve_stack_volume(const Polygons &polygons) {
  double volume = 0;
  if (polygons.size() == 0)
    return volume;
  const auto origin = polygons.points()[0];
  for (const auto &face : polygons) {
    const auto a = face[0] - origin;
    const auto b = face[1] - origin;
    const auto c = face[2] - origin;
    volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) -
               a[1] * (b[0] * c[2] - b[2] * c[0]) +
               a[2] * (b[0] * c[1] - b[1] * c[0])) /
              6;
  }
  return volume;
}

} // namespace

TEST_CASE("carve stack: a twin fanned off its plane fans its partner",
          "[csg][carve]") {
  // the first solid: its wall faces, coned to a point behind the wall
  const std::array<std::array<double, 3>, 15> wall_points = {{
      {1258457.0726018194, 564308.30132263119, 513.34000577049869},
      {1258457.4037504247, 564307.09753268794, 512.924414336307},
      {1258457.0726018192, 564308.30132263119, 513.34000577049835},
      {1258457.0726018192, 564308.30132263119, 513.34000577049835},
      {1258457.4037504247, 564307.09753268794, 512.92441433631529},
      {1258458.6002177249, 564306.70492551697, 513.11970889210852},
      {1258458.673380102, 564307.18742366449, 513.34886494619559},
      {1258458.8093052974, 564307.11871280416, 513.36071255954039},
      {1258458.7504283823, 564306.66112531442, 513.14658143232487},
      {1258457.403750425, 564307.09753268794, 512.924414336322},
      {1258458.6541351078, 564307.19715210458, 513.34718749964009},
      {1258458.4090280649, 564306.76067486242, 513.08550524825034},
      {1258459.52479043, 564306.39162415289, 513.2409957633098},
      {1258460.4390193291, 564306.07344514213, 513.35246340318236},
      {1258458.2087284147, 564307.12557711313, 513.2883176091234},
  }};
  const std::array<std::array<std::int64_t, 3>, 26> wall_faces = {{
      {0, 1, 2},    {1, 3, 2},  {0, 4, 1},   {5, 6, 7},   {7, 8, 5},
      {9, 10, 11},  {4, 0, 9},  {11, 6, 5},  {6, 11, 10}, {10, 9, 0},
      {12, 7, 13},  {7, 12, 8}, {10, 0, 14}, {3, 1, 14},  {0, 2, 14},
      {2, 3, 14},   {1, 4, 14}, {11, 5, 14}, {7, 6, 14},  {13, 7, 14},
      {5, 8, 14},   {4, 9, 14}, {6, 10, 14}, {9, 11, 14}, {8, 12, 14},
      {12, 13, 14},
  }};
  // the second solid, whole: the wall, the ribbon and the needles
  const std::array<std::array<double, 3>, 22> needle_points = {{
      {1258457.0726018192, 564308.30132263119, 513.34000577049835},
      {1258457.4037504247, 564307.09753268794, 512.924414336307},
      {1258457.0726018194, 564308.30132263119, 513.34000577049869},
      {1258457.0726018192, 564308.30132263119, 513.34000577049835},
      {1258457.4037504247, 564307.09753268794, 512.92441433631529},
      {1258458.8093052974, 564307.11871280416, 513.36071255954039},
      {1258458.673380102, 564307.18742366449, 513.34886494619559},
      {1258458.6002177249, 564306.70492551697, 513.11970889210852},
      {1258458.7504283823, 564306.66112531442, 513.14658143232487},
      {1258458.4090280649, 564306.76067486242, 513.08550524825034},
      {1258458.6541351078, 564307.19715210458, 513.34718749964009},
      {1258457.403750425, 564307.09753268794, 512.924414336322},
      {1258460.4390193291, 564306.07344514213, 513.35246340318236},
      {1258459.52479043, 564306.39162415289, 513.2409957633098},
      {1258458.4919821406, 564306.3217572124, 512.68168063140035},
      {1258458.4919821406, 564306.3217572124, 512.68168063141138},
      {1258459.5683288197, 564306.18661300128, 513.05464379996954},
      {1258458.5279396337, 564306.3218374186, 512.69877878092313},
      {1258458.4919821406, 564306.3217572124, 512.68168063143059},
      {1258458.4101675798, 564306.37717274798, 512.69890268341169},
      {1258458.41016758, 564306.37717274786, 512.69890268337656},
      {1258458.41016758, 564306.37717274786, 512.69890268342306},
  }};
  const std::array<std::array<std::int64_t, 3>, 40> needle_faces = {{
      {0, 1, 2},    {0, 3, 1},    {1, 4, 2},    {5, 6, 7},    {7, 8, 5},
      {9, 10, 11},  {11, 2, 4},   {7, 6, 9},    {10, 9, 6},   {2, 11, 10},
      {12, 5, 13},  {8, 13, 5},   {14, 0, 15},  {0, 14, 3},   {16, 5, 12},
      {17, 5, 16},  {5, 17, 6},   {6, 17, 10},  {15, 10, 18}, {17, 18, 10},
      {10, 15, 2},  {15, 0, 2},   {1, 3, 19},   {3, 14, 19},  {20, 19, 14},
      {20, 14, 21}, {15, 21, 14}, {18, 21, 15}, {1, 11, 4},   {11, 1, 19},
      {19, 21, 11}, {19, 20, 21}, {18, 17, 21}, {17, 9, 21},  {17, 7, 9},
      {7, 17, 8},   {13, 8, 16},  {8, 17, 16},  {16, 12, 13}, {9, 11, 21},
  }};

  auto op0 =
      tf::test::make_tagged_operand(carve_stack_mesh(wall_points, wall_faces));
  auto op1 = tf::test::make_tagged_operand(
      carve_stack_mesh(needle_points, needle_faces));
  const double wall_volume = carve_stack_volume(op0.mesh.polygons());
  const auto graph = tf::test::build_pair_csg_graph(
      op0.form(), op1.form(), tf::test::no_sheets(),
      tf::triangulation_type::cdt);
  REQUIRE(tf::csg::graph::make_census_conviction(graph).green());
  REQUIRE(graph.census().rounds == 0);
  const auto meet = tf::test::csg_mesh_of(graph, tf::csg::intersection(0, 1));
  const auto rest = tf::test::csg_mesh_of(graph, tf::csg::difference(0, 1));
  REQUIRE(tf::is_closed(meet.polygons()));
  REQUIRE(tf::is_closed(rest.polygons()));
  REQUIRE(std::abs(carve_stack_volume(meet.polygons())) < 1e-12);
  REQUIRE(std::abs(carve_stack_volume(rest.polygons()) - wall_volume) <
          1e-9 * wall_volume);
}
