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
#include "../../../../core/algorithm/parallel_fill.hpp"
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/blocked_buffer.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/point.hpp"
#include "../../../../core/points_buffer.hpp"
#include "../../../../core/polygons.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../../../../spatial/aabb_tree.hpp"
#include "../../../../spatial/policy/tree.hpp"
#include "../../../../spatial/tree_config.hpp"
#include "../tet_site_position.hpp"
#include "./read_tet_surface_size.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <tbb/parallel_sort.h>

namespace tf::topology::cdt::dt3 {

/// One surface edge's length as its end `site` reads it.
template <typename Index> struct tet_site_edge_length {
  Index site;
  double length;
};

/// The tables the sites' sizes are measured on: the edge records, and for the
/// sites no triangle names the surface read where they stand.
template <typename Index> struct tet_site_size_workspace {
  tf::buffer<tet_site_edge_length<Index>> records;
  tf::buffer<Index> unsized;
  tf::buffer<double> readings;
  tf::points_buffer<double, 3> points;
  tf::blocked_buffer<Index, 3> faces;
  tf::aabb_tree<Index, double, 3> tree;
};

/// The size of every site of `owner`, in `sizes` on the lattice the sites
/// stand on: a site the surface `triangles` names reads the mean length of
/// its surface edges OVER `factor` — the factor scales the mesh, so a factor
/// above one asks for finer cells than the surface's own edges and one below
/// for coarser — and every other site the surface's size at its position
/// (@ref read_tet_surface_size). Every edge of a triangle is read from both
/// ends, the records sorted by site and each run averaged by its first
/// record, so a site's size is a function of the surface. O(triangles log
/// triangles), and a tree over the triangles only where a site is unnamed.
template <typename Owner, typename Triangles>
auto measure_tet_site_sizes(
    const Owner &owner, const Triangles &triangles, double factor,
    tet_site_size_workspace<typename Owner::index_type> &work,
    tf::buffer<double> &sizes) -> void {
  using Index = typename Owner::index_type;
  auto &records = work.records;
  const std::size_t n = triangles.size();
  records.allocate(6 * n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&owner, &triangles, &records](std::size_t t) {
        const auto &triangle = triangles[t];
        for (std::size_t e = 0; e < 3; ++e) {
          const Index a = Index(triangle[e]), b = Index(triangle[(e + 1) % 3]);
          const auto pa = tet_site_position(owner, a).floor;
          const auto pb = tet_site_position(owner, b).floor;
          double length = 0;
          for (std::size_t k = 0; k < 3; ++k) {
            const double d = double(pb[k]) - double(pa[k]);
            length += d * d;
          }
          length = std::sqrt(length);
          records[6 * t + 2 * e] = {a, length};
          records[6 * t + 2 * e + 1] = {b, length};
        }
      },
      tf::checked);
  tbb::parallel_sort(records.begin(), records.end(),
                     [](const tet_site_edge_length<Index> &x,
                        const tet_site_edge_length<Index> &y) {
                       return x.site < y.site ||
                              (x.site == y.site && x.length < y.length);
                     });
  sizes.allocate(tet_site_count(owner));
  tf::parallel_fill(sizes, 0.0);
  tf::parallel_for_each(
      tf::make_sequence_range(records.size()),
      [&records, &sizes, factor](std::size_t i) {
        if (i && records[i - 1].site == records[i].site)
          return;
        double sum = 0;
        std::size_t j = i;
        for (; j < records.size() && records[j].site == records[i].site; ++j)
          sum += records[j].length;
        sizes[std::size_t(records[i].site)] = sum / (double(j - i) * factor);
      },
      tf::checked);
  const std::size_t sites = sizes.size();
  work.unsized.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(sites), work.unsized,
      [&sizes](std::size_t q, auto &out) {
        if (!(sizes[q] > 0))
          out.push_back(Index(q));
      },
      tf::checked);
  if (!work.unsized.size() || !n)
    return;
  auto &points = work.points;
  points.allocate(sites);
  tf::parallel_for_each(
      tf::make_sequence_range(sites),
      [&owner, &points](std::size_t q) {
        const auto floor = tet_site_position(owner, Index(q)).floor;
        for (std::size_t k = 0; k < 3; ++k)
          points.data_buffer()[3 * q + k] = double(floor[k]);
      },
      tf::checked);
  auto &faces = work.faces;
  faces.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&triangles, &faces](std::size_t t) {
        for (std::size_t k = 0; k < 3; ++k)
          faces.data_buffer()[3 * t + k] = Index(triangles[t][k]);
      },
      tf::checked);
  const auto surface = tf::make_polygons(faces, points.points());
  work.tree.build(surface, tf::config_tree(4, 4));
  auto &readings = work.readings;
  readings.allocate(work.unsized.size());
  tf::parallel_for_each(
      tf::make_sequence_range(work.unsized.size()),
      [&](std::size_t i) {
        const auto *at =
            points.data_buffer().begin() + 3 * std::size_t(work.unsized[i]);
        readings[i] = read_tet_surface_size(
            surface | tf::tag(work.tree), sizes,
            tf::make_point(std::array<double, 3>{at[0], at[1], at[2]}));
      },
      tf::checked);
  tf::parallel_for_each(
      tf::make_sequence_range(work.unsized.size()),
      [&](std::size_t i) { sizes[std::size_t(work.unsized[i])] = readings[i]; },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
