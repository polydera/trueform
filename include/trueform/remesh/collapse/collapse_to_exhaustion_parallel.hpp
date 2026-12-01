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

#include "tbb/task_group.h"

#include "../../core/algorithm/parallel_fill.hpp"
#include "../../core/buffer.hpp"
#include "../../core/coordinate_type.hpp"
#include "../../core/points.hpp"
#include "../../core/views/mapped_range.hpp"
#include "../../core/views/sequence_range.hpp"
#include "../../topology/half_edges.hpp"
#include "./collapse_to_exhaustion.hpp"
#include "./grow_cleanup_region.hpp"
#include "./partition_faces_by_quota.hpp"

namespace tf::remesh {

/// @ingroup remesh
/// @brief Parallel collapse edges until no eligible edges remain.
///
/// Partitions the mesh by quota (@ref tf::remesh::partition_faces_by_quota)
/// and freezes the vertices at the partition boundaries. The whole partition
/// is stated before any task runs, so every collapse reads a frozen structure
/// and mutates only its own interior. A sequential cleanup pass then works the
/// boundary region @ref tf::remesh::grow_cleanup_region marks.
///
/// @tparam Policy The collapse policy type (must provide `error_threshold()`).
/// @param policy The collapse policy (must be initialized).
/// @return The number of edges collapsed.
template <std::size_t N_BUCKETS = 2048, typename Index, typename Policy,
          typename PointsPolicy>
auto collapse_to_exhaustion_parallel(tf::half_edges<Index> &he,
                                     tf::points<PointsPolicy> &points,
                                     Policy &policy) -> Index {
  int n_parts = tf::remesh::collapse_partition_count(
      std::size_t(he.number_of_faces()));
  Index n_faces_alloc = Index(he.face_half_edge_handles().size());
  Index n_edges = Index(he.half_edges_buffer().size() / 2);
  Index n_verts = Index(he.vertex_half_edge_handles().size());
  Index current_faces = he.number_of_faces();

  tf::buffer<int> face_label;
  face_label.allocate(n_faces_alloc);
  tf::parallel_fill(face_label, int(-1));

  tf::buffer<Index> face_order;
  face_order.allocate(n_faces_alloc);

  // frozen buffer: 0 = free, 1 = partition boundary (parallel only)
  tf::buffer<char> frozen;
  frozen.allocate(n_verts);
  tf::parallel_fill(frozen, char(0));

  auto dispatch_partition = [&](tbb::task_group &tg, int p, Index begin,
                                Index end) {
    tg.run([&, p, begin, end] {
      tf::buffer<Index> local_edges;

      for (Index i = begin; i < end; ++i) {
        Index f = face_order[i];
        auto fhe = he.face_half_edge_handles()[f];
        if (!fhe.is_valid())
          continue;
        auto cur = fhe;
        for (int e = 0; e < 3; ++e) {
          auto v0 = he.start_vertex_handle(tf::unsafe, cur).id();
          auto v1 = he.end_vertex_handle(tf::unsafe, cur).id();
          if (frozen[v0] || frozen[v1]) {
            cur = he.next(tf::unsafe, cur);
            continue;
          }

          auto opp_heh = he.opposite(tf::unsafe, cur);
          auto &opp_h = he.half_edge(opp_heh);

          if (!opp_h.is_simple()) {
          } else if (face_label[opp_h.face] != p) {
          } else if (f < opp_h.face) {
            local_edges.push_back(he.edge_handle(tf::unsafe, cur).id());
          }

          cur = he.next(tf::unsafe, cur);
        }
      }

      auto frozen_range =
          tf::make_range(frozen.data(), std::size_t(frozen.size()));
      auto edge_range =
          tf::make_range(local_edges.data(), std::size_t(local_edges.size()));

      tf::remesh::collapse_to_exhaustion<N_BUCKETS>(he, points, policy,
                                                    edge_range, frozen_range);
    });
  };

  // Block p of these offsets is the face run of partition p, and p is its
  // label.
  tf::buffer<Index> partition_offsets;
  tf::remesh::partition_faces_by_quota(he, n_parts, face_label, face_order,
                                       partition_offsets, frozen);
  if (partition_offsets.size() < 2)
    return 0;


  tbb::task_group tg;
  for (int p = 0; p + 1 < int(partition_offsets.size()); ++p)
    dispatch_partition(tg, p, partition_offsets[p], partition_offsets[p + 1]);
  tg.wait();

  // The counts are the barrier's to state, never a partition's.
  he.recount();


  tf::remesh::grow_cleanup_region(he, frozen);

  // 0 → frozen (interior, already handled), stamped → collapsible (partition
  // boundary region)
  auto cleanup_frozen = tf::make_mapped_range(
      tf::make_range(frozen), [](char v) -> char { return !v; });

  auto all_edges = tf::make_sequence_range(n_edges);

  tf::remesh::collapse_to_exhaustion<N_BUCKETS>(he, points, policy, all_edges,
                                                cleanup_frozen);

  return current_faces - he.number_of_faces();
}

} // namespace tf::remesh
