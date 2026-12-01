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

#include <algorithm>
#include <cstddef>
#include <thread>

#include "../../core/buffer.hpp"
#include "../../core/unsafe.hpp"
#include "../../topology/half_edges.hpp"

namespace tf::remesh {

/// @ingroup remesh
/// @brief The fewest faces a collapse partition holds: the faces touching its
/// frozen border stay, so a smaller part leaves its border too large a share
/// for its interior to reach the target.
inline constexpr std::size_t minimum_faces_per_part = 12000;

/// @ingroup remesh
/// @brief How many partitions a parallel collapse over @p n_faces faces runs:
/// two per hardware thread, none below @ref minimum_faces_per_part, at least
/// one.
inline auto collapse_partition_count(std::size_t n_faces) -> int {
  std::size_t by_size = n_faces / minimum_faces_per_part;
  std::size_t by_threads = 2 * std::size_t(std::thread::hardware_concurrency());
  return int(std::max(std::size_t(1), std::min(by_size, by_threads)));
}

/// @ingroup remesh
/// @brief Partition the live faces into @p n_parts labels of one quota each,
/// and freeze the vertices on every label's border.
///
/// A label grows breadth-first and, when its walk drains before the quota,
/// seeds the next unlabeled face under the same label, so a label ends only at
/// its quota or when no face remains; the faces past `n_parts` quotas take one
/// extra label. Takes @p face_label at -1 and @p frozen at 0 for every slot;
/// fills @p face_order with the faces label by label and @p partition_offsets
/// with the face run of each label, block `p` belonging to label `p`.
template <typename Index>
auto partition_faces_by_quota(const tf::half_edges<Index> &he, int n_parts,
                              tf::buffer<int> &face_label,
                              tf::buffer<Index> &face_order,
                              tf::buffer<Index> &partition_offsets,
                              tf::buffer<char> &frozen) -> void {
  Index n_faces_alloc = Index(he.face_half_edge_handles().size());
  Index faces_per_part =
      std::max(Index(1), Index(he.number_of_faces() / n_parts));
  Index read = 0, write = 0;
  Index seed = 0;

  auto enqueue_neighbors = [&](Index f, int label) {
    auto fhe = he.face_half_edge_handles()[f];
    if (!fhe.is_valid())
      return;
    auto cur = fhe;
    for (int i = 0; i < 3; ++i) {
      auto opp = he.opposite(tf::unsafe, cur);
      if (opp.is_valid()) {
        auto nf = he.half_edge(opp).face;
        if (nf >= 0 && face_label[nf] < 0) {
          face_label[nf] = label;
          face_order[write++] = nf;
        }
      }
      cur = he.next(tf::unsafe, cur);
    }
  };

  auto mark_frozen = [&](Index part_begin, Index part_end, int label) {
    for (Index i = part_begin; i < part_end; ++i) {
      Index f = face_order[i];
      auto fhe = he.face_half_edge_handles()[f];
      if (!fhe.is_valid())
        continue;
      auto cur = fhe;
      for (int e = 0; e < 3; ++e) {
        auto opp_heh = he.opposite(tf::unsafe, cur);
        auto &opp_h = he.half_edge(opp_heh);
        if (!opp_h.is_simple() || face_label[opp_h.face] != label) {
          frozen[he.half_edge(cur).vertex] = 1;
          frozen[opp_h.vertex] = 1;
        }
        cur = he.next(tf::unsafe, cur);
      }
    }
  };

  partition_offsets.clear();
  partition_offsets.reserve(std::size_t(n_parts) + 2);
  partition_offsets.push_back(0);

  int label = 0;
  for (; label < n_parts; ++label) {
    Index part_begin = write;
    Index quota_end = read + faces_per_part;
    while (read < quota_end) {
      if (read == write) {
        while (seed < n_faces_alloc &&
               (face_label[seed] >= 0 ||
                !he.face_half_edge_handles()[seed].is_valid()))
          ++seed;
        if (seed >= n_faces_alloc)
          break;
        face_label[seed] = label;
        face_order[write++] = seed;
      }
      enqueue_neighbors(face_order[read++], label);
    }
    read = write;
    if (write == part_begin)
      break;
    mark_frozen(part_begin, write, label);
    partition_offsets.push_back(write);
  }

  Index extra_begin = write;
  for (Index f = 0; f < n_faces_alloc; ++f) {
    if (face_label[f] < 0 && he.face_half_edge_handles()[f].is_valid()) {
      face_label[f] = label;
      face_order[write++] = f;
    }
  }
  if (write > extra_begin) {
    mark_frozen(extra_begin, write, label);
    partition_offsets.push_back(write);
  }
}

} // namespace tf::remesh
