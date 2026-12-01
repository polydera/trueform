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
#include "../../core/algorithm/parallel_contains.hpp"
#include "../../core/algorithm/parallel_for.hpp"
#include "../../core/algorithm/parallel_for_each.hpp"
#include "../../core/buffer.hpp"
#include "../../core/checked.hpp"
#include "../../core/small_vector.hpp"
#include "../../core/static_size.hpp"
#include "../../core/views/sequence_range.hpp"
#include "../face_edge_neighbors.hpp"
#include "../face_membership_like.hpp"
#include "../manifold_edge_peer.hpp"
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <type_traits>

namespace tf::topology {
/// The manifold edge link of `faces` over their membership `blink`. A
/// triangle mesh whose vertices each hold at most 64 faces reads every edge
/// by the membership merge (@ref face_edge_neighbors), the one loop it
/// always ran; where some vertex holds more, the faces at those hubs are
/// read in a second pass from their edges' lighter ends
/// (@ref face_edge_neighbors_searched): the decision is made once per face
/// set, never per edge.
template <typename Index, typename Range0, typename Policy, typename Range1>
auto compute_manifold_edge_link(const Range0 &faces,
                                const tf::face_membership_like<Policy> &blink,
                                Range1 &peer_blocks) {
  tf::buffer<char> at_hub;
  // a pass over the faces, reading each edge by the search where `Searched`
  // says so, and taking only the faces whose hub mark is `Searched` where
  // `Masked` says so
  const auto pass = [&](auto searched, auto masked) {
    return [&](auto begin, auto end) {
      constexpr bool Searched = decltype(searched)::value;
      constexpr bool Masked = decltype(masked)::value;
      tf::small_vector<Index, 6> inner_peers;
      while (begin != end) {
        Index face_id = *begin++;
        if constexpr (Masked)
          if (bool(at_hub[std::size_t(face_id)]) != Searched)
            continue;
        auto &&peers = peer_blocks[face_id];
        const auto &face = faces[face_id];
        Index N = peers.size();
        Index current = N - 1;
        for (Index next = 0; next < Index(N); current = next++) {
          inner_peers.clear();
          if constexpr (Searched)
            face_edge_neighbors_searched(
                blink, faces, face_id, Index(face[current]), Index(face[next]),
                [&inner_peers](auto peer) {
                  inner_peers.push_back(Index(peer));
                  return false;
                });
          else
            tf::face_edge_neighbors(blink, faces, face_id, Index(face[current]),
                                    Index(face[next]),
                                    std::back_inserter(inner_peers));
          switch (inner_peers.size()) {
          case 0:
            peers[current] = {manifold_edge_peer<Index>::boundary};
            break;
          case 1:
            peers[current] = {inner_peers[0]};
            break;
          default:
            if (std::all_of(inner_peers.begin(), inner_peers.end(),
                            [&](const auto &x) { return x > face_id; }))
              peers[current] = {
                  manifold_edge_peer<Index>::non_manifold_representative};
            else
              peers[current] = {manifold_edge_peer<Index>::non_manifold};
            break;
          }
        }
      }
    };
  };
  const auto faces_range = tf::make_sequence_range(faces.size());
  bool hubs = false;
  if constexpr (tf::static_size_v<decltype(faces[0])> == 3)
    hubs = tf::parallel_contains(
        tf::make_sequence_range(blink.size()),
        [&blink](std::size_t v) { return blink[v].size() > 64; }, tf::checked);
  if (!hubs) {
    tf::parallel_for(faces_range, pass(std::false_type{}, std::false_type{}));
    return;
  }
  at_hub.allocate(faces.size());
  tf::parallel_for_each(
      faces_range,
      [&](std::size_t f) {
        const auto &face = faces[f];
        at_hub[f] = blink[Index(face[0])].size() > 64 ||
                    blink[Index(face[1])].size() > 64 ||
                    blink[Index(face[2])].size() > 64;
      },
      tf::checked);
  tf::parallel_for(faces_range, pass(std::false_type{}, std::true_type{}));
  tf::parallel_for(faces_range, pass(std::true_type{}, std::true_type{}));
}
template <typename Range0, typename Policy, typename Range1>
auto compute_manifold_edge_link(const Range0 &faces,
                                const tf::face_membership_like<Policy> &blink,
                                Range1 &peer_blocks) {
  using Index = std::decay_t<decltype(peer_blocks[0][0].face_peer)>;
  return compute_manifold_edge_link<Index>(faces, blink, peer_blocks);
}
} // namespace tf::topology
