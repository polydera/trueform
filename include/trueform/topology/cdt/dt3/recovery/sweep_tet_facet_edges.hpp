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
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/config/verify.hpp"
#include "../flip_tet_facet_edge.hpp"
#include "../locate_tet_facet.hpp"
#include "../tet_edge_ref.hpp"
#include "../tet_facet_edge_flip.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_state.hpp"
#include "./tet_facet_visit.hpp"
#include "./tet_piece_segment.hpp"
#include "./tet_segment_recovery.hpp"
#include <algorithm>
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// THE FACET SWEEP: the protected facets of `rows` — the rows a facet's
/// writer named, as the restoration hands them, a hull row's among them —
/// each in-facet edge flipped where it is not locally Delaunay in its
/// facet's plane (@ref flip_tet_facet_edge), the subfaces a flip makes read
/// in turn: a Lawson pass over the facets' own subfaces. A facet is queued
/// as a visit, its ticket and its corners (@ref tet_facet_visit), and found
/// again by its corners where a flip rewrote its row in place. An edge
/// stands by right where it is a segment, two facets or two stacks apart,
/// or not the diagonal of a strictly convex quad. An edge whose rewrite the
/// cells about it refuse keeps its facet among the refused, and the refused
/// are read again after every pass that flipped, so the sweep ends at its
/// fixed point: a pass that flips nothing. The facets still refused then
/// are counted in `facet_refusals`, the flips in `facet_flips`; under
/// `tf::core::verification` every edge of a facet the sweep read that is
/// not locally Delaunay is one a refused facet holds.
/// The facets whose every edge stands are read apart first, in parallel, and
/// never queued: a flip changes only the subfaces it makes, which it queues
/// itself.
/// The flips are serial, in the rows' writing order, so the sweep is the same
/// at any worker count.
template <typename Owner, typename Rows, typename Index, typename Coord>
auto sweep_tet_facet_edges(Owner &owner, const Rows &rows,
                           tet_segment_recovery<Index, Coord> &recovery)
    -> void {
  using visit_t = tet_facet_visit<Index>;
  auto &queue = recovery.facet_queue;
  auto &refused = recovery.facet_refused;
  auto &refused_edges = recovery.facet_refused_edges;
  auto &read = recovery.facet_read;
  auto &star = recovery.facet_star;
  queue.clear();
  refused.clear();
  refused_edges.clear();
  read.clear();
  const auto is_segment = [&recovery](Index p, Index q) {
    return tet_piece_segment(recovery, p, q) != Index(-1);
  };
  const auto facet_of = [&owner](Index ticket) {
    const auto row = owner._corners[std::size_t(ticket) / 4];
    return tet_facet(std::array<Index, 4>{row[0], row[1], row[2], row[3]},
                     std::size_t(ticket) % 4);
  };
  const auto key_of = [&facet_of](Index ticket) {
    auto key = facet_of(ticket);
    std::sort(key.begin(), key.end());
    return key;
  };
  const auto stands = [&owner](Index ticket) {
    const auto cell = std::size_t(ticket) / 4;
    return owner._states[cell] != tet_state::dead &&
           tet_facet_is_protected(owner, Index(cell), std::size_t(ticket) % 4);
  };
  // the ticket the visit's facet stands at now, `none` once it is gone
  const auto find = [&](const visit_t &visit) -> Index {
    if (stands(visit.ticket) && key_of(visit.ticket) == visit.key)
      return visit.ticket;
    const Index ticket = locate_tet_facet(owner, visit.key, star);
    return ticket != Owner::none && stands(ticket) ? ticket
                                                   : Index(Owner::none);
  };
  const auto push = [&owner, &queue, &key_of](Index row) {
    if (owner._states[std::size_t(row)] == tet_state::dead ||
        std::size_t(row) >= owner._protected_slots.size() ||
        !owner._protected_slots[std::size_t(row)])
      return;
    for (std::size_t slot = 0; slot < 4; ++slot)
      if (tet_facet_is_protected(owner, row, slot)) {
        const Index ticket = Index(4 * std::size_t(row) + slot);
        queue.push_back({ticket, key_of(ticket)});
      }
  };
  // whether the facet of `ticket` holds an edge the sweep would not keep
  const auto due = [&owner, &is_segment, &facet_of](Index ticket) {
    const Index cell = Index(std::size_t(ticket) / 4);
    const auto facet = facet_of(ticket);
    for (std::size_t e = 0; e < 3; ++e)
      if (flip_tet_facet_edge<false>(
              owner, tet_edge_of(owner, cell, facet[e], facet[(e + 1) % 3]),
              is_segment)
              .verdict != tet_facet_edge_verdict::kept)
        return true;
    return false;
  };
  tf::sequenced_generate(
      rows, queue,
      [&owner, &due, &key_of](const auto row, auto &out) {
        if (owner._states[std::size_t(row)] == tet_state::dead ||
            std::size_t(row) >= owner._protected_slots.size() ||
            !owner._protected_slots[std::size_t(row)])
          return;
        for (std::size_t slot = 0; slot < 4; ++slot) {
          const Index ticket = Index(4 * std::size_t(row) + slot);
          if (tet_facet_is_protected(owner, Index(row), slot) && due(ticket))
            out.push_back({ticket, key_of(ticket)});
        }
      },
      tf::checked);
  for (;;) {
    std::size_t flips = 0;
    while (queue.size()) {
      const visit_t visit = queue.back();
      queue.pop_back();
      const Index ticket = find(visit);
      if (ticket == Owner::none)
        continue;
      if constexpr (tf::core::verification)
        read.push_back(visit);
      const Index cell = Index(std::size_t(ticket) / 4);
      const auto facet = facet_of(ticket);
      bool flipped = false, refusing = false;
      for (std::size_t e = 0; e < 3 && !flipped; ++e) {
        const Index a = facet[e], b = facet[(e + 1) % 3];
        const auto flip = flip_tet_facet_edge(
            owner, tet_edge_of(owner, cell, a, b), is_segment);
        if (flip.verdict == tet_facet_edge_verdict::refused) {
          refusing = true;
          if constexpr (tf::core::verification)
            refused_edges.push_back({std::min(a, b), std::max(a, b)});
          continue;
        }
        if (flip.verdict != tet_facet_edge_verdict::flipped)
          continue;
        ++recovery.facet_flips;
        ++flips;
        for (const Index made : flip.rows)
          push(made);
        flipped = true;
      }
      if (refusing && !flipped)
        refused.push_back({ticket, visit.key});
    }
    if (!flips || !refused.size())
      break;
    // the refused read again, in the order they refused
    for (std::size_t i = refused.size(); i-- > 0;)
      queue.push_back(refused[i]);
    refused.clear();
    refused_edges.clear();
  }
  recovery.facet_refusals += refused.size();
  if constexpr (tf::core::verification) {
    using edge_t = std::array<Index, 2>;
    std::sort(refused_edges.begin(), refused_edges.end());
    for (const auto &visit : read) {
      const Index ticket = find(visit);
      if (ticket == Owner::none)
        continue;
      const Index cell = Index(std::size_t(ticket) / 4);
      const auto facet = facet_of(ticket);
      for (std::size_t e = 0; e < 3; ++e) {
        const Index a = facet[e], b = facet[(e + 1) % 3];
        const bool kept = flip_tet_facet_edge<false>(
                              owner, tet_edge_of(owner, cell, a, b), is_segment)
                              .verdict == tet_facet_edge_verdict::kept;
        tf::core::verify(kept || std::binary_search(
                                     refused_edges.begin(), refused_edges.end(),
                                     edge_t{std::min(a, b), std::max(a, b)}),
                         "the facet sweep ends at its fixed point");
      }
    }
  }
}

} // namespace tf::topology::cdt::dt3
