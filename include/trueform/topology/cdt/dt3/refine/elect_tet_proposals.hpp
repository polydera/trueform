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
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "./tet_election_record.hpp"
#include "./tet_flood_verdict.hpp"
#include "./tet_refinement_cavities.hpp"
#include "./tet_refinement_proposal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tbb/parallel_sort.h>

namespace tf::topology::cdt::dt3 {

/// THE ELECTION: a canonical maximal independent set of a wave's small
/// proposals. Each claims every cell of its cavity and every cell one ring
/// past it, across its boundary facets — the cells its star kills and the
/// cells whose slots it writes — and the claims are sorted by cell, then
/// priority. In each pass a proposal still standing wins where no other
/// standing proposal holds a better claim on a cell it claims, and every
/// proposal sharing a cell with a winner falls; the passes repeat until none
/// stands, so a proposal that lost only to a proposal that fell is admitted
/// in the same wave. Two admitted stars never share a cell or a facet and
/// their writes need no claim, lock or deferral; the priority is total, so
/// the set is a function of the complex. A proposal claims nothing and is
/// not admitted where its flood was not `small`. `admitted` lists the winners
/// in proposal order. Each pass is O(claims) times the claims one cell holds,
/// beside one prefix over the proposals and one parallel sort of the claims.
template <typename Index, typename Coord>
auto elect_tet_proposals(
    const tf::buffer<tet_refinement_proposal<Index, Coord>> &proposals,
    const tet_refinement_cavities<Index> &cavities,
    const tf::buffer<tet_flood_verdict> &verdicts,
    tf::buffer<Index> &claim_offsets,
    tf::buffer<tet_election_record<Index>> &records,
    tf::buffer<std::uint8_t> &lost, tf::buffer<tet_election_standing> &standing,
    tf::buffer<Index> &winners, tf::buffer<Index> &admitted) -> std::size_t {
  const std::size_t n = proposals.size();
  const auto &cell_offsets = cavities.cells.offsets_buffer();
  const auto &facet_offsets = cavities.facets.offsets_buffer();
  const auto &cells = cavities.cells.data_buffer();
  const auto &facets = cavities.facets.data_buffer();
  claim_offsets.allocate(n + 1);
  claim_offsets[0] = Index(0);
  standing.allocate(n);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t p) {
        const bool stands = verdicts[p] == tet_flood_verdict::small;
        standing[p] =
            stands ? tet_election_standing::in : tet_election_standing::out;
        claim_offsets[p + 1] =
            stands ? Index((cell_offsets[p + 1] - cell_offsets[p]) +
                           (facet_offsets[p + 1] - facet_offsets[p]))
                   : Index(0);
      },
      tf::checked);
  for (std::size_t p = 0; p < n; ++p)
    claim_offsets[p + 1] = claim_offsets[p + 1] + claim_offsets[p];
  const std::size_t n_claims = std::size_t(claim_offsets[n]);
  records.allocate(n_claims);
  tf::parallel_for_each(
      tf::make_sequence_range(n),
      [&](std::size_t p) {
        if (claim_offsets[p] == claim_offsets[p + 1])
          return;
        const auto priority = proposals[p].priority;
        std::size_t at = std::size_t(claim_offsets[p]);
        for (auto c = cell_offsets[p]; c < cell_offsets[p + 1]; ++c, ++at)
          records[at] = {cells[std::size_t(c)], priority, Index(p), Index(at)};
        for (auto f = facet_offsets[p]; f < facet_offsets[p + 1]; ++f, ++at)
          records[at] = {facets[std::size_t(f)].cell, priority, Index(p),
                         Index(at)};
      },
      tf::checked);
  tbb::parallel_sort(records.begin(), records.end());
  lost.allocate(n_claims);
  const auto block_holds = [&lost, &claim_offsets](std::size_t p) {
    const auto begin = lost.begin() + std::ptrdiff_t(claim_offsets[p]);
    const auto end = lost.begin() + std::ptrdiff_t(claim_offsets[p + 1]);
    return std::find(begin, end, std::uint8_t(1)) != end;
  };
  std::size_t passes = 0;
  for (;;) {
    ++passes;
    // a standing claim loses where a better claim of another standing
    // proposal stands before it in its cell's run
    tf::parallel_for_each(
        tf::make_sequence_range(n_claims),
        [&records, &lost, &standing](std::size_t i) {
          const auto &record = records[i];
          bool beaten = false;
          if (standing[std::size_t(record.proposal)] ==
              tet_election_standing::in)
            for (std::size_t j = i;
                 !beaten && j-- > 0 && records[j].cell == record.cell;)
              beaten = records[j].proposal != record.proposal &&
                       standing[std::size_t(records[j].proposal)] ==
                           tet_election_standing::in;
          lost[std::size_t(record.ticket)] = std::uint8_t(beaten);
        },
        tf::checked);
    winners.clear();
    tf::sequenced_generate(
        tf::make_sequence_range(n), winners,
        [&standing, &block_holds](std::size_t p, auto &out) {
          if (standing[p] == tet_election_standing::in && !block_holds(p))
            out.push_back(Index(p));
        },
        tf::checked);
    if (!winners.size())
      break;
    tf::parallel_for_each(
        winners,
        [&standing](Index p) {
          standing[std::size_t(p)] = tet_election_standing::won;
        },
        tf::checked);
    // a standing claim falls where its cell's run holds a winner's claim
    tf::parallel_for_each(
        tf::make_sequence_range(n_claims),
        [&records, &lost, &standing, n_claims](std::size_t i) {
          const auto &record = records[i];
          bool falls = false;
          if (standing[std::size_t(record.proposal)] ==
              tet_election_standing::in) {
            for (std::size_t j = i;
                 !falls && j-- > 0 && records[j].cell == record.cell;)
              falls = standing[std::size_t(records[j].proposal)] ==
                      tet_election_standing::won;
            for (std::size_t j = i + 1;
                 !falls && j < n_claims && records[j].cell == record.cell; ++j)
              falls = standing[std::size_t(records[j].proposal)] ==
                      tet_election_standing::won;
          }
          lost[std::size_t(record.ticket)] = std::uint8_t(falls);
        },
        tf::checked);
    tf::parallel_for_each(
        tf::make_sequence_range(n),
        [&standing, &block_holds](std::size_t p) {
          if (standing[p] == tet_election_standing::in && block_holds(p))
            standing[p] = tet_election_standing::out;
        },
        tf::checked);
  }
  admitted.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(n), admitted,
      [&standing](std::size_t p, auto &out_ids) {
        if (standing[p] == tet_election_standing::won)
          out_ids.push_back(Index(p));
      },
      tf::checked);
  return passes;
}

} // namespace tf::topology::cdt::dt3
