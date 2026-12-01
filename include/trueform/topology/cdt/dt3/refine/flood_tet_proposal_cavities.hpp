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
#include "../../../../core/algorithm/block_reduce_sequenced_aggregate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/indirect_range.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_facet_is_protected.hpp"
#include "./flood_tet_proposal_cavity.hpp"
#include "./gate_tet_proposal_cavity.hpp"
#include "./tet_boundary_facet.hpp"
#include "./tet_flood_verdict.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_proposal_flood_scratch.hpp"
#include "./tet_refinement_cavities.hpp"
#include "./tet_refinement_feature.hpp"
#include "./tet_refinement_proposal.hpp"
#include "./walk_tet_to_wall.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Every proposal's bounded flood against the standing complex `owner`, in
/// parallel and read-only (@ref flood_tet_proposal_cavity), seeded at the
/// cell `seeds` holds its point in, as an insertion seeds its own
/// (@ref locate_tet_proposals). A
/// proposal with no seed lies beyond a wall and dies. Proposal `p` is ranked
/// as the site named `first_name + p`: every name past the complex's, so
/// each cospherical tie a flood breaks breaks as the insertion that follows
/// it would. `verdicts[p]` states each flood's end, and a small cavity lands
/// proposal-aligned in `cavities`, every other proposal holding two empty
/// blocks, appended in proposal order, and `shrunk[p]` says the shrink gave
/// a cell of a small cavity back. Where `gates`, a small cavity whose walls, or
/// a point beyond a wall whose wall, a constraint feature it encroaches holds
/// (@ref find_tet_encroached_feature) is `encroached`, the feature in
/// `features[p]` (@ref gate_tet_proposal_cavity), one an insertion radius
/// holds `crowded`, and `radius[p]` the radius a small cavity's point
/// inserts with. O(proposals times `cap`).
template <typename Owner, typename Coord>
auto flood_tet_proposal_cavities(
    const Owner &owner,
    const tf::buffer<tet_refinement_proposal<
        typename Owner::index_type, typename Owner::coord_type>> &proposals,
    const tf::buffer<typename Owner::index_type> &seeds, std::size_t first_name,
    std::size_t cap, bool gates,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const tf::buffer<tet_insertion_radius<typename Owner::index_type>> &radii,
    tet_refinement_cavities<typename Owner::index_type> &cavities,
    tf::buffer<tet_flood_verdict> &verdicts, tf::buffer<char> &shrunk,
    tf::buffer<tet_refinement_feature<typename Owner::index_type,
                                      typename Owner::coord_type>> &features,
    tf::buffer<double> &radius) -> tet_flood_tally {
  using Index = typename Owner::index_type;
  struct local_t {
    tf::buffer<Index> n_cells;
    tf::buffer<Index> n_facets;
    tf::buffer<Index> cells;
    tf::buffer<tet_boundary_facet<Index>> facets;
    tet_flood_tally tally;
    tet_proposal_flood_scratch<Index> scratch;
    tf::buffer<Index> walls;
  };
  auto &cell_offsets = cavities.cells.offsets_buffer();
  auto &facet_offsets = cavities.facets.offsets_buffer();
  auto &cells = cavities.cells.data_buffer();
  auto &facets = cavities.facets.data_buffer();
  const std::size_t n = proposals.size();
  cell_offsets.allocate(n + 1);
  facet_offsets.allocate(n + 1);
  cell_offsets[0] = facet_offsets[0] = Index(0);
  cells.clear();
  facets.clear();
  verdicts.allocate(n);
  shrunk.allocate(n);
  features.allocate(n);
  radius.allocate(n);
  std::size_t at = 0;
  tet_flood_tally tally;
  tf::blocked_reduce_sequenced_aggregate(
      tf::make_sequence_range(n), cavities, local_t{},
      [&owner, &proposals, &seeds, &verdicts, &shrunk, &features, &recovery,
       &radii, &radius, first_name, cap,
       gates](const auto &chunk, local_t &local) {
        local.n_cells.clear();
        local.n_facets.clear();
        local.cells.clear();
        local.facets.clear();
        local.tally = {};
        auto &scratch = local.scratch;
        for (const std::size_t p : chunk) {
          const auto &proposal = proposals[p];
          auto verdict = seeds[p] < 0
                             ? tet_flood_verdict::died
                             : flood_tet_proposal_cavity(
                                   owner, seeds[p], Index(first_name + p),
                                   proposal.point, cap, scratch);
          // the walls a small cavity met, or the one the point lies beyond
          auto &walls = local.walls;
          walls.clear();
          features[p] = {};
          radius[p] = 0;
          if (gates && verdict == tet_flood_verdict::small) {
            for (const auto &facet : scratch.boundary)
              if (tet_facet_is_protected(owner, facet.cell,
                                         std::size_t(facet.slot)))
                walls.push_back(Index(4 * std::size_t(facet.cell) +
                                      std::size_t(facet.slot)));
            verdict = gate_tet_proposal_cavity(
                owner, recovery, radii, proposal,
                tf::make_indirect_range(scratch.cavity, owner._corners), walls,
                features[p], radius[p]);
          } else if (gates && seeds[p] < 0) {
            const Index wall =
                walk_tet_to_wall(owner, proposal.point, proposal.cell);
            if (wall >= 0)
              walls.push_back(wall);
            double unused = 0;
            if (gate_tet_proposal_cavity(
                    owner, recovery, radii, proposal,
                    tf::make_indirect_range(
                        tf::make_range(seeds.begin(), seeds.begin()),
                        owner._corners),
                    walls, features[p],
                    unused) == tet_flood_verdict::encroached)
              verdict = tet_flood_verdict::encroached;
          }
          verdicts[p] = verdict;
          shrunk[p] =
              char(verdict == tet_flood_verdict::small && scratch.shrunk);
          local.tally.small += verdict == tet_flood_verdict::small;
          local.tally.big += verdict == tet_flood_verdict::big;
          local.tally.died += verdict == tet_flood_verdict::died;
          local.tally.crowded += verdict == tet_flood_verdict::crowded;
          if (verdict != tet_flood_verdict::small) {
            local.n_cells.push_back(Index(0));
            local.n_facets.push_back(Index(0));
            continue;
          }
          local.n_cells.push_back(Index(scratch.cavity.size()));
          local.n_facets.push_back(Index(scratch.boundary.size()));
          for (auto cell : scratch.cavity)
            local.cells.push_back(cell);
          for (const auto &facet : scratch.boundary)
            local.facets.push_back(facet);
        }
      },
      [&cell_offsets, &facet_offsets, &cells, &facets, &at,
       &tally](const local_t &local, auto &) {
        const std::size_t n_cells = cells.size(), n_facets = facets.size();
        cells.reallocate(n_cells + local.cells.size());
        facets.reallocate(n_facets + local.facets.size());
        std::copy(local.cells.begin(), local.cells.end(),
                  cells.begin() + std::ptrdiff_t(n_cells));
        std::copy(local.facets.begin(), local.facets.end(),
                  facets.begin() + std::ptrdiff_t(n_facets));
        for (std::size_t i = 0; i < local.n_cells.size(); ++i, ++at) {
          cell_offsets[at + 1] = cell_offsets[at] + local.n_cells[i];
          facet_offsets[at + 1] = facet_offsets[at] + local.n_facets[i];
        }
        tally.small += local.tally.small;
        tally.big += local.tally.big;
        tally.died += local.tally.died;
        tally.crowded += local.tally.crowded;
      },
      tf::checked(64));
  return tally;
}

} // namespace tf::topology::cdt::dt3
