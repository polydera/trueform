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
#include "../../../../core/buffer.hpp"
#include "../../../../core/config/verify.hpp"
#include "../../../../core/none.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/mapped_range.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../measure_tet_site_domain.hpp"
#include "../recovery/prepare_tet_segment_splits.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_owner_complex.hpp"
#include "../tet_site_position.hpp"
#include "./compact_tet_path_sites.hpp"
#include "./grow_tet_insertion_radii.hpp"
#include "./judge_tet_cells.hpp"
#include "./run_tet_refinement_round.hpp"
#include "./run_tet_size_round.hpp"
#include "./state_tet_corner_balls.hpp"
#include "./tet_admitted_site_count.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include "./tet_size_policy.hpp"
#include "./wind_tet_appended_rows.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Refine the published complex `owner` in rounds, inside the cells
/// `winding` keeps, by `policy`; where the workspace is `sized`, the size
/// path's rounds run before them (@ref run_tet_size_round), the
/// judge being the size proposer (@ref tet_size_policy) over the sites'
/// sizes. A ROUND IS A DIFF: its first judge
/// reads every kept cell, and every later one only the rows the round before
/// wrote and the cells it left bad (@ref judge_tet_cells), and a round's
/// work is the proposals it admits (@ref run_tet_refinement_round) and, where
/// the workspace asks (`refines_surface`), the constraint features they
/// encroach, split before the round restores, after a round zero has read
/// the input's own pieces against the sites standing. The rows
/// between rounds stand as the round left them, which is a function of the
/// complex at any worker count; once the rounds end, `carry()` states the
/// winding the rounds kept over the complex and publishes it. The
/// rounds end where the judge finds no proposal, a round inserts nothing, the
/// sites reach `site_budget`, or the rounds reach
/// @ref tet_execution_tuning::refinement_rounds. A round that inserts nothing
/// ends them because every death it states holds while the complex stands: a
/// point a standing site crowds stays crowded, and a cavity the ownership or
/// the walls refuse stays refused, so the next round would state the same
/// deaths over the same cells — which is why a death is a refusal of its
/// point and its cell stands bad in `work.spent` (@ref
/// close_tet_refinement_round) rather than being judged again.
template <typename Owner, typename Policy, typename Coord, typename Carry,
          typename Identities>
auto refine_tet_complex(
    Owner &owner, const Policy &policy, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t site_budget, const Carry &carry, Identities &identities,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work)
    -> tet_refinement_census {
  using Index = typename Owner::index_type;
  tet_refinement_census census;
  const std::size_t n_finite = owner._n_finite;
  bool zero = false;
  // every restoration keeps the subfaces Delaunay in their facets
  recovery.sweeps_facets = work.refines_surface;
  if (work.refines_surface) {
    // a split writes its winding on the rows it makes and reads the rest, so
    // every row the recovery left past the winding takes its own first
    wind_tet_appended_rows(owner, winding, winding.size(), work.queue);
    // the sites the refinement was handed carry no radius, and the floor is
    // their diameter's share
    work.radii.clear();
    grow_tet_insertion_radii(owner, work.radii);
    work.retired.clear();
    work.balled.clear();
    // a recovery that split no segment never read their ends, which state
    // the acute corners and the corners' balls
    if (recovery.ends.size() != 2 * recovery.status.size()) {
      const tf::none_t serial{};
      const tet_owner_complex<false, Owner, const tf::none_t> complex(owner,
                                                                      serial);
      prepare_tet_segment_splits(complex, recovery);
    }
    if constexpr (tf::core::verification)
      tf::core::verify(work.acute_ends.size() == 2 * recovery.status.size(),
                       "the facets' acute segment ends are stated");
    state_tet_corner_balls(owner, recovery, work.balls);
    {
      const auto domain =
          measure_tet_site_domain<true, typename Owner::coord_type>(
              tf::make_mapped_range(owner._floors,
                                    [](const auto &site) { return site.pt; }));
      double diameter2 = 0;
      for (std::size_t k = 0; k < 3; ++k)
        diameter2 += 4 * double(domain.span[k]) * double(domain.span[k]);
      work.floor2 = diameter2 * tet_execution_tuning::refinement_floor_share *
                    tet_execution_tuning::refinement_floor_share;
    }
    // ROUND ZERO: every input piece and subface read against existing apexes,
    // segments before subfaces, until nothing new splits
    {
      work.proposals.clear();
      work.unplaced.clear();
      bool inserted = true;
      const std::size_t rounds = census.rounds;
      zero = run_tet_refinement_round(owner, winding, recovery, site_budget,
                                      work, census, inserted, true) != 0;
      census.rounds = rounds;
    }
  }
  // THE SIZE PATH: every cell the last round wrote proposes once
  if (work.sized) {
    auto &band = work.band;
    band.curve =
        make_tet_band_curve<typename Owner::coord_type>(tf::make_mapped_range(
            owner._floors, [](const auto &site) { return site.pt; }));
    band.keys.allocate(tet_site_count(owner));
    tf::parallel_fill(band.keys, std::uint64_t(0));
    band.passes = 0;
    // the path's slots stand from here, the sites it drops closing up once
    band.first = tet_site_count(owner);
    band.admitted.allocate(0);
    band.minted.clear();
    band.dropped = 0;
    for (std::size_t r = 0; r < tet_execution_tuning::refinement_rounds; ++r) {
      const tet_size_policy<decltype(tf::make_range(band.sizes))> sizing{
          tf::make_range(band.sizes), band.gradation};
      if (!r)
        judge_tet_cells(owner, sizing, winding,
                        tf::make_sequence_range(Index(owner._corners.size())),
                        band.proposals, work.unplaced);
      else
        judge_tet_cells(owner, sizing, winding, work.dirty, band.proposals,
                        work.unplaced);
      if (!band.proposals.size() ||
          tet_admitted_site_count(owner, band) >= site_budget)
        break;
      bool inserted = true;
      const std::size_t admitted =
          run_tet_size_round(owner, winding, recovery, site_budget, work,
                             identities, census, inserted);
      if (!admitted || !inserted)
        break;
    }
    compact_tet_path_sites(owner, band, recovery.site_patches, work.radii,
                           identities);
    band.proposals.clear();
    work.spent.clear();
    // the band's free rows stay dead past its rounds
    band.free_rows.clear();
  }
  // the first judge reads every kept cell, so no cell stands spent before it
  work.spent.clear();
  // a judge the size rounds did not run reads every kept cell first: to a
  // new policy every cell is dirty
  const std::size_t judged =
      zero || work.sized ? owner._corners.size() : n_finite;
  for (bool first = true; work.qualified; first = false) {
    if (first)
      judge_tet_cells(owner, policy, winding,
                      tf::make_sequence_range(Index(judged)), work.proposals,
                      work.unplaced);
    else
      judge_tet_cells(owner, policy, winding, work.dirty, work.proposals,
                      work.unplaced);
    census.refused =
        work.proposals.size() + work.unplaced.size() + work.spent.size();
    if (!work.proposals.size() ||
        census.rounds == tet_execution_tuning::refinement_rounds ||
        tet_site_count(owner) >= site_budget ||
        work.proposals.size() >
            std::size_t(Owner::max_sites) - owner._next_name)
      break;
    bool inserted = true;
    const std::size_t admitted = run_tet_refinement_round(
        owner, winding, recovery, site_budget, work, census, inserted);
    if (!admitted || !inserted)
      break;
  }
  if (census.rounds || zero)
    carry();
  census.sites = tet_site_count(owner);
  return census;
}

} // namespace tf::topology::cdt::dt3
