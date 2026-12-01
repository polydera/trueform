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
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./gather_tet_apex_encroachment.hpp"
#include "./split_tet_encroached_features.hpp"
#include "./tet_admitted_site_count.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The features a round's points met, split before the round restores: the
/// encroached features, a proposal that died on a split since no longer
/// spent (`dead`), then the pieces and subfaces the splits made read against
/// the standing apexes until a pass splits nothing new — every protected
/// facet of the complex where the round is the `whole` one, else the pieces
/// past `pieces_at_start`. Returns the sites the splits admitted.
template <typename Owner, typename Coord>
auto split_tet_round_features(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t site_budget,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work,
    tet_refinement_census &census, tf::buffer<char> &dead, bool whole,
    std::size_t pieces_at_start) -> std::size_t {
  using Index = typename Owner::index_type;
  std::size_t admitted = 0;
  const auto features = split_tet_encroached_features(owner, winding, recovery,
                                                      site_budget, work);
  census.feature_splits += features.splits;
  census.sharp += features.sharp;
  census.unsplit += features.unsplit;
  census.crowded += features.crowded;
  census.retired += features.retired;
  census.balled += features.balled;
  admitted += features.splits;
  // a proposal that died on a feature split since is no longer spent
  for (const Index p : work.revived)
    dead[std::size_t(p)] = 0;
  // the pieces and subfaces the splits made, read against existing apexes
  // until a pass splits nothing new
  std::size_t pieces = whole ? 0 : pieces_at_start, facets = 0;
  // round zero reads every protected facet the complex holds
  if (whole)
    tf::sequenced_generate(
        tf::make_sequence_range(owner._corners.size()), recovery.facet_rows,
        [&owner](std::size_t row, auto &out) {
          if (owner._states[row] == tet_state::live &&
              row < owner._protected_slots.size() &&
              owner._protected_slots[row])
            out.push_back(Index(row));
        },
        tf::checked);
  for (;;) {
    const std::size_t pieces_end = recovery.subsegments.size();
    const std::size_t facets_end = recovery.facet_rows.size();
    work.encroached.clear();
    gather_tet_apex_encroachment(owner, recovery, pieces, facets,
                                 work.encroached);
    pieces = pieces_end;
    facets = facets_end;
    if (!work.encroached.size() ||
        tet_admitted_site_count(owner, work.band) >= site_budget)
      break;
    const auto apexes = split_tet_encroached_features(owner, winding, recovery,
                                                      site_budget, work);
    census.feature_splits += apexes.splits;
    census.apex_splits += apexes.splits;
    census.sharp += apexes.sharp;
    census.unsplit += apexes.unsplit;
    census.crowded += apexes.crowded;
    census.retired += apexes.retired;
    census.balled += apexes.balled;
    if (whole) {
      census.zero_pieces += apexes.pieces;
      census.zero_subfaces += apexes.subfaces;
    }
    admitted += apexes.splits;
    if (!apexes.splits)
      break;
  }
  return admitted;
}

} // namespace tf::topology::cdt::dt3
