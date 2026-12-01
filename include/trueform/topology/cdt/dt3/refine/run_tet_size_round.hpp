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
#include "../../../../core/views/drop.hpp"
#include "../clear_tet_written_rows.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "./close_tet_refinement_round.hpp"
#include "./insert_tet_size_band.hpp"
#include "./split_tet_round_features.hpp"
#include "./state_tet_site_blocks.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// ONE ROUND of the size path on the proposals `work.band.proposals` holds,
/// inside the cells `winding` keeps: the band inserts them (@ref
/// insert_tet_size_band), the features its points met split (@ref
/// split_tet_round_features) where the surface is refinable, and the round
/// closes (@ref close_tet_refinement_round). Returns the sites admitted,
/// `inserted` false where the cell space could not hold a pass.
template <typename Owner, typename Coord, typename Identities>
auto run_tet_size_round(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t site_budget,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work,
    Identities &identities, tet_refinement_census &census, bool &inserted)
    -> std::size_t {
  const std::uint32_t round = ++work.round;
  const std::size_t pieces_at_start = recovery.subsegments.size();
  const auto &proposals = work.band.proposals;
  census.proposals += proposals.size();
  if (!work.partitioned) {
    state_tet_site_blocks(owner, recovery, work.blocks, work.block_ids);
    work.partitioned = true;
  }
  auto &dead = work.dead;
  dead.allocate(proposals.size());
  tf::parallel_fill(dead, char(0));
  {
    auto &killed = work.killed;
    const std::size_t known = killed.size();
    const auto rows = std::size_t(owner._corners.size());
    if (known < rows) {
      killed.reallocate(rows);
      tf::parallel_fill(tf::drop(killed, known), std::uint32_t(0));
    }
  }
  clear_tet_written_rows(owner);
  owner._record_written = true;
  std::size_t admitted =
      insert_tet_size_band(owner, winding, recovery, site_budget, work,
                           identities, round, census, inserted);
  if (inserted && work.refines_surface)
    admitted +=
        split_tet_round_features(owner, winding, recovery, site_budget, work,
                                 census, dead, false, pieces_at_start);
  close_tet_refinement_round(
      owner, winding, recovery, work, census, round, admitted,
      work.band.written, proposals.size(),
      [&proposals](std::size_t p) { return proposals[p].cell; }, dead,
      work.restores);
  return admitted;
}

} // namespace tf::topology::cdt::dt3
