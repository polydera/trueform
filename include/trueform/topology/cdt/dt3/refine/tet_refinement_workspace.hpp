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
#include "../../../../core/buffer.hpp"
#include "../tet_appended_key.hpp"
#include "../tet_edge_star.hpp"
#include "./tet_band_workspace.hpp"
#include "./tet_election_record.hpp"
#include "./tet_flood_verdict.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_refinement_cavities.hpp"
#include "./tet_refinement_feature.hpp"
#include "./tet_refinement_proposal.hpp"
#include "./tet_rim_end.hpp"
#include "./tet_site_blocks.hpp"
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// The tables one refinement's rounds walk on, constructed by its owner and
/// reused round to round: the judge's `proposals` and the bad cells it
/// placed nothing for (`unplaced`); a round's queue (`keyed`, the Morton keys),
/// the `killed` stamp per row, and a wave's `members`, their copies (`wave`),
/// the cell holding each point (`seeds`), the floods' `verdicts`, the
/// small `cavities` and which the shrink cut (`shrunk`), the rows the
/// restoration reads (`seeded`), the queue's `lanes` and each member's lane
/// (`member_lanes`); the election's
/// `claim_offsets`, `claims`, the verdict per claim (`lost`), where each
/// proposal is `standing`, a pass's `winners` and the `admitted`; per
/// insertion its `fresh` row prefix and the rows the record did not hold
/// (`unrecorded`); the proposals whose points died (`dead`), the cells left
/// spent (`spent`, `kept_spent` the next), the next round's carrier
/// (`dirty`) and the claim per row that carried it into either
/// (`claimed`), the closure's
/// `queue`, the `round` the stamps read, which only advances, and the
/// `blocks` the restoration's regions are, the scratch they are split on
/// (`block_ids`) and whether they are stated (`partitioned`); the feature
/// each wave member encroached (`features`), the round's, in level and key
/// order once its waves end (`encroached`), the walls an alone cavity met
/// (`walls`), the proposals a split feature had killed (`revived`), every
/// site's insertion radius (`radii`) and a wave member's (`wave_radii`), the
/// features retired below the floor, sorted (`retired`), the floor's square
/// (`floor2`), the corners' protecting balls (`balls`), per segment end
/// whether a facet turns acutely there (`acute_ends`, stated on
/// `rim_ends`), the features a ball refused for their encroacher
/// (`balled`, sorted), and
/// a feature split's windings (`wound`) and edge `star`, and the sites an
/// alone insertion's cavity holds, each once (`cavity_sites`, by the
/// `seen_stamp` each site holds in `seen`). `refines_surface`,
/// the owner's to ask, lets the rounds split the constraint features their
/// points encroach; without it a proposal beyond a wall dies, and nothing
/// of the features, the radii or the balls is read. `restores` is whether the
/// sizing's rounds restore the Delaunay property between them
/// (@ref tf::tet_mesh_config::restore_between_rounds). `sized`, the owner's
/// to ask, runs the size path's rounds on the `band` before the quality
/// rounds, which `qualified` false leaves out.
/// One run of a round's queue: its positions `[next, end)` still to take,
/// the proposal a wave `returned` to it (`-1` none), and what a wave's
/// assembly `taken` from it and `skipped`.
template <typename Index> struct tet_refinement_lane {
  std::size_t next;
  std::size_t end;
  Index returned;
  Index taken;
  std::size_t skipped;
};

template <typename Index, typename Coord> struct tet_refinement_workspace {
  tf::buffer<tet_refinement_proposal<Index, Coord>> proposals;
  tf::buffer<Index> unplaced;
  tf::buffer<tet_appended_key<Index>> keyed;
  tf::buffer<std::uint32_t> killed;
  tf::buffer<Index> members;
  tf::buffer<tet_refinement_proposal<Index, Coord>> wave;
  tf::buffer<Index> seeds;
  tf::buffer<tet_flood_verdict> verdicts;
  tf::buffer<char> shrunk;
  tf::buffer<std::uint32_t> seeded;
  tet_refinement_cavities<Index> cavities;
  tf::buffer<tet_refinement_lane<Index>> lanes;
  tf::buffer<Index> member_lanes;
  tf::buffer<Index> claim_offsets;
  tf::buffer<tet_election_record<Index>> claims;
  tf::buffer<std::uint8_t> lost;
  tf::buffer<tet_election_standing> standing;
  tf::buffer<Index> winners;
  tf::buffer<Index> admitted;
  tf::buffer<Index> fresh;
  tf::buffer<Index> unrecorded;
  tf::buffer<Index> dirty;
  tf::buffer<std::uint32_t> claimed;
  tf::buffer<char> dead;
  tf::buffer<Index> spent;
  tf::buffer<Index> kept_spent;
  tf::buffer<Index> queue;
  std::uint32_t round = 0;
  tet_site_blocks<Index, Coord> blocks;
  tf::buffer<Index> block_ids;
  tf::buffer<tet_refinement_feature<Index, Coord>> features;
  tf::buffer<tet_refinement_feature<Index, Coord>> encroached;
  tf::buffer<Index> walls;
  tf::buffer<Index> revived;
  tf::buffer<tet_insertion_radius<Index>> radii;
  tf::buffer<double> wave_radii;
  tf::buffer<tet_refinement_feature<Index, Coord>> retired;
  double floor2 = 0;
  tf::buffer<double> balls;
  tf::buffer<char> acute_ends;
  tf::buffer<tet_rim_end<Index>> rim_ends;
  tf::buffer<tet_refinement_feature<Index, Coord>> balled;
  tf::buffer<int> wound;
  tf::buffer<Index> cavity_sites;
  tf::buffer<std::uint32_t> seen;
  std::uint32_t seen_stamp = 0;
  tet_edge_star<Index> star;
  bool partitioned = false;
  bool refines_surface = false;
  bool sized = false;
  bool restores = false;
  bool qualified = true;
  tet_band_workspace<Index, Coord> band;
};

} // namespace tf::topology::cdt::dt3
