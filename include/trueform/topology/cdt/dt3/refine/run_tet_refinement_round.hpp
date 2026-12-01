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
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/range.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/mapped_range.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../clear_tet_written_rows.hpp"
#include "../measure_tet_site_domain.hpp"
#include "../recovery/tet_kept_rows.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_appended_key.hpp"
#include "../tet_execution_tuning.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_site_morton_key.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "../walk_straight_tet.hpp"
#include "./close_tet_refinement_round.hpp"
#include "./elect_tet_proposals.hpp"
#include "./flood_tet_proposal_cavities.hpp"
#include "./gate_tet_proposal_cavity.hpp"
#include "./grow_tet_insertion_radii.hpp"
#include "./insert_tet_proposal_alone.hpp"
#include "./insert_tet_proposals.hpp"
#include "./locate_tet_proposals.hpp"
#include "./split_tet_round_features.hpp"
#include "./state_tet_site_blocks.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_refinement_census.hpp"
#include "./tet_refinement_workspace.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tbb/parallel_sort.h>
#include <thread>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// ONE ROUND on the proposals `work.proposals` holds, inside the cells
/// `winding` keeps, its work proportional to what it admits. THE QUEUE: the
/// proposals in the Morton order of their points over their own domain
/// (@ref tet_site_morton_key), priority breaking ties, cut into
/// @ref tet_execution_tuning::refinement_wave_per_thread runs per hardware
/// thread, the lanes. A WAVE takes from every lane the proposal an earlier
/// wave returned to it, else its next whose judged cell no insertion of the
/// round has killed — one stamp read each, a killed one `skipped` — so its
/// members stand apart in space; locates each point
/// (@ref locate_tet_proposals) and floods its whole cavity read-only in
/// parallel (@ref flood_tet_proposal_cavities). The wave's cavities are
/// elected into a canonical maximal independent set
/// (@ref elect_tet_proposals), the elected written beside each other
/// (@ref insert_tet_proposals) and their cavities' rows stamped killed, and
/// the small ones passed over return to their lanes; a cavity past
/// @ref tet_execution_tuning::refinement_wave_cavity_bound cells is then
/// inserted alone, in wave order, while its cell stands
/// (@ref insert_tet_proposal_alone). When the queue drains the features the
/// round met split (@ref split_tet_round_features) and the round closes
/// (@ref close_tet_refinement_round).
/// The queue's order is a function of the points, a wave's members of that
/// order and the kills, and its election of the wave and the complex, so the
/// round is the same at any worker count. The regions the restoration sweeps
/// are stated once by position over the sites (@ref state_tet_site_blocks). The
/// census counts the round. Returns the sites admitted, `inserted` false where
/// an insertion refused for capacity.
template <typename Owner, typename Coord>
auto run_tet_refinement_round(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t site_budget,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work,
    tet_refinement_census &census, bool &inserted, bool whole = false)
    -> std::size_t {
  using Index = typename Owner::index_type;
  using Tuning = tet_execution_tuning;
  inserted = true;
  const std::uint32_t round = ++work.round;
  const std::size_t pieces_at_start = recovery.subsegments.size();
  const auto &proposals = work.proposals;
  census.proposals += proposals.size();
  if (!work.partitioned) {
    state_tet_site_blocks(owner, recovery, work.blocks, work.block_ids);
    work.partitioned = true;
  }
  auto &killed = work.killed;
  auto &dead = work.dead;
  dead.allocate(proposals.size());
  tf::parallel_fill(dead, char(0));
  {
    const std::size_t known = killed.size();
    const auto rows = std::size_t(owner._corners.size());
    if (known < rows) {
      killed.reallocate(rows);
      tf::parallel_fill(tf::drop(killed, known), std::uint32_t(0));
    }
  }
  // the queue
  auto &keyed = work.keyed;
  keyed.allocate(proposals.size());
  if (proposals.size()) {
    const auto floors = tf::make_mapped_range(
        proposals, [](const auto &proposal) { return proposal.point.floor; });
    const auto domain =
        measure_tet_site_domain<true, typename Owner::coord_type>(floors);
    const auto shift = tet_site_morton_shift(domain);
    tf::parallel_for_each(
        tf::make_sequence_range(proposals.size()),
        [&keyed, &floors, &domain, shift](std::size_t p) {
          keyed[p] = {tet_site_morton_key(floors[p], domain, shift), Index(p)};
        },
        tf::checked);
  }
  tbb::parallel_sort(keyed.begin(), keyed.end(),
                     [&proposals](const tet_appended_key<Index> &x,
                                  const tet_appended_key<Index> &y) {
                       if (x.key != y.key)
                         return x.key < y.key;
                       return proposals[std::size_t(x.site)].priority <
                              proposals[std::size_t(y.site)].priority;
                     });
  const std::size_t width =
      std::max<std::size_t>(1, std::thread::hardware_concurrency()) *
      Tuning::refinement_wave_per_thread;
  const auto alive = [&killed, round](Index cell) {
    return std::size_t(cell) >= killed.size() ||
           killed[std::size_t(cell)] != round;
  };
  clear_tet_written_rows(owner);
  owner._record_written = true;
  auto &members = work.members;
  auto &lanes = work.lanes;
  auto &wave = work.wave;
  // the queue cut into `width` runs of the order, each a lane: a wave takes
  // the head of every lane, so its members stand apart in space
  const std::size_t n_lanes = std::min(width, keyed.size());
  lanes.allocate(n_lanes);
  for (std::size_t l = 0; l < n_lanes; ++l)
    lanes[l] = {keyed.size() * l / n_lanes, keyed.size() * (l + 1) / n_lanes,
                Index(-1), Index(-1), 0};
  std::size_t admitted = 0;
  for (;;) {
    if (tet_site_count(owner) >= site_budget)
      break;
    // the wave: each lane's returned proposal, else its next alive one
    tf::parallel_for_each(lanes, [&](tet_refinement_lane<Index> &lane) {
      lane.taken = Index(-1);
      lane.skipped = 0;
      if (lane.returned >= 0) {
        const Index p = lane.returned;
        lane.returned = Index(-1);
        if (alive(proposals[std::size_t(p)].cell)) {
          lane.taken = p;
          return;
        }
        ++lane.skipped;
      }
      while (lane.next < lane.end) {
        const Index p = keyed[lane.next++].site;
        if (alive(proposals[std::size_t(p)].cell)) {
          lane.taken = p;
          return;
        }
        ++lane.skipped;
      }
    });
    members.clear();
    work.member_lanes.clear();
    tf::sequenced_generate(
        tf::make_sequence_range(n_lanes), std::tie(members, work.member_lanes),
        [&lanes](std::size_t l, auto &out) {
          if (lanes[l].taken >= 0) {
            std::get<0>(out).push_back(lanes[l].taken);
            std::get<1>(out).push_back(Index(l));
          }
        },
        tf::checked);
    for (const auto &lane : lanes)
      census.skipped += lane.skipped;
    if (!members.size())
      break;
    ++census.waves;
    wave.allocate(members.size());
    tf::parallel_for_each(
        tf::make_sequence_range(members.size()),
        [&wave, &members, &proposals](std::size_t i) {
          wave[i] = proposals[std::size_t(members[i])];
        },
        tf::checked);
    locate_tet_proposals(owner, wave, winding, work.seeds);
    const auto tally = flood_tet_proposal_cavities(
        owner, wave, work.seeds, owner._next_name,
        Tuning::refinement_wave_cavity_bound, work.refines_surface, recovery,
        work.radii, work.cavities, work.verdicts, work.shrunk, work.features,
        work.wave_radii);
    census.floods += wave.size();
    census.died += tally.died;
    census.crowded += tally.crowded;
    tf::parallel_for_each(
        tf::make_sequence_range(wave.size()),
        [&](std::size_t i) {
          if (work.verdicts[i] == tet_flood_verdict::died ||
              work.verdicts[i] == tet_flood_verdict::encroached ||
              work.verdicts[i] == tet_flood_verdict::crowded)
            dead[std::size_t(members[i])] = 1;
        },
        tf::checked);
    // a point within a feature's ball dies, and the feature is the round's
    for (std::size_t i = 0; i < wave.size(); ++i)
      if (work.verdicts[i] == tet_flood_verdict::encroached) {
        work.encroached.push_back(work.features[i]);
        work.encroached.back().proposal = members[i];
        ++census.encroached;
      }
    elect_tet_proposals(wave, work.cavities, work.verdicts, work.claim_offsets,
                        work.claims, work.lost, work.standing, work.winners,
                        work.admitted);
    const std::size_t sites = tet_site_count(owner);
    const std::size_t room = site_budget > sites ? site_budget - sites : 0;
    if (work.admitted.size() > room)
      work.admitted.erase_till_end(work.admitted.begin() +
                                   std::ptrdiff_t(room));
    // the elected cavities' rows are killed before their stars take them
    {
      const auto &offsets = work.cavities.cells.offsets_buffer();
      const auto &cells = work.cavities.cells.data_buffer();
      tf::parallel_for_each(
          work.admitted,
          [&](Index p) {
            for (auto c = offsets[std::size_t(p)];
                 c < offsets[std::size_t(p) + 1]; ++c)
              killed[std::size_t(cells[std::size_t(c)])] = round;
          },
          tf::checked);
    }
    const std::size_t first_site = tet_site_count(owner);
    if (!insert_tet_proposals(owner, wave, work.cavities, work.admitted,
                              winding, work.fresh, work.unrecorded,
                              recovery.site_patches, work.blocks, work.shrunk,
                              round, work.seeded)) {
      inserted = false;
      break;
    }
    admitted += work.admitted.size();
    // every inserted point carries its radius
    if (work.refines_surface) {
      grow_tet_insertion_radii(owner, work.radii);
      tf::parallel_for_each(
          tf::make_sequence_range(work.admitted.size()),
          [&](std::size_t k) {
            work.radii[first_site + k] = {
                work.wave_radii[std::size_t(work.admitted[k])], Index(-1),
                tet_site_carrier::interior};
          },
          tf::checked);
    }
    {
      const std::size_t known = killed.size();
      const auto rows = std::size_t(owner._corners.size());
      if (known < rows) {
        killed.reallocate(rows);
        tf::parallel_fill(tf::drop(killed, known), std::uint32_t(0));
      }
    }
    // a cavity past the bound is inserted alone, after the elected, while
    // its cell stands; the small the election passed over return
    bool refused = false;
    std::size_t a = 0;
    for (std::size_t i = 0; i < wave.size() && !refused; ++i) {
      if (a < work.admitted.size() && std::size_t(work.admitted[a]) == i) {
        ++a;
        continue;
      }
      if (work.verdicts[i] == tet_flood_verdict::small) {
        lanes[std::size_t(work.member_lanes[i])].returned = members[i];
        continue;
      }
      if (work.verdicts[i] != tet_flood_verdict::big ||
          tet_site_count(owner) >= site_budget || !alive(wave[i].cell))
        continue;
      const Index seed = walk_straight_tet(owner, wave[i].point, wave[i].cell);
      if (std::size_t(seed) >= winding.size() ||
          owner._corners[std::size_t(seed)][3] == Owner::infinite ||
          winding[std::size_t(seed)] <= 0)
        continue;
      // the whole cavity is read by the bulk path's policy before its star
      const auto gate = [&](const auto &cavity, const auto &boundary) {
        if (!work.refines_surface)
          return true;
        auto &walls = work.walls;
        walls.clear();
        for (const Index ticket : boundary)
          if (tet_facet_is_protected(owner, Index(std::size_t(ticket) / 4),
                                     std::size_t(ticket) % 4))
            walls.push_back(ticket);
        // the cavity's sites, each once
        auto &seen = work.seen;
        if (seen.size() < tet_site_count(owner)) {
          const std::size_t known = seen.size();
          seen.reallocate(tet_site_count(owner));
          tf::parallel_fill(tf::drop(seen, known), std::uint32_t(0));
        }
        if (!++work.seen_stamp) {
          tf::parallel_fill(seen, std::uint32_t(0));
          work.seen_stamp = 1;
        }
        auto &sites = work.cavity_sites;
        sites.clear();
        for (const Index cell : cavity)
          for (const Index site : owner._corners[std::size_t(cell)])
            if (site != Owner::infinite &&
                seen[std::size_t(site)] != work.seen_stamp) {
              seen[std::size_t(site)] = work.seen_stamp;
              sites.push_back(site);
            }
        auto &feature = work.features[i];
        const auto verdict = gate_tet_proposal_cavity(
            owner, recovery, work.radii, wave[i],
            std::array<decltype(tf::make_range(sites)), 1>{
                tf::make_range(sites)},
            walls, feature, work.wave_radii[i]);
        if (verdict == tet_flood_verdict::small)
          return true;
        dead[std::size_t(members[i])] = 1;
        if (verdict == tet_flood_verdict::crowded) {
          ++census.crowded;
          return false;
        }
        work.encroached.push_back(feature);
        work.encroached.back().proposal = members[i];
        ++census.encroached;
        return false;
      };
      const auto result = insert_tet_proposal_alone(
          owner, wave[i], seed, winding, recovery.site_patches, work.blocks,
          round, killed, work.seeded, gate);
      refused = result == tet_alone_insertion::capacity;
      if (result == tet_alone_insertion::placed) {
        ++admitted;
        ++census.serial;
        if (work.refines_surface) {
          grow_tet_insertion_radii(owner, work.radii);
          work.radii[tet_site_count(owner) - 1] = {
              work.wave_radii[i], Index(-1), tet_site_carrier::interior};
        }
      }
    }
    if (refused) {
      inserted = false;
      break;
    }
  }
  // the features the round met split before it restores
  if (inserted && work.refines_surface)
    admitted +=
        split_tet_round_features(owner, winding, recovery, site_budget, work,
                                 census, dead, whole, pieces_at_start);
  // the quality rounds write no carrier head: every row they wrote stands in
  // the record
  close_tet_refinement_round(
      owner, winding, recovery, work, census, round, admitted, 0,
      proposals.size(),
      [&proposals](std::size_t p) { return proposals[p].cell; }, dead, true);
  return admitted;
}

} // namespace tf::topology::cdt::dt3
