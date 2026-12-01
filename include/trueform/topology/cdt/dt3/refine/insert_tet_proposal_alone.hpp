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
#include "../advance_tet_name.hpp"
#include "../flood_tet_cavity.hpp"
#include "../star_tet_cavity.hpp"
#include "../state_tet_deep_site.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./tet_refinement_proposal.hpp"
#include "./tet_site_blocks.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// What inserting one proposal alone did.
enum class tet_alone_insertion : std::uint8_t {
  placed,
  dropped,
  gated,
  capacity
};

/// Insert the proposal `proposal`, whose point the cell `seed` holds, alone,
/// by the kernel's own insertion: the barred flood of its cavity from `seed`
/// and its star (@ref flood_tet_cavity, @ref star_tet_cavity). Its site is
/// named by the owner's counter and takes the block its position falls in
/// where `patches` names every site; a cavity that wraps gives the site back,
/// its name spent, and the proposal is `dropped`; one `gate(cavity,
/// boundary)` refuses — the policy the bulk path reads
/// (@ref gate_tet_proposal_cavity), over the whole cavity and its boundary
/// tickets — is given back alike and `gated`; one whose star would pass the
/// owner's rows refuses for `capacity`. The star's rows take the winding
/// of its cavity and are stamped `round` in `seeded` for the restoration,
/// every row its cavity killed is stamped `round` in `killed`,
/// the lanes grown over the rows the star appended. Costs its cavity.
template <typename Owner, typename Gate>
auto insert_tet_proposal_alone(
    Owner &owner,
    const tet_refinement_proposal<typename Owner::index_type,
                                  typename Owner::coord_type> &proposal,
    typename Owner::index_type seed, tf::buffer<int> &winding,
    tf::buffer<typename Owner::index_type> &patches,
    const tet_site_blocks<typename Owner::index_type,
                          typename Owner::coord_type> &blocks,
    std::uint32_t round, tf::buffer<std::uint32_t> &killed,
    tf::buffer<std::uint32_t> &seeded, const Gate &gate)
    -> tet_alone_insertion {
  using Index = typename Owner::index_type;
  const Index site = Index(tet_site_count(owner));
  const Index name = Index(owner._next_name);
  const std::size_t input = owner._index_map.f().size();
  owner._floors.push_back({name, proposal.point.floor});
  state_tet_deep_site(owner, name, proposal.point);
  owner._next_name = advance_tet_name(owner._next_name, name);
  owner._index_map.f().push_back(site);
  owner._index_map.kept_ids().push_back(Index(input));
  const bool patched = patches.size() == std::size_t(site);
  if (patched)
    patches.push_back(blocks.nodes.size()
                          ? tet_site_block_of(blocks, proposal.point.floor)
                          : Index(-1));
  if (owner._record_site_cells)
    owner._site_cells.resize(tet_site_count(owner), Owner::none);
  owner._canonical = false;
  bool stands = flood_tet_cavity(owner, seed, site);
  const bool fits =
      std::size_t(owner._corners.size()) + owner._boundary.size() <=
      std::size_t(Owner::max_tets);
  const bool gated = stands && fits && !gate(owner._cavity, owner._boundary);
  if (stands && (!fits || gated)) {
    for (const Index cell : owner._cavity)
      owner._states[std::size_t(cell)] =
          owner._corners[std::size_t(cell)][3] == Owner::infinite
              ? tet_state::infinite
              : tet_state::live;
    owner._n_dead -= owner._cavity.size();
    stands = false;
  }
  if (!stands) {
    owner._floors.allocate(std::size_t(site));
    owner._index_map.f()[input] = Owner::none;
    owner._index_map.kept_ids().allocate(std::size_t(site));
    if (patched)
      patches.allocate(std::size_t(site));
    if (owner._record_site_cells)
      owner._site_cells.resize(std::size_t(site), Owner::none);
    return !fits   ? tet_alone_insertion::capacity
           : gated ? tet_alone_insertion::gated
                   : tet_alone_insertion::dropped;
  }
  int wound = winding[std::size_t(seed)];
  for (const Index cell : owner._cavity) {
    wound = std::max(wound, winding[std::size_t(cell)]);
    killed[std::size_t(cell)] = round;
  }
  owner._hint = star_tet_cavity(owner, site);
  const auto rows = std::size_t(owner._corners.size());
  // a row the lanes do not reach yet is named by no star until this one:
  // the rows past them stood before, the hull's among them
  if (winding.size() < rows) {
    const std::size_t known = winding.size();
    winding.reallocate(rows);
    tf::parallel_fill(tf::drop(winding, known), 0);
  }
  if (killed.size() < rows) {
    const std::size_t known = killed.size();
    killed.reallocate(rows);
    tf::parallel_fill(tf::drop(killed, known), std::uint32_t(0));
  }
  if (seeded.size() < rows) {
    const std::size_t known = seeded.size();
    seeded.reallocate(rows);
    tf::parallel_fill(tf::drop(seeded, known), std::uint32_t(0));
  }
  for (const Index row : owner._rows) {
    winding[std::size_t(row)] = wound;
    seeded[std::size_t(row)] = round;
  }
  ++owner._stats.insertions;
  return tet_alone_insertion::placed;
}

} // namespace tf::topology::cdt::dt3
