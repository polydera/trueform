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
#include "../advance_tet_name.hpp"
#include "../state_tet_deep_site.hpp"
#include "../tet_position.hpp"
#include "../tet_site_position.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// A site a serial insertion staged: its slot, the input it names and
/// whether it took a patch.
template <typename Index> struct tet_staged_site {
  Index site;
  std::size_t input;
  bool patched;
};

/// Stage a fresh site at `point` on `owner`, named by its counter, its
/// patch that of the corner `anchor` of the cell holding it where `patches`
/// names every site.
template <typename Owner>
auto stage_tet_refinement_site(
    Owner &owner, const tet_position<typename Owner::coord_type> &point,
    typename Owner::index_type anchor,
    tf::buffer<typename Owner::index_type> &patches)
    -> tet_staged_site<typename Owner::index_type> {
  using Index = typename Owner::index_type;
  const Index site = Index(tet_site_count(owner));
  const Index name = Index(owner._next_name);
  const std::size_t input = owner._index_map.f().size();
  owner._floors.push_back({name, point.floor});
  state_tet_deep_site(owner, name, point);
  owner._next_name = advance_tet_name(owner._next_name, name);
  owner._index_map.f().push_back(site);
  owner._index_map.kept_ids().push_back(Index(input));
  const bool patched = patches.size() == std::size_t(site);
  if (patched)
    patches.push_back(std::size_t(anchor) < patches.size()
                          ? patches[std::size_t(anchor)]
                          : Index(-1));
  if (owner._record_site_cells)
    owner._site_cells.resize(tet_site_count(owner), Owner::none);
  owner._canonical = false;
  return {site, input, patched};
}

/// Give a staged site back: its input names no site.
template <typename Owner>
auto unstage_tet_refinement_site(
    Owner &owner, const tet_staged_site<typename Owner::index_type> &staged,
    tf::buffer<typename Owner::index_type> &patches) -> void {
  owner._floors.allocate(std::size_t(staged.site));
  owner._index_map.f()[staged.input] = Owner::none;
  owner._index_map.kept_ids().allocate(std::size_t(staged.site));
  if (staged.patched)
    patches.allocate(std::size_t(staged.site));
  if (owner._record_site_cells)
    owner._site_cells.resize(std::size_t(staged.site), Owner::none);
}

} // namespace tf::topology::cdt::dt3
