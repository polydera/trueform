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
#include "../../core/algorithm/mask_to_map.hpp"
#include "../../core/algorithm/parallel_fill.hpp"
#include "../../core/algorithm/parallel_for_each.hpp"
#include "../../core/buffer.hpp"
#include "../../core/checked.hpp"
#include "../../core/views/sequence_range.hpp"
#include "../../topology/cdt/dt3/tet_site_position.hpp"
#include <cstddef>

namespace tf::tetmesh {

/// Number the sites `used` names by the input each stands for, in input
/// order, into `point_of`, `-1` for none, and return their count: a site
/// stands for the input `owner`'s index map keeps for it, so the build's
/// points come first in their order and every site appended later follows in
/// the order it was appended. `marks` and `by_input` are the caller's scratch.
/// Two parallel passes and the one prefix over the inputs: each site is
/// reached once more, through the input its index map keeps for it.
template <typename Index, typename Owner>
auto number_tet_sites_by_input(const Owner &owner, const tf::buffer<char> &used,
                               tf::buffer<char> &marks,
                               tf::buffer<Index> &by_input,
                               tf::buffer<Index> &point_of) -> Index {
  const auto &kept = owner._index_map.kept_ids();
  const std::size_t n_inputs = owner._index_map.f().size();
  const std::size_t n_sites = tf::topology::cdt::dt3::tet_site_count(owner);
  marks.allocate(n_inputs);
  tf::parallel_fill(marks, char(0));
  tf::parallel_for_each(
      tf::make_sequence_range(n_sites),
      [&marks, &kept, &used](std::size_t site) {
        if (used[site])
          marks[std::size_t(kept[site])] = 1;
      },
      tf::checked);
  by_input.allocate(n_inputs);
  const Index next = tf::mask_to_map(marks, by_input, Index(-1));
  tf::parallel_for_each(
      tf::make_sequence_range(n_sites),
      [&point_of, &by_input, &kept, &used](std::size_t site) {
        point_of[site] =
            used[site] ? by_input[std::size_t(kept[site])] : Index(-1);
      },
      tf::checked);
  return next;
}

} // namespace tf::tetmesh
