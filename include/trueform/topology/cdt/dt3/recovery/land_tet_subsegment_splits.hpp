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
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "./grow_tet_steiner.hpp"
#include "./split_tet_subsegment.hpp"
#include "./tet_segment_recovery.hpp"
#include "./ticket_tet_subsegment.hpp"
#include "./withdraw_tet_subsegment.hpp"
#include <algorithm>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Land the first `live` of `recovery.splits` into their rows: split `i`
/// whose target `recovery.targets[i]` is not `-1` splits its row into that
/// target at the site `site_of(i)`, a site `minted(i)` says the split
/// placed being marked the recovery's own, and both rows are ticketed at
/// their lower sites and due again. The rows run to `n_rows` and the
/// complex holds `n_sites` sites. O(live) plus the lanes grown.
template <typename Index, typename Coord, typename SiteOf, typename Minted>
auto land_tet_subsegment_splits(tet_segment_recovery<Index, Coord> &recovery,
                                std::size_t live, std::size_t n_rows,
                                std::size_t n_sites, const SiteOf &site_of,
                                const Minted &minted) -> void {
  const auto &splits = recovery.splits;
  const auto &targets = recovery.targets;
  const auto segment_of = [&recovery](const auto &split) {
    return recovery.subsegments[std::size_t(split.subsegment)].segment;
  };
  const std::size_t next_row = n_rows;
  recovery.subsegments.reallocate(next_row);
  recovery.row_links.reallocate(next_row);
  recovery.proposed.reallocate(next_row);
  recovery.minted.reallocate(n_sites - recovery.first_minted);
  grow_tet_steiner(recovery, n_sites);
  tf::parallel_for_each(
      tf::make_sequence_range(live),
      [&recovery, &splits, &targets, &segment_of, &site_of,
       &minted](std::size_t i) {
        if (targets[i] == Index(-1))
          return;
        const auto &split = splits[i];
        const Index site = site_of(i);
        if (minted(i)) {
          recovery.minted[std::size_t(site) - recovery.first_minted] =
              segment_of(split);
          recovery.steiner[std::size_t(site)] = char(1);
        }
        split_tet_subsegment(recovery, split.subsegment, targets[i], site,
                             split.numerator);
      },
      tf::checked);
  for (std::size_t i = 0; i < live; ++i) {
    if (targets[i] == Index(-1))
      continue;
    const Index k = splits[i].subsegment, next = targets[i];
    const auto &head = recovery.subsegments[std::size_t(k)];
    const Index was =
        std::min(head.a, recovery.subsegments[std::size_t(next)].b);
    recovery.revisits.push_back(k);
    recovery.revisits.push_back(next);
    if (std::min(head.a, head.b) != was) {
      withdraw_tet_subsegment(recovery, was, k);
      ticket_tet_subsegment(recovery, k);
    }
    ticket_tet_subsegment(recovery, next);
  }
}

} // namespace tf::topology::cdt::dt3
