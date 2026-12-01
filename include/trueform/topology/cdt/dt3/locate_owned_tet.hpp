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
#include "./step_tet_walk.hpp"

namespace tf::topology::cdt::dt3 {

/// Walk from `hint` to the cell holding `site`, every cell entered as the
/// ownership `own` admits it: its `start`, each `step`, and the cell the walk
/// ends in held by `stand`. `-1` where the ownership refuses. Neighbours of a
/// live cell are live, so only the start can meet a dead row.
template <typename Owner, typename Ownership>
auto locate_owned_tet(const Owner &owner, const Ownership &own,
                      typename Owner::index_type site,
                      typename Owner::index_type hint) ->
    typename Owner::index_type {
  using Index = typename Owner::index_type;
  Index cell = own.start(hint);
  if (cell < 0)
    return -1;
  Index previous = Owner::none;
  for (;;) {
    const auto next = step_tet_walk(owner, cell, previous, site);
    if (next == Owner::none) {
      own.stand(cell);
      return cell;
    }
    if (!own.step(cell, next))
      return -1;
    previous = cell;
    cell = next;
  }
}

} // namespace tf::topology::cdt::dt3
