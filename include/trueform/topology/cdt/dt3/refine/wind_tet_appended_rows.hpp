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
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_state.hpp"
#include <cstddef>
#include <limits>

namespace tf::topology::cdt::dt3 {

/// Grow `winding`, stated over its first `known` rows of `owner`, over the
/// rows appended past them. A flip rewrites only rows of its own ring, each
/// on the side of every protected facet it stood on — an in-facet flip
/// (@ref flip_tet_facet_edge) too — so every row below `known` keeps its
/// winding,
/// and an appended row lies in the region of every cell it meets across an
/// unprotected facet: it takes its winding from the first the closure over
/// those facets reaches, walked from the appended rows meeting a row below
/// `known`, in row order. An appended row no closure reaches holds none.
/// O(the appended rows).
template <typename Owner, typename Index>
auto wind_tet_appended_rows(const Owner &owner, tf::buffer<int> &winding,
                            std::size_t known, tf::buffer<Index> &queue)
    -> void {
  const std::size_t rows = owner._corners.size();
  if (rows <= known)
    return;
  const int unknown = std::numeric_limits<int>::min();
  winding.reallocate(rows);
  tf::parallel_fill(tf::drop(winding, known), unknown);
  queue.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(known, rows), queue,
      [&owner, &winding, known](std::size_t row, auto &out) {
        if (owner._states[row] != tet_state::live)
          return;
        for (std::size_t slot = 0; slot < 4; ++slot) {
          const auto beyond = std::size_t(owner._neighbors[row][slot]);
          if (beyond >= known ||
              tet_facet_is_protected(owner, Index(row), slot))
            continue;
          winding[row] = winding[beyond];
          out.push_back(Index(row));
          return;
        }
      },
      tf::checked);
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const auto row = std::size_t(queue[head]);
    for (std::size_t slot = 0; slot < 4; ++slot) {
      const auto beyond = std::size_t(owner._neighbors[row][slot]);
      if (beyond < known || beyond >= rows || winding[beyond] != unknown ||
          owner._states[beyond] != tet_state::live ||
          tet_facet_is_protected(owner, Index(row), slot))
        continue;
      winding[beyond] = winding[row];
      queue.push_back(Index(beyond));
    }
  }
}

} // namespace tf::topology::cdt::dt3
