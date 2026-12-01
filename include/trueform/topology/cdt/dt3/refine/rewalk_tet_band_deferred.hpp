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
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../step_tet_walk.hpp"
#include "../tet_state.hpp"
#include "./tet_band_workspace.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The barrier of a pass for its points: the deferred, in the pass's order,
/// are the next pass's `deferred`, each walking again toward its staged site
/// from where it stood, else from a cell a stream of the pass wrote last.
/// The complex between passes need not be one a straight walk is proven on,
/// so the walk is bounded and a point keeps the cell it reached.
template <typename Owner>
auto rewalk_tet_band_deferred(
    const Owner &owner,
    tet_band_workspace<typename Owner::index_type, typename Owner::coord_type>
        &band,
    std::size_t first, std::size_t base) -> void {
  using Index = typename Owner::index_type;
  band.deferred.clear();
  tf::sequenced_generate(
      tf::make_sequence_range(band.order.size()), band.deferred,
      [&band](std::size_t i, auto &out) {
        if (band.deferred_at[i])
          out.push_back(std::size_t(band.order[i].p));
      },
      tf::checked);
  const auto live = [&owner](Index cell) {
    return cell >= 0 && owner._states[std::size_t(cell)] != tet_state::dead;
  };
  Index fallback = owner._hint;
  for (std::size_t r = base; r < band.streams.size(); ++r)
    if (live(band.streams[r].hint)) {
      fallback = band.streams[r].hint;
      break;
    }
  tf::parallel_for_each(
      tf::make_sequence_range(band.deferred.size()),
      [&](std::size_t i) {
        const std::size_t j = band.deferred[i];
        Index cell = live(band.start[j]) ? band.start[j] : fallback;
        if (!live(cell))
          return;
        Index previous = Owner::none;
        for (std::size_t step = 0; step < (1u << 16); ++step) {
          const Index to =
              step_tet_walk(owner, cell, previous, Index(first + j));
          if (to == Owner::none)
            break;
          previous = cell;
          cell = to;
        }
        band.start[j] = cell;
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
