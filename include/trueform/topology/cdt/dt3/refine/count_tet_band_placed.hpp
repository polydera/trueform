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
#include "../../../../core/algorithm/parallel_copy.hpp"
#include "../../../../core/algorithm/reduce.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/drop.hpp"
#include "./tet_band_workspace.hpp"
#include <array>
#include <cstddef>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// The sites a round of the size path placed, its staged slots `[first,
/// first + n)` taking its `placed` flags among the path's `admitted` and
/// what it dropped joining `dropped`.
template <typename Index, typename Coord>
auto count_tet_band_placed(tet_band_workspace<Index, Coord> &band,
                           std::size_t first, std::size_t n) -> std::size_t {
  using count_t = std::array<std::size_t, 1>;
  tf::parallel_copy(band.placed, tf::drop(band.admitted, first - band.first));
  const std::size_t placed = tf::reduce(
      band.placed,
      [](count_t sum, const auto &at) {
        if constexpr (std::is_same_v<std::decay_t<decltype(at)>, count_t>)
          sum[0] += at[0];
        else
          sum[0] += std::size_t(at != 0);
        return sum;
      },
      count_t{0}, tf::checked)[0];
  band.dropped += n - placed;
  return placed;
}

} // namespace tf::topology::cdt::dt3
