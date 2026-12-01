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
#include "../tet_execution_tuning.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// THE LADDER: the bounds of a round's bands over its `n` points in level
/// order, `bands` ascending from zero to `n`. A coarse complex takes a serial
/// prefix of at most @ref tet_execution_tuning::serial_prefix points and
/// bands growing by @ref tet_execution_tuning::band_growth from it, so a band
/// is inserted into a complex its predecessors refined; a `dense` one takes
/// every point in one band.
inline auto make_tet_band_ladder(std::size_t n, bool dense,
                                 tf::buffer<std::size_t> &bands) -> void {
  using Tuning = tet_execution_tuning;
  bands.clear();
  bands.push_back(0);
  if (dense) {
    bands.push_back(n);
    return;
  }
  std::size_t prefix = n;
  while (prefix > Tuning::serial_prefix)
    prefix /= Tuning::band_growth;
  if (prefix)
    bands.push_back(prefix);
  while (bands[bands.size() - 1] < n) {
    const std::size_t last = bands[bands.size() - 1];
    bands.push_back(
        last > n / Tuning::band_growth ? n : last * Tuning::band_growth);
  }
}

} // namespace tf::topology::cdt::dt3
