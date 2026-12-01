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
#include <algorithm>
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Per triangle of `facet` and per side `e`, running from its corner `e` to
/// `e + 1`, the triangle across it, `-1` where none is: the sides sorted by
/// their two sites, equal neighbours paired. A side three triangles of a
/// stack share pairs two of them. `sides` is the caller's scratch.
/// O(T log T).
template <typename Facet, typename Index>
auto make_tet_facet_adjacency(const Facet &facet,
                              tf::buffer<std::array<Index, 3>> &across,
                              tf::buffer<std::array<Index, 4>> &sides) -> void {
  const std::size_t n = facet.size();
  across.allocate(n);
  sides.allocate(3 * n);
  for (std::size_t t = 0; t < n; ++t)
    for (std::size_t e = 0; e < 3; ++e) {
      const Index a = Index(facet[t][e]),
                  b = Index(facet[t][e == 2 ? 0 : e + 1]);
      across[t][e] = Index(-1);
      sides[3 * t + e] = {std::min(a, b), std::max(a, b), Index(t), Index(e)};
    }
  std::sort(sides.begin(), sides.end());
  for (std::size_t i = 0; i + 1 < sides.size();) {
    const auto &x = sides[i], &y = sides[i + 1];
    if (x[0] == y[0] && x[1] == y[1]) {
      across[std::size_t(x[2])][std::size_t(x[3])] = y[2];
      across[std::size_t(y[2])][std::size_t(y[3])] = x[2];
      i += 2;
      continue;
    }
    ++i;
  }
}

} // namespace tf::topology::cdt::dt3
