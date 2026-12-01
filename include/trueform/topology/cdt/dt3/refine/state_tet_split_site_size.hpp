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
#include "../tet_site_position.hpp"
#include <algorithm>
#include <array>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// THE SIZE A MINTED SITE CARRIES in the size path's lane: the mean of the
/// sizes of the sites its feature joins — a segment piece's two ends, a
/// facet's three corners — which is the size law's reading on that feature.
/// The lane states every site standing when the stage begins (@ref
/// measure_tet_site_sizes) and the band's own points, and it is grown here to
/// hold the site the split minted. The sites of a feature are stated before
/// it is split, so the mean is read off stated sizes. Nothing where the lane
/// is not the size path's. O(1).
template <typename Owner, typename Index>
auto state_tet_split_site_size(const Owner &owner, Index site,
                               const std::array<Index, 3> &feature,
                               tf::buffer<double> &sizes) -> void {
  if (!sizes.size() || site < 0)
    return;
  double sum = 0;
  std::size_t held = 0;
  for (const Index corner : feature)
    if (corner >= 0 && std::size_t(corner) < sizes.size()) {
      sum += sizes[std::size_t(corner)];
      ++held;
    }
  const std::size_t sites = tet_site_count(owner);
  if (sizes.size() < sites) {
    const std::size_t known = sizes.size();
    sizes.reallocate(sites);
    std::fill(sizes.begin() + std::ptrdiff_t(known), sizes.end(), 0.0);
  }
  if (held && std::size_t(site) < sizes.size())
    sizes[std::size_t(site)] = sum / double(held);
}

} // namespace tf::topology::cdt::dt3
