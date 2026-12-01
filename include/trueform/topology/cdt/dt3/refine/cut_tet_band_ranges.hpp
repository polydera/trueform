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
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../tet_band_curve.hpp"
#include "../tet_band_key.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tbb/parallel_sort.h>

namespace tf::topology::cdt::dt3 {

/// THE PARTITION of a pass: the `pending` points, staged at `first` on, in
/// `order` along the pass's `curve`, cut into ranges of `width` points each
/// where the key changes (`starts`), each range the arc from its lowest key
/// (`lows`) to the next one's: a site is a range's where its key on the
/// pass's curve falls in that arc, so a range owns the cells whose corners
/// are all its sites. A site's key stands in `keys` under the `pass` that
/// stated it, the pending ones' stated here.
/// O(pending log pending).
template <typename Owner, typename Coord>
auto cut_tet_band_ranges(
    const Owner &owner, std::size_t first,
    const tf::buffer<std::size_t> &pending, const tet_band_curve<Coord> &curve,
    std::uint64_t pass, tf::buffer<std::uint64_t> &keys, std::size_t width,
    tf::buffer<tet_band_key<typename Owner::index_type>> &order,
    tf::buffer<std::size_t> &starts, tf::buffer<std::uint64_t> &lows) -> void {
  using Index = typename Owner::index_type;
  const std::size_t m = pending.size();
  order.allocate(m);
  tf::parallel_for_each(
      tf::make_sequence_range(m),
      [&](std::size_t i) {
        const std::size_t j = pending[i];
        const std::uint64_t stamped =
            curve.stamped(owner._floors[first + j].pt, pass);
        keys[first + j] = stamped;
        order[i] = {stamped & tet_band_curve<Coord>::key_mask, Index(j)};
      },
      tf::checked);
  tbb::parallel_sort(
      order.begin(), order.end(),
      [](const tet_band_key<Index> &x, const tet_band_key<Index> &y) {
        return x.key != y.key ? x.key < y.key : x.p < y.p;
      });
  starts.clear();
  for (std::size_t from = 0; from < m; from += width) {
    std::size_t at = from;
    while (at > 0 && at < m && order[at].key == order[at - 1].key)
      ++at;
    if (at < m && (!starts.size() || at > starts[starts.size() - 1]))
      starts.push_back(at);
  }
  const std::size_t ranges = starts.size();
  lows.allocate(ranges + 1);
  for (std::size_t r = 0; r < ranges; ++r)
    lows[r] = r ? order[starts[r]].key : 0;
  lows[ranges] = ~std::uint64_t(0);
}

} // namespace tf::topology::cdt::dt3
