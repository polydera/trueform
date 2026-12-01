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
#include "../../../../exact/meta.hpp"
#include "../tet_deep_lattice.hpp"
#include "../tet_deepest_of.hpp"
#include "../tet_position.hpp"
#include "../tet_with_sites.hpp"
#include "../tetrahedralization_owner.hpp"
#include "./tet_segment_point.hpp"
#include "./tet_segment_recovery.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tf::topology::cdt::dt3 {

/// Whether `site` is an end of row `k`'s segment at an acute corner, read
/// only where `k` is the segment's first or last row.
template <typename Index, typename Coord>
auto tet_subsegment_acute_end(
    const tet_segment_recovery<Index, Coord> &recovery, Index k, Index site)
    -> bool {
  const auto segment =
      std::size_t(recovery.subsegments[std::size_t(k)].segment);
  if (recovery.first[segment] != k && recovery.last[segment] != k)
    return false;
  const auto &ends = recovery.ends;
  const auto at = std::lower_bound(
      ends.begin(), ends.end(), site,
      [](const auto &end, Index value) { return end.site < value; });
  return at != ends.end() && at->site == site &&
         bool(recovery.acute[std::size_t(at - ends.begin())]);
}

/// The numerator strictly inside row `row` nearest the fraction `t` of the
/// way along it, the row framed with at least one numerator inside.
template <typename Row>
auto tet_subsegment_split_numerator(const Row &row, double t) -> std::int64_t {
  return std::min(
      row.n1 - 1,
      std::max(row.n0 + 1, row.n0 + std::int64_t(std::llround(
                                        t * double(row.n1 - row.n0)))));
}

/// The position at `numerator / 2^bits` along the segment from `from` to
/// `to`, minted where it stands (@ref tet_segment_point).
template <typename Index, typename Coord, typename Int>
auto mint_tet_segment_split(
    const tetrahedralization_owner<Index, Coord, Int> &owner, Index from,
    Index to, std::int64_t numerator, int bits) -> tet_position<Coord> {
  return tet_with_sites(
      owner, tet_deepest_of(owner, from, to), [&](const auto &sites) {
        using lattice = typename std::decay_t<decltype(sites)>::int_type;
        return tet_minted_position<Coord>(
            tet_segment_point<typename tf::exact::meta<lattice>::T2>(
                sites[std::size_t(from)].pt, sites[std::size_t(to)].pt,
                numerator, bits),
            0, sites.depth + bits);
      });
}

/// Whether a split standing at `position` is admitted: on the frame, or
/// below it where `recovery.deepens`, as deep as the owner's deep lattice
/// admits (@ref tet_deep_lattice).
template <typename Int, typename Index, typename Coord>
auto tet_segment_split_admitted(
    const tet_segment_recovery<Index, Coord> &recovery,
    const tet_position<Coord> &position) -> bool {
  return !position.depth ||
         (recovery.deepens &&
          position.depth <= tet_deep_lattice<Int, Coord>::cap);
}

} // namespace tf::topology::cdt::dt3
