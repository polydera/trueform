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
#include "../tet_position.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// The levels of a refinement's features, a lower one preempting a higher:
/// a segment's piece, a protected facet, a cell (@ref tet_cell_level).
inline constexpr std::uint8_t tet_segment_level = 0;
inline constexpr std::uint8_t tet_facet_level = 1;
/// No feature.
inline constexpr std::uint8_t tet_no_feature = 0xff;

/// A constraint feature a point encroaches: its `level`, its corners
/// ascending as its `key` (a segment's piece its two ends and `-1`), the
/// encroaching `point`, the round's `proposal` that encroached it (`-1`
/// none), and the existing site that did (`encroacher`, `-1` none). Sorted by
/// level, key and point, a feature's run opens with its least encroacher.
template <typename Index, typename Coord> struct tet_refinement_feature {
  std::uint8_t level = tet_no_feature;
  std::array<Index, 3> key{};
  tet_position<Coord> point{};
  Index proposal = Index(-1);
  Index encroacher = Index(-1);
};

/// What one pass over a round's encroached features did: the proposals
/// that `encroached`, the features it split (`splits`), those it left at a
/// sharp corner (`sharp`), and those no admitted point splits (`unsplit`).
struct tet_feature_tally {
  std::size_t encroached = 0;
  std::size_t splits = 0;
  std::size_t sharp = 0;
  std::size_t unsplit = 0;
  std::size_t crowded = 0;
  std::size_t retired = 0;
  std::size_t balled = 0;
  std::size_t pieces = 0;
  std::size_t subfaces = 0;
};

template <typename Index, typename Coord>
auto operator<(const tet_refinement_feature<Index, Coord> &a,
               const tet_refinement_feature<Index, Coord> &b) -> bool {
  if (std::tie(a.level, a.key) != std::tie(b.level, b.key))
    return std::tie(a.level, a.key) < std::tie(b.level, b.key);
  return (a.point) < (b.point);
}

} // namespace tf::topology::cdt::dt3
