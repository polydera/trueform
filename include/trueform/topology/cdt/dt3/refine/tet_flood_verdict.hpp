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
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// What a bounded flood of a proposal's cavity found: a `small` cavity, held
/// whole under the bound; a `big` one, which reached it; one whose point
/// `encroached` a constraint feature (@ref find_tet_encroached_feature); one
/// whose point a site's insertion radius holds, `crowded`
/// (@ref tet_point_is_crowded); or one that `died` — its point beyond a wall
/// it does not encroach, the cavity wrapped, emptied, or dropping a site.
enum class tet_flood_verdict : std::uint8_t {
  small,
  big,
  encroached,
  crowded,
  died
};

/// The proposals of one round by their floods' verdicts.
struct tet_flood_tally {
  std::size_t small = 0;
  std::size_t big = 0;
  std::size_t died = 0;
  std::size_t crowded = 0;
};

} // namespace tf::topology::cdt::dt3
