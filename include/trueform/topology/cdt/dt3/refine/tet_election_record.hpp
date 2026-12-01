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
#include "./tet_refinement_priority.hpp"
#include <cstdint>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// One claim of a proposal on a cell its star would write: a cavity cell or
/// a cell one ring past the cavity. `ticket` is the claim's position in the
/// proposal-aligned table the election writes before it sorts, so a verdict
/// read in sorted order is written back where its proposal's block reads it.
template <typename Index> struct tet_election_record {
  Index cell;
  tet_refinement_priority<Index> priority;
  Index proposal;
  Index ticket;
};

/// Where a proposal stands in the election: still `in`, `won`, or `out`.
enum class tet_election_standing : std::uint8_t { in, won, out };

/// The order of the claims: by cell, then by priority, so a cell's run opens
/// with the claims of the proposal that wins it.
template <typename Index>
auto operator<(const tet_election_record<Index> &a,
               const tet_election_record<Index> &b) -> bool {
  if (a.cell != b.cell)
    return a.cell < b.cell;
  if (!(a.priority == b.priority))
    return a.priority < b.priority;
  return std::tie(a.proposal, a.ticket) < std::tie(b.proposal, b.ticket);
}

} // namespace tf::topology::cdt::dt3
