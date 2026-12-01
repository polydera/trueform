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
#include "./tet_facet_owner.hpp"
#include "./tet_round_state.hpp"
#include <array>

namespace tf::topology::cdt::dt3 {

/// State `face` into the stack of the shared facet `key` with the `layers` of
/// it the facet covers: the row waits for the merge that ends the pass
/// (@ref merge_tet_shared_owners), where a row the face holds already takes
/// the layers stated last. WHILE A ROUND RUNS THE ROW IS THE REGION'S OWN
/// (@ref tet_round_state), handed to the merge at the barrier in region
/// order.
template <typename Owner, typename Index>
auto share_tet_facet(Owner &owner,
                     const std::array<typename Owner::index_type, 3> &key,
                     typename Owner::index_type face,
                     typename Owner::index_type layers,
                     tet_round_state<Index> &round) -> void {
  const tet_facet_owner<typename Owner::index_type> row{key, face, layers};
  if (round.open())
    round.shared.push_back(row);
  else
    owner._shared_pending.push_back(row);
}

/// The same outside a round, where the statement is the one task's.
template <typename Owner>
auto share_tet_facet(Owner &owner,
                     const std::array<typename Owner::index_type, 3> &key,
                     typename Owner::index_type face,
                     typename Owner::index_type layers = 1) -> void {
  tet_round_state<typename Owner::index_type> closed;
  share_tet_facet(owner, key, face, layers, closed);
}

} // namespace tf::topology::cdt::dt3
