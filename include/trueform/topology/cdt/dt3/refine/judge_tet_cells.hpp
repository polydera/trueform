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
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../tet_state.hpp"
#include "./tet_cell_verdict.hpp"
#include <cstddef>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// Judge the cells `cells` names of the complex `owner` that are live and
/// that `winding` keeps, positively wound, by `policy`, in parallel: the bad
/// cells it places a point for into `proposals` and the rest into
/// `unplaced`, both in the order `cells` names them, so the tables are a
/// function of the complex and of that order; a proposal is what the
/// policy's judge fills. Nothing is written to the complex. O(cells named).
template <typename Owner, typename Policy, typename Cells, typename Proposal>
auto judge_tet_cells(const Owner &owner, const Policy &policy,
                     const tf::buffer<int> &winding, const Cells &cells,
                     tf::buffer<Proposal> &proposals,
                     tf::buffer<typename Owner::index_type> &unplaced) -> void {
  using Index = typename Owner::index_type;
  proposals.clear();
  unplaced.clear();
  tf::sequenced_generate(
      cells, std::tie(proposals, unplaced),
      [&owner, &policy, &winding](Index cell, auto &out) {
        if (owner._states[std::size_t(cell)] != tet_state::live ||
            std::size_t(cell) >= winding.size() ||
            winding[std::size_t(cell)] <= 0)
          return;
        Proposal proposal{};
        const auto verdict = policy.judge(owner, cell, proposal);
        if (verdict == tet_cell_verdict::proposed)
          std::get<0>(out).push_back(proposal);
        else if (verdict == tet_cell_verdict::bad)
          std::get<1>(out).push_back(cell);
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
