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
#include "../../../core/algorithm/parallel_for_each.hpp"
#include "../../../core/buffer.hpp"
#include "../../../core/checked.hpp"
#include "../../../core/config/verify.hpp"
#include "../../../core/views/sequence_range.hpp"
#include "./tet_facet_owner.hpp"
#include "./tet_shared_statement.hpp"
#include <cstddef>
#include <tbb/parallel_sort.h>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// State the pass's statements into the sorted table of shared facets
/// (@ref tetrahedralization_owner `_shared`), the table's one producer: the
/// rows `_shared_leaving` names leave it, and the rows `_shared_pending`
/// states, in the order they were stated, join it — a face's row once, the
/// last statement of its layers standing, a row the table holds taking the
/// layers stated. A pass's leaving rows are rows of the table, never rows it
/// states. One sort of each list and one pass over the table; both lists are
/// consumed, and a pass that stated nothing costs nothing.
template <typename Owner> auto merge_tet_shared_owners(Owner &owner) -> void {
  using Index = typename Owner::index_type;
  using row_t = tet_facet_owner<Index>;
  auto &pending = owner._shared_pending;
  auto &leaving = owner._shared_leaving;
  if (!pending.size() && !leaving.size())
    return;
  const auto before = [](const row_t &x, const row_t &y) {
    return std::tie(x.key, x.face) < std::tie(y.key, y.face);
  };
  const auto same = [](const row_t &x, const row_t &y) {
    return x.key == y.key && x.face == y.face;
  };
  const std::size_t m = pending.size();
  auto &order = owner._shared_order;
  order.allocate(m);
  tf::parallel_for_each(
      tf::make_sequence_range(m),
      [&pending, &order](std::size_t i) { order[i] = {pending[i], i}; },
      tf::checked);
  tbb::parallel_sort(order.begin(), order.end(),
                     [](const tet_shared_statement<Index> &x,
                        const tet_shared_statement<Index> &y) {
                       return std::tie(x.row.key, x.row.face, x.at) <
                              std::tie(y.row.key, y.row.face, y.at);
                     });
  // the last statement of each face's row stands
  std::size_t kept = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (i + 1 < m && same(order[i + 1].row, order[i].row))
      continue;
    pending[kept++] = order[i].row;
  }
  tbb::parallel_sort(leaving.begin(), leaving.end(), before);
  auto &shared = owner._shared;
  auto &merged = owner._shared_merged;
  merged.allocate(shared.size() + kept);
  std::size_t a = 0, b = 0, d = 0, out = 0;
  while (a < shared.size() || b < kept) {
    if (b == kept || (a < shared.size() && before(shared[a], pending[b]))) {
      while (d < leaving.size() && before(leaving[d], shared[a]))
        ++d;
      if (!(d < leaving.size() && same(leaving[d], shared[a])))
        merged[out++] = shared[a];
      ++a;
      continue;
    }
    if constexpr (tf::core::verification)
      tf::core::verify(
          [&] {
            std::size_t e = d;
            while (e < leaving.size() && before(leaving[e], pending[b]))
              ++e;
            return !(e < leaving.size() && same(leaving[e], pending[b]));
          }(),
          "a pass states no row it takes from the table");
    if (a < shared.size() && same(shared[a], pending[b]))
      ++a;
    merged[out++] = pending[b++];
  }
  merged.allocate(out);
  std::swap(shared, merged);
  pending.clear();
  leaving.clear();
}

} // namespace tf::topology::cdt::dt3
