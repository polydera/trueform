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
#include "./acquire_tet_cell.hpp"
#include "./claim_tet_cell.hpp"
#include "./tet_claim_scratch.hpp"
#include "./tet_claim_word.hpp"
#include "./tet_claim_workspace.hpp"
#include "./tet_state.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE CLAIM OWNERSHIP of one stream's attempt: a cell is read only once its
/// claim word names the stream, taken by compare and swap, and the word
/// carries the cell's verdict for the attempt. A walk holds one cell at a
/// time; a refused claim refuses the attempt, which lets every claim go.
/// The ownership the plain build and every canonical append run on, the
/// streams' work shape changing with the workers and the bytes not.
template <typename Owner, typename Index> struct tet_claim_ownership {
  const Owner &owner;
  tet_claim_workspace<Index> &work;
  std::size_t worker;
  tet_claim_scratch<Index> &scratch;
  mutable std::size_t steps = 0;

  /// Claim `cell` to start a walk from it: a dead row is given back.
  auto claim_start(std::size_t cell) const -> bool {
    auto &word = work.ownership[cell];
    tet_claim_word expected = tet_unowned;
    if (!word.compare_exchange_strong(expected, std::uint32_t(worker),
                                      std::memory_order_acquire,
                                      std::memory_order_relaxed))
      return false;
    if (owner._states[cell] != tet_state::dead)
      return true;
    word.store(tet_unowned, std::memory_order_release);
    return false;
  }

  /// The walk's first cell: `hint` claimed, else the first free row past it.
  /// A stream draws its rows from its own range, so the first free row past
  /// the hint lies in the region the stream is filling.
  auto start(Index hint) const -> Index {
    steps = 0;
    if (hint >= 0 && claim_start(std::size_t(hint)))
      return hint;
    const std::size_t rows = work.ownership.size();
    const std::size_t from = hint < 0 ? 0 : std::size_t(hint);
    for (std::size_t k = 0; k < rows; ++k) {
      const auto i = (from + k) % rows;
      if (work.ownership[i].load(std::memory_order_relaxed) == tet_unowned &&
          claim_start(i))
        return Index(i);
    }
    return -1;
  }

  /// Hold the source until the destination is claimed: its adjacency cannot
  /// become stale. A walk that enters more cells than the complex holds rows
  /// is turning in a ring no walk of a sound complex meets, and the attempt
  /// is REFUSED where its caller can state the refusal — never capped on a
  /// walk that would have ended.
  auto step(Index from, Index to) const -> bool {
    if (++steps > work.ownership.size()) {
      work.ownership[std::size_t(from)].store(tet_unowned,
                                              std::memory_order_release);
      return false;
    }
    const bool acquired = acquire_tet_cell(work, worker, to);
    work.ownership[std::size_t(from)].store(tet_unowned,
                                            std::memory_order_release);
    return acquired;
  }

  auto stand(Index cell) const -> void { scratch.held.push_back(cell); }

  auto seed(Index cell) const -> void {
    work.ownership[std::size_t(cell)].store(std::uint32_t(worker) |
                                                tet_classified | tet_conflict,
                                            std::memory_order_relaxed);
  }

  /// The verdict the attempt holds on `side`, claiming it first: `-1` a
  /// refused claim, `0` none yet, `1` outside the cavity, `2` inside. A
  /// side's claim is not listed: classified, it stands in the cavity or on
  /// the boundary, and those two lists are what an attempt lets go.
  auto enter(Index side) const -> int {
    tet_claim_word word =
        work.ownership[std::size_t(side)].load(std::memory_order_relaxed);
    if ((word & tet_worker_mask) != worker) {
      if (!acquire_tet_cell(work, worker, side))
        return -1;
      return 0;
    }
    if (!(word & tet_classified))
      return 0;
    return word & tet_conflict ? 2 : 1;
  }

  auto classify(Index side, bool inside) const -> bool {
    work.ownership[std::size_t(side)].store(
        std::uint32_t(worker) | tet_classified | (inside ? tet_conflict : 0U),
        std::memory_order_relaxed);
    return true;
  }

  /// A hull cell's finite mate, read once claimed.
  auto hold(Index mate) const -> bool {
    tet_claim_word word;
    return claim_tet_cell(work, worker, scratch, mate, word);
  }

  /// The side whose hull mate refused its hold, let go with the attempt.
  auto refuse(Index side) const -> void { scratch.held.push_back(side); }
};

} // namespace tf::topology::cdt::dt3
