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
#include "../../../core/buffer.hpp"
#include "./tet_band_curve.hpp"
#include "./tet_flood_marks.hpp"
#include "./tet_state.hpp"
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// THE RANGE OWNERSHIP of one range of a band's pass: the sites whose key on
/// the pass's curve lies in `[low, high)`, the hull's corner counting as
/// every range's. A range owns a cell whose four corners are its own and
/// reads one with three; a cell it owns is owned by no other range, and a
/// cell sharing a facet with it is written by none, so the ranges of a pass
/// run beside each other on a partition fixed by the input. A site's key is
/// read from `keys` where the pass `pass` stated it, else stated: one value
/// per site and pass, in one word. A flood's verdicts stand in `marks`; a
/// walk ends past `max_steps`.
template <typename Owner> struct tet_range_ownership {
  using Index = typename Owner::index_type;
  using Curve = tet_band_curve<typename Owner::coord_type>;
  static constexpr std::size_t max_steps = std::size_t(1) << 16;
  const Owner &owner;
  tf::buffer<std::uint64_t> &keys;
  const Curve &curve;
  std::uint64_t pass, low, high;
  tet_flood_marks<Index> &marks;
  mutable std::size_t steps = 0;

  auto in_range(Index site) const -> bool {
    if (site == Owner::infinite)
      return true;
    // a stream that states a key writes the one value any stream would
    std::uint64_t word = keys[std::size_t(site)];
    if ((word >> Curve::pass_bits) != pass) {
      word = curve.stamped(owner._floors[std::size_t(site)].pt, pass);
      keys[std::size_t(site)] = word;
    }
    const std::uint64_t key = word & Curve::key_mask;
    return low <= key && key < high;
  }

  auto owned(Index cell) const -> bool {
    const auto c = owner._corners[std::size_t(cell)];
    return in_range(c[0]) && in_range(c[1]) && in_range(c[2]) && in_range(c[3]);
  }

  auto readable(Index cell) const -> bool {
    const auto c = owner._corners[std::size_t(cell)];
    return int(in_range(c[0])) + int(in_range(c[1])) + int(in_range(c[2])) +
               int(in_range(c[3])) >=
           3;
  }

  /// A live row the range reads.
  auto standing(Index cell) const -> bool {
    return cell >= 0 && owner._states[std::size_t(cell)] != tet_state::dead &&
           readable(cell);
  }

  /// The walk starts where its caller found a standing cell.
  auto start(Index cell) const -> Index {
    steps = 0;
    return cell;
  }

  auto step(Index, Index to) const -> bool {
    return ++steps <= max_steps && readable(to);
  }

  auto stand(Index) const -> void {}

  auto seed(Index cell) const -> void {
    open_tet_flood_marks(marks);
    mark_tet_flood(marks, cell, tet_flood_taken);
  }

  auto enter(Index side) const -> int {
    const auto bits = tet_flood_bits(marks, side);
    return bits & tet_flood_taken ? 2 : bits & tet_flood_outside ? 1 : 0;
  }

  /// A cell enters the cavity only where the range owns it.
  auto classify(Index side, bool inside) const -> bool {
    if (inside && !owned(side))
      return false;
    mark_tet_flood(marks, side, inside ? tet_flood_taken : tet_flood_outside);
    return true;
  }

  auto hold(Index mate) const -> bool { return readable(mate); }

  auto refuse(Index) const -> void {}
};

} // namespace tf::topology::cdt::dt3
