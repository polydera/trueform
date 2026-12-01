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
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// The marks one read-only flood sets on the cells it reaches, in place of
/// the marks a serial flood writes into the complex: an open-addressed table
/// of cells, each with its `taken`, `left` and `outside` bits, stamped by the
/// flood's generation so a new flood clears nothing. It doubles while half
/// full, so a flood of any size costs its own cells.
template <typename Index> struct tet_flood_marks {
  tf::buffer<Index> cells;
  tf::buffer<std::uint32_t> stamps;
  tf::buffer<std::uint8_t> bits;
  std::uint32_t stamp = 0;
  std::size_t held = 0;
};

inline constexpr std::uint8_t tet_flood_taken = 1;
inline constexpr std::uint8_t tet_flood_left = 2;
inline constexpr std::uint8_t tet_flood_outside = 4;

/// Open `marks` for a new flood.
template <typename Index>
auto open_tet_flood_marks(tet_flood_marks<Index> &marks) -> void {
  if (!marks.cells.size()) {
    marks.cells.allocate(1024);
    marks.stamps.allocate(1024);
    marks.bits.allocate(1024);
    for (auto &s : marks.stamps)
      s = 0;
    marks.stamp = 0;
  }
  if (++marks.stamp == 0) {
    for (auto &s : marks.stamps)
      s = 0;
    marks.stamp = 1;
  }
  marks.held = 0;
}

/// The slot of `cell` in `marks`, a free one where it is not held.
template <typename Index>
auto tet_flood_slot(const tet_flood_marks<Index> &marks, Index cell)
    -> std::size_t {
  const std::size_t mask = marks.cells.size() - 1;
  std::size_t at =
      std::size_t((std::uint64_t(cell) * 0x9E3779B97F4A7C15ull) >> 40) & mask;
  while (marks.stamps[at] == marks.stamp && marks.cells[at] != cell)
    at = (at + 1) & mask;
  return at;
}

/// The bits `marks` holds for `cell`.
template <typename Index>
auto tet_flood_bits(const tet_flood_marks<Index> &marks, Index cell)
    -> std::uint8_t {
  const std::size_t at = tet_flood_slot(marks, cell);
  return marks.stamps[at] == marks.stamp ? marks.bits[at] : std::uint8_t(0);
}

/// Set `bit` on `cell` in `marks`.
template <typename Index>
auto mark_tet_flood(tet_flood_marks<Index> &marks, Index cell, std::uint8_t bit)
    -> void {
  if (2 * (marks.held + 1) > marks.cells.size()) {
    // double, keeping what this flood holds
    const std::size_t n = marks.cells.size();
    tf::buffer<Index> cells;
    tf::buffer<std::uint8_t> bits;
    cells.allocate(n);
    bits.allocate(n);
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i)
      if (marks.stamps[i] == marks.stamp) {
        cells[k] = marks.cells[i];
        bits[k++] = marks.bits[i];
      }
    marks.cells.allocate(2 * n);
    marks.stamps.allocate(2 * n);
    marks.bits.allocate(2 * n);
    for (auto &s : marks.stamps)
      s = 0;
    marks.held = 0;
    for (std::size_t i = 0; i < k; ++i) {
      const std::size_t at = tet_flood_slot(marks, cells[i]);
      marks.cells[at] = cells[i];
      marks.stamps[at] = marks.stamp;
      marks.bits[at] = bits[i];
      ++marks.held;
    }
  }
  const std::size_t at = tet_flood_slot(marks, cell);
  if (marks.stamps[at] != marks.stamp) {
    marks.cells[at] = cell;
    marks.stamps[at] = marks.stamp;
    marks.bits[at] = 0;
    ++marks.held;
  }
  marks.bits[at] = std::uint8_t(marks.bits[at] | bit);
}

} // namespace tf::topology::cdt::dt3
