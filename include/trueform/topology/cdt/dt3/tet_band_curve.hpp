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
#include "./measure_tet_site_domain.hpp"
#include "./tet_morton_code.hpp"
#include "./tet_site_domain.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// The Morton curve a band orders on: the `domain` of the sites a refinement
/// starts from, fixed for it since a proposal lies in a kept cell inside
/// their hull, the `shift` that fits twice its span into the code, and the
/// `delta` a pass offsets every axis by, wrapping at twice the span. Each
/// pass of each round takes its own fixed offset (@ref shift_to), so the
/// range boundaries of one pass fall inside the next pass's ranges: a curve
/// moved along itself keeps its far jumps where they were, and the cells
/// across them would be no range's in any pass.
template <typename Coord> struct tet_band_curve {
  tet_site_domain<Coord> domain;
  unsigned shift;
  std::array<std::uint64_t, 3> delta;

  auto shift_to(std::uint32_t round, std::size_t pass) -> void {
    const std::uint64_t seed =
        (std::uint64_t(round) * 64 + pass + 1) * 0x9E3779B97F4A7C15ull;
    for (std::size_t k = 0; k < 3; ++k)
      delta[k] = (seed >> (7 + 11 * k)) % (std::uint64_t(domain.span[k]) + 1);
  }

  template <typename Point> auto key(const Point &pt) const -> std::uint64_t {
    std::uint32_t c[3];
    // an offset and a delta are each at most the span, so their sum wraps
    // at twice it with one subtraction
    for (std::size_t k = 0; k < 3; ++k) {
      const std::uint64_t wrap = 2 * (std::uint64_t(domain.span[k]) + 1);
      std::uint64_t at = std::uint64_t(domain.offset(k, pt[k])) + delta[k];
      at -= at >= wrap ? wrap : 0;
      c[k] = std::uint32_t(at >> shift);
    }
    return tet_morton_code(c[0], c[1], c[2]);
  }

  /// A site's key on a pass's curve and the pass, in one word: the key's
  /// upper 48 bits under the pass's name.
  static constexpr unsigned pass_bits = 48;
  static constexpr std::uint64_t key_mask = (std::uint64_t(1) << pass_bits) - 1;

  template <typename Point>
  auto stamped(const Point &pt, std::uint64_t pass) const -> std::uint64_t {
    return (pass << pass_bits) | (key(pt) >> (63 - pass_bits));
  }
};

/// The curve over the site floors `sites`.
template <typename Coord, typename SiteFloors>
auto make_tet_band_curve(const SiteFloors &sites) -> tet_band_curve<Coord> {
  tet_band_curve<Coord> curve{};
  curve.domain = measure_tet_site_domain<true, Coord>(sites);
  auto remaining =
      std::max(curve.domain.span[0],
               std::max(curve.domain.span[1], curve.domain.span[2])) >>
      (tet_morton_bits - 1);
  while (remaining != Coord(0)) {
    ++curve.shift;
    remaining = remaining >> 1U;
  }
  return curve;
}

} // namespace tf::topology::cdt::dt3
