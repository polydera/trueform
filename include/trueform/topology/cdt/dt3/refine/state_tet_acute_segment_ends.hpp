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
#include "../../../../core/algorithm/parallel_fill.hpp"
#include "../../../../core/algorithm/parallel_for_each.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/offset_block_buffer.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_site_position.hpp"
#include "./tet_position_point.hpp"
#include "./tet_rim_end.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// One full turn, the angle a rim end reads past every other.
inline constexpr double tet_rim_turn = 6.283185307179586;

/// Into `acute`, per segment end of `recovery`, `2 * segment + end` with end
/// `0` its first row's first site, whether a facet whose rim runs along the
/// segment turns below sixty degrees there: the angle inside the facet from
/// the segment to the next edge of its rim at that end. The facets are the
/// blocks of `rims`, `holders` aligned with them, face `f` below `n_faces`
/// read through `block_of(f)`, `-1` for a face that holds none; each block's
/// ends are sorted apart in `records`, so a corner's rim in one facet is one
/// run. A choice of where to protect, read in doubles; an end two facets
/// turn acutely is marked by both, with the one same mark.
template <typename Owner, typename Coord, typename BlockOf>
auto state_tet_acute_segment_ends(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    const tf::offset_block_buffer<typename Owner::index_type,
                                  typename Owner::index_type> &rims,
    const tf::buffer<std::array<typename Owner::index_type, 3>> &holders,
    std::size_t n_faces, const BlockOf &block_of,
    tf::buffer<tet_rim_end<typename Owner::index_type>> &records,
    tf::buffer<char> &acute) -> void {
  using Index = typename Owner::index_type;
  using end_t = tet_rim_end<Index>;
  using vec_t = std::array<double, 3>;
  const auto &offsets = rims.offsets_buffer();
  const auto &segments = rims.data_buffer();
  acute.allocate(2 * recovery.status.size());
  tf::parallel_fill(acute, char(0));
  records.allocate(2 * segments.size());
  const auto point = [&owner](Index site) {
    return tet_position_point(tet_site_position(owner, site));
  };
  const auto minus = [](const vec_t &x, const vec_t &y) {
    return vec_t{x[0] - y[0], x[1] - y[1], x[2] - y[2]};
  };
  const auto cross = [](const vec_t &x, const vec_t &y) {
    return vec_t{x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2],
                 x[0] * y[1] - x[1] * y[0]};
  };
  const auto dot = [](const vec_t &x, const vec_t &y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const auto &rows = recovery.subsegments;
  tf::parallel_for_each(
      tf::make_sequence_range(n_faces),
      [&](std::size_t f) {
        const Index b = block_of(f);
        if (b < 0)
          return;
        const auto from = std::size_t(offsets[std::size_t(b)]);
        const auto to = std::size_t(offsets[std::size_t(b) + 1]);
        if (from == to)
          return;
        auto *const out = records.begin() + 2 * from;
        auto *const last = out + 2 * (to - from);
        for (std::size_t e = from; e < to; ++e) {
          out[2 * (e - from)] = {holders[e][0], Index(e)};
          out[2 * (e - from) + 1] = {holders[e][1], Index(e)};
        }
        std::sort(out, last, [](const end_t &x, const end_t &y) {
          return x.site < y.site || (x.site == y.site && x.entry < y.entry);
        });
        // the facet's normal, its rim wound about it
        const auto &h = holders[from];
        const auto p0 = point(h[0]);
        const auto normal =
            cross(minus(point(h[1]), p0), minus(point(h[2]), p0));
        const double length = std::sqrt(dot(normal, normal));
        if (!(length > 0))
          return;
        for (auto *i = out; i != last;) {
          auto *j = i;
          while (j != last && j->site == i->site)
            ++j;
          const auto at = point(i->site);
          for (auto *r = i; r != j; ++r) {
            const auto &edge = holders[std::size_t(r->entry)];
            // the facet lies left of its wound edge: the angle turns
            // counterclockwise from the edge at its first site, clockwise
            // at its second
            const double sense = edge[0] == r->site ? 1 : -1;
            const auto d = minus(point(sense > 0 ? edge[1] : edge[0]), at);
            double angle = tet_rim_turn;
            for (auto *q = i; q != j; ++q) {
              if (q == r)
                continue;
              const auto &other = holders[std::size_t(q->entry)];
              const auto e =
                  minus(point(other[0] == q->site ? other[1] : other[0]), at);
              double phi = sense * std::atan2(dot(normal, cross(d, e)) / length,
                                              dot(d, e));
              if (phi <= 0)
                phi += tet_rim_turn;
              angle = std::min(angle, phi);
            }
            if (angle < tet_rim_turn / 6) {
              const auto s = std::size_t(segments[std::size_t(r->entry)]);
              const bool head =
                  rows[std::size_t(recovery.first[s])].a == r->site;
              acute[2 * s + (head ? 0 : 1)] = 1;
            }
          }
          i = j;
        }
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
