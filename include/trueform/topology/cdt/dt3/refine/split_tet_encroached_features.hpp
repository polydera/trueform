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
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/none.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../../../../exact/meta.hpp"
#include "../find_tet_edge.hpp"
#include "../locate_tet_facet.hpp"
#include "../record_tet_site_cells.hpp"
#include "../recovery/deepen_tet_segment_frame.hpp"
#include "../recovery/land_tet_subsegment_splits.hpp"
#include "../recovery/prepare_tet_segment_splits.hpp"
#include "../recovery/tet_piece_row.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../recovery/tet_subsegment_split_rule.hpp"
#include "../split_tetrahedralization_site.hpp"
#include "../tet_deepest_of.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_insertion.hpp"
#include "../tet_owner_complex.hpp"
#include "../tet_position.hpp"
#include "../tet_site_position.hpp"
#include "../tet_split_scratch.hpp"
#include "../tet_with_sites.hpp"
#include "../walk_straight_tet.hpp"
#include "./grow_tet_insertion_radii.hpp"
#include "./state_tet_split_site_size.hpp"
#include "./tet_facet_split_point.hpp"
#include "./tet_feature_encroached.hpp"
#include "./tet_feature_is_sharp.hpp"
#include "./tet_insertion_radius.hpp"
#include "./tet_piece_acute_end.hpp"
#include "./tet_point_is_crowded.hpp"
#include "./tet_position_point.hpp"
#include "./tet_refinement_feature.hpp"
#include "./tet_refinement_site.hpp"
#include "./tet_refinement_workspace.hpp"
#include "./walk_tet_facet_target.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tbb/parallel_sort.h>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// Where along the piece from `a` to `b` a refinement splits it, as a
/// fraction from `a`: on the shell about an acute end — the power of two
/// nearest half the piece's length, so the pieces of that corner's chains
/// split on common spheres and never encroach one another — and at the
/// midpoint otherwise. A criterion, measured in doubles.
template <typename Point>
auto tet_piece_split_fraction(const Point &a, const Point &b, bool acute_a,
                              bool acute_b) -> double {
  if (!acute_a && !acute_b)
    return 0.5;
  double length = 0;
  for (std::size_t k = 0; k < 3; ++k)
    length += (double(b[k]) - double(a[k])) * (double(b[k]) - double(a[k]));
  length = std::sqrt(length);
  if (!(length > 0))
    return 0.5;
  const double shell = std::exp2(std::round(std::log2(length / 2)));
  const double t = shell / length;
  return acute_a ? t : 1 - t;
}

/// Where the segment piece `k` of `recovery` splits
/// (@ref tet_piece_split_fraction), rounded to the nearest numerator
/// strictly inside the piece — off an acute end, at `aim` where one is
/// asked — or the piece's midpoint where it is not framed;
/// a piece with no numerator inside deepens its segment's frame where
/// `recovery.deepens` (@ref deepen_tet_segment_frame). The split is the one
/// the recovery itself would mint there, admitted as the recovery admits
/// one (@ref tet_segment_split_admitted). Returns whether it stands.
template <typename Int, typename Owner, typename Coord>
auto tet_piece_split(
    const Owner &owner,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    typename Owner::index_type k,
    tet_subsegment_split<typename Owner::index_type, Coord> &split,
    double aim = -1) -> bool {
  using Index = typename Owner::index_type;
  const auto &rows = recovery.subsegments;
  const auto &row = rows[std::size_t(k)];
  const auto segment = std::size_t(row.segment);
  const Index head = rows[std::size_t(recovery.first[segment])].a;
  const Index tail = rows[std::size_t(recovery.last[segment])].b;
  for (;;) {
    const int bits = recovery.bits[segment];
    const bool framed = row.n0 >= 0 && row.n1 >= 0;
    if (framed && row.n1 - row.n0 >= 2) {
      const auto acute_end = [&recovery, k](Index site) {
        return tet_subsegment_acute_end(recovery, k, site);
      };
      double t = tet_with_sites(
          owner, tet_deepest_of(owner, row.a, row.b), [&](const auto &sites) {
            return tet_piece_split_fraction(sites[std::size_t(row.a)].pt,
                                            sites[std::size_t(row.b)].pt,
                                            acute_end(row.a), acute_end(row.b));
          });
      if (aim > 0 && aim < 1)
        t = aim;
      const std::int64_t numerator =
          t != 0.5 ? tet_subsegment_split_numerator(row, t)
                   : row.n0 + (row.n1 - row.n0) / 2;
      split = {k, numerator,
               mint_tet_segment_split(owner, head, tail, numerator, bits),
               Index(-1)};
      return tet_segment_split_admitted<Int>(recovery, split.position);
    }
    if (!framed && row.halvings < bits) {
      split = {k, -1, mint_tet_segment_split(owner, row.a, row.b, 1, 1),
               Index(-1)};
      return tet_segment_split_admitted<Int>(recovery, split.position);
    }
    if (!recovery.deepens ||
        bits + 1 >= std::min(tf::exact::meta<Int>::param_bits, 63))
      return false;
    deepen_tet_segment_frame(recovery, Index(segment));
  }
}

/// Split the constraint features the round's proposals encroached
/// (`work.encroached`), each once, for its least
/// encroacher, in level and key order, so every segment's piece splits
/// before any facet: a piece at the point its encroacher asks
/// (@ref tet_piece_split), a facet at its own split point
/// (@ref tet_facet_split_point) — where its circumcentre lies beyond the
/// triangle, in the subface of the facet that holds it
/// (@ref walk_tet_facet_target) — unless a piece of the facet's rim lies
/// between or the point encroaches one, which then splits in its place. A
/// piece that ends at an acute corner or stands at a sharp one
/// (@ref tet_feature_is_sharp) is never split for an interior point and is
/// counted `sharp`; a feature whose split would stand within the floor of
/// an existing site (@ref tet_execution_tuning::refinement_floor_share) is
/// retired, counted and never split again; one a split earlier in the pass
/// replaced is passed by, its
/// encroacher judged again. A split is the recovery's own: the site lands on
/// the feature by the split of the simplex it lies in, carrying every
/// protection (@ref split_tetrahedralization_site), each cell it makes taking
/// the winding of the cell it lies in, and a piece's split lands in its
/// segment's rows (@ref land_tet_subsegment_splits). The pass is serial over
/// the round's features, each split costing its simplex; the sites stop at
/// `site_budget`.
template <typename Owner, typename Coord>
auto split_tet_encroached_features(
    Owner &owner, tf::buffer<int> &winding,
    tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t site_budget,
    tet_refinement_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &work)
    -> tet_feature_tally {
  using Index = typename Owner::index_type;
  using Int = typename Owner::int_type;
  tet_feature_tally tally;
  // the tables a pass appends to are sorted by its own tail, merged into
  // their sorted heads
  const std::size_t retired_from = work.retired.size();
  const std::size_t balled_from = work.balled.size();
  auto &encroached = work.encroached;
  work.revived.clear();
  if (!encroached.size())
    return tally;
  tbb::parallel_sort(encroached.begin(), encroached.end());
  record_tet_site_cells(owner);
  auto &patches = recovery.site_patches;
  auto &star = work.star;
  // whether the feature at hand computed a split within the floor, or one a
  // corner's protecting ball holds
  bool floored = false, balled = false;
  // the site at `position` on `carrier`, split into the simplex it lies in,
  // walked to from the cell `from`, unless an insertion radius holds it; a
  // point next to a sharp feature carries a third of its nearest distance
  const auto place = [&](const tet_position<Coord> &position, Index from,
                         tet_site_carrier kind, Index carrier,
                         const std::array<Index, 2> &ends,
                         const std::array<Index, 3> &feature, bool sharp,
                         Index &site) {
    const Index at = walk_straight_tet(owner, position, from);
    if (at < 0 || owner._corners[std::size_t(at)][3] == Owner::infinite)
      return tet_insertion::wrapped;
    double nearest2 = std::numeric_limits<double>::infinity();
    const auto crowding =
        tet_point_is_crowded(owner, work.radii, owner._corners[std::size_t(at)],
                             position, kind, carrier, ends, nearest2);
    if (crowding == tet_crowding::ball) {
      balled = true;
      return tet_insertion::wrapped;
    }
    if (crowding == tet_crowding::radius) {
      ++tally.crowded;
      return tet_insertion::wrapped;
    }
    if (nearest2 < work.floor2) {
      floored = true;
      return tet_insertion::wrapped;
    }
    const auto staged = stage_tet_refinement_site(
        owner, position, owner._corners[std::size_t(at)][0], patches);
    const auto result = split_tetrahedralization_site(owner, staged.site, at);
    if (result != tet_insertion::placed) {
      unstage_tet_refinement_site(owner, staged, patches);
      return result;
    }
    const auto &split = owner._split;
    auto &wound = work.wound;
    wound.allocate(split.old.size());
    for (std::size_t j = 0; j < split.old.size(); ++j)
      wound[j] = std::size_t(split.old[j]) < winding.size()
                     ? winding[std::size_t(split.old[j])]
                     : 0;
    const auto rows = std::size_t(owner._corners.size());
    if (winding.size() < rows)
      winding.reallocate(rows);
    for (std::size_t i = 0; i < split.rows.size(); ++i)
      winding[std::size_t(split.rows[i])] = wound[tet_split_source(split, i)];
    // the split's rows are the restoration's to read
    auto &seeded = work.seeded;
    if (seeded.size() < rows) {
      const std::size_t known = seeded.size();
      seeded.reallocate(rows);
      std::fill(seeded.begin() + std::ptrdiff_t(known), seeded.end(),
                std::uint32_t(0));
    }
    for (const Index row : split.rows) {
      seeded[std::size_t(row)] = work.round;
      recovery.facet_rows.push_back(row);
    }
    site = staged.site;
    grow_tet_insertion_radii(owner, work.radii);
    work.radii[std::size_t(site)] = {sharp ? std::sqrt(nearest2) / 3 : 0.0,
                                     carrier, kind};
    state_tet_split_site_size(owner, site, feature, work.band.sizes);
    return tet_insertion::placed;
  };
  // the piece `x`, `y` split for the encroacher at `by`, an interior point
  // where `interior`
  const auto split_piece = [&](Index x, Index y, bool interior,
                               const tet_position<Coord> &by,
                               Index encroacher) {
    const Index k = tet_piece_row(recovery, x, y);
    if (k == Index(-1))
      return tet_insertion::wrapped;
    // a piece that ends at an acute corner or stands at a sharp one is
    // never split for an interior point
    const bool sharp = tet_segment_is_sharp(owner, winding, x, y, star);
    if (interior &&
        (tet_piece_acute_end(recovery, work.acute_ends, k, x) ||
         tet_piece_acute_end(recovery, work.acute_ends, k, y) || sharp)) {
      ++tally.sharp;
      return tet_insertion::wrapped;
    }
    // an existing encroacher joined by an input segment to an end of the
    // segment — an input corner, or a point of a segment that end ends —
    // splits the piece on the shell about that end, at the encroacher's
    // distance from it, which then holds its protecting ball; any other at
    // its projection; either at the midpoint where the point lands nearer
    // the opposite end than the encroacher stands from it
    const auto segment =
        std::size_t(recovery.subsegments[std::size_t(k)].segment);
    const std::array<Index, 2> whole{
        recovery.subsegments[std::size_t(recovery.first[segment])].a,
        recovery.subsegments[std::size_t(recovery.last[segment])].b};
    double aim = -1;
    Index shelled = Index(-1);
    if (!interior && encroacher >= 0) {
      const auto joined = [&](Index end) {
        const auto &runs = recovery.end_runs;
        const auto site = std::size_t(end);
        if (site + 1 < runs.size())
          for (auto i = std::size_t(runs[site]);
               i < std::size_t(runs[site + 1]); ++i) {
            const auto &at = recovery.ends[i];
            const auto s = std::size_t(at.segment);
            const auto &rows = recovery.subsegments;
            if ((at.end ? rows[std::size_t(recovery.first[s])].a
                        : rows[std::size_t(recovery.last[s])].b) == encroacher)
              return true;
          }
        if (std::size_t(encroacher) >= work.radii.size() ||
            work.radii[std::size_t(encroacher)].kind !=
                tet_site_carrier::segment)
          return false;
        const auto other =
            std::size_t(work.radii[std::size_t(encroacher)].carrier);
        const auto &rows = recovery.subsegments;
        return rows[std::size_t(recovery.first[other])].a == end ||
               rows[std::size_t(recovery.last[other])].b == end;
      };
      for (const Index end : whole)
        if (shelled == Index(-1) && joined(end))
          shelled = end;
    }
    if (shelled != Index(-1)) {
      const Index opposite = shelled == whole[0] ? whole[1] : whole[0];
      const auto pe = tet_site_position(owner, shelled);
      const auto pf = tet_site_position(owner, opposite);
      const double length = std::sqrt(tet_position_distance2(pe, pf));
      const double reach = std::sqrt(tet_position_distance2(pe, by));
      // the shell point along the whole segment, read as a share of the piece
      const auto at_x = tet_site_position(owner, x),
                 at_y = tet_site_position(owner, y);
      const double from_x = std::sqrt(tet_position_distance2(pe, at_x));
      const double piece = std::sqrt(tet_position_distance2(at_x, at_y));
      const bool forward =
          tet_position_distance2(pe, at_y) > tet_position_distance2(pe, at_x);
      double t = piece > 0 ? (forward ? (reach - from_x) / piece
                                      : (from_x - reach) / piece)
                           : 0.5;
      const double to_far = length - reach;
      // the encroacher's distance from the shell point, by the law of cosines
      double cosine = 0;
      {
        double ed[3], eb[3], dd = 0, bb = 0, db = 0;
        const auto at_e = tet_position_point(pe), at_f = tet_position_point(pf),
                   at_by = tet_position_point(by);
        for (std::size_t c = 0; c < 3; ++c) {
          ed[c] = at_f[c] - at_e[c];
          eb[c] = at_by[c] - at_e[c];
          dd += ed[c] * ed[c];
          bb += eb[c] * eb[c];
          db += ed[c] * eb[c];
        }
        cosine = dd > 0 && bb > 0 ? db / std::sqrt(dd * bb) : 1;
      }
      const double lfs = reach * std::sqrt(std::max(0.0, 2 - 2 * cosine));
      if (!(t > 0 && t < 1) || to_far < lfs)
        t = 0.5;
      aim = t;
      // the corner holds its ball from here on
      grow_tet_insertion_radii(owner, work.radii);
      auto &ball = work.radii[std::size_t(shelled)];
      if (!(ball.radius > 0) && std::size_t(shelled) < work.balls.size())
        ball = {work.balls[std::size_t(shelled)], Index(-1),
                tet_site_carrier::corner};
    } else if (!interior) {
      const auto pa = tet_position_point(tet_site_position(owner, x)),
                 pb = tet_position_point(tet_site_position(owner, y)),
                 pp = tet_position_point(by);
      double ab[3], ap[3], ab2 = 0, t = 0;
      for (std::size_t c = 0; c < 3; ++c) {
        ab[c] = pb[c] - pa[c];
        ap[c] = pp[c] - pa[c];
        ab2 += ab[c] * ab[c];
        t += ab[c] * ap[c];
      }
      t = ab2 > 0 ? t / ab2 : 0.5;
      double lfs2 = 0;
      for (std::size_t c = 0; c < 3; ++c)
        lfs2 += (ap[c] - t * ab[c]) * (ap[c] - t * ab[c]);
      const double to_a2 = t * t * ab2, to_b2 = (1 - t) * (1 - t) * ab2;
      aim = t > 0 && t < 1 && to_a2 >= lfs2 && to_b2 >= lfs2 ? t : 0.5;
    }
    auto &split = recovery.splits;
    split.allocate(1);
    if (!tet_piece_split<Int>(owner, recovery, k, split[0], aim)) {
      ++tally.unsplit;
      return tet_insertion::wrapped;
    }
    Index site = Index(-1);
    const auto result = place(
        split[0].position, tet_site_handle(owner, x).cell,
        tet_site_carrier::segment, recovery.subsegments[std::size_t(k)].segment,
        whole, std::array<Index, 3>{x, y, Index(-1)}, sharp, site);
    if (result != tet_insertion::placed)
      return result;
    split[0].site = site;
    recovery.targets.allocate(1);
    recovery.targets[0] = Index(recovery.subsegments.size());
    land_tet_subsegment_splits(
        recovery, 1, recovery.subsegments.size() + 1, tet_site_count(owner),
        [site](std::size_t) { return site; }, [](std::size_t) { return true; });
    return tet_insertion::placed;
  };
  for (std::size_t first = 0, last = 0; first < encroached.size();
       first = last) {
    last = first + 1;
    while (last < encroached.size() &&
           encroached[last].level == encroached[first].level &&
           encroached[last].key == encroached[first].key)
      ++last;
    const auto &feature = encroached[first];
    const bool interior = feature.proposal >= 0;
    floored = false;
    balled = false;
    if (feature.encroacher >= 0) {
      const auto refused =
          std::lower_bound(work.balled.begin(), work.balled.end(), feature,
                           [](const auto &x, const auto &y) {
                             return std::tie(x.level, x.key, x.encroacher) <
                                    std::tie(y.level, y.key, y.encroacher);
                           });
      if (refused != work.balled.end() && refused->level == feature.level &&
          refused->key == feature.key &&
          refused->encroacher == feature.encroacher)
        continue;
    }
    {
      const auto gone = std::lower_bound(
          work.retired.begin(), work.retired.end(), feature,
          [](const auto &x, const auto &y) {
            return std::tie(x.level, x.key) < std::tie(y.level, y.key);
          });
      if (gone != work.retired.end() && gone->level == feature.level &&
          gone->key == feature.key)
        continue;
    }
    if (tet_site_count(owner) >= site_budget)
      break;
    const auto &point = feature.point;
    auto result = tet_insertion::wrapped;
    if (feature.level == tet_segment_level) {
      const Index x = feature.key[0], y = feature.key[1];
      if (tet_piece_row(recovery, x, y) == Index(-1))
        continue;
      result = split_piece(x, y, interior, point, feature.encroacher);
    } else {
      const Index ticket = locate_tet_facet(owner, feature.key, star);
      if (ticket == Owner::none ||
          !tet_facet_is_protected(owner, Index(std::size_t(ticket) / 4),
                                  std::size_t(ticket) % 4))
        continue;
      if (tet_facet_is_sharp(owner, recovery, winding, feature.key, star)) {
        ++tally.sharp;
        continue;
      }
      tet_position<Coord> at{};
      int beyond = -1;
      std::array<double, 3> aim{};
      bool found = tet_facet_split_point(owner, feature.key, point, at, beyond,
                                         aim, !interior);
      // a circumcentre beyond the triangle splits the subface of the facet
      // that holds it, or the piece of the facet's rim between
      std::array<Index, 3> host = feature.key;
      std::array<Index, 2> rim{Index(-1), Index(-1)};
      if (beyond >= 0) {
        if (!walk_tet_facet_target(owner, recovery, feature.key, aim, star,
                                   host, rim)) {
          ++tally.unsplit;
          continue;
        }
        if (rim[0] == Index(-1)) {
          int again = -1;
          found = tet_facet_split_point(owner, host, point, at, again, aim,
                                        !interior, &aim);
        }
      }
      if (rim[0] == Index(-1) && !found) {
        ++tally.unsplit;
        continue;
      }
      for (std::size_t e = 0; e < 3 && found && rim[0] == Index(-1); ++e) {
        const Index x = host[e], y = host[(e + 1) % 3];
        if (tet_piece_row(recovery, x, y) != Index(-1) &&
            tet_segment_encroached(owner, x, y, at))
          rim = {x, y};
      }
      if (rim[0] != Index(-1))
        result = split_piece(rim[0], rim[1], true, at, Index(-1));
      else {
        const Index held = locate_tet_facet(owner, host, star);
        if (held == Owner::none) {
          ++tally.unsplit;
          continue;
        }
        Index site = Index(-1);
        result =
            place(at, Index(std::size_t(held) / 4), tet_site_carrier::facet,
                  owner._owners[std::size_t(held)],
                  std::array<Index, 2>{Index(-1), Index(-1)},
                  tet_facet(owner._corners[std::size_t(held) / 4],
                            std::size_t(held) % 4),
                  false, site);
      }
    }
    if (result == tet_insertion::capacity)
      break;
    // a feature whose split falls within the floor is retired, never queued
    // again
    if (floored) {
      work.retired.push_back({feature.level, feature.key, {}, Index(-1)});
      ++tally.retired;
    }
    // a split a protecting ball holds retires the feature for its encroacher
    if (balled) {
      work.balled.push_back(
          {feature.level, feature.key, {}, Index(-1), feature.encroacher});
      ++tally.balled;
    }
    if (result != tet_insertion::placed)
      continue;
    ++tally.splits;
    ++(feature.level == tet_segment_level ? tally.pieces : tally.subfaces);
    // every proposal that died on the feature is judged again
    for (std::size_t k = first; k < last; ++k)
      if (encroached[k].proposal >= 0)
        work.revived.push_back(encroached[k].proposal);
  }
  {
    const auto before = [](const auto &x, const auto &y) {
      return std::tie(x.level, x.key, x.encroacher) <
             std::tie(y.level, y.key, y.encroacher);
    };
    const auto at = work.balled.begin() + std::ptrdiff_t(balled_from);
    std::sort(at, work.balled.end(), before);
    std::inplace_merge(work.balled.begin(), at, work.balled.end(), before);
  }
  {
    const auto before = [](const auto &x, const auto &y) {
      return std::tie(x.level, x.key) < std::tie(y.level, y.key);
    };
    const auto at = work.retired.begin() + std::ptrdiff_t(retired_from);
    std::sort(at, work.retired.end(), before);
    std::inplace_merge(work.retired.begin(), at, work.retired.end(), before);
  }
  return tally;
}

} // namespace tf::topology::cdt::dt3
