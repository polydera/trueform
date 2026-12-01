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
#include "../../../../core/views/sequence_range.hpp"
#include "../find_tet_edge.hpp"
#include "../recovery/tet_piece_row.hpp"
#include "../recovery/tet_segment_recovery.hpp"
#include "../tet_edge_ref.hpp"
#include "../tet_edge_star.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_orient3d_sites.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./tet_feature_encroached.hpp"
#include "./tet_position_point.hpp"
#include "./tet_refinement_feature.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace tf::topology::cdt::dt3 {

/// THE EXISTING APEXES' ENCROACHMENT, as a diff: into `features`, the
/// segment pieces of `recovery` from row `piece_from` on and the protected
/// facets of the rows `facet_rows` names from `facet_from` on — the pieces
/// and subfaces a round's splits made — that an existing site encroaches. A
/// piece is read against the apexes of the cells about it, a subface against
/// the two apexes of its own cells only, each where its projection falls
/// inside the triangle; an apex in the subface's plane — a vertex of its
/// facet, on its rim or on one of its segments — never encroaches, as the
/// facet's own sweep answers it. Each feature takes its nearest encroacher,
/// with no proposal, in the order of the pieces and the rows. Every read is
/// its own, so the pieces and the rows are read in parallel. A criterion
/// where it measures, exact where it decides; O(the pieces and subfaces
/// read).
template <typename Owner, typename Coord>
auto gather_tet_apex_encroachment(
    const Owner &owner,
    const tet_segment_recovery<typename Owner::index_type, Coord> &recovery,
    std::size_t piece_from, std::size_t facet_from,
    tf::buffer<tet_refinement_feature<typename Owner::index_type,
                                      typename Owner::coord_type>> &features)
    -> void {
  using Index = typename Owner::index_type;
  const auto at = [&owner](Index site) {
    return tet_position_point(tet_site_position(owner, site));
  };
  const auto &rows = recovery.subsegments;
  tf::sequenced_generate(
      tf::make_sequence_range(piece_from, rows.size()), features,
      [&](std::size_t k, auto &out, tet_edge_star<Index> &star) {
        const Index x = rows[k].a, y = rows[k].b;
        if (tet_piece_row(recovery, x, y) != Index(k))
          return;
        tet_edge_ref<Index> edge{};
        if (!find_tet_edge(owner, x, y, edge, star))
          return;
        const auto px = at(x), py = at(y);
        double best = std::numeric_limits<double>::infinity();
        Index chosen = Index(-1);
        auto spin = edge;
        do {
          const Index apex = tet_edge_corners(owner, spin)[2];
          if (apex != Owner::infinite &&
              tet_segment_encroached(owner, x, y,
                                     tet_site_position(owner, apex))) {
            const auto q = at(apex);
            double ab[3], aq[3], ab2 = 0, t = 0;
            for (std::size_t c = 0; c < 3; ++c) {
              ab[c] = py[c] - px[c];
              aq[c] = q[c] - px[c];
              ab2 += ab[c] * ab[c];
              t += ab[c] * aq[c];
            }
            t = ab2 > 0 ? t / ab2 : 0;
            double d2 = 0;
            for (std::size_t c = 0; c < 3; ++c)
              d2 += (aq[c] - t * ab[c]) * (aq[c] - t * ab[c]);
            if (d2 < best) {
              best = d2;
              chosen = apex;
            }
          }
          spin = tet_edge_next(owner, spin);
        } while (spin.cell != edge.cell);
        if (chosen != Index(-1))
          out.push_back({tet_segment_level,
                         {std::min(x, y), std::max(x, y), Index(-1)},
                         tet_site_position(owner, chosen),
                         Index(-1),
                         chosen});
      },
      tet_edge_star<Index>{}, tf::checked);
  const auto &named = recovery.facet_rows;
  tf::sequenced_generate(
      tf::make_sequence_range(facet_from, named.size()), features,
      [&](std::size_t r, auto &out) {
        const Index cell = named[r];
        if (owner._states[std::size_t(cell)] != tet_state::live ||
            std::size_t(cell) >= owner._protected_slots.size() ||
            !owner._protected_slots[std::size_t(cell)])
          return;
        const auto row = owner._corners[std::size_t(cell)];
        const std::array<Index, 4> corners{row[0], row[1], row[2], row[3]};
        for (std::size_t slot = 0; slot < 4; ++slot) {
          if (!tet_facet_is_protected(owner, cell, slot))
            continue;
          auto key = tet_facet(corners, slot);
          std::sort(key.begin(), key.end());
          const auto p0 = at(key[0]), p1 = at(key[1]), p2 = at(key[2]);
          double u[3], v[3];
          for (std::size_t c = 0; c < 3; ++c) {
            u[c] = p1[c] - p0[c];
            v[c] = p2[c] - p0[c];
          }
          const double n[3] = {u[1] * v[2] - u[2] * v[1],
                               u[2] * v[0] - u[0] * v[2],
                               u[0] * v[1] - u[1] * v[0]};
          const double nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
          if (!(nn > 0))
            continue;
          const Index mate = owner._neighbors[std::size_t(cell)][slot];
          std::size_t back = 0;
          while (back < 4 && owner._neighbors[std::size_t(mate)][back] != cell)
            ++back;
          const Index apexes[2] = {
              corners[slot], back < 4 ? owner._corners[std::size_t(mate)][back]
                                      : Owner::infinite};
          double best = std::numeric_limits<double>::infinity();
          Index chosen = Index(-1);
          for (const Index apex : apexes) {
            if (apex == Owner::infinite ||
                tet_orient3d_sites(owner, key[0], key[1], key[2], apex) == 0 ||
                !tet_facet_encroached(owner, key[0], key[1], key[2],
                                      tet_site_position(owner, apex)))
              continue;
            const auto q = at(apex);
            double w[3];
            for (std::size_t c = 0; c < 3; ++c)
              w[c] = q[c] - p0[c];
            const double rise = (w[0] * n[0] + w[1] * n[1] + w[2] * n[2]) / nn;
            double f[3];
            for (std::size_t c = 0; c < 3; ++c)
              f[c] = w[c] - rise * n[c];
            // the projection's weights, each against the normal
            const auto weight = [&n](const double *a, const double *b) {
              const double c[3] = {a[1] * b[2] - a[2] * b[1],
                                   a[2] * b[0] - a[0] * b[2],
                                   a[0] * b[1] - a[1] * b[0]};
              return c[0] * n[0] + c[1] * n[1] + c[2] * n[2];
            };
            const double to_u[3] = {u[0] - f[0], u[1] - f[1], u[2] - f[2]};
            const double to_v[3] = {v[0] - f[0], v[1] - f[1], v[2] - f[2]};
            const double minus[3] = {-f[0], -f[1], -f[2]};
            if (!(weight(to_u, to_v) >= 0 && weight(to_v, minus) >= 0 &&
                  weight(minus, to_u) >= 0))
              continue;
            const double d2 = rise * rise * nn;
            if (d2 < best) {
              best = d2;
              chosen = apex;
            }
          }
          if (chosen != Index(-1))
            out.push_back({tet_facet_level, key,
                           tet_site_position(owner, chosen), Index(-1),
                           chosen});
        }
      },
      tf::checked);
}

} // namespace tf::topology::cdt::dt3
