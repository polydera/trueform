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
#include "../../../../core/algorithm/reduce.hpp"
#include "../../../../core/algorithm/sequenced_generate.hpp"
#include "../../../../core/buffer.hpp"
#include "../../../../core/checked.hpp"
#include "../../../../core/config/verify.hpp"
#include "../../../../core/views/drop.hpp"
#include "../../../../core/views/sequence_range.hpp"
#include "../reserve_tet_protection.hpp"
#include "../tet_deep_site.hpp"
#include "../tet_facet_is_protected.hpp"
#include "../tet_facets.hpp"
#include "../tet_orient3d_sites.hpp"
#include "../tet_site_position.hpp"
#include "../tet_state.hpp"
#include "./tet_refinement_cavities.hpp"
#include "./tet_refinement_proposal.hpp"
#include "./tet_site_blocks.hpp"
#include "./tet_star_edge.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

namespace tf::topology::cdt::dt3 {

/// Insert the `admitted` proposals into `owner`, in parallel: their
/// cavities are pairwise disjoint and no two meet across a facet
/// (@ref elect_tet_proposals), so every star writes only rows and slots no
/// other star touches. Admitted proposal `i` appends the site at slot
/// `first + i`, named `next + i` from the owner's first fresh name, where it
/// stands below the frame its deep row stated; its cavity's cells die and
/// its star is written, one cell per boundary facet — the facet's corners as
/// the cell outside winds them, then the site — into the cavity's own rows
/// first and the fresh rows the counts and one prefix reserve past the
/// complex's after (`fresh`), linked within the star across the boundary's
/// edges, each paired with the one other facet holding it, and across the
/// facet into the slot of the cell outside. A star cell keeps its base
/// facet's protection and its owner, and takes the `winding` of the cavity,
/// which one region holds by the walls: the greatest its cells hold, so a
/// cell the winding has not reached yet takes it from the rest. The site cells
/// the stars moved settle on the least live row holding each site, and
/// where the owner records its writes a star row the record holds since its
/// mark counts the write and every other is appended in proposal order, by a
/// count per star (`unrecorded`) and one prefix, so the product is the same
/// at any worker count. Returns
/// false, writing nothing, where the rows or the sites would pass the owner's
/// capacity. A star whose cavity the shrink cut (`shrunk`) stamps its rows
/// `round` in `seeded`: the only stars the restoration need read, the rest
/// standing Delaunay as their whole cavities state them. O(sum of the
/// stars) plus one prefix over the admitted.
template <typename Owner>
auto insert_tet_proposals(
    Owner &owner,
    const tf::buffer<tet_refinement_proposal<
        typename Owner::index_type, typename Owner::coord_type>> &proposals,
    const tet_refinement_cavities<typename Owner::index_type> &cavities,
    const tf::buffer<typename Owner::index_type> &admitted,
    tf::buffer<int> &winding, tf::buffer<typename Owner::index_type> &fresh,
    tf::buffer<typename Owner::index_type> &unrecorded,
    tf::buffer<typename Owner::index_type> &patches,
    const tet_site_blocks<typename Owner::index_type,
                          typename Owner::coord_type> &blocks,
    const tf::buffer<char> &shrunk, std::uint32_t round,
    tf::buffer<std::uint32_t> &seeded) -> bool {
  using Index = typename Owner::index_type;
  const std::size_t count = admitted.size();
  if (!count)
    return true;
  const auto &cells = cavities.cells;
  const auto &facets = cavities.facets;
  fresh.allocate(count + 1);
  fresh[0] = Index(0);
  std::size_t dying = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t p = std::size_t(admitted[i]);
    const std::size_t k = cells[p].size(), b = facets[p].size();
    fresh[i + 1] = Index(std::size_t(fresh[i]) + (b > k ? b - k : 0));
    dying += k > b ? k - b : 0;
  }
  const std::size_t standing = owner._corners.size();
  const std::size_t rows = standing + std::size_t(fresh[count]);
  const std::size_t first = tet_site_count(owner);
  const std::size_t next = owner._next_name;
  const std::size_t input = owner._index_map.f().size();
  if (rows > std::size_t(Owner::max_tets) ||
      count > std::size_t(Owner::max_sites) - std::max(first, next) ||
      count > std::size_t(Owner::max_sites) - input)
    return false;
  const auto row_of = [&cells, &facets, &admitted, &fresh,
                       standing](std::size_t i, std::size_t j) {
    const auto cavity = cells[std::size_t(admitted[i])];
    const std::size_t reused =
        std::min(cavity.size(), facets[std::size_t(admitted[i])].size());
    return j < reused ? cavity[j]
                      : Index(standing + std::size_t(fresh[i]) + j - reused);
  };

  owner._corners.reallocate(rows);
  owner._neighbors.reallocate(rows);
  owner._states.reallocate(rows);
  const bool protects = owner._protected_slots.size() != 0;
  if (protects)
    reserve_tet_protection(owner);
  {
    const std::size_t known = winding.size();
    winding.reallocate(rows);
    tf::parallel_fill(tf::drop(winding, known), 0);
  }
  if (seeded.size() < rows) {
    const std::size_t known = seeded.size();
    seeded.reallocate(rows);
    tf::parallel_fill(tf::drop(seeded, known), std::uint32_t(0));
  }

  // the sites, each where its proposal's point stands
  owner._floors.reallocate(first + count);
  owner._index_map.f().reallocate(input + count);
  owner._index_map.kept_ids().reallocate(first + count);
  const bool patched = patches.size() == first;
  if (patched)
    patches.reallocate(first + count);
  tf::parallel_for_each(
      tf::make_sequence_range(count),
      [&owner, &proposals, &admitted, &patches, &blocks, patched, first, next,
       input](std::size_t i) {
        const auto &point = proposals[std::size_t(admitted[i])].point;
        owner._floors[first + i] = {Index(next + i), point.floor};
        owner._index_map.f()[input + i] = Index(first + i);
        owner._index_map.kept_ids()[first + i] = Index(input + i);
        if (patched)
          patches[first + i] = blocks.nodes.size()
                                   ? tet_site_block_of(blocks, point.floor)
                                   : Index(-1);
      },
      tf::checked);
  {
    tf::buffer<tet_deep_site<Index>> deep;
    tf::sequenced_generate(
        tf::make_sequence_range(count), deep,
        [&proposals, &admitted, next](std::size_t i, auto &out) {
          const auto &point = proposals[std::size_t(admitted[i])].point;
          if (point.depth)
            out.push_back({Index(next + i), point.depth, point.residual});
        },
        tf::checked);
    if (deep.size()) {
      auto &at = owner._deep_at;
      const std::size_t known = at.size(), standing_rows = owner._deep.size();
      if (known < next + count) {
        at.reallocate(next + count);
        tf::parallel_fill(tf::drop(at, known), Owner::none);
      }
      owner._deep.reallocate(standing_rows + deep.size());
      tf::parallel_for_each(
          tf::make_sequence_range(deep.size()),
          [&owner, &deep, standing_rows](std::size_t r) {
            owner._deep[standing_rows + r] = deep[r];
            owner._deep_at[std::size_t(deep[r].id)] = Index(standing_rows + r);
          },
          tf::checked);
      for (const auto &row : deep)
        owner._deepest = std::max(owner._deepest, row.depth);
    }
  }
  owner._next_name = next + count;
  if (owner._record_site_cells)
    owner._site_cells.resize(first + count, Owner::none);

  // the stars: an edge of a star's boundary is held by exactly two of its
  // facets, the boundary being a sphere every facet of which the site sees
  struct local_t {
    tf::buffer<tet_star_edge<Index>> edges;
    tf::buffer<Index> across;
  };
  tf::parallel_for_each(
      tf::make_sequence_range(count),
      [&](std::size_t i, local_t &local) {
        const std::size_t p = std::size_t(admitted[i]);
        const auto cavity = cells[p];
        const auto boundary = facets[p];
        const std::size_t b = boundary.size();
        const Index apex = Index(first + i);
        int wound = winding[std::size_t(cavity[0])];
        for (const Index cell : cavity)
          wound = std::max(wound, winding[std::size_t(cell)]);
        auto &edges = local.edges;
        auto &across = local.across;
        edges.allocate(3 * b);
        across.allocate(3 * b);
        for (std::size_t j = 0; j < b; ++j) {
          const auto f =
              tet_facet(owner._corners[std::size_t(boundary[j].cell)],
                        std::size_t(boundary[j].slot));
          for (std::size_t e = 0; e < 3; ++e) {
            const Index u = f[(e + 1) % 3], v = f[(e + 2) % 3];
            edges[3 * j + e] = {std::min(u, v), std::max(u, v), Index(j),
                                Index(e)};
          }
        }
        std::sort(edges.begin(), edges.end());
        for (std::size_t t = 0; t < 3 * b; t += 2) {
          const auto &x = edges[t];
          const auto &y = edges[t + 1];
          if constexpr (tf::core::verification)
            tf::core::verify(x.lo == y.lo && x.hi == y.hi &&
                                 (t + 2 == 3 * b || !(edges[t + 2].lo == x.lo &&
                                                      edges[t + 2].hi == x.hi)),
                             "two facets of a star's boundary hold each edge");
          across[3 * std::size_t(x.facet) + std::size_t(x.slot)] = y.facet;
          across[3 * std::size_t(y.facet) + std::size_t(y.slot)] = x.facet;
        }
        for (std::size_t j = b; j < cavity.size(); ++j)
          owner._states[std::size_t(cavity[j])] = tet_state::dead;
        for (std::size_t j = 0; j < b; ++j) {
          const auto outer = boundary[j];
          const auto f = tet_facet(owner._corners[std::size_t(outer.cell)],
                                   std::size_t(outer.slot));
          const Index row = row_of(i, j);
          auto corners = owner._corners[std::size_t(row)];
          auto links = owner._neighbors[std::size_t(row)];
          for (std::size_t e = 0; e < 3; ++e) {
            corners[e] = f[e];
            links[e] = row_of(i, std::size_t(across[3 * j + e]));
          }
          corners[3] = apex;
          links[3] = outer.cell;
          owner._neighbors[std::size_t(outer.cell)][std::size_t(outer.slot)] =
              row;
          owner._states[std::size_t(row)] = tet_state::live;
          winding[std::size_t(row)] = wound;
          if (shrunk[p])
            seeded[std::size_t(row)] = round;
          if (protects) {
            const bool held = tet_facet_is_protected(owner, outer.cell,
                                                     std::size_t(outer.slot));
            owner._protected_slots[std::size_t(row)] =
                std::uint8_t(held ? 1u << 3 : 0u);
            for (std::size_t slot = 0; slot < 3; ++slot)
              owner._owners[4 * std::size_t(row) + slot] = Owner::none;
            owner._owners[4 * std::size_t(row) + 3] =
                held ? owner._owners[4 * std::size_t(outer.cell) +
                                     std::size_t(outer.slot)]
                     : Owner::none;
          }
          if constexpr (tf::core::verification)
            tf::core::verify(tet_orient3d_sites(owner, f[0], f[1], f[2], apex) >
                                 0,
                             "a star cell is positively oriented");
        }
      },
      local_t{}, tf::checked(64));
  owner._n_dead += dying;
  owner._canonical = false;
  owner._hint = row_of(0, 0);

  // every site a star holds: its cell, if the star took it, lowered to the
  // least live star row holding it — a minimum over a set, order-free
  const auto for_each_star_corner = [&](const auto &f) {
    tf::parallel_for_each(
        tf::make_sequence_range(count),
        [&](std::size_t i) {
          const std::size_t b = facets[std::size_t(admitted[i])].size();
          for (std::size_t j = 0; j < b; ++j) {
            const Index row = row_of(i, j);
            for (auto corner : owner._corners[std::size_t(row)])
              f(std::size_t(corner), row);
          }
        },
        tf::checked(64));
  };
  if (owner._record_site_cells)
    for_each_star_corner([&owner](std::size_t site, Index row) {
      owner._site_cells.settle(site, row, [&owner, site](Index at) {
        if (at < 0 || owner._states[std::size_t(at)] != tet_state::live)
          return false;
        const auto held = owner._corners[std::size_t(at)];
        return std::find(held.begin(), held.end(), Index(site)) != held.end();
      });
    });
  if (owner._record_written) {
    auto &written = owner._written;
    auto &at = owner._written_at;
    if (at.size() < rows) {
      const std::size_t known = at.size();
      at.reallocate(rows);
      tf::parallel_fill(tf::drop(at, known), Owner::none);
    }
    const std::size_t floor = owner._written_floor;
    const std::size_t recorded = written.size();
    const auto ticket = [&](Index row) {
      const Index k = at[std::size_t(row)];
      return k != Owner::none && std::size_t(k) >= floor &&
                     std::size_t(k) < recorded &&
                     written[std::size_t(k)].row == row
                 ? k
                 : Owner::none;
    };
    // the stars' rows are distinct, so each counts on its own record: a
    // count per star, one prefix, and every star appends its own
    auto &counts = unrecorded;
    counts.allocate(count + 1);
    counts[0] = Index(0);
    tf::parallel_for_each(
        tf::make_sequence_range(count),
        [&](std::size_t i) {
          const std::size_t b = facets[std::size_t(admitted[i])].size();
          Index n = 0;
          for (std::size_t j = 0; j < b; ++j) {
            const Index row = row_of(i, j);
            const Index k = ticket(row);
            if (k != Owner::none)
              ++written[std::size_t(k)].writes;
            else
              ++n;
          }
          counts[i + 1] = n;
        },
        tf::checked(64));
    for (std::size_t i = 0; i < count; ++i)
      counts[i + 1] = counts[i + 1] + counts[i];
    written.reallocate(recorded + std::size_t(counts[count]));
    tf::parallel_for_each(
        tf::make_sequence_range(count),
        [&](std::size_t i) {
          const std::size_t b = facets[std::size_t(admitted[i])].size();
          std::size_t to = recorded + std::size_t(counts[i]);
          for (std::size_t j = 0; j < b; ++j) {
            const Index row = row_of(i, j);
            if (ticket(row) != Owner::none)
              continue;
            written[to] = {row, 1u};
            at[std::size_t(row)] = Index(to);
            ++to;
          }
        },
        tf::checked(64));
  }
  return true;
}

} // namespace tf::topology::cdt::dt3
