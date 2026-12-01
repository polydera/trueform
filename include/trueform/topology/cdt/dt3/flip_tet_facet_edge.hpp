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
#include "../../../core/config/verify.hpp"
#include "../../../core/small_vector.hpp"
#include "./merge_tet_shared_owners.hpp"
#include "./share_tet_facet.hpp"
#include "./state_tet_facet_protection.hpp"
#include "./tet_edge_ref.hpp"
#include "./tet_execution_tuning.hpp"
#include "./tet_facet_edge_flip.hpp"
#include "./tet_facet_is_protected.hpp"
#include "./tet_facet_key.hpp"
#include "./tet_facet_owner.hpp"
#include "./tet_insphere_sign_sites.hpp"
#include "./tet_orient3d_sites.hpp"
#include "./tet_shared_owners.hpp"
#include "./write_tet.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

namespace tf::topology::cdt::dt3 {

/// Flip the edge a b of `edge` within its facet: where exactly two protected
/// subfaces a b c and a b d stand about it, owned alike — one face, or two
/// equal stacks — the edge is no segment, and d lies inside the circle of
/// a b c in their plane while a and b lie strictly apart across c d, the
/// facet's other diagonal c d replaces it. The circle is the plane's section
/// of the circumsphere of a cell on a b c, so the test is that cell's
/// insphere read against d, exact at the deepest depth among them and
/// strict, with no symbolic tie-break: a quad whose four corners stand on
/// one circle keeps its diagonal, so the verdict is the four points' own,
/// the same from either side.
///
/// THE REWRITE IS A CONE PER SIDE: the cells about a b on one side of the
/// facet fill the region over the quad a c b d, which is rewritten as the
/// cone from one of that side's apexes x — over every face of the region
/// x is not on, the new floor c d a and c d b among them — taken where x
/// lies strictly inside every such face, its kernel; a hull side, whose one
/// apex is the infinite vertex, is the hull's own cone. A side of one apex
/// is the 4-4 of the quad. Every row a side held is rewritten on that side,
/// the rows past them appended, so a lane stated per row keeps its value on
/// every reused row and an appended row lies in the region of every cell it
/// meets across an unprotected facet. The outer facets keep their links and
/// protection, the two new subfaces carry the protection, the owner and the
/// stack the old pair held, and the edge a b dies. All or nothing: every
/// predicate is read before a row is written, and `refused` writes none.
/// Serial: the rows it appends are the complex's own. Where not `Writes`,
/// only whether the edge stands is read: an edge it would not keep reads
/// `flipped`, and nothing is written, so such reads run side by side.
template <bool Writes = true, typename Owner, typename IsSegment>
auto flip_tet_facet_edge(Owner &owner,
                         const tet_edge_ref<typename Owner::index_type> &edge,
                         const IsSegment &is_segment)
    -> tet_facet_edge_flip<typename Owner::index_type> {
  using Index = typename Owner::index_type;
  using ref_t = tet_edge_ref<Index>;
  using result_t = tet_facet_edge_flip<Index>;
  using key_t = std::array<Index, 3>;
  using cell_t = std::array<Index, 4>;
  constexpr std::size_t limit = tet_execution_tuning::facet_flip_ring;
  const result_t kept{tet_facet_edge_verdict::kept, {}};
  const result_t refused{tet_facet_edge_verdict::refused, {}};
  const auto corners = tet_edge_corners(owner, edge);
  const Index a = corners[0], b = corners[1];
  if (a == Owner::infinite || b == Owner::infinite || is_segment(a, b))
    return kept;
  tf::small_vector<ref_t, limit> ring;
  {
    auto spin = edge;
    do {
      if (ring.size() == limit)
        return refused;
      ring.push_back(spin);
      spin = tet_edge_next(owner, spin);
    } while (spin.cell != edge.cell);
  }
  const std::size_t n = ring.size();
  const auto apex = [&owner, &ring, n](std::size_t k) {
    return tet_edge_corners(owner, ring[k % n])[2];
  };
  const auto orient = [&owner](Index p, Index q, Index r, Index s) {
    return tet_orient3d_sites(owner, p, q, r, s);
  };
  // the two subfaces about a b, at ring positions `p` before `q`
  std::size_t p = limit, q = limit, held = 0;
  for (std::size_t k = 0; k < n; ++k)
    if (tet_facet_is_protected(owner, ring[k].cell, tet_edge_oppo(ring[k]))) {
      ++held;
      (p == limit ? p : q) = k;
    }
  if (held != 2)
    return kept;
  const auto owner_at = [&owner, &ring](std::size_t k) {
    return owner
        ._owners[4 * std::size_t(ring[k].cell) + tet_edge_oppo(ring[k])];
  };
  const Index face = owner_at(p);
  if (face != owner_at(q))
    return kept;
  const Index c = apex(p), d = apex(q);
  if (c == Owner::infinite || d == Owner::infinite || orient(a, b, c, d) != 0)
    return kept;
  const key_t key_c = tet_facet_key(key_t{a, b, c});
  const key_t key_d = tet_facet_key(key_t{a, b, d});
  tf::small_vector<tet_facet_owner<Index>, 4> stack;
  if (face == Owner::shared_owner) {
    const auto at_c = tet_shared_owners(owner, key_c);
    const auto at_d = tet_shared_owners(owner, key_d);
    if (at_c.second - at_c.first != at_d.second - at_d.first)
      return kept;
    for (auto x = at_c.first, y = at_d.first; x != at_c.second; ++x, ++y)
      if (x->face != y->face || x->layers != y->layers)
        return kept;
    for (auto x = at_c.first; x != at_c.second; ++x)
      stack.push_back(*x);
  }
  // a finite cell on a b c, whose sphere's section is the circle
  {
    std::size_t k = p;
    if (apex(p + 1) == Owner::infinite)
      k = (p + n - 1) % n;
    const auto row = owner._corners[std::size_t(ring[k].cell)];
    if (row[3] == Owner::infinite)
      return refused;
    if (tet_insphere_sign_sites(owner, row[0], row[1], row[2], row[3], d) <= 0)
      return kept;
    const Index x = k == p ? apex(p + 1) : apex(p + n - 1);
    const int oa = orient(c, d, x, a), ob = orient(c, d, x, b);
    if (oa == 0 || ob == 0 || oa == ob)
      return kept;
  }
  if constexpr (!Writes)
    return result_t{tet_facet_edge_verdict::flipped, {}};
  // each side's cone, decided on the points
  tf::small_vector<cell_t, 2 * limit> made;
  std::array<std::size_t, 2> made_at{};
  tf::small_vector<Index, limit> chain;
  std::array<Index, 2> cone{};
  for (std::size_t side = 0; side < 2; ++side) {
    const std::size_t from = side ? q : p, to = side ? p + n : q;
    chain.clear();
    for (std::size_t k = from; k <= to; ++k)
      chain.push_back(apex(k));
    const std::size_t inner = chain.size() - 2;
    bool hull = false;
    for (std::size_t j = 1; j <= inner; ++j)
      hull = hull || chain[j] == Owner::infinite;
    made_at[side] = made.size();
    if (hull) {
      if (inner != 1)
        return refused;
      cone[side] = Owner::infinite;
      made.push_back({c, d, a, Owner::infinite});
      made.push_back({c, d, b, Owner::infinite});
      continue;
    }
    std::size_t chosen = 0;
    for (std::size_t j = 1; j <= inner && !chosen; ++j) {
      const Index x = chain[j];
      bool sees = orient(c, d, a, x) != 0;
      for (std::size_t i = 0; i + 1 < chain.size() && sees; ++i) {
        if (chain[i] == x || chain[i + 1] == x)
          continue;
        const Index t0 = chain[i], t1 = chain[i + 1];
        const int over_a = orient(a, t0, t1, x);
        const int over_b = orient(b, t0, t1, x);
        sees = over_a != 0 && over_a == orient(a, t0, t1, b) && over_b != 0 &&
               over_b == orient(b, t0, t1, a);
      }
      if (sees)
        chosen = j;
    }
    if (!chosen)
      return refused;
    const Index x = chain[chosen];
    cone[side] = x;
    for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
      if (chain[i] == x || chain[i + 1] == x)
        continue;
      made.push_back({x, a, chain[i], chain[i + 1]});
      made.push_back({x, b, chain[i], chain[i + 1]});
    }
    made.push_back({x, c, d, a});
    made.push_back({x, c, d, b});
  }
  // a finite cell positive; a hull cell wound with the other side's apex
  // on the negative side of its facet
  for (std::size_t m = 0; m < made.size(); ++m) {
    auto &cell = made[m];
    if (cell[3] == Owner::infinite) {
      const Index inside = cone[m < made_at[1] ? 1 : 0];
      if (orient(cell[0], cell[1], cell[2], inside) > 0)
        std::swap(cell[0], cell[1]);
      continue;
    }
    const int o = orient(cell[0], cell[1], cell[2], cell[3]);
    if (o == 0)
      return refused;
    if (o < 0)
      std::swap(cell[2], cell[3]);
  }
  const std::size_t first = owner._corners.size();
  if (made.size() < n ||
      first + (made.size() - n) > std::size_t(Owner::max_tets))
    return refused;
  const std::size_t fresh = made.size() - n;
  // the outer facets, every one a link and a protection carried
  struct carried {
    key_t key;
    Index across;
    std::size_t back;
    bool protect;
    Index owner;
  };
  tf::small_vector<carried, 2 * limit> outer;
  const auto in_ring = [&ring](Index cell) {
    for (const auto &r : ring)
      if (r.cell == cell)
        return true;
    return false;
  };
  for (const auto &r : ring) {
    const auto row = owner._corners[std::size_t(r.cell)];
    const cell_t now{row[0], row[1], row[2], row[3]};
    for (std::size_t s = 0; s < 4; ++s) {
      const Index across = owner._neighbors[std::size_t(r.cell)][s];
      if (in_ring(across))
        continue;
      std::size_t back = 0;
      while (back < 4 && owner._neighbors[std::size_t(across)][back] != r.cell)
        ++back;
      const bool protect = tet_facet_is_protected(owner, r.cell, s);
      outer.push_back(
          {tet_facet_key(now, s), across, back, protect,
           protect ? owner._owners[4 * std::size_t(r.cell) + s] : Owner::none});
    }
  }
  std::sort(outer.begin(), outer.end(),
            [](const carried &x, const carried &y) { return x.key < y.key; });
  // the subfaces' stacks leave with the flip, the made subfaces' join
  for (const auto &o : stack) {
    owner._shared_leaving.push_back({key_c, o.face, o.layers});
    owner._shared_leaving.push_back({key_d, o.face, o.layers});
  }
  state_tet_facet_protection(owner, ring[p].cell, tet_edge_oppo(ring[p]), false,
                             Owner::none);
  state_tet_facet_protection(owner, ring[q].cell, tet_edge_oppo(ring[q]), false,
                             Owner::none);
  // each side's cells on that side's rows, the rest appended
  owner._canonical = false;
  owner._corners.reallocate(first + fresh);
  owner._neighbors.reallocate(first + fresh);
  owner._states.reallocate(first + fresh);
  tf::small_vector<Index, 2 * limit> rows;
  rows.resize(made.size());
  std::size_t next = first;
  for (std::size_t side = 0; side < 2; ++side) {
    const std::size_t begin = made_at[side];
    const std::size_t end = side ? made.size() : made_at[1];
    const std::size_t from = side ? q : p, to = side ? p + n : q;
    std::size_t old = from;
    for (std::size_t m = begin; m < end; ++m)
      rows[m] = old < to ? ring[old++ % n].cell : Index(next++);
    if constexpr (tf::core::verification)
      tf::core::verify(old == to, "a side's cone takes every row it held");
  }
  for (std::size_t m = 0; m < made.size(); ++m)
    write_tet(owner, rows[m], made[m][0], made[m][1], made[m][2], made[m][3]);
  struct held_t {
    Index row;
    std::size_t slot;
    Index owner;
  };
  tf::small_vector<held_t, 2 * limit> protect;
  const key_t made_a = tet_facet_key(key_t{c, d, a});
  const key_t made_b = tet_facet_key(key_t{c, d, b});
  std::array<Index, 2> subfaces{Owner::none, Owner::none};
  for (std::size_t m = 0; m < made.size(); ++m) {
    const Index row = rows[m];
    const auto now = owner._corners[std::size_t(row)];
    const cell_t read{now[0], now[1], now[2], now[3]};
    auto link = owner._neighbors[std::size_t(row)];
    for (std::size_t s = 0; s < 4; ++s) {
      if (link[s] != Owner::none)
        continue;
      const auto key = tet_facet_key(read, s);
      const auto out = std::lower_bound(
          outer.begin(), outer.end(), key,
          [](const carried &x, const key_t &y) { return x.key < y; });
      if (out != outer.end() && out->key == key) {
        link[s] = out->across;
        owner._neighbors[std::size_t(out->across)][out->back] = row;
        if (out->protect)
          protect.push_back({row, s, out->owner});
        continue;
      }
      for (std::size_t j = 0; j < made.size() && link[s] == Owner::none; ++j) {
        if (j == m)
          continue;
        const auto mate = owner._corners[std::size_t(rows[j])];
        const cell_t other{mate[0], mate[1], mate[2], mate[3]};
        for (std::size_t t = 0; t < 4; ++t)
          if (tet_facet_key(other, t) == key) {
            link[s] = rows[j];
            owner._neighbors[std::size_t(rows[j])][t] = row;
            break;
          }
      }
      if constexpr (tf::core::verification)
        tf::core::verify(link[s] != Owner::none,
                         "every cell an in-facet flip makes is linked");
      if (key == made_a || key == made_b) {
        protect.push_back({row, s, face});
        subfaces[key == made_a ? 0 : 1] = row;
      }
    }
  }
  for (const auto &h : protect)
    if (!tet_facet_is_protected(owner, h.row, h.slot))
      state_tet_facet_protection(owner, h.row, h.slot, true, h.owner);
  for (const auto &o : stack) {
    share_tet_facet(owner, made_a, o.face, o.layers);
    share_tet_facet(owner, made_b, o.face, o.layers);
  }
  merge_tet_shared_owners(owner);
  if (owner._record_killed)
    owner._killed.push_back({std::min(a, b), std::max(a, b)});
  owner._hint = rows[made_at[cone[0] == Owner::infinite ? 1 : 0]];
  owner._delaunay = false;
  return {tet_facet_edge_verdict::flipped, subfaces};
}

} // namespace tf::topology::cdt::dt3
