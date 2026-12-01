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
#include "../topology/cdt/dt3/tet_execution_tuning.hpp"
#include "./tet_mesh_surface.hpp"
#include <cstddef>
#include <type_traits>

namespace tf {

/// @ingroup tetmesh
/// @brief The facts of one @ref tf::make_tet_mesh call, the 2D CDT's shape
///        (@ref tf::cdt_config).
///
/// `split_constraints` resolves the surface: a crossing the recovery meets
/// is cut in a drain. `false` takes the surface as given, and a crossing in
/// it refuses. `tolerance`, in the input's coordinates, is plane pooling
/// and nothing else: the entrance pools faces that one plane within it
/// could hold onto that plane, and builds no tree and no link for it
/// (@ref tf::exact::input_lattice::build_pooled). `site_budget_ratio`
/// bounds the sites a run may hold per site its entrance states, one budget
/// the recovery's splits and face points and the drains' mints all consume:
/// a split or face point of the recovery that would pass it refuses as
/// `budget` (@ref tf::tet_mesh_report::refused_budget), and a drain whose
/// mints it cannot hold refuses the run (`budget_drains` in the census).
/// `quality` is the bound on
/// a kept cell's circumradius over its shortest edge the mesher refines
/// toward, inserting points of its own inside the regions it keeps, their
/// sites spending the same budget (@ref tf::tet_mesh_report::refinement);
/// `0` refines nothing; `surface` states what it may do to the recovered
/// surface (@ref tf::tet_mesh_surface), preserved unless refinable is asked.
/// `size_factor` SCALES the sizing: the target edge at a point is the
/// surface's own size there — the mean length of each vertex's surface
/// edges — DIVIDED by it, plus `gradation` times the distance to the
/// surface, so `1` asks for the surface's own edges, a factor above one for
/// finer cells and one below for coarser; `gradation` at `0`, the default,
/// sizes the interior uniformly. The mesher proposes and inserts the sized
/// points in rounds before any quality round (@ref
/// tf::tet_mesh_report::refinement), and `0` states no sizing.
/// `restore_between_rounds` restores the Delaunay property after every round
/// of the sizing; `false`, the default, leaves the stars the rounds wrote.
/// All are set by name. Implicitly constructible from `bool` alone; a number
/// converts to nothing.
struct tet_mesh_config {
  bool split_constraints = true;
  double tolerance = 0.0;
  std::size_t site_budget_ratio =
      tf::topology::cdt::dt3::tet_execution_tuning::site_budget_ratio;
  double quality = 0.0;
  tet_mesh_surface surface = tet_mesh_surface::preserved;
  double size_factor = 0.0;
  double gradation = 0.0;
  bool restore_between_rounds = false;

  constexpr tet_mesh_config() = default;
  template <typename Split,
            std::enable_if_t<std::is_same_v<Split, bool>, int> = 0>
  constexpr tet_mesh_config(Split split) : split_constraints(split) {}
  template <typename Split,
            std::enable_if_t<std::is_same_v<Split, bool>, int> = 0>
  constexpr tet_mesh_config(Split split, double tolerance)
      : split_constraints(split), tolerance(tolerance) {}
};

} // namespace tf
