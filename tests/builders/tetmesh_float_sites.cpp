/**
 * @file tetmesh_float_sites.cpp
 * @brief The compiled tet mesher for int32 indices, float coordinates with
 * caller-supplied sites, double coordinates out
 *
 * Copyright (c) 2026 Ziga Sajovic, XLAB
 */

#include "tetmesh_builders.hpp"

#include <trueform/core/return_report.hpp>
#include <trueform/reindex/return_index_map.hpp>
#include <trueform/tetmesh/make_tet_mesh.hpp>

namespace tf::test {

auto build_tet_mesh_with_sites(
    const tf::polygons_buffer<int, float, 3, 3> &mesh,
    const tf::points_buffer<float, 3> &sites) -> double_tet_mesh_t {
  return tf::make_tet_mesh<tf::none_t, double>(
      mesh.polygons(), sites.points(), tf::return_report,
      tf::return_index_map);
}

} // namespace tf::test
