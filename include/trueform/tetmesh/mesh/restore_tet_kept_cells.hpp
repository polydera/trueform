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
#include "../../core/range.hpp"
#include "../../topology/cdt/dt3/clear_tet_written_rows.hpp"
#include "../../topology/cdt/dt3/recovery/restore_tet_delaunay.hpp"
#include "../../topology/cdt/dt3/recovery/tet_kept_rows.hpp"
#include "../../topology/cdt/dt3/recovery/tet_segment_recovery.hpp"
#include "../regions/tet_regions.hpp"
#include "./carry_tet_kept_cells.hpp"
#include <cstddef>

namespace tf::tetmesh {

/// Restore the region-labeled complex `owner` to Delaunay wherever flips reach
/// among the cells `regions` keeps: the rows the recovery recorded that the
/// region labeling winds positively seed the restoration (@ref
/// restore_tet_delaunay), the segments of `recovery` barred, and the regions
/// carried onto the rows its flips wrote (@ref carry_tet_kept_cells), which
/// publishes it canonically: a refinement reads the restored complex in row
/// order. The rows are recorded no further. Returns the recorded edges no
/// flip removed.
template <typename Owner, typename Faces, typename Coord>
auto restore_tet_kept_cells(Owner &owner, const Faces &faces,
                            tet_regions<typename Owner::index_type> &regions,
                            tf::topology::cdt::dt3::tet_segment_recovery<
                                typename Owner::index_type, Coord> &recovery)
    -> std::size_t {
  using Index = typename Owner::index_type;
  const std::size_t n_finite = owner._n_finite;
  const int *winding = regions.winding.begin();
  const std::size_t left = tf::topology::cdt::dt3::restore_tet_delaunay(
      owner, recovery,
      tf::topology::cdt::dt3::tet_kept_rows<Index>{
          tf::make_range(winding, winding + n_finite), true});
  owner._record_written = false;
  tf::topology::cdt::dt3::clear_tet_written_rows(owner);
  carry_tet_kept_cells(owner, faces, regions, [](Index) { return false; });
  return left;
}

} // namespace tf::tetmesh
