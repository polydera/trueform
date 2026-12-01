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
#include "../../core/config/verify.hpp"
#include "../../topology/cdt/dt3/check_tetrahedralization_validity.hpp"
#include "../regions/carry_tet_regions.hpp"
#include "../regions/tet_regions.hpp"
#include "../regions/wind_tet_regions.hpp"
#include <cstddef>

namespace tf::tetmesh {

/// State the winding of `regions`, stated over the rows its lane holds before
/// `owner`'s last writes, over the complex as it stands and publish it as
/// `Canonical` states (@ref carry_tet_regions): the writes crossed no protected
/// facet, so every winding stands, and a region whose every stated row was
/// replaced is labeled again over the covering triangles `faces` (@ref
/// wind_tet_regions). A site `unnamed(site)` names is one no cell is required
/// to hold.
template <bool Canonical = true, typename Owner, typename Faces,
          typename Unnamed>
auto carry_tet_kept_cells(Owner &owner, const Faces &faces,
                          tet_regions<typename Owner::index_type> &regions,
                          const Unnamed &unnamed) -> void {
  using Index = typename Owner::index_type;
  if (carry_tet_regions<Canonical>(owner, regions))
    wind_tet_regions(owner, faces, regions);
  if constexpr (tf::core::verification) {
    tf::core::verify(tf::topology::cdt::dt3::check_tetrahedralization_validity(
                         owner, unnamed),
                     "the carried complex is a valid complex");
    tf::core::verify(owner._n_dead == 0,
                     "the carried complex is published, its dead rows gone");
    tet_regions<Index> stated;
    wind_tet_regions(owner, faces, stated);
    bool carried =
        stated.consistent && stated.winding.size() == regions.winding.size();
    for (std::size_t cell = 0; carried && cell < stated.winding.size(); ++cell)
      carried = stated.winding[cell] == regions.winding[cell];
    tf::core::verify(carried, "the carried winding is the labeling's");
  }
}

} // namespace tf::tetmesh
