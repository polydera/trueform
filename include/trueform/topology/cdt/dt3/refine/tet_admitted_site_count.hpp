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
#include "../tet_site_position.hpp"
#include "./tet_band_workspace.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// The sites the complex holds: the slots it stands on less the ones the
/// size path staged and dropped, which stand as holes until the path closes
/// up (@ref compact_tet_path_sites). What a budget or a density counts.
template <typename Owner>
auto tet_admitted_site_count(
    const Owner &owner,
    const tet_band_workspace<typename Owner::index_type,
                             typename Owner::coord_type> &band) -> std::size_t {
  return tet_site_count(owner) - band.dropped;
}

} // namespace tf::topology::cdt::dt3
