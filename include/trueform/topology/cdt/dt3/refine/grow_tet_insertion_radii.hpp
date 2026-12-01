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
#include "../../../../core/buffer.hpp"
#include "../../../../core/views/drop.hpp"
#include "../tet_site_position.hpp"
#include "./tet_insertion_radius.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// Grow `radii` over every site of `owner`: a site it does not reach yet
/// carries no radius until its insertion states one.
template <typename Owner>
auto grow_tet_insertion_radii(
    const Owner &owner,
    tf::buffer<tet_insertion_radius<typename Owner::index_type>> &radii)
    -> void {
  const std::size_t known = radii.size();
  const std::size_t sites = tet_site_count(owner);
  if (sites <= known)
    return;
  radii.reallocate(sites);
  tf::parallel_fill(tf::drop(radii, known),
                    tet_insertion_radius<typename Owner::index_type>{});
}

} // namespace tf::topology::cdt::dt3
