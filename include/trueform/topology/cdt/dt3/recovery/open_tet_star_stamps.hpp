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
#include "./open_tet_stamps.hpp"
#include "./tet_star_stamps.hpp"

namespace tf::topology::cdt::dt3 {

/// Open a generation of the owner's star marks over the cell rows of `dt`,
/// four marks per row at the rows' room, so the lane is filled only as the
/// room grows, and return it.
template <typename DT>
auto open_tet_star_stamps(const DT &dt) -> tet_star_stamps & {
  auto &stamps = dt.owner()._star_stamps;
  open_tet_stamps(stamps, 4 * dt.owner()._states.capacity());
  return stamps;
}

} // namespace tf::topology::cdt::dt3
