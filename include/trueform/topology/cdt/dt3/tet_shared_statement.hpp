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
#include "./tet_facet_owner.hpp"
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// A row stated into the shared table and its place among the pass's
/// statements, so the last statement of a face's row is the one that stands
/// (@ref merge_tet_shared_owners).
template <typename Index> struct tet_shared_statement {
  tet_facet_owner<Index> row;
  std::size_t at;
};

} // namespace tf::topology::cdt::dt3
