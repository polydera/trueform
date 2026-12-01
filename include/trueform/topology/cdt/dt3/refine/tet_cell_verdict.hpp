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
#include <cstdint>

namespace tf::topology::cdt::dt3 {

/// A policy's reading of one cell: `good`, `bad` with no point to split it
/// by, or `proposed`, bad with the point that splits it.
enum class tet_cell_verdict : std::uint8_t { good, bad, proposed };

} // namespace tf::topology::cdt::dt3
