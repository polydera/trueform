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

/// What face recovery made of one face.
enum class tet_face_status : std::uint8_t {
  pending,   ///< Still due; never published.
  recovered, ///< The lane facets it owns tile it.
  refused,   ///< A rim segment refused, a segment pierces it, a point had no
             ///< place, or an edge piercing it could be neither flipped nor cut
             ///< away.
  retired,   ///< Replaced by the faces a cut of it states; it holds no facet.
  line ///< Its recovered rim runs every piece both ways, so it encloses no
       ///< area: a segment's chain passes through the face's own corner, the
       ///< election having named the split there. It owns no facet, emits
       ///< nothing, and its neighbours meet across its pinched sides (THE LINE
       ///< LAW, the arrangement's collinear face and the drain's line member).
};

} // namespace tf::topology::cdt::dt3
