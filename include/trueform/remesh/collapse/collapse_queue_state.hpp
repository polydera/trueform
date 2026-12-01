/*
 * Copyright (c) 2025 XLAB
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

namespace tf::remesh {

/// @ingroup remesh
/// @brief How a collapse queue holds an edge, one byte per edge.
///
/// A collapse refused at its optimum is queued once more at its endpoint
/// (`endpoint`), scored there, and checked only if the queue reaches it. An
/// edge refused there, or with no endpoint to retry, is parked (`parked`):
/// every collapse that changes the star it was refused in returns it,
/// rescored, as a link edge of the surviving vertex. A ring rescore clears
/// every state.
namespace collapse_queue_state {
inline constexpr char parked = 1;
inline constexpr char endpoint = 2;
} // namespace collapse_queue_state

} // namespace tf::remesh
