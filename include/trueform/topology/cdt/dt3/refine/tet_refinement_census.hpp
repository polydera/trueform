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
#include <cstddef>

namespace tf::topology::cdt::dt3 {

/// What refinement did: the `rounds` that inserted, the `proposals` their
/// judges made, the `waves` that took them, the `floods` the waves ran and
/// those that `died` or stood `crowded` inside an insertion radius
/// (@ref tet_point_is_crowded), the proposals `skipped` because an insertion
/// killed their cell, those `admitted`, one site each, alone (`serial`) and the
/// rest by the election, the proposals that `encroached` a constraint
/// feature, the `feature_splits` made for them, the features left `sharp` —
/// a piece that ends at an acute corner or stands at a sharp one — and the
/// features no admitted point splits (`unsplit`), the splits existing apexes
/// asked of the round's new pieces and subfaces (`apex_splits`,
/// @ref gather_tet_apex_encroachment), the features `retired` because their
/// split would stand within the floor of an existing site, those a corner's
/// protecting ball refused for their encroacher (`balled`), the pieces and
/// subfaces round zero split over the whole input (`zero_pieces`,
/// `zero_subfaces`), the
/// `sites` the complex holds at the end, and the bad cells it holds then
/// (`refused`): judged bad and not split, the reading of the last tier to
/// run — the quality loop's own judge, else the size path's last round
/// (@ref close_tet_refinement_round), whose standing cells are the ones it
/// died in and never revisits.
struct tet_refinement_census {
  std::size_t proposals = 0;
  std::size_t waves = 0;
  std::size_t floods = 0;
  std::size_t skipped = 0;
  std::size_t died = 0;
  std::size_t crowded = 0;
  std::size_t admitted = 0;
  std::size_t serial = 0;
  std::size_t encroached = 0;
  std::size_t feature_splits = 0;
  std::size_t sharp = 0;
  std::size_t unsplit = 0;
  std::size_t apex_splits = 0;
  std::size_t retired = 0;
  std::size_t balled = 0;
  std::size_t zero_pieces = 0;
  std::size_t zero_subfaces = 0;
  std::size_t rounds = 0;
  std::size_t sites = 0;
  std::size_t refused = 0;
};

} // namespace tf::topology::cdt::dt3
