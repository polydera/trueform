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
#include "../../core/algorithm/reduce.hpp"
#include "../../core/checked.hpp"
#include "../../core/views/mapped_range.hpp"
#include "../../core/views/sequence_range.hpp"
#include <cstddef>
#include <functional>

namespace tf::tetmesh {

/// Count the build's inputs in `[first, last)` that `holds(input, standing,
/// slot)` admits: `slot` the site `owner` stands the input at and `standing`
/// the input that site keeps, the input itself unless the build welded it
/// into a smaller one.
template <typename Owner, typename Holds>
auto count_tet_sites(const Owner &owner, std::size_t first, std::size_t last,
                     const Holds &holds) -> std::size_t {
  const auto &f = owner._index_map.f();
  const auto &kept = owner._index_map.kept_ids();
  return tf::reduce(
      tf::make_mapped_range(tf::make_sequence_range(first, last),
                            [&f, &kept, &holds](std::size_t input) {
                              const auto slot = std::size_t(f[input]);
                              return std::size_t(
                                  holds(input, std::size_t(kept[slot]), slot));
                            }),
      std::plus<std::size_t>{}, std::size_t(0), tf::checked);
}

} // namespace tf::tetmesh
