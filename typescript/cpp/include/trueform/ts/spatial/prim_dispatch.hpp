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

#include "trueform/core/aabb_like.hpp"
#include "trueform/core/line_like.hpp"
#include "trueform/core/plane_like.hpp"
#include "trueform/core/point_view.hpp"
#include "trueform/core/points.hpp"
#include "trueform/core/polygon.hpp"
#include "trueform/core/range.hpp"
#include "trueform/core/ray_like.hpp"
#include "trueform/core/segment.hpp"
#include "trueform/core/unit_vector_view.hpp"
#include "trueform/core/vector_view.hpp"
#include "trueform/core/views/mapped_range.hpp"
#include "trueform/core/views/sequence_range.hpp"
#include "trueform/ts/core/wasm_ndarray.hpp"
#include <stdexcept>

namespace tf {
namespace ts {

// ============================================================================
// Primitive type enum (mirrors TS PrimitiveType, excluding "vector")
// ============================================================================

enum class prim_type : int {
  point = 0,
  segment = 1,
  triangle = 2,
  ray = 3,
  line = 4,
  plane = 5,
  aabb = 6,
  polygon = 7
};

// ============================================================================
// Single-element adapters: raw Real* → C++ primitive view
// ============================================================================

template <typename Real>
inline auto as_point(const Real *ptr) { return tf::make_point_view<3>(ptr); }

template <typename Real>
inline auto as_segment(const Real *ptr) {
  return tf::make_segment_between_points(tf::make_point_view<3>(ptr),
                                         tf::make_point_view<3>(ptr + 3));
}

template <typename Real>
inline auto as_triangle(const Real *ptr) {
  return tf::make_polygon<3>(tf::make_points<3>(tf::make_range(ptr, 9)));
}

template <typename Real>
inline auto as_ray(const Real *ptr) {
  return tf::make_ray_like(tf::make_point_view<3>(ptr),
                           tf::make_vector_view<3>(ptr + 3));
}

template <typename Real>
inline auto as_line(const Real *ptr) {
  return tf::make_line_like(tf::make_point_view<3>(ptr),
                            tf::make_vector_view<3>(ptr + 3));
}

template <typename Real>
inline auto as_plane(const Real *ptr) {
  return tf::make_plane_like(tf::make_unit_vector_view(
                                 tf::unsafe, tf::make_vector_view<3>(ptr)),
                             *(ptr + 3));
}

template <typename Real>
inline auto as_aabb(const Real *ptr) {
  return tf::make_aabb_like(tf::make_point_view<3>(ptr),
                            tf::make_point_view<3>(ptr + 3));
}

template <typename Real>
inline auto as_polygon(const Real *ptr, int n_verts) {
  return tf::make_polygon(
      tf::make_points<3>(tf::make_range(ptr, n_verts * 3)));
}

// ============================================================================
// Stride / batch helpers
// ============================================================================

/// Floats per single element for a given primitive type.
inline int prim_stride(prim_type t, int poly_verts = 0) {
  switch (t) {
  case prim_type::point:
    return 3;
  case prim_type::segment:
    return 6;
  case prim_type::triangle:
    return 9;
  case prim_type::ray:
    return 6;
  case prim_type::line:
    return 6;
  case prim_type::plane:
    return 4;
  case prim_type::aabb:
    return 6;
  case prim_type::polygon:
    return poly_verts * 3;
  }
  return 0;
}

/// Expected ndim for a single (non-batched) element.
inline int single_ndim(prim_type t) {
  switch (t) {
  case prim_type::point:
  case prim_type::plane:
    return 1;
  default:
    return 2;
  }
}

/// Number of vertices for polygon-type primitives from shape.
template <typename Real>
inline int poly_verts(const wasm_ndarray<Real> &arr, prim_type t) {
  if (t == prim_type::polygon) {
    // shape is [V, 3] for single or [N, V, 3] for batch
    auto &s = arr.raw_shape();
    return s[static_cast<int>(s.size()) - 2];
  }
  if (t == prim_type::triangle)
    return 3;
  return 0;
}

template <typename Real>
inline bool is_batch(const wasm_ndarray<Real> &arr, prim_type t) {
  return arr.ndim() > single_ndim(t);
}

template <typename Real>
inline int batch_count(const wasm_ndarray<Real> &arr, prim_type t) {
  return is_batch(arr, t) ? arr.raw_shape()[0] : 1;
}

template <typename Real>
inline int stride_of(const wasm_ndarray<Real> &arr, prim_type t) {
  return prim_stride(t, poly_verts(arr, t));
}

// ============================================================================
// Batch dispatch: call fn(range of primitives) once for n elements
// ============================================================================

/// One operand of a batched call: its storage, kind and layout. A non-batch
/// operand has stride 0 and broadcasts its one primitive over the batch.
template <typename Real> struct prim_batch {
  const Real *ptr;
  prim_type type;
  int stride;
  int n_verts;
};

template <typename Real>
inline auto make_prim_batch(wasm_ndarray<Real> &arr, prim_type t)
    -> prim_batch<Real> {
  return {arr.raw_data(), t, is_batch(arr, t) ? stride_of(arr, t) : 0,
          poly_verts(arr, t)};
}

template <prim_type Kind, typename Real>
inline auto as_prim(const Real *ptr, int n_verts) {
  if constexpr (Kind == prim_type::point)
    return as_point(ptr);
  else if constexpr (Kind == prim_type::segment)
    return as_segment(ptr);
  else if constexpr (Kind == prim_type::triangle)
    return as_triangle(ptr);
  else if constexpr (Kind == prim_type::ray)
    return as_ray(ptr);
  else if constexpr (Kind == prim_type::line)
    return as_line(ptr);
  else if constexpr (Kind == prim_type::plane)
    return as_plane(ptr);
  else if constexpr (Kind == prim_type::aabb)
    return as_aabb(ptr);
  else
    return as_polygon(ptr, n_verts);
}

template <prim_type Kind, typename Real>
inline auto make_prim_range(const prim_batch<Real> &b, int n) {
  auto at = [b](int i) {
    return as_prim<Kind>(b.ptr + i * b.stride, b.n_verts);
  };
  return tf::make_mapped_range(tf::make_sequence_range(n), at);
}

template <typename Real, typename Fn>
auto dispatch_batch(Fn &&fn, const prim_batch<Real> &b, int n)
    -> decltype(fn(make_prim_range<prim_type::point>(b, n))) {
  switch (b.type) {
  case prim_type::point:
    return fn(make_prim_range<prim_type::point>(b, n));
  case prim_type::segment:
    return fn(make_prim_range<prim_type::segment>(b, n));
  case prim_type::triangle:
    return fn(make_prim_range<prim_type::triangle>(b, n));
  case prim_type::ray:
    return fn(make_prim_range<prim_type::ray>(b, n));
  case prim_type::line:
    return fn(make_prim_range<prim_type::line>(b, n));
  case prim_type::plane:
    return fn(make_prim_range<prim_type::plane>(b, n));
  case prim_type::aabb:
    return fn(make_prim_range<prim_type::aabb>(b, n));
  case prim_type::polygon:
    return fn(make_prim_range<prim_type::polygon>(b, n));
  default:
    throw std::runtime_error("unknown primitive type");
  }
}

// ============================================================================
// Pair batch dispatch: call fn(range_a, range_b) once for n pairs
// ============================================================================

template <typename Real, typename Fn>
auto dispatch_pair_batch(Fn &&fn, const prim_batch<Real> &a,
                         const prim_batch<Real> &b, int n)
    -> decltype(fn(make_prim_range<prim_type::point>(a, n),
                   make_prim_range<prim_type::point>(b, n))) {
  return dispatch_batch(
      [&](const auto &ra) {
        return dispatch_batch([&](const auto &rb) { return fn(ra, rb); }, b,
                              n);
      },
      a, n);
}

} // namespace ts
} // namespace tf
