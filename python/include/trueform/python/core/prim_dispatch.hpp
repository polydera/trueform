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
 * Author: Ziga Sajovic
 */

#pragma once

#include "primitive_wrapper.hpp"
#include <trueform/core/aabb_like.hpp>
#include <trueform/core/line_like.hpp>
#include <trueform/core/plane.hpp>
#include <trueform/core/point_view.hpp>
#include <trueform/core/points.hpp>
#include <trueform/core/polygon.hpp>
#include <trueform/core/polygons.hpp>
#include <trueform/core/range.hpp>
#include <trueform/core/ray_like.hpp>
#include <trueform/core/segment.hpp>
#include <trueform/core/segments.hpp>
#include <trueform/core/unit_vector_view.hpp>
#include <trueform/core/unsafe.hpp>
#include <trueform/core/vector_view.hpp>
#include <trueform/core/views/blocked_range.hpp>
#include <trueform/core/views/mapped_range.hpp>
#include <trueform/core/views/sequence_range.hpp>
#include <stdexcept>

namespace tf::py {

// ============================================================================
// Element factory: pointer to one primitive's storage → tf primitive view
// ============================================================================

template <prim_type Kind, std::size_t Dims, typename RealT>
auto make_prim_at(const RealT *ptr, int nv) {
  if constexpr (Kind == prim_type::point) {
    return tf::make_point_view<Dims>(ptr);
  } else if constexpr (Kind == prim_type::segment) {
    return tf::make_segment(
        tf::make_points<Dims>(tf::make_range(ptr, 2 * Dims)));
  } else if constexpr (Kind == prim_type::triangle) {
    return tf::make_polygon<3>(
        tf::make_points<Dims>(tf::make_range(ptr, 3 * Dims)));
  } else if constexpr (Kind == prim_type::ray) {
    auto pts = tf::make_points<Dims>(tf::make_range(ptr, 2 * Dims));
    return tf::make_ray_like(pts[0], pts[1].as_vector_view());
  } else if constexpr (Kind == prim_type::line) {
    auto pts = tf::make_points<Dims>(tf::make_range(ptr, 2 * Dims));
    return tf::make_line_like(pts[0], pts[1].as_vector_view());
  } else if constexpr (Kind == prim_type::plane) {
    return tf::make_plane(
        tf::make_unit_vector_view(tf::unsafe,
                                  tf::make_vector_view<Dims>(ptr)),
        ptr[Dims]);
  } else if constexpr (Kind == prim_type::aabb) {
    auto pts = tf::make_points<Dims>(tf::make_range(ptr, 2 * Dims));
    return tf::make_aabb_like(pts[0], pts[1]);
  } else {
    return tf::make_polygon(tf::make_points<Dims>(
        tf::make_range(ptr, static_cast<std::size_t>(nv) * Dims)));
  }
}

// ============================================================================
// Single-element factories: primitive_wrapper → tf primitive view
// ============================================================================

template <std::size_t Dims, typename RealT>
auto make_point(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::point, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_segment(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::segment, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_triangle(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::triangle, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_ray(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::ray, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_line(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::line, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_plane(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::plane, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_aabb(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::aabb, Dims>(pw.data_ptr(), 0);
}

template <std::size_t Dims, typename RealT>
auto make_polygon(const primitive_wrapper<Dims, RealT> &pw) {
  return make_prim_at<prim_type::polygon, Dims>(pw.data_ptr(), pw.poly_verts());
}

// ============================================================================
// Batch factories: primitive_wrapper → tf batch type / mapped range
// ============================================================================

template <std::size_t Dims, typename RealT>
auto make_points(const primitive_wrapper<Dims, RealT> &pw) -> decltype(auto) {
  return tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * Dims));
}

template <std::size_t Dims, typename RealT>
auto make_segments(const primitive_wrapper<Dims, RealT> &pw)
    -> decltype(auto) {
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * 2 * Dims));
  auto blocks = tf::make_blocked_range<2>(pts);
  return tf::make_segments(tf::make_mapped_range(
      blocks, [](auto block) { return tf::make_segment(block); }));
}

template <std::size_t Dims, typename RealT>
auto make_triangles(const primitive_wrapper<Dims, RealT> &pw)
    -> decltype(auto) {
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * 3 * Dims));
  auto blocks = tf::make_blocked_range<3>(pts);
  return tf::make_polygons(tf::make_mapped_range(
      blocks, [](auto block) { return tf::make_polygon<3>(block); }));
}

template <std::size_t Dims, typename RealT>
auto make_rays(const primitive_wrapper<Dims, RealT> &pw) -> decltype(auto) {
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * 2 * Dims));
  auto blocks = tf::make_blocked_range<2>(pts);
  return tf::make_mapped_range(blocks, [](auto block) {
    return tf::make_ray_like(block[0], block[1].as_vector_view());
  });
}

template <std::size_t Dims, typename RealT>
auto make_lines(const primitive_wrapper<Dims, RealT> &pw) -> decltype(auto) {
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * 2 * Dims));
  auto blocks = tf::make_blocked_range<2>(pts);
  return tf::make_mapped_range(blocks, [](auto block) {
    return tf::make_line_like(block[0], block[1].as_vector_view());
  });
}

template <std::size_t Dims, typename RealT>
auto make_planes(const primitive_wrapper<Dims, RealT> &pw) -> decltype(auto) {
  auto flat = tf::make_range(pw.data_ptr(),
                             static_cast<std::size_t>(pw.count()) * (Dims + 1));
  auto blocks = tf::make_blocked_range<Dims + 1>(flat);
  return tf::make_mapped_range(blocks, [](auto block) {
    return tf::make_plane(
        tf::make_unit_vector_view(tf::unsafe,
                                  tf::make_vector_view<Dims>(&block[0])),
        block[Dims]);
  });
}

template <std::size_t Dims, typename RealT>
auto make_aabbs(const primitive_wrapper<Dims, RealT> &pw) -> decltype(auto) {
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(), static_cast<std::size_t>(pw.count()) * 2 * Dims));
  auto blocks = tf::make_blocked_range<2>(pts);
  return tf::make_mapped_range(blocks, [](auto block) {
    return tf::make_aabb_like(block[0], block[1]);
  });
}

template <std::size_t Dims, typename RealT>
auto make_polygons(const primitive_wrapper<Dims, RealT> &pw)
    -> decltype(auto) {
  auto nv = pw.poly_verts();
  auto pts = tf::make_points<Dims>(tf::make_range(
      pw.data_ptr(),
      static_cast<std::size_t>(pw.count()) * static_cast<std::size_t>(nv) *
          Dims));
  auto blocks = tf::make_blocked_range(pts, static_cast<std::size_t>(nv));
  return tf::make_polygons(tf::make_mapped_range(
      blocks, [](auto block) { return tf::make_polygon(block); }));
}

// ============================================================================
// dispatch_batch: n elements of one kind → fn(range of tf views), once.
// A non-batch wrapper broadcasts its one primitive over the n elements.
// ============================================================================

template <prim_type Kind, std::size_t Dims, typename RealT>
auto make_prim_range(const primitive_wrapper<Dims, RealT> &pw, int n) {
  auto at = [ptr = pw.data_ptr(), stride = pw.is_batch() ? pw.stride() : 0,
             nv = pw.poly_verts()](int i) {
    return make_prim_at<Kind, Dims>(ptr + i * stride, nv);
  };
  return tf::make_mapped_range(tf::make_sequence_range(n), at);
}

template <std::size_t Dims, typename RealT, typename Fn>
auto dispatch_batch(Fn &&fn, const primitive_wrapper<Dims, RealT> &pw, int n)
    -> decltype(fn(make_prim_range<prim_type::point>(pw, n))) {
  switch (pw.type()) {
  case prim_type::point:
    return fn(make_prim_range<prim_type::point>(pw, n));
  case prim_type::segment:
    return fn(make_prim_range<prim_type::segment>(pw, n));
  case prim_type::triangle:
    return fn(make_prim_range<prim_type::triangle>(pw, n));
  case prim_type::ray:
    return fn(make_prim_range<prim_type::ray>(pw, n));
  case prim_type::line:
    return fn(make_prim_range<prim_type::line>(pw, n));
  case prim_type::plane:
    if constexpr (Dims >= 3) {
      return fn(make_prim_range<prim_type::plane>(pw, n));
    } else {
      throw std::runtime_error("plane primitive requires 3D");
    }
  case prim_type::aabb:
    return fn(make_prim_range<prim_type::aabb>(pw, n));
  case prim_type::polygon:
    return fn(make_prim_range<prim_type::polygon>(pw, n));
  default: // silence MSVC C4715: not all control paths return a value
    throw std::runtime_error("unknown primitive type");
  }
}

// ============================================================================
// dispatch_single: one primitive → fn(tf view), through dispatch_batch at n = 1
// ============================================================================

template <std::size_t Dims, typename RealT, typename Fn>
auto dispatch_single(Fn &&fn, const primitive_wrapper<Dims, RealT> &pw)
    -> decltype(fn(make_prim_at<prim_type::point, Dims>(pw.data_ptr(), 0))) {
  return dispatch_batch([&](const auto &prims) { return fn(prims[0]); }, pw,
                        1);
}

// ============================================================================
// dispatch_pair_batch: n pairs → fn(range_a, range_b) via nested
// dispatch_batch
// ============================================================================

template <std::size_t Dims, typename RealT, typename Fn>
auto dispatch_pair_batch(Fn &&fn, const primitive_wrapper<Dims, RealT> &a,
                         const primitive_wrapper<Dims, RealT> &b, int n)
    -> decltype(fn(make_prim_range<prim_type::point>(a, n),
                   make_prim_range<prim_type::point>(b, n))) {
  return dispatch_batch(
      [&](const auto &ra) {
        return dispatch_batch([&](const auto &rb) { return fn(ra, rb); }, b,
                              n);
      },
      a, n);
}

} // namespace tf::py
