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

#include "trueform/core/algorithm/parallel_for_each.hpp"
#include "trueform/core/intersects.hpp"
#include "trueform/core/views/sequence_range.hpp"
#include "trueform/spatial/intersects.hpp"
#include "trueform/ts/core/promise.hpp"
#include "trueform/ts/core/wasm_mesh.hpp"
#include "trueform/ts/core/wasm_ndarray.hpp"
#include "trueform/ts/core/wasm_point_cloud.hpp"
#include "trueform/ts/spatial/prim_dispatch.hpp"
#include <emscripten/bind.h>
#include <cstdint>

namespace tf {
namespace ts {

// ============================================================================
// PP helpers (prim × prim)
// ============================================================================

template <typename Real>
inline auto pp_fill(const prim_batch<Real> &a, const prim_batch<Real> &b,
                    int count, std::int8_t *dst) -> void {
  dispatch_pair_batch(
      [&](const auto &ra, const auto &rb) {
        auto compute = [&](int i) {
          dst[i] = tf::intersects(ra[i], rb[i]) ? 1 : 0;
        };
        if (count >= 1000)
          tf::parallel_for_each(tf::make_sequence_range(count), compute);
        else
          for (int i = 0; i < count; ++i)
            compute(i);
      },
      a, b, count);
}

template <typename Real>
inline auto pp_single(const Real *a, prim_type ta, const Real *b, prim_type tb,
                      int va, int vb) -> bool {
  std::int8_t hit;
  pp_fill<Real>({a, ta, 0, va}, {b, tb, 0, vb}, 1, &hit);
  return hit != 0;
}

template <typename Real>
inline auto pp_batch(wasm_ndarray<Real> &a, prim_type ta, wasm_ndarray<Real> &b,
                     prim_type tb) -> wasm_ndarray<std::int8_t> {
  int n = is_batch(a, ta) ? batch_count(a, ta) : batch_count(b, tb);

  tf::buffer<std::int8_t> out;
  out.allocate(n);
  pp_fill<Real>(make_prim_batch(a, ta), make_prim_batch(b, tb), n, out.data());

  return wasm_ndarray<std::int8_t>::from_buffer(std::move(out), {n});
}

// ============================================================================
// FP helpers (form × prim) — templated on FormT
// ============================================================================

template <typename Real, typename FormT>
inline auto fp_fill(FormT &m, const prim_batch<Real> &b, int count,
                    std::int8_t *dst) -> void {
  m.with_form([&](const auto &form) {
    dispatch_batch(
        [&](const auto &prims) {
          auto compute = [&](int i) {
            dst[i] = tf::intersects(form, prims[i]) ? 1 : 0;
          };
          if (count >= 100)
            tf::parallel_for_each(tf::make_sequence_range(count), compute);
          else
            for (int i = 0; i < count; ++i)
              compute(i);
        },
        b, count);
  });
}

template <typename Real, typename FormT>
inline auto fp_single(FormT &m, const Real *b, prim_type tb, int vb) -> bool {
  std::int8_t hit;
  fp_fill<Real>(m, {b, tb, 0, vb}, 1, &hit);
  return hit != 0;
}

template <typename Real, typename FormT>
inline auto fp_batch(FormT &m, wasm_ndarray<Real> &b, prim_type tb)
    -> wasm_ndarray<std::int8_t> {
  int n = batch_count(b, tb);

  tf::buffer<std::int8_t> out;
  out.allocate(n);
  fp_fill<Real>(m, make_prim_batch(b, tb), n, out.data());

  return wasm_ndarray<std::int8_t>::from_buffer(std::move(out), {n});
}

// ============================================================================
// FF helper (form × form) — templated on F0, F1
// ============================================================================

template <typename F0, typename F1>
inline auto ff_compute(F0 &m0, F1 &m1) -> bool {
  return m0.with_form([&](const auto &form0) -> bool {
    return m1.with_form([&](const auto &form1) -> bool {
      return tf::intersects(form0, form1);
    });
  });
}

// ============================================================================
// Sync FP dispatch — template on Real and FormT
// ============================================================================

template <typename Real, typename FormT>
inline auto sync_fp(FormT &m, wasm_ndarray<Real> &b, int tb_int)
    -> emscripten::val {
  auto tb = static_cast<prim_type>(tb_int);
  if (!is_batch(b, tb))
    return emscripten::val(
        fp_single<Real>(m, b.raw_data(), tb, poly_verts(b, tb)));
  return emscripten::val(fp_batch<Real>(m, b, tb));
}

// ============================================================================
// Sync entry points
// ============================================================================

template <typename Real>
inline auto sync_intersects_pp(wasm_ndarray<Real> &a, int ta_int,
                               wasm_ndarray<Real> &b, int tb_int)
    -> emscripten::val {
  auto ta = static_cast<prim_type>(ta_int);
  auto tb = static_cast<prim_type>(tb_int);
  if (!is_batch(a, ta) && !is_batch(b, tb))
    return emscripten::val(pp_single<Real>(a.raw_data(), ta, b.raw_data(), tb,
                                           poly_verts(a, ta),
                                           poly_verts(b, tb)));
  return emscripten::val(pp_batch<Real>(a, ta, b, tb));
}

template <typename Real>
inline auto sync_intersects_fp(wasm_mesh<Real> &m, wasm_ndarray<Real> &b,
                               int tb) -> emscripten::val {
  return sync_fp<Real>(m, b, tb);
}

template <typename Real>
inline auto sync_intersects_fp_pc(wasm_point_cloud<Real> &m,
                                  wasm_ndarray<Real> &b, int tb)
    -> emscripten::val {
  return sync_fp<Real>(m, b, tb);
}

template <typename Real>
inline auto sync_intersects_ff(wasm_mesh<Real> &m0, wasm_mesh<Real> &m1)
    -> bool {
  return ff_compute(m0, m1);
}

template <typename Real>
inline auto sync_intersects_ff_mp(wasm_mesh<Real> &m0,
                                  wasm_point_cloud<Real> &m1) -> bool {
  return ff_compute(m0, m1);
}

template <typename Real>
inline auto sync_intersects_ff_pm(wasm_point_cloud<Real> &m0,
                                  wasm_mesh<Real> &m1) -> bool {
  return ff_compute(m0, m1);
}

template <typename Real>
inline auto sync_intersects_ff_pc(wasm_point_cloud<Real> &m0,
                                  wasm_point_cloud<Real> &m1) -> bool {
  return ff_compute(m0, m1);
}

// ============================================================================
// Async FP dispatch — template on Real and FormT
// ============================================================================

template <typename Real, typename FormT>
inline auto async_fp(FormT &m, wasm_ndarray<Real> &b, int tb_int)
    -> promise_t {
  auto tb = static_cast<prim_type>(tb_int);

  if (!is_batch(b, tb)) {
    int vb = poly_verts(b, tb);
    return promise([m = m, b = b, tb, vb]() -> bool {
      return fp_single<Real>(const_cast<FormT &>(m),
                             const_cast<wasm_ndarray<Real> &>(b).raw_data(),
                             tb, vb);
    });
  }

  return promise([m = m, b = b, tb]() -> wasm_ndarray<std::int8_t> {
    return fp_batch<Real>(const_cast<FormT &>(m),
                          const_cast<wasm_ndarray<Real> &>(b), tb);
  });
}

// ============================================================================
// Async entry points
// ============================================================================

template <typename Real>
inline auto async_intersects_pp(wasm_ndarray<Real> &a, int ta_int,
                                wasm_ndarray<Real> &b, int tb_int)
    -> promise_t {
  auto ta = static_cast<prim_type>(ta_int);
  auto tb = static_cast<prim_type>(tb_int);

  if (!is_batch(a, ta) && !is_batch(b, tb)) {
    int va = poly_verts(a, ta);
    int vb = poly_verts(b, tb);
    return promise([a = a, b = b, ta, tb, va, vb]() -> bool {
      return pp_single<Real>(
          const_cast<wasm_ndarray<Real> &>(a).raw_data(), ta,
          const_cast<wasm_ndarray<Real> &>(b).raw_data(), tb, va, vb);
    });
  }

  return promise([a = a, b = b, ta, tb]() -> wasm_ndarray<std::int8_t> {
    return pp_batch<Real>(const_cast<wasm_ndarray<Real> &>(a), ta,
                          const_cast<wasm_ndarray<Real> &>(b), tb);
  });
}

template <typename Real>
inline auto async_intersects_fp(wasm_mesh<Real> &m, wasm_ndarray<Real> &b,
                                int tb) -> promise_t {
  return async_fp<Real>(m, b, tb);
}

template <typename Real>
inline auto async_intersects_fp_pc(wasm_point_cloud<Real> &m,
                                   wasm_ndarray<Real> &b, int tb)
    -> promise_t {
  return async_fp<Real>(m, b, tb);
}

template <typename F0, typename F1>
inline auto async_ff(F0 &m0, F1 &m1) -> promise_t {
  return promise([a = m0, b = m1]() -> bool {
    return ff_compute(const_cast<F0 &>(a), const_cast<F1 &>(b));
  });
}

template <typename Real>
inline auto async_intersects_ff(wasm_mesh<Real> &m0, wasm_mesh<Real> &m1)
    -> promise_t {
  return async_ff(m0, m1);
}

template <typename Real>
inline auto async_intersects_ff_mp(wasm_mesh<Real> &m0,
                                   wasm_point_cloud<Real> &m1) -> promise_t {
  return async_ff(m0, m1);
}

template <typename Real>
inline auto async_intersects_ff_pm(wasm_point_cloud<Real> &m0,
                                   wasm_mesh<Real> &m1) -> promise_t {
  return async_ff(m0, m1);
}

template <typename Real>
inline auto async_intersects_ff_pc(wasm_point_cloud<Real> &m0,
                                   wasm_point_cloud<Real> &m1) -> promise_t {
  return async_ff(m0, m1);
}

} // namespace ts
} // namespace tf
