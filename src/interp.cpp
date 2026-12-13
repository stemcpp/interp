#include "stem/interp.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/thread_pool.h"

using namespace keel;

namespace stem::interp {

namespace {

usize find_interval(const f64* x, usize n, f64 xq) noexcept {
    if (xq <= x[0]) return 0;
    if (xq >= x[n - 1]) return n - 2;
    // Upper bound binary search: first index with x[idx] > xq.
    usize lo = 0;
    usize hi = n;
    while (lo < hi) {
        const usize mid = lo + (hi - lo) / 2;
        if (x[mid] <= xq) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo == 0) ? 0 : (lo - 1);
}

usize find_cell(const f64* grid, usize n, f64 q) noexcept {
    if (n < 2 || is_nan(q) || q < grid[0] || q > grid[n - 1]) return kInvalidIndex;
    usize lo = 0;
    usize hi = n - 1;
    while (hi - lo > 1) {
        const usize mid = lo + (hi - lo) / 2;
        if (grid[mid] <= q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

f64 keys_cubic(f64 s) noexcept {
    s = keel::abs(s);
    if (s <= 1.0) return ((1.5 * s - 2.5) * s) * s + 1.0;
    if (s < 2.0) return (((-0.5 * s + 2.5) * s) - 4.0) * s + 2.0;
    return 0.0;
}

// Not-a-knot cubic spline second derivatives sigma[0..n-1].
void compute_spline_sigma(const f64* y, usize n, const f64* h, f64* sigma, Allocator* salloc) {
    for (usize i = 0; i < n; ++i) sigma[i] = 0.0;
    if (n < 3) return;

    if (n == 3) {
        const f64 c = 2.0 * ((y[2] - y[1]) / h[1] - (y[1] - y[0]) / h[0]) / (h[0] + h[1]);
        sigma[0] = c;
        sigma[1] = c;
        sigma[2] = c;
        return;
    }

    const usize m = n - 2;
    Array<f64> diag(m, salloc);
    Array<f64> upper(m, 0.0, salloc);
    Array<f64> lower(m, 0.0, salloc);
    Array<f64> rhs(m, salloc);

    for (usize i = 0; i < m; ++i) {
        const usize j = i + 1;
        diag[i] = 2.0 * (h[j - 1] + h[j]);
        rhs[i] = 6.0 * ((y[j + 1] - y[j]) / h[j] - (y[j] - y[j - 1]) / h[j - 1]);
        if (i > 0) lower[i] = h[j - 1];
        if (i < m - 1) upper[i] = h[j];
    }

    if (m >= 2) {
        const f64 h0 = h[0];
        const f64 h1 = h[1];
        diag[0] = (h0 + h1) * (h0 + 2.0 * h1) / h1;
        upper[0] = (h1 * h1 - h0 * h0) / h1;

        const f64 hl = h[n - 3];
        const f64 hl1 = h[n - 2];
        diag[m - 1] = (hl + hl1) * (2.0 * hl + hl1) / hl;
        lower[m - 1] = (hl * hl - hl1 * hl1) / hl;
    }

    for (usize i = 1; i < m; ++i) {
        const f64 w = lower[i] / diag[i - 1];
        diag[i] -= w * upper[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }

    sigma[m] = rhs[m - 1] / diag[m - 1];
    for (usize i = m - 1; i-- > 0;) {
        sigma[i + 1] = (rhs[i] - upper[i] * sigma[i + 2]) / diag[i];
    }

    if (m >= 2) {
        const f64 h0 = h[0];
        const f64 h1 = h[1];
        sigma[0] = ((h0 + h1) * sigma[1] - h0 * sigma[2]) / h1;
        const f64 hl = h[n - 3];
        const f64 hl1 = h[n - 2];
        sigma[n - 1] = ((hl + hl1) * sigma[n - 2] - hl1 * sigma[n - 3]) / hl;
    }
}

i32 sign_i32(f64 v) noexcept {
    if (v > 0.0) return 1;
    if (v < 0.0) return -1;
    return 0;
}

void compute_pchip_slopes(const f64* h, const f64* delta, usize n, f64* d) noexcept {
    const usize nm1 = n - 1;
    if (n == 2) {
        d[0] = delta[0];
        d[1] = delta[0];
        return;
    }
    for (usize i = 1; i < nm1; ++i) {
        if (delta[i - 1] * delta[i] <= 0.0) {
            d[i] = 0.0;
        } else {
            const f64 w1 = 2.0 * h[i] + h[i - 1];
            const f64 w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
        }
    }
    d[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1]);
    if (sign_i32(d[0]) != sign_i32(delta[0])) {
        d[0] = 0.0;
    } else if (sign_i32(delta[0]) != sign_i32(delta[1]) &&
               keel::abs(d[0]) > keel::abs(3.0 * delta[0])) {
        d[0] = 3.0 * delta[0];
    }

    d[nm1] = ((2.0 * h[nm1 - 1] + h[nm1 - 2]) * delta[nm1 - 1] - h[nm1 - 1] * delta[nm1 - 2]) /
             (h[nm1 - 1] + h[nm1 - 2]);
    if (sign_i32(d[nm1]) != sign_i32(delta[nm1 - 1])) {
        d[nm1] = 0.0;
    } else if (sign_i32(delta[nm1 - 2]) != sign_i32(delta[nm1 - 1]) &&
               keel::abs(d[nm1]) > keel::abs(3.0 * delta[nm1 - 1])) {
        d[nm1] = 3.0 * delta[nm1 - 1];
    }
}

void compute_makima_slopes(const f64* delta, usize n, f64* d, Allocator* salloc) {
    const usize nm1 = n - 1;
    if (n == 2) {
        d[0] = delta[0];
        d[1] = delta[0];
        return;
    }
    Array<f64> m_ext(n + 3, salloc);
    for (usize i = 0; i < nm1; ++i) m_ext[2 + i] = delta[i];
    m_ext[1] = 2.0 * m_ext[2] - m_ext[3];
    m_ext[0] = 2.0 * m_ext[1] - m_ext[2];
    m_ext[2 + nm1] = 2.0 * m_ext[2 + nm1 - 1] - m_ext[2 + nm1 - 2];
    m_ext[2 + nm1 + 1] = 2.0 * m_ext[2 + nm1] - m_ext[2 + nm1 - 1];

    for (usize i = 0; i < n; ++i) {
        const f64 ml2 = m_ext[i];
        const f64 ml1 = m_ext[i + 1];
        const f64 mr1 = m_ext[i + 2];
        const f64 mr2 = m_ext[i + 3];
        const f64 w1 = keel::abs(mr2 - mr1) + 0.5 * keel::abs(mr2 + mr1);
        const f64 w2 = keel::abs(ml1 - ml2) + 0.5 * keel::abs(ml1 + ml2);
        const f64 wsum = w1 + w2;
        d[i] = (wsum == 0.0) ? 0.0 : (w1 * ml1 + w2 * mr1) / wsum;
    }
}

void eval_linear(const f64* x, const f64* y, usize n, const f64* xq, usize nq, f64* out) noexcept {
    for (usize k = 0; k < nq; ++k) {
        if (is_nan(xq[k])) {
            out[k] = Limits<f64>::quiet_nan();
            continue;
        }
        const usize i = find_interval(x, n, xq[k]);
        const f64 dx = x[i + 1] - x[i];
        if (dx == 0.0) {
            out[k] = y[i];
        } else {
            const f64 t = (xq[k] - x[i]) / dx;
            out[k] = y[i] + t * (y[i + 1] - y[i]);
        }
    }
}

void eval_spline(const f64* x, const f64* y, usize n, const f64* xq, usize nq, f64* out,
                 Allocator* salloc) {
    if (n < 3) {
        eval_linear(x, y, n, xq, nq, out);
        return;
    }
    const usize nm1 = n - 1;
    Array<f64> h(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) h[i] = x[i + 1] - x[i];
    Array<f64> sigma(n, salloc);
    compute_spline_sigma(y, n, h.data(), sigma.data(), salloc);

    for (usize k = 0; k < nq; ++k) {
        if (is_nan(xq[k])) {
            out[k] = Limits<f64>::quiet_nan();
            continue;
        }
        const usize i = find_interval(x, n, xq[k]);
        const f64 dx = xq[k] - x[i];
        const f64 dx1 = x[i + 1] - xq[k];
        const f64 hi = h[i];
        out[k] = sigma[i] * dx1 * dx1 * dx1 / (6.0 * hi) +
                 sigma[i + 1] * dx * dx * dx / (6.0 * hi) +
                 (y[i] / hi - sigma[i] * hi / 6.0) * dx1 +
                 (y[i + 1] / hi - sigma[i + 1] * hi / 6.0) * dx;
    }
}

void eval_hermite(const f64* x, const f64* y, const f64* h, const f64* d, usize n, const f64* xq,
                  usize nq, f64* out) noexcept {
    for (usize k = 0; k < nq; ++k) {
        if (is_nan(xq[k])) {
            out[k] = Limits<f64>::quiet_nan();
            continue;
        }
        const usize i = find_interval(x, n, xq[k]);
        const f64 t = (xq[k] - x[i]) / h[i];
        const f64 t2 = t * t;
        const f64 t3 = t2 * t;
        const f64 h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        const f64 h10 = t3 - 2.0 * t2 + t;
        const f64 h01 = -2.0 * t3 + 3.0 * t2;
        const f64 h11 = t3 - t2;
        out[k] = h00 * y[i] + h10 * h[i] * d[i] + h01 * y[i + 1] + h11 * h[i] * d[i + 1];
    }
}

void build_vpad_2d(MatRef<f64> v, Array<f64>& vpad) {
    const usize rows = v.rows();
    const usize cols = v.cols();
    const usize pr = rows + 2;
    const usize pc = cols + 2;
    vpad.assign(pr * pc, 0.0);
    auto at = [&](usize i, usize j) -> f64& { return vpad[j * pr + i]; };
    for (usize j = 0; j < cols; ++j) {
        for (usize i = 0; i < rows; ++i) {
            at(i + 1, j + 1) = v(i, j);
        }
    }
    for (usize j = 0; j < cols; ++j) {
        at(0, j + 1) = 3.0 * v(0, j) - 3.0 * v(1, j) + v(2, j);
        at(rows + 1, j + 1) = 3.0 * v(rows - 1, j) - 3.0 * v(rows - 2, j) + v(rows - 3, j);
    }
    for (usize i = 0; i < pr; ++i) {
        at(i, 0) = 3.0 * at(i, 1) - 3.0 * at(i, 2) + at(i, 3);
        at(i, cols + 1) = 3.0 * at(i, cols) - 3.0 * at(i, cols - 1) + at(i, cols - 2);
    }
}

f64 sample_2d_basic(MatRef<f64> v, const f64* vpad, const f64* x_grid, const f64* y_grid, f64 xq,
                    f64 yq, Interp2Method method) noexcept {
    const usize rows = v.rows();
    const usize cols = v.cols();
    const usize ix = find_cell(x_grid, cols, xq);
    const usize iy = find_cell(y_grid, rows, yq);
    if (ix == kInvalidIndex || iy == kInvalidIndex) return Limits<f64>::quiet_nan();

    if (method == Interp2Method::Cubic) {
        const f64 tx = (xq - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]);
        const f64 ty = (yq - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]);
        const f64 wx[4] = {keys_cubic(1.0 + tx), keys_cubic(tx), keys_cubic(1.0 - tx),
                           keys_cubic(2.0 - tx)};
        const f64 wy[4] = {keys_cubic(1.0 + ty), keys_cubic(ty), keys_cubic(1.0 - ty),
                           keys_cubic(2.0 - ty)};
        const usize pr = rows + 2;
        f64 acc = 0.0;
        for (usize a = 0; a < 4; ++a) {
            f64 row_acc = 0.0;
            for (usize b = 0; b < 4; ++b) {
                row_acc += wx[b] * vpad[(ix + b) * pr + (iy + a)];
            }
            acc += wy[a] * row_acc;
        }
        return acc;
    }

    if (method == Interp2Method::Nearest) {
        const usize cx = (xq - x_grid[ix] <= x_grid[ix + 1] - xq) ? ix : (ix + 1);
        const usize cy = (yq - y_grid[iy] <= y_grid[iy + 1] - yq) ? iy : (iy + 1);
        return v(cy, cx);
    }

    const f64 tx = (xq - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]);
    const f64 ty = (yq - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]);
    const f64 v00 = v(iy, ix);
    const f64 v10 = v(iy, ix + 1);
    const f64 v01 = v(iy + 1, ix);
    const f64 v11 = v(iy + 1, ix + 1);
    return (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 +
           tx * ty * v11;
}

template <typename ElemT>
[[nodiscard]] ElemT make_interp_scalar(f64 v) noexcept {
    if constexpr (IsSame<ElemT, c64>) {
        return c64(v, 0.0);
    } else {
        return as<ElemT>(v);
    }
}

template <typename ElemT>
[[nodiscard]] ElemT make_interp_nan() noexcept {
    if constexpr (IsSame<ElemT, c64>) {
        return c64(kNaN, kNaN);
    } else if constexpr (IsSame<ElemT, f32>) {
        return kNaNF;
    } else {
        return kNaN;
    }
}

template <typename ElemT>
[[nodiscard]] ElemT interp_lerp_elem(ElemT v0, ElemT v1, f64 t) noexcept {
    if constexpr (IsSame<ElemT, f32>) {
        const f64 d0 = as<f64>(v0);
        const f64 d1 = as<f64>(v1);
        return as<f32>(d0 + (d1 - d0) * t);
    } else {
        return v0 + (v1 - v0) * t;
    }
}

template <typename ElemT>
void run_uniform_interp1_cols(const f64* xd, usize n, f64 inv_step, const ElemT* yd,
                              usize y_stride, const f64* xqd, usize nq, Interp1Method method,
                              ExtrapMode extrap, f64 fill, ElemT* od, usize o_stride,
                              usize num_cols) noexcept {
    const f64 x0 = xd[0];
    const f64 x_end = xd[n - 1];
    const ElemT nan_val = make_interp_nan<ElemT>();
    const ElemT const_fill =
        (extrap == ExtrapMode::Constant) ? make_interp_scalar<ElemT>(fill) : nan_val;
    const usize max_i = n - 2;

    auto find_uniform_idx = [&](f64 q) noexcept -> usize {
        const f64 u = (q - x0) * inv_step;
        usize idx = (u <= 0.0) ? usize{0} : keel::min<usize>(as<usize>(u), max_i);
        if (q < xd[idx] && idx > 0) {
            --idx;
        } else if (q > xd[idx + 1] && idx < max_i) {
            ++idx;
        }
        return idx;
    };

    auto eval_col_range = [&](usize q0, usize q1, usize c0, usize c1) noexcept {
        for (usize col = c0; col < c1; ++col) {
            const ElemT* y_col = yd + col * y_stride;
            ElemT* o_col = od + col * o_stride;
            if (method == Interp1Method::Linear) {
                for (usize k = q0; k < q1; ++k) {
                    const f64 q = xqd[k];
                    if (is_nan(q)) {
                        o_col[k] = nan_val;
                        continue;
                    }
                    if (q < x0 || q > x_end) {
                        if (extrap == ExtrapMode::Method) {
                            const usize idx = (q < x0) ? usize{0} : max_i;
                            const f64 t = (q - xd[idx]) / (xd[idx + 1] - xd[idx]);
                            o_col[k] = interp_lerp_elem(y_col[idx], y_col[idx + 1], t);
                        } else {
                            o_col[k] = const_fill;
                        }
                        continue;
                    }
                    if (q == x_end) {
                        o_col[k] = y_col[n - 1];
                        continue;
                    }
                    const usize idx = find_uniform_idx(q);
                    const f64 t = (q - xd[idx]) / (xd[idx + 1] - xd[idx]);
                    o_col[k] = interp_lerp_elem(y_col[idx], y_col[idx + 1], t);
                }
            } else if (method == Interp1Method::Nearest) {
                for (usize k = q0; k < q1; ++k) {
                    const f64 q = xqd[k];
                    if (is_nan(q)) {
                        o_col[k] = nan_val;
                        continue;
                    }
                    if (q < x0 || q > x_end) {
                        o_col[k] = (extrap == ExtrapMode::Method) ? ((q < x0) ? y_col[0] : y_col[n - 1])
                                                                  : const_fill;
                        continue;
                    }
                    if (q == x_end) {
                        o_col[k] = y_col[n - 1];
                        continue;
                    }
                    const usize idx = find_uniform_idx(q);
                    const f64 mid = 0.5 * (xd[idx] + xd[idx + 1]);
                    o_col[k] = (q >= mid) ? y_col[idx + 1] : y_col[idx];
                }
            } else if (method == Interp1Method::Previous) {
                for (usize k = q0; k < q1; ++k) {
                    const f64 q = xqd[k];
                    if (is_nan(q)) {
                        o_col[k] = nan_val;
                        continue;
                    }
                    if (q < x0) {
                        o_col[k] = (extrap == ExtrapMode::Constant) ? const_fill : nan_val;
                        continue;
                    }
                    if (q > x_end) {
                        o_col[k] = (extrap == ExtrapMode::Method) ? y_col[n - 1] : const_fill;
                        continue;
                    }
                    if (q == x_end) {
                        o_col[k] = y_col[n - 1];
                        continue;
                    }
                    const f64 u = (q - x0) * inv_step;
                    usize idx = (u <= 0.0) ? usize{0} : keel::min<usize>(as<usize>(u), max_i);
                    if (q < xd[idx] && idx > 0) {
                        --idx;
                    } else if (q >= xd[idx + 1] && idx < max_i) {
                        ++idx;
                    }
                    o_col[k] = (q >= xd[idx + 1]) ? y_col[idx + 1] : y_col[idx];
                }
            } else {
                for (usize k = q0; k < q1; ++k) {
                    const f64 q = xqd[k];
                    if (is_nan(q)) {
                        o_col[k] = nan_val;
                        continue;
                    }
                    if (q > x_end) {
                        o_col[k] = (extrap == ExtrapMode::Constant) ? const_fill : nan_val;
                        continue;
                    }
                    if (q < x0) {
                        o_col[k] = (extrap == ExtrapMode::Method) ? y_col[0] : const_fill;
                        continue;
                    }
                    if (q == x0) {
                        o_col[k] = y_col[0];
                        continue;
                    }
                    const usize idx = find_uniform_idx(q);
                    o_col[k] = (q == xd[idx]) ? y_col[idx] : y_col[idx + 1];
                }
            }
        }
    };

    if (num_cols >= 2 && num_cols * nq >= 16384) {
        keel::parallel_for(num_cols, 1,
                           [&](usize c0, usize c1) { eval_col_range(0, nq, c0, c1); });
    } else if (num_cols == 1 && nq >= 16384) {
        keel::parallel_for(nq, 8192,
                           [&](usize q0, usize q1) { eval_col_range(q0, q1, 0, 1); });
    } else {
        eval_col_range(0, nq, 0, num_cols);
    }
}

template <typename ElemT>
Error validate_interp1_cols(ArrayRef<f64> x, MatRef<ElemT> y, ArrayRef<f64> xq,
                            const Interp1Options& opts, MutMatRef<ElemT> out, f64& inv_step,
                            bool& uniform_asc, bool& early_ok) noexcept {
    early_ok = false;
    uniform_asc = false;
    inv_step = 0.0;

    const usize n = x.size();
    const usize nq = xq.size();
    if (n < 2 || !is_strictly_increasing(x)) {
        return ErrorCode::InvalidArgument;
    }
    if (y.cols() == 0) {
        if (!out.empty()) return ErrorCode::InvalidArgument;
        early_ok = true;
        return Error::ok();
    }
    if (y.rows() != n) {
        return ErrorCode::InvalidArgument;
    }
    if (nq == 0) {
        if (!out.empty()) return ErrorCode::InvalidArgument;
        early_ok = true;
        return Error::ok();
    }
    if (out.rows() != nq || out.cols() != y.cols()) {
        return ErrorCode::InvalidArgument;
    }

    const bool is_local_piecewise =
        (opts.method == Interp1Method::Linear || opts.method == Interp1Method::Nearest ||
         opts.method == Interp1Method::Previous || opts.method == Interp1Method::Next);
    if (is_local_piecewise && is_uniform_grid(x)) {
        const f64 step = (x[n - 1] - x[0]) / as<f64>(n - 1);
        inv_step = 1.0 / step;
        uniform_asc = (step > 0.0) && is_finite(step) && is_finite(inv_step);
    }
    return Error::ok();
}

} // namespace

// ============================================================================
// 1. Grid Validation Helpers
// ============================================================================

bool is_strictly_increasing(ArrayRef<f64> grid) noexcept {
    if (grid.empty()) return true;
    if (!is_finite(grid[0])) return false;
    for (usize i = 1; i < grid.size(); ++i) {
        if (!is_finite(grid[i]) || !(grid[i] > grid[i - 1])) return false;
    }
    return true;
}

bool is_uniform_grid(ArrayRef<f64> grid) noexcept {
    if (grid.size() < 2) return true;
    const f64 step = grid[1] - grid[0];
    const f64 tol = 1e-10 * keel::max(1.0, keel::abs(step));
    for (usize i = 2; i < grid.size(); ++i) {
        if (keel::abs((grid[i] - grid[i - 1]) - step) > tol) return false;
    }
    return true;
}

// ============================================================================
// 2. 1D Interpolation
// ============================================================================

Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq, MutArrayRef<f64> out,
              Allocator* scratch_alloc) {
    return interp1(x, y, xq, Interp1Options{}, out, scratch_alloc);
}

Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq, const Interp1Options& opts,
              MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize n = x.size();
    const usize nq = xq.size();
    if (n < 2 || y.size() != n || out.size() < nq || !is_strictly_increasing(x)) {
        return ErrorCode::InvalidArgument;
    }
    if (nq == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();
    const f64 nan = Limits<f64>::quiet_nan();
    const Interp1Method method = opts.method;
    const ExtrapMode extrap = opts.extrap;
    const f64 extrap_val = opts.extrap_val;

    switch (method) {
        case Interp1Method::Linear:
            eval_linear(x.data(), y.data(), n, xq.data(), nq, out.data());
            break;
        case Interp1Method::Nearest:
            for (usize k = 0; k < nq; ++k) {
                if (is_nan(xq[k])) {
                    out[k] = nan;
                    continue;
                }
                const usize i = find_interval(x.data(), n, xq[k]);
                out[k] = (keel::abs(xq[k] - x[i]) < keel::abs(xq[k] - x[i + 1])) ? y[i] : y[i + 1];
            }
            break;
        case Interp1Method::Previous:
            for (usize k = 0; k < nq; ++k) {
                const f64 q = xq[k];
                if (is_nan(q) || q < x[0] || q > x[n - 1]) {
                    out[k] = nan;
                    continue;
                }
                if (q == x[n - 1]) {
                    out[k] = y[n - 1];
                } else {
                    out[k] = y[find_interval(x.data(), n, q)];
                }
            }
            break;
        case Interp1Method::Next:
            for (usize k = 0; k < nq; ++k) {
                const f64 q = xq[k];
                if (is_nan(q) || q < x[0] || q > x[n - 1]) {
                    out[k] = nan;
                    continue;
                }
                usize lo = 0;
                usize hi = n - 1;
                while (lo < hi) {
                    const usize mid = lo + (hi - lo) / 2;
                    if (x[mid] < q) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                out[k] = y[lo];
            }
            break;
        case Interp1Method::Spline:
            eval_spline(x.data(), y.data(), n, xq.data(), nq, out.data(), salloc);
            break;
        case Interp1Method::Pchip:
            if (n < 3) {
                eval_linear(x.data(), y.data(), n, xq.data(), nq, out.data());
            } else {
                const usize nm1 = n - 1;
                Array<f64> h(nm1, salloc);
                Array<f64> delta(nm1, salloc);
                for (usize i = 0; i < nm1; ++i) {
                    h[i] = x[i + 1] - x[i];
                    delta[i] = (y[i + 1] - y[i]) / h[i];
                }
                Array<f64> d(n, 0.0, salloc);
                compute_pchip_slopes(h.data(), delta.data(), n, d.data());
                eval_hermite(x.data(), y.data(), h.data(), d.data(), n, xq.data(), nq, out.data());
            }
            break;
        case Interp1Method::Makima:
            if (n < 3) {
                eval_linear(x.data(), y.data(), n, xq.data(), nq, out.data());
            } else {
                const usize nm1 = n - 1;
                Array<f64> h(nm1, salloc);
                Array<f64> delta(nm1, salloc);
                for (usize i = 0; i < nm1; ++i) {
                    h[i] = x[i + 1] - x[i];
                    delta[i] = (y[i + 1] - y[i]) / h[i];
                }
                Array<f64> d(n, 0.0, salloc);
                compute_makima_slopes(delta.data(), n, d.data(), salloc);
                eval_hermite(x.data(), y.data(), h.data(), d.data(), n, xq.data(), nq, out.data());
            }
            break;
        case Interp1Method::Cubic:
            if (n < 3) {
                eval_linear(x.data(), y.data(), n, xq.data(), nq, out.data());
            } else if (!is_uniform_grid(x)) {
                eval_spline(x.data(), y.data(), n, xq.data(), nq, out.data(), salloc);
            } else {
                const f64 step = x[1] - x[0];
                Array<f64> ypad(n + 2, salloc);
                for (usize j = 0; j < n; ++j) ypad[j + 1] = y[j];
                ypad[0] = 3.0 * y[0] - 3.0 * y[1] + y[2];
                ypad[n + 1] = 3.0 * y[n - 1] - 3.0 * y[n - 2] + y[n - 3];
                for (usize k = 0; k < nq; ++k) {
                    if (is_nan(xq[k])) {
                        out[k] = nan;
                        continue;
                    }
                    const usize i = find_interval(x.data(), n, xq[k]);
                    const f64 t = (xq[k] - x[i]) / step;
                    out[k] = keys_cubic(1.0 + t) * ypad[i] + keys_cubic(t) * ypad[i + 1] +
                             keys_cubic(1.0 - t) * ypad[i + 2] + keys_cubic(2.0 - t) * ypad[i + 3];
                }
            }
            break;
    }

    // Apply out-of-range extrapolation policy.
    const f64 lo = x[0];
    const f64 hi = x[n - 1];
    const bool method_extraps = (method == Interp1Method::Spline || method == Interp1Method::Pchip ||
                                 method == Interp1Method::Makima);
    for (usize k = 0; k < nq; ++k) {
        const f64 q = xq[k];
        if (is_nan(q) || (q >= lo && q <= hi)) continue;
        switch (extrap) {
            case ExtrapMode::Constant:
                out[k] = extrap_val;
                break;
            case ExtrapMode::Method:
                if (method == Interp1Method::Previous) {
                    out[k] = (q > hi) ? y[n - 1] : nan;
                } else if (method == Interp1Method::Next) {
                    out[k] = (q < lo) ? y[0] : nan;
                }
                break;
            case ExtrapMode::Default:
                if (!method_extraps) out[k] = nan;
                break;
        }
    }
    return Error::ok();
}

Error interp1_cols(ArrayRef<f64> x, MatRef<f64> y, ArrayRef<f64> xq, const Interp1Options& opts,
                   MutMatRef<f64> out, Allocator* alloc) {
    f64 inv_step = 0.0;
    bool uniform_asc = false;
    bool early_ok = false;
    const Error verr =
        validate_interp1_cols(x, y, xq, opts, out, inv_step, uniform_asc, early_ok);
    if (verr.is_err() || early_ok) return verr;

    const usize n = x.size();
    const usize nq = xq.size();
    const usize cols = y.cols();

    if (uniform_asc) {
        run_uniform_interp1_cols<f64>(x.data(), n, inv_step, y.data(), n, xq.data(), nq,
                                      opts.method, opts.extrap, opts.extrap_val, out.data(), nq,
                                      cols);
        return Error::ok();
    }

    if (cols >= 2 && cols * nq >= 4096) {
        keel::parallel_for(cols, 1, [&](usize c0, usize c1) {
            ArenaTemp ws = get_scratch();
            Allocator* salloc = ws.allocator();
            for (usize j = c0; j < c1; ++j) {
                keel::discard(interp1(x, y.col(j), xq, opts, out.col(j), salloc));
            }
        });
    } else {
        ArenaTemp scratch = get_scratch(alloc);
        Allocator* salloc = scratch.allocator();
        for (usize j = 0; j < cols; ++j) {
            const Error err = interp1(x, y.col(j), xq, opts, out.col(j), salloc);
            if (err.is_err()) return err;
        }
    }
    return Error::ok();
}

Error interp1_cols_f32(ArrayRef<f64> x, MatRef<f32> y, ArrayRef<f64> xq, const Interp1Options& opts,
                       MutMatRef<f32> out, Allocator* alloc) {
    f64 inv_step = 0.0;
    bool uniform_asc = false;
    bool early_ok = false;
    const Error verr =
        validate_interp1_cols(x, y, xq, opts, out, inv_step, uniform_asc, early_ok);
    if (verr.is_err() || early_ok) return verr;

    const usize n = x.size();
    const usize nq = xq.size();
    const usize cols = y.cols();

    if (uniform_asc) {
        run_uniform_interp1_cols<f32>(x.data(), n, inv_step, y.data(), n, xq.data(), nq,
                                      opts.method, opts.extrap, opts.extrap_val, out.data(), nq,
                                      cols);
        return Error::ok();
    }

    auto run_cols = [&](usize c0, usize c1, Allocator* salloc) {
        Array<f64> y64(n, salloc);
        Array<f64> o64(nq, salloc);
        for (usize j = c0; j < c1; ++j) {
            const ArrayRef<f32> src = y.col(j);
            for (usize i = 0; i < n; ++i) {
                y64[i] = as<f64>(src[i]);
            }
            keel::discard(interp1(x, y64.as_ref(), xq, opts, o64.as_mut_ref(), salloc));
            const MutArrayRef<f32> dst = out.col(j);
            for (usize k = 0; k < nq; ++k) {
                dst[k] = as<f32>(o64[k]);
            }
        }
    };

    if (cols >= 2 && cols * nq >= 4096) {
        keel::parallel_for(cols, 1, [&](usize c0, usize c1) {
            ArenaTemp ws = get_scratch();
            run_cols(c0, c1, ws.allocator());
        });
    } else {
        ArenaTemp scratch = get_scratch(alloc);
        run_cols(0, cols, scratch.allocator());
    }
    return Error::ok();
}

Error interp1_cols_c64(ArrayRef<f64> x, MatRef<c64> y, ArrayRef<f64> xq, const Interp1Options& opts,
                       MutMatRef<c64> out, Allocator* alloc) {
    f64 inv_step = 0.0;
    bool uniform_asc = false;
    bool early_ok = false;
    const Error verr =
        validate_interp1_cols(x, y, xq, opts, out, inv_step, uniform_asc, early_ok);
    if (verr.is_err() || early_ok) return verr;

    const usize n = x.size();
    const usize nq = xq.size();
    const usize cols = y.cols();

    if (uniform_asc) {
        run_uniform_interp1_cols<c64>(x.data(), n, inv_step, y.data(), n, xq.data(), nq,
                                      opts.method, opts.extrap, opts.extrap_val, out.data(), nq,
                                      cols);
        return Error::ok();
    }

    const Interp1Options imag_opts{
        opts.method,
        opts.extrap,
        (opts.extrap == ExtrapMode::Constant) ? 0.0 : opts.extrap_val,
    };

    auto run_cols = [&](usize c0, usize c1, Allocator* salloc) {
        Array<f64> yr(n, salloc);
        Array<f64> yi(n, salloc);
        Array<f64> rr(nq, salloc);
        Array<f64> ri(nq, salloc);
        for (usize j = c0; j < c1; ++j) {
            const ArrayRef<c64> src = y.col(j);
            for (usize i = 0; i < n; ++i) {
                yr[i] = src[i].real();
                yi[i] = src[i].imag();
            }
            keel::discard(interp1(x, yr.as_ref(), xq, opts, rr.as_mut_ref(), salloc));
            keel::discard(interp1(x, yi.as_ref(), xq, imag_opts, ri.as_mut_ref(), salloc));
            const MutArrayRef<c64> dst = out.col(j);
            for (usize k = 0; k < nq; ++k) {
                dst[k] = c64(rr[k], ri[k]);
            }
        }
    };

    if (cols >= 2 && cols * nq >= 4096) {
        keel::parallel_for(cols, 1, [&](usize c0, usize c1) {
            ArenaTemp ws = get_scratch();
            run_cols(c0, c1, ws.allocator());
        });
    } else {
        ArenaTemp scratch = get_scratch(alloc);
        run_cols(0, cols, scratch.allocator());
    }
    return Error::ok();
}
// ============================================================================

Error spline_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                      Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n < 2 || y.size() != n || !is_strictly_increasing(x)) return ErrorCode::InvalidArgument;
    const usize nm1 = n - 1;
    if (coefs.rows() != nm1 || coefs.cols() != 4) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> h(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) h[i] = x[i + 1] - x[i];
    Array<f64> sigma(n, salloc);
    compute_spline_sigma(y.data(), n, h.data(), sigma.data(), salloc);

    for (usize i = 0; i < nm1; ++i) {
        const f64 hi = h[i];
        coefs(i, 0) = (sigma[i + 1] - sigma[i]) / (6.0 * hi);
        coefs(i, 1) = 0.5 * sigma[i];
        coefs(i, 2) = (y[i + 1] - y[i]) / hi - hi * (2.0 * sigma[i] + sigma[i + 1]) / 6.0;
        coefs(i, 3) = y[i];
    }
    return Error::ok();
}

Error spline_clamped_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, f64 slope_left, f64 slope_right,
                              MutMatRef<f64> coefs, Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n < 2 || y.size() != n || !is_strictly_increasing(x) ||
        !is_finite(slope_left) || !is_finite(slope_right)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nm1 = n - 1;
    if (coefs.rows() != nm1 || coefs.cols() != 4) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> h(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) h[i] = x[i + 1] - x[i];

    Array<f64> diag(n, salloc);
    Array<f64> upper(n, 0.0, salloc);
    Array<f64> lower(n, 0.0, salloc);
    Array<f64> rhs(n, salloc);

    diag[0] = 2.0 * h[0];
    upper[0] = h[0];
    rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - slope_left);

    for (usize i = 1; i < nm1; ++i) {
        lower[i] = h[i - 1];
        diag[i] = 2.0 * (h[i - 1] + h[i]);
        upper[i] = h[i];
        rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
    }

    lower[n - 1] = h[n - 2];
    diag[n - 1] = 2.0 * h[n - 2];
    rhs[n - 1] = 6.0 * (slope_right - (y[n - 1] - y[n - 2]) / h[n - 2]);

    for (usize i = 1; i < n; ++i) {
        const f64 w = lower[i] / diag[i - 1];
        diag[i] -= w * upper[i - 1];
        rhs[i] -= w * rhs[i - 1];
    }

    Array<f64> sigma(n, salloc);
    sigma[n - 1] = rhs[n - 1] / diag[n - 1];
    for (usize i = n - 1; i-- > 0;) {
        sigma[i] = (rhs[i] - upper[i] * sigma[i + 1]) / diag[i];
    }

    for (usize i = 0; i < nm1; ++i) {
        const f64 hi = h[i];
        coefs(i, 0) = (sigma[i + 1] - sigma[i]) / (6.0 * hi);
        coefs(i, 1) = 0.5 * sigma[i];
        coefs(i, 2) = (y[i + 1] - y[i]) / hi - hi * (2.0 * sigma[i] + sigma[i + 1]) / 6.0;
        coefs(i, 3) = y[i];
    }
    return Error::ok();
}

Result<Interp1PpResult> interp1_pp(ArrayRef<f64> x, MatRef<f64> y, Interp1Method method,
                                   Allocator* alloc) {
    const usize n = x.size();
    const usize dim = y.cols();
    if (n < 2 || dim == 0 || y.rows() != n || !is_strictly_increasing(x)) {
        return ErrorCode::InvalidArgument;
    }
    const usize pieces = n - 1;
    usize order = 4;
    if (method == Interp1Method::Linear) order = 2;
    else if (method == Interp1Method::Previous || method == Interp1Method::Next) order = 1;
    else if (method == Interp1Method::Nearest) return ErrorCode::InvalidArgument;

    Interp1PpResult res(alloc);
    res.pieces = pieces;
    res.order = order;
    res.dim = dim;
    res.coefs.resize(dim * pieces * order);
    MutMatRef<f64> dst(res.coefs.as_mut_ref(), dim * pieces, order);

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* sa = scratch.allocator();
    Array<f64> col_coefs(pieces * order, sa);
    MutMatRef<f64> col_mat(col_coefs.as_mut_ref(), pieces, order);

    for (usize d = 0; d < dim; ++d) {
        const ArrayRef<f64> yc = y.col(d);
        if (method == Interp1Method::Spline) {
            KEEL_TRY(spline_pp_coefs(x, yc, col_mat, sa));
        } else if (method == Interp1Method::Pchip) {
            KEEL_TRY(pchip_pp_coefs(x, yc, col_mat, sa));
        } else if (method == Interp1Method::Makima) {
            KEEL_TRY(makima_pp_coefs(x, yc, col_mat, sa));
        } else if (method == Interp1Method::Cubic) {
            if (n < 3 || !is_uniform_grid(x)) {
                KEEL_TRY(spline_pp_coefs(x, yc, col_mat, sa));
            } else {
                const f64 step = x[1] - x[0];
                const f64 step2 = step * step;
                const f64 step3 = step2 * step;
                Array<f64> ypad(n + 2, sa);
                for (usize j = 0; j < n; ++j) ypad[j + 1] = yc[j];
                ypad[0] = 3.0 * yc[0] - 3.0 * yc[1] + yc[2];
                ypad[n + 1] = 3.0 * yc[n - 1] - 3.0 * yc[n - 2] + yc[n - 3];
                for (usize i = 0; i < pieces; ++i) {
                    const f64 ym = ypad[i];
                    const f64 y0 = ypad[i + 1];
                    const f64 y1 = ypad[i + 2];
                    const f64 y2 = ypad[i + 3];
                    col_mat(i, 0) = (-0.5 * ym + 1.5 * y0 - 1.5 * y1 + 0.5 * y2) / step3;
                    col_mat(i, 1) = (1.0 * ym - 2.5 * y0 + 2.0 * y1 - 0.5 * y2) / step2;
                    col_mat(i, 2) = (-0.5 * ym + 0.5 * y1) / step;
                    col_mat(i, 3) = y0;
                }
            }
        } else if (method == Interp1Method::Linear) {
            for (usize i = 0; i < pieces; ++i) {
                col_mat(i, 0) = (yc[i + 1] - yc[i]) / (x[i + 1] - x[i]);
                col_mat(i, 1) = yc[i];
            }
        } else if (method == Interp1Method::Previous) {
            for (usize i = 0; i < pieces; ++i) col_mat(i, 0) = yc[i];
        } else {
            for (usize i = 0; i < pieces; ++i) col_mat(i, 0) = yc[i + 1];
        }

        for (usize i = 0; i < pieces; ++i) {
            const usize row = d + i * dim;
            for (usize k = 0; k < order; ++k) dst(row, k) = col_mat(i, k);
        }
    }
    return res;
}

Error pchip_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                     Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n < 2 || y.size() != n || !is_strictly_increasing(x)) return ErrorCode::InvalidArgument;
    const usize nm1 = n - 1;
    if (coefs.rows() != nm1 || coefs.cols() != 4) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> h(nm1, salloc);
    Array<f64> delta(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) {
        h[i] = x[i + 1] - x[i];
        delta[i] = (y[i + 1] - y[i]) / h[i];
    }
    Array<f64> d(n, 0.0, salloc);
    compute_pchip_slopes(h.data(), delta.data(), n, d.data());

    for (usize i = 0; i < nm1; ++i) {
        const f64 hi = h[i];
        coefs(i, 0) = (d[i] + d[i + 1] - 2.0 * delta[i]) / (hi * hi);
        coefs(i, 1) = (3.0 * delta[i] - 2.0 * d[i] - d[i + 1]) / hi;
        coefs(i, 2) = d[i];
        coefs(i, 3) = y[i];
    }
    return Error::ok();
}

Error makima_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                      Allocator* scratch_alloc) {
    const usize n = x.size();
    if (n < 2 || y.size() != n || !is_strictly_increasing(x)) return ErrorCode::InvalidArgument;
    const usize nm1 = n - 1;
    if (coefs.rows() != nm1 || coefs.cols() != 4) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> h(nm1, salloc);
    Array<f64> delta(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) {
        h[i] = x[i + 1] - x[i];
        delta[i] = (y[i + 1] - y[i]) / h[i];
    }
    Array<f64> d(n, 0.0, salloc);
    compute_makima_slopes(delta.data(), n, d.data(), salloc);

    for (usize i = 0; i < nm1; ++i) {
        const f64 hi = h[i];
        coefs(i, 0) = (d[i] + d[i + 1] - 2.0 * delta[i]) / (hi * hi);
        coefs(i, 1) = (3.0 * delta[i] - 2.0 * d[i] - d[i + 1]) / hi;
        coefs(i, 2) = d[i];
        coefs(i, 3) = y[i];
    }
    return Error::ok();
}

Error ppval(ArrayRef<f64> breaks, MatRef<f64> coefs, ArrayRef<f64> xq,
            MutArrayRef<f64> out) noexcept {
    const usize pieces = coefs.rows();
    const usize order = coefs.cols();
    if (pieces == 0 || order == 0 || breaks.size() != pieces + 1 || out.size() < xq.size() ||
        !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nq = xq.size();
    for (usize i = 0; i < nq; ++i) {
        const f64 xi = xq[i];
        if (is_nan(xi)) {
            out[i] = Limits<f64>::quiet_nan();
            continue;
        }
        usize j = 0;
        if (xi <= breaks[0]) {
            j = 0;
        } else if (xi >= breaks[pieces]) {
            j = pieces - 1;
        } else {
            usize lo = 0;
            usize hi = pieces - 1;
            while (lo < hi) {
                const usize mid = lo + (hi - lo + 1) / 2;
                if (breaks[mid] <= xi) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            j = lo;
        }
        const f64 u = xi - breaks[j];
        f64 y = coefs(j, 0);
        for (usize k = 1; k < order; ++k) {
            y = y * u + coefs(j, k);
        }
        out[i] = y;
    }
    return Error::ok();
}

// ============================================================================
// 4. 2D & 3D Gridded Interpolation
// ============================================================================

Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                        ArrayRef<f64> xq, ArrayRef<f64> yq, MutArrayRef<f64> out,
                        Allocator* scratch_alloc) {
    return interp2_pointwise(v, x_grid, y_grid, xq, yq, Interp2Method::Linear, out, scratch_alloc);
}

Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                        ArrayRef<f64> xq, ArrayRef<f64> yq, Interp2Method method,
                        MutArrayRef<f64> out, Allocator* scratch_alloc) {
    const usize rows = v.rows();
    const usize cols = v.cols();
    if (rows < 2 || cols < 2 || x_grid.size() != cols || y_grid.size() != rows) {
        return ErrorCode::InvalidArgument;
    }
    if (xq.size() != yq.size() || out.size() < xq.size()) return ErrorCode::InvalidArgument;
    if (!is_strictly_increasing(x_grid) || !is_strictly_increasing(y_grid)) {
        return ErrorCode::InvalidArgument;
    }

    const usize nq = xq.size();
    if (nq == 0) return Error::ok();

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();

    if (method == Interp2Method::Cubic) {
        if (rows < 3 || cols < 3 || !is_uniform_grid(x_grid) || !is_uniform_grid(y_grid)) {
            return ErrorCode::InvalidArgument;
        }
        Array<f64> vpad(salloc);
        build_vpad_2d(v, vpad);
        for (usize k = 0; k < nq; ++k) {
            out[k] = sample_2d_basic(v, vpad.data(), x_grid.data(), y_grid.data(), xq[k], yq[k],
                                     method);
        }
        return Error::ok();
    }

    if (method == Interp2Method::Spline) {
        Array<f64> vrow(rows * cols, salloc);
        for (usize i = 0; i < rows; ++i) {
            for (usize j = 0; j < cols; ++j) vrow[i * cols + j] = v(i, j);
        }
        Array<f64> col_tmp(rows, salloc);
        if (cols >= 3) {
            const usize cm1 = cols - 1;
            Array<f64> hx(cm1, salloc);
            for (usize j = 0; j < cm1; ++j) hx[j] = x_grid[j + 1] - x_grid[j];
            Array<f64> row_sigmas(rows * cols, salloc);
            for (usize i = 0; i < rows; ++i) {
                compute_spline_sigma(vrow.data() + i * cols, cols, hx.data(),
                                     row_sigmas.data() + i * cols, salloc);
            }
            for (usize k = 0; k < nq; ++k) {
                if (is_nan(xq[k]) || is_nan(yq[k])) {
                    out[k] = Limits<f64>::quiet_nan();
                    continue;
                }
                const usize ix = find_interval(x_grid.data(), cols, xq[k]);
                const f64 dx = xq[k] - x_grid[ix];
                const f64 dx1 = x_grid[ix + 1] - xq[k];
                const f64 hi = hx[ix];
                const f64 c0 = dx1 * dx1 * dx1 / (6.0 * hi) - hi * dx1 / 6.0;
                const f64 c1 = dx * dx * dx / (6.0 * hi) - hi * dx / 6.0;
                const f64 w0 = dx1 / hi;
                const f64 w1 = dx / hi;
                for (usize i = 0; i < rows; ++i) {
                    const f64* rptr = vrow.data() + i * cols;
                    const f64* sptr = row_sigmas.data() + i * cols;
                    col_tmp[i] =
                        sptr[ix] * c0 + sptr[ix + 1] * c1 + rptr[ix] * w0 + rptr[ix + 1] * w1;
                }
                eval_spline(y_grid.data(), col_tmp.data(), rows, &yq[k], 1, &out[k], salloc);
            }
        } else {
            for (usize k = 0; k < nq; ++k) {
                for (usize i = 0; i < rows; ++i) {
                    eval_linear(x_grid.data(), vrow.data() + i * cols, cols, &xq[k], 1,
                                &col_tmp[i]);
                }
                eval_spline(y_grid.data(), col_tmp.data(), rows, &yq[k], 1, &out[k], salloc);
            }
        }
        return Error::ok();
    }

    for (usize k = 0; k < nq; ++k) {
        out[k] = sample_2d_basic(v, nullptr, x_grid.data(), y_grid.data(), xq[k], yq[k], method);
    }
    return Error::ok();
}

Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                   ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, MutMatRef<f64> out,
                   Allocator* scratch_alloc) {
    return interp2_grid(v, x_grid, y_grid, xq_cols, yq_rows, Interp2Method::Linear, out,
                        scratch_alloc);
}

Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                   ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, Interp2Method method,
                   MutMatRef<f64> out, Allocator* scratch_alloc) {
    const usize rows = v.rows();
    const usize cols = v.cols();
    if (rows < 2 || cols < 2 || x_grid.size() != cols || y_grid.size() != rows) {
        return ErrorCode::InvalidArgument;
    }
    const usize nx = xq_cols.size();
    const usize ny = yq_rows.size();
    if (!is_strictly_increasing(x_grid) || !is_strictly_increasing(y_grid)) {
        return ErrorCode::InvalidArgument;
    }
    if (nx == 0 || ny == 0) return Error::ok();
    if (out.rows() != ny || out.cols() != nx) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();

    if (method == Interp2Method::Cubic) {
        if (rows < 3 || cols < 3 || !is_uniform_grid(x_grid) || !is_uniform_grid(y_grid)) {
            return ErrorCode::InvalidArgument;
        }
        Array<f64> vpad(salloc);
        build_vpad_2d(v, vpad);
        for (usize j = 0; j < nx; ++j) {
            for (usize i = 0; i < ny; ++i) {
                out(i, j) = sample_2d_basic(v, vpad.data(), x_grid.data(), y_grid.data(),
                                            xq_cols[j], yq_rows[i], method);
            }
        }
        return Error::ok();
    }

    if (method == Interp2Method::Spline) {
        Array<f64> vrow(cols, salloc);
        Array<f64> mid_colmajor(rows * nx, salloc);
        Array<f64> row_out(nx, salloc);
        for (usize i = 0; i < rows; ++i) {
            for (usize j = 0; j < cols; ++j) vrow[j] = v(i, j);
            eval_spline(x_grid.data(), vrow.data(), cols, xq_cols.data(), nx, row_out.data(),
                        salloc);
            for (usize j = 0; j < nx; ++j) mid_colmajor[j * rows + i] = row_out[j];
        }
        for (usize j = 0; j < nx; ++j) {
            eval_spline(y_grid.data(), mid_colmajor.data() + j * rows, rows, yq_rows.data(), ny,
                        out.data() + j * ny, salloc);
        }
        return Error::ok();
    }

    for (usize j = 0; j < nx; ++j) {
        for (usize i = 0; i < ny; ++i) {
            out(i, j) = sample_2d_basic(v, nullptr, x_grid.data(), y_grid.data(), xq_cols[j],
                                        yq_rows[i], method);
        }
    }
    return Error::ok();
}

Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                        ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                        ArrayRef<f64> zq, MutArrayRef<f64> out) noexcept {
    return interp3_pointwise(v, x_grid, y_grid, z_grid, xq, yq, zq, Interp3Method::Linear, out);
}

Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                        ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                        ArrayRef<f64> zq, Interp3Method method, MutArrayRef<f64> out) noexcept {
    const usize rows = v.extent(0);
    const usize cols = v.extent(1);
    const usize pages = v.extent(2);
    if (rows < 2 || cols < 2 || pages < 2 || x_grid.size() != cols || y_grid.size() != rows ||
        z_grid.size() != pages) {
        return ErrorCode::InvalidArgument;
    }
    const usize nq = xq.size();
    if (yq.size() != nq || zq.size() != nq || out.size() < nq) return ErrorCode::InvalidArgument;
    if (!is_strictly_increasing(x_grid) || !is_strictly_increasing(y_grid) ||
        !is_strictly_increasing(z_grid)) {
        return ErrorCode::InvalidArgument;
    }

    const f64 nan = Limits<f64>::quiet_nan();
    for (usize q = 0; q < nq; ++q) {
        const usize ix = find_cell(x_grid.data(), cols, xq[q]);
        const usize iy = find_cell(y_grid.data(), rows, yq[q]);
        const usize iz = find_cell(z_grid.data(), pages, zq[q]);
        if (ix == kInvalidIndex || iy == kInvalidIndex || iz == kInvalidIndex) {
            out[q] = nan;
            continue;
        }
        if (method == Interp3Method::Nearest) {
            const usize cx = (xq[q] - x_grid[ix] <= x_grid[ix + 1] - xq[q]) ? ix : (ix + 1);
            const usize cy = (yq[q] - y_grid[iy] <= y_grid[iy + 1] - yq[q]) ? iy : (iy + 1);
            const usize cz = (zq[q] - z_grid[iz] <= z_grid[iz + 1] - zq[q]) ? iz : (iz + 1);
            out[q] = v(cy, cx, cz);
            continue;
        }
        const f64 tx = (xq[q] - x_grid[ix]) / (x_grid[ix + 1] - x_grid[ix]);
        const f64 ty = (yq[q] - y_grid[iy]) / (y_grid[iy + 1] - y_grid[iy]);
        const f64 tz = (zq[q] - z_grid[iz]) / (z_grid[iz + 1] - z_grid[iz]);
        const f64 c00 = (1.0 - tx) * v(iy, ix, iz) + tx * v(iy, ix + 1, iz);
        const f64 c10 = (1.0 - tx) * v(iy + 1, ix, iz) + tx * v(iy + 1, ix + 1, iz);
        const f64 c01 = (1.0 - tx) * v(iy, ix, iz + 1) + tx * v(iy, ix + 1, iz + 1);
        const f64 c11 = (1.0 - tx) * v(iy + 1, ix, iz + 1) + tx * v(iy + 1, ix + 1, iz + 1);
        const f64 c0 = (1.0 - ty) * c00 + ty * c10;
        const f64 c1 = (1.0 - ty) * c01 + ty * c11;
        out[q] = (1.0 - tz) * c0 + tz * c1;
    }
    return Error::ok();
}

Array<f64> extract_grid_axis(ArrayRef<f64> grid, usize rows, usize cols, usize pages,
                             i32 preferred_axis, Allocator* alloc) {
    const usize p = (pages == 0) ? usize{1} : pages;
    usize page_stride = 0;
    usize total = 0;
    if (!keel::detail::checked_mul_usize(rows, cols, page_stride) ||
        !keel::detail::checked_mul_usize(page_stride, p, total) || grid.size() < total) {
        return Array<f64>(alloc);
    }

    if (p <= 1 && (rows <= 1 || cols <= 1)) {
        Array<f64> out(grid.size(), alloc);
        if (!grid.empty()) {
            keel::copy_n(grid.data(), grid.size(), out.data());
        }
        return out;
    }

    auto extract_along = [&](i32 dim) {
        const usize n = (dim == 0) ? rows : (dim == 1) ? cols : p;
        Array<f64> v(n, alloc);
        for (usize k = 0; k < n; ++k) {
            const usize flat =
                (dim == 0) ? k : (dim == 1) ? (k * rows) : (k * page_stride);
            v[k] = grid[flat];
        }
        return v;
    };

    auto is_const = [](const Array<f64>& v) noexcept {
        if (v.size() < 2) return true;
        for (usize i = 1; i < v.size(); ++i) {
            if (v[i] != v[0]) return false;
        }
        return true;
    };

    const i32 pref = ((preferred_axis % 3) + 3) % 3;
    for (i32 tries = 0; tries < 3; ++tries) {
        const i32 dim = (pref + tries) % 3;
        if (dim == 2 && p <= 1) continue;
        Array<f64> v = extract_along(dim);
        if (!is_const(v)) {
            return v;
        }
    }
    return extract_along(pref);
}

void fill_index_grid_1based(MutArrayRef<f64> out) noexcept {
    for (usize i = 0; i < out.size(); ++i) {
        out[i] = as<f64>(i + 1);
    }
}

Error meshgrid_expand_2d(ArrayRef<f64> x_cols, ArrayRef<f64> y_rows,
                         MutMatRef<f64> xq_out, MutMatRef<f64> yq_out) noexcept {
    const usize rows = y_rows.size();
    const usize cols = x_cols.size();
    if (xq_out.rows() != rows || xq_out.cols() != cols ||
        yq_out.rows() != rows || yq_out.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    for (usize c = 0; c < cols; ++c) {
        const f64 xv = x_cols[c];
        for (usize r = 0; r < rows; ++r) {
            xq_out(r, c) = xv;
            yq_out(r, c) = y_rows[r];
        }
    }
    return Error::ok();
}

Error extract_strided_grid_axis(ArrayRef<f64> src, usize stride,
                                MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0) return Error::ok();
    if (stride == 0 || (n - 1) > (Limits<usize>::kMax / stride) ||
        (n - 1) * stride >= src.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize k = 0; k < n; ++k) {
        out[k] = src[k * stride];
    }
    return Error::ok();
}

Error expand_ndgrid_queries(ArrayRef<ArrayRef<f64>> axis_vecs, Array<Array<f64>>& expanded_out,
                            Allocator* alloc) {
    const usize ndim = axis_vecs.size();
    if (alloc != nullptr && alloc != expanded_out.allocator()) {
        expanded_out = Array<Array<f64>>(alloc);
    } else {
        expanded_out.clear();
    }
    if (ndim == 0) {
        return Error::ok();
    }
    usize total = 1;
    for (usize d = 0; d < ndim; ++d) {
        if (!keel::detail::checked_mul_usize(total, axis_vecs[d].size(), total)) {
            return ErrorCode::InvalidArgument;
        }
    }
    Allocator* dst_alloc = alloc ? alloc : expanded_out.allocator();
    expanded_out.reserve(ndim);
    usize inner = 1;
    for (usize d = 0; d < ndim; ++d) {
        const ArrayRef<f64> qv = axis_vecs[d];
        const usize len = qv.size();
        Array<f64> expanded(total, dst_alloc);
        if (total > 0) {
            const usize outer = total / (inner * len);
            for (usize o = 0; o < outer; ++o) {
                for (usize i = 0; i < len; ++i) {
                    const f64 val = qv[i];
                    const usize base = (o * len + i) * inner;
                    for (usize in = 0; in < inner; ++in) {
                        expanded[base + in] = val;
                    }
                }
            }
            inner *= len;
        }
        expanded_out.push_back(keel::move(expanded));
    }
    return Error::ok();
}

Error expand_meshgrid_3d(ArrayRef<f64> x_vec, ArrayRef<f64> y_vec, ArrayRef<f64> z_vec,
                         MutArrayRef<f64> xq_out, MutArrayRef<f64> yq_out,
                         MutArrayRef<f64> zq_out) noexcept {
    const usize ny = y_vec.size();
    const usize nx = x_vec.size();
    const usize nz = z_vec.size();
    usize ny_nx = 0;
    usize total = 0;
    if (!keel::detail::checked_mul_usize(ny, nx, ny_nx) ||
        !keel::detail::checked_mul_usize(ny_nx, nz, total)) {
        return ErrorCode::InvalidArgument;
    }
    if (xq_out.size() < total || yq_out.size() < total || zq_out.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0) {
        return Error::ok();
    }
    for (usize p = 0; p < nz; ++p) {
        const f64 zv = z_vec[p];
        const usize page_off = p * ny_nx;
        for (usize c = 0; c < nx; ++c) {
            const f64 xv = x_vec[c];
            const usize col_off = page_off + c * ny;
            for (usize r = 0; r < ny; ++r) {
                const usize idx = col_off + r;
                xq_out[idx] = xv;
                yq_out[idx] = y_vec[r];
                zq_out[idx] = zv;
            }
        }
    }
    return Error::ok();
}

Error build_refined_grid_1based(usize len, i32 k_refine, Array<f64>& out, Allocator* alloc) {
    if (len == 0 || k_refine < 0 || as<usize>(k_refine) >= sizeof(usize) * 8) {
        return ErrorCode::InvalidArgument;
    }
    const usize step = usize{1} << as<usize>(k_refine);
    usize scaled = 0;
    if (!keel::detail::checked_mul_usize(len - 1, step, scaled) ||
        scaled > Limits<usize>::kMax - 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = scaled + 1;
    if (alloc != nullptr && alloc != out.allocator()) {
        out = Array<f64>(n, alloc);
    } else {
        out.resize(n);
    }
    const f64 inv = 1.0 / as<f64>(step);
    for (usize i = 0; i < n; ++i) {
        out[i] = 1.0 + as<f64>(i) * inv;
    }
    return Error::ok();
}

void apply_extrap_2d(ArrayRef<f64> x_grid, ArrayRef<f64> y_grid, ArrayRef<f64> xq,
                     ArrayRef<f64> yq, bool is_grid, f64 extrap_val,
                     MutArrayRef<f64> out) noexcept {
    if (x_grid.empty() || y_grid.empty() || out.empty()) return;
    const f64 x_lo = x_grid.front();
    const f64 x_hi = x_grid.back();
    const f64 y_lo = y_grid.front();
    const f64 y_hi = y_grid.back();
    if (is_grid) {
        const usize ny = yq.size();
        const usize nx = xq.size();
        usize total = 0;
        if (ny == 0 || nx == 0 || !keel::detail::checked_mul_usize(ny, nx, total) ||
            out.size() < total) {
            return;
        }
        for (usize c = 0; c < nx; ++c) {
            const f64 xv = xq[c];
            const bool x_nan = is_nan(xv);
            const bool x_oob = !x_nan && (xv < x_lo || xv > x_hi);
            for (usize r = 0; r < ny; ++r) {
                const f64 yv = yq[r];
                const usize idx = c * ny + r;
                if (x_nan || is_nan(yv)) {
                    out[idx] = kNaN;
                } else if (x_oob || yv < y_lo || yv > y_hi) {
                    out[idx] = extrap_val;
                }
            }
        }
        return;
    }
    const usize n = out.size();
    if (xq.empty() || yq.empty() || (xq.size() != 1 && xq.size() < n) ||
        (yq.size() != 1 && yq.size() < n)) {
        return;
    }
    for (usize i = 0; i < n; ++i) {
        const f64 xv = xq[xq.size() == 1 ? usize{0} : i];
        const f64 yv = yq[yq.size() == 1 ? usize{0} : i];
        if (is_nan(xv) || is_nan(yv)) {
            out[i] = kNaN;
        } else if (xv < x_lo || xv > x_hi || yv < y_lo || yv > y_hi) {
            out[i] = extrap_val;
        }
    }
}

Error interpn_pointwise(ArrayRef<f64> v, ArrayRef<usize> v_shape, ArrayRef<ArrayRef<f64>> grids,
                        ArrayRef<ArrayRef<f64>> queries, InterpNMethod method,
                        MutArrayRef<f64> out, Allocator* scratch_alloc) {
    return interpn_pointwise(v, v_shape, grids, queries, method, false, kNaN, out, scratch_alloc);
}

Error interpn_pointwise(ArrayRef<f64> v, ArrayRef<usize> v_shape, ArrayRef<ArrayRef<f64>> grids,
                        ArrayRef<ArrayRef<f64>> queries, InterpNMethod method,
                        bool has_extrap_val, f64 extrap_val, MutArrayRef<f64> out,
                        Allocator* scratch_alloc) {
    const usize ndim = v_shape.size();
    if (ndim == 0 || ndim >= sizeof(usize) * 8 || grids.size() != ndim ||
        queries.size() != ndim) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* sa = scratch.allocator();

    Array<usize> v_strides(ndim, usize{1}, sa);
    usize stride_acc = 1;
    for (usize d = 0; d < ndim; ++d) {
        const usize sd = v_shape[d];
        if (sd < 2 || grids[d].size() != sd || !is_strictly_increasing(grids[d])) {
            return ErrorCode::InvalidArgument;
        }
        if (method == InterpNMethod::Cubic && (sd < 3 || !is_uniform_grid(grids[d]))) {
            return ErrorCode::InvalidArgument;
        }
        v_strides[d] = stride_acc;
        if (!keel::detail::checked_mul_usize(stride_acc, sd, stride_acc)) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (v.size() < stride_acc) {
        return ErrorCode::InvalidArgument;
    }

    const usize n_query = out.size();
    for (usize d = 0; d < ndim; ++d) {
        const usize qlen = queries[d].size();
        if (qlen != n_query && qlen != 1) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (n_query == 0) {
        return Error::ok();
    }

    const bool is_higher_order = (method != InterpNMethod::Linear && method != InterpNMethod::Nearest);
    if (is_higher_order) {
        Interp1Method m1d = Interp1Method::Spline;
        if (method == InterpNMethod::Cubic) m1d = Interp1Method::Cubic;
        else if (method == InterpNMethod::Makima) m1d = Interp1Method::Makima;
        else if (method == InterpNMethod::Pchip) m1d = Interp1Method::Pchip;
        const Interp1Options opts1d{m1d, ExtrapMode::Method, 0.0};

        Array<usize> valid_q(sa);
        valid_q.reserve(n_query);
        for (usize q = 0; q < n_query; ++q) {
            bool any_nan = false;
            bool out_of_bounds = false;
            for (usize d = 0; d < ndim; ++d) {
                const ArrayRef<f64> xq_ref = queries[d];
                const f64 xq = xq_ref[xq_ref.size() == 1 ? usize{0} : q];
                const ArrayRef<f64> g = grids[d];
                if (is_nan(xq)) {
                    any_nan = true;
                    break;
                }
                if (xq < g[0] || xq > g[g.size() - 1]) {
                    out_of_bounds = true;
                }
            }
            if (any_nan) {
                out[q] = kNaN;
            } else if (out_of_bounds && (has_extrap_val || method != InterpNMethod::Spline)) {
                out[q] = has_extrap_val ? extrap_val : kNaN;
            } else {
                valid_q.push_back(q);
            }
        }
        if (valid_q.empty()) {
            return Error::ok();
        }

        const usize n_valid = valid_q.size();
        const ArrayRef<f64> xq0_ref = queries[0];
        if (ndim == 1) {
            Array<f64> q0(n_valid, sa);
            Array<f64> y_out(n_valid, sa);
            for (usize i = 0; i < n_valid; ++i) {
                const usize q = valid_q[i];
                q0[i] = xq0_ref[xq0_ref.size() == 1 ? usize{0} : q];
            }
            const Error err = interp1(grids[0], v, q0.as_ref(), opts1d, y_out.as_mut_ref(), sa);
            if (err.is_err()) return err;
            for (usize i = 0; i < n_valid; ++i) {
                out[valid_q[i]] = y_out[i];
            }
            return Error::ok();
        }

        const usize sd0 = v_shape[0];
        const usize cols0 = stride_acc / sd0;
        const MatRef<f64> v_mat({v.data(), stride_acc}, sd0, cols0);
        constexpr usize kMaxChunkElems = usize{4} * usize{1024} * usize{1024};
        const usize chunk_cap =
            keel::min(n_valid, keel::max(usize{1}, kMaxChunkElems / keel::max(usize{1}, cols0)));

        Array<f64> q0_buf(chunk_cap, sa);
        Array<f64> after0_buf(chunk_cap * cols0, sa);
        Array<f64> work_a(cols0, sa);
        Array<f64> work_b(cols0, sa);

        for (usize base = 0; base < n_valid; base += chunk_cap) {
            const usize cnt = keel::min(chunk_cap, n_valid - base);
            for (usize i = 0; i < cnt; ++i) {
                const usize q = valid_q[base + i];
                q0_buf[i] = xq0_ref[xq0_ref.size() == 1 ? usize{0} : q];
            }
            const Error err0 = interp1_cols(
                grids[0], v_mat, ArrayRef<f64>(q0_buf.data(), cnt), opts1d,
                MutMatRef<f64>({after0_buf.data(), cnt * cols0}, cnt, cols0), sa);
            if (err0.is_err()) return err0;

            for (usize i = 0; i < cnt; ++i) {
                const usize q = valid_q[base + i];
                for (usize c = 0; c < cols0; ++c) {
                    work_a[c] = after0_buf[c * cnt + i];
                }
                usize rem_size = cols0;
                for (usize d = 1; d < ndim; ++d) {
                    const usize sd = v_shape[d];
                    const usize cols = rem_size / sd;
                    const ArrayRef<f64> xq_ref = queries[d];
                    const f64 qval = xq_ref[xq_ref.size() == 1 ? usize{0} : q];
                    const Error err = interp1_cols(
                        grids[d], MatRef<f64>({work_a.data(), rem_size}, sd, cols),
                        ArrayRef<f64>(&qval, 1), opts1d,
                        MutMatRef<f64>({work_b.data(), cols}, 1, cols), sa);
                    if (err.is_err()) return err;
                    if (d + 1 < ndim) {
                        keel::copy_n(work_b.data(), cols, work_a.data());
                    }
                    rem_size = cols;
                }
                out[q] = work_b[0];
            }
        }
        return Error::ok();
    }

    Array<usize> idx0(ndim, sa);
    Array<f64> frac(ndim, sa);
    const usize n_corners = usize{1} << ndim;

    for (usize q = 0; q < n_query; ++q) {
        bool any_nan = false;
        bool out_of_bounds = false;
        for (usize d = 0; d < ndim; ++d) {
            const ArrayRef<f64> xq_ref = queries[d];
            const f64 xq = xq_ref[xq_ref.size() == 1 ? usize{0} : q];
            const ArrayRef<f64> g = grids[d];
            if (is_nan(xq)) {
                any_nan = true;
                break;
            }
            if (xq < g[0] || xq > g[g.size() - 1]) {
                out_of_bounds = true;
                break;
            }
            const usize ub = keel::upper_bound(g, xq);
            usize i0 = (ub == 0) ? usize{0} : (ub - 1);
            if (i0 >= g.size() - 1) i0 = g.size() - 2;
            const f64 denom = g[i0 + 1] - g[i0];
            idx0[d] = i0;
            frac[d] = (denom != 0.0) ? (xq - g[i0]) / denom : 0.0;
        }
        if (any_nan) {
            out[q] = kNaN;
            continue;
        }
        if (out_of_bounds) {
            out[q] = has_extrap_val ? extrap_val : kNaN;
            continue;
        }
        if (method == InterpNMethod::Nearest) {
            usize lin = 0;
            for (usize d = 0; d < ndim; ++d) {
                const usize pick = idx0[d] + (frac[d] >= 0.5 ? usize{1} : usize{0});
                lin += pick * v_strides[d];
            }
            out[q] = v[lin];
        } else {
            f64 acc = 0.0;
            for (usize mask = 0; mask < n_corners; ++mask) {
                f64 w = 1.0;
                usize lin = 0;
                for (usize d = 0; d < ndim; ++d) {
                    const bool hi = ((mask >> d) & usize{1}) != 0;
                    const f64 fd = frac[d];
                    w *= hi ? fd : (1.0 - fd);
                    lin += (idx0[d] + (hi ? usize{1} : usize{0})) * v_strides[d];
                }
                acc += w * v[lin];
            }
            out[q] = acc;
        }
    }
    return Error::ok();
}

} // namespace stem::interp
