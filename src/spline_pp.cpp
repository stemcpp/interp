#include "stem/interp.h"

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/math.h"

using namespace keel;

namespace stem::interp {

namespace {

[[nodiscard]] usize find_pp_piece(ArrayRef<f64> breaks, f64 xi, bool left_limit) noexcept {
    const usize pieces = breaks.size() - 1;
    if (xi <= breaks[0]) return 0;
    if (left_limit) {
        if (xi > breaks[pieces]) return pieces - 1;
        usize lo = 0;
        usize hi = pieces - 1;
        while (lo < hi) {
            const usize mid = lo + (hi - lo + 1) / 2;
            if (breaks[mid] < xi) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return lo;
    }
    if (xi >= breaks[pieces]) return pieces - 1;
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
    return lo;
}

[[nodiscard]] f64 eval_pp_2d_single(ArrayRef<f64> b1, ArrayRef<f64> b2, ArrayRef<f64> coefs,
                                    usize k1, usize k2, f64 x1, f64 x2,
                                    bool left1, bool left2) noexcept {
    if (is_nan(x1) || is_nan(x2)) return Limits<f64>::quiet_nan();
    const usize L1 = b1.size() - 1;
    const usize L2 = b2.size() - 1;
    const usize j1 = find_pp_piece(b1, x1, left1);
    const usize j2 = find_pp_piece(b2, x2, left2);
    const f64 u1 = x1 - b1[j1];
    const f64 u2 = x2 - b2[j2];

    f64 res = 0.0;
    for (usize m1 = 0; m1 < k1; ++m1) {
        f64 inner = coefs[j1 + L1 * (m1 + k1 * (j2 + L2 * 0))];
        for (usize m2 = 1; m2 < k2; ++m2) {
            inner = inner * u2 + coefs[j1 + L1 * (m1 + k1 * (j2 + L2 * m2))];
        }
        res = (m1 == 0) ? inner : (res * u1 + inner);
    }
    return res;
}

} // namespace

Error aveknt(ArrayRef<f64> t, i32 k, MutArrayRef<f64> out) noexcept {
    const usize n = t.size();
    if (k < 2 || as<usize>(k) > n) return ErrorCode::InvalidArgument;
    const usize m = n - as<usize>(k);
    if (out.size() < m) return ErrorCode::InvalidArgument;
    if (m == 0) return Error::ok();
    const f64 inv = 1.0 / as<f64>(k - 1);
    const usize ku = as<usize>(k);
    for (usize i = 0; i < m; ++i) {
        f64 sum = 0.0;
        for (usize j = 1; j < ku; ++j) sum += t[i + j];
        out[i] = sum * inv;
    }
    return Error::ok();
}

Error augknt(ArrayRef<f64> knots, i32 k, MutArrayRef<f64> out) noexcept {
    const usize n = knots.size();
    if (k < 1 || n < 2) return ErrorCode::InvalidArgument;
    const usize ku = as<usize>(k);
    const usize extra = 2 * (ku - 1);
    if (extra > Limits<usize>::kMax - n) return ErrorCode::InvalidArgument;
    const usize out_n = n + extra;
    if (out.size() < out_n) return ErrorCode::InvalidArgument;
    const f64 first = knots[0];
    const f64 last = knots[n - 1];
    usize idx = 0;
    for (usize i = 0; i < ku; ++i) out[idx++] = first;
    for (usize i = 1; i + 1 < n; ++i) out[idx++] = knots[i];
    for (usize i = 0; i < ku; ++i) out[idx++] = last;
    return Error::ok();
}

Result<AugkntResult> augknt_ex(ArrayRef<f64> knots, i32 k, ArrayRef<usize> mults,
                              bool has_mults, Allocator* alloc) {
    const usize n = knots.size();
    if (k < 1 || n < 2) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    KnotBreaks kb = knt2brk(knots, salloc);
    const usize nb = kb.breaks.size();
    if (nb < 2) return ErrorCode::InvalidArgument;

    const i64 addl = as<i64>(k) - as<i64>(kb.mults[0]);
    const usize n_int = nb - 2;
    Array<usize> target(nb, salloc);
    target[0] = as<usize>(k);
    target[nb - 1] = as<usize>(k);

    if (!has_mults || mults.empty()) {
        for (usize i = 1; i + 1 < nb; ++i) target[i] = kb.mults[i];
    } else if (mults.size() == 1) {
        for (usize i = 1; i + 1 < nb; ++i) target[i] = mults[0];
    } else if (mults.size() == n_int) {
        for (usize i = 1; i + 1 < nb; ++i) target[i] = mults[i - 1];
    } else {
        return ErrorCode::InvalidArgument;
    }

    auto knots_res = brk2knt(kb.breaks.as_ref(), target.as_ref(), alloc);
    if (!knots_res.is_ok()) return knots_res.error();
    AugkntResult res(alloc);
    res.knots = keel::move(*knots_res);
    res.addl = addl;
    return res;
}

Result<Array<f64>> brk2knt(ArrayRef<f64> breaks, ArrayRef<usize> mults, Allocator* alloc) {
    const usize n = breaks.size();
    if (mults.size() != n) return ErrorCode::InvalidArgument;
    usize total = 0;
    for (usize i = 0; i < n; ++i) {
        if (mults[i] > Limits<usize>::kMax - total) return ErrorCode::InvalidArgument;
        total += mults[i];
    }
    Array<f64> out_knots(total, alloc);
    usize idx = 0;
    for (usize i = 0; i < n; ++i) {
        const usize mi = mults[i];
        const f64 bi = breaks[i];
        for (usize j = 0; j < mi; ++j) out_knots[idx++] = bi;
    }
    return out_knots;
}

KnotBreaks knt2brk(ArrayRef<f64> knots, Allocator* alloc) {
    KnotBreaks res(alloc);
    const usize n = knots.size();
    if (n == 0) return res;

    ArenaTemp scratch = get_scratch(alloc);
    Array<f64> sorted(n, scratch.allocator());
    copy_n(knots.data(), n, sorted.data());
    keel::sort(sorted.begin(), sorted.end());

    f64 cur = sorted[0];
    usize cnt = 1;
    for (usize i = 1; i < n; ++i) {
        const f64 ki = sorted[i];
        if (ki == cur) {
            ++cnt;
        } else {
            res.breaks.push_back(cur);
            res.mults.push_back(cnt);
            cur = ki;
            cnt = 1;
        }
    }
    res.breaks.push_back(cur);
    res.mults.push_back(cnt);
    return res;
}

Error ppval_nd_ex(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
                  bool left_limit, MutMatRef<f64> out) noexcept {
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (order == 0 || dim > Limits<usize>::kMax / pieces) return ErrorCode::InvalidArgument;
    const usize rows = dim * pieces;
    if (coefs.rows() != rows || !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nq = xq.size();
    if (nq == 0) return Error::ok();
    if (out.rows() != dim || out.cols() != nq) return ErrorCode::InvalidArgument;
    for (usize i = 0; i < nq; ++i) {
        const f64 xi = xq[i];
        if (is_nan(xi)) {
            for (usize r = 0; r < dim; ++r) {
                out(r, i) = Limits<f64>::quiet_nan();
            }
            continue;
        }
        const usize j = find_pp_piece(breaks, xi, left_limit);
        const f64 u = xi - breaks[j];
        for (usize r = 0; r < dim; ++r) {
            const usize row = r + j * dim;
            f64 y = coefs(row, 0);
            for (usize m = 1; m < order; ++m) {
                y = y * u + coefs(row, m);
            }
            out(r, i) = y;
        }
    }
    return Error::ok();
}

Error ppval_nd(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
               MutMatRef<f64> out) noexcept {
    return ppval_nd_ex(breaks, coefs, dim, xq, false, out);
}

Result<PpRestrictResult> pp_restrict(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                                     f64 a, f64 b, Allocator* alloc) {
    if (!(a < b) || !is_finite(a) || !is_finite(b)) return ErrorCode::InvalidArgument;
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (order == 0 || dim > Limits<usize>::kMax / pieces) return ErrorCode::InvalidArgument;
    if (coefs.rows() != dim * pieces || !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> nb(alloc);
    nb.push_back(a);
    for (usize i = 0; i < breaks.size(); ++i) {
        if (breaks[i] > a && breaks[i] < b) {
            nb.push_back(breaks[i]);
        }
    }
    nb.push_back(b);

    const usize new_L = nb.size() - 1;
    const usize out_rows = dim * new_L;
    Array<f64> out_coefs(out_rows * order, 0.0, alloc);
    Array<f64> t(order, salloc);

    for (usize p = 0; p < new_L; ++p) {
        const usize j = find_pp_piece(breaks, nb[p], false);
        const f64 delta = nb[p] - breaks[j];
        for (usize r = 0; r < dim; ++r) {
            const usize src_row = r + j * dim;
            for (usize m = 0; m < order; ++m) {
                t[m] = coefs(src_row, m);
            }
            if (delta != 0.0) {
                for (usize s = 0; s < order; ++s) {
                    for (usize m = 1; m < order - s; ++m) {
                        t[m] += t[m - 1] * delta;
                    }
                }
            }
            const usize dst_row = r + p * dim;
            for (usize m = 0; m < order; ++m) {
                out_coefs[dst_row + m * out_rows] = t[m];
            }
        }
    }

    PpRestrictResult res(alloc);
    res.breaks = keel::move(nb);
    res.coefs = keel::move(out_coefs);
    res.pieces = new_L;
    res.order = order;
    return res;
}

Result<PpRestrictResult> pp_piece(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                                  usize piece_idx, Allocator* alloc) {
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (piece_idx < 1 || piece_idx > pieces || order == 0 || coefs.rows() != dim * pieces) {
        return ErrorCode::InvalidArgument;
    }
    const usize j = piece_idx - 1;
    Array<f64> nb(2, alloc);
    nb[0] = breaks[j];
    nb[1] = breaks[j + 1];
    Array<f64> out_coefs(dim * order, 0.0, alloc);
    for (usize m = 0; m < order; ++m) {
        for (usize r = 0; r < dim; ++r) {
            out_coefs[r + m * dim] = coefs(r + j * dim, m);
        }
    }
    PpRestrictResult res(alloc);
    res.breaks = keel::move(nb);
    res.coefs = keel::move(out_coefs);
    res.pieces = 1;
    res.order = order;
    return res;
}

Error pp_combine_mul(MatRef<f64> c1, MatRef<f64> c2, usize dim, usize pieces,
                     MutMatRef<f64> out) noexcept {
    if (dim == 0 || pieces == 0 || c1.cols() == 0 || c2.cols() == 0) return ErrorCode::InvalidArgument;
    const usize rows = dim * pieces;
    const usize k1 = c1.cols();
    const usize k2 = c2.cols();
    const usize out_k = k1 + k2 - 1;
    if (c1.rows() != rows || c2.rows() != rows || out.rows() != rows || out.cols() != out_k) {
        return ErrorCode::InvalidArgument;
    }
    for (usize m = 0; m < out_k; ++m) {
        for (usize r = 0; r < rows; ++r) out(r, m) = 0.0;
    }
    for (usize m1 = 0; m1 < k1; ++m1) {
        for (usize m2 = 0; m2 < k2; ++m2) {
            const usize mo = m1 + m2;
            for (usize r = 0; r < rows; ++r) {
                out(r, mo) += c1(r, m1) * c2(r, m2);
            }
        }
    }
    return Error::ok();
}

Error pp_combine_lin(MatRef<f64> c1, f64 wa, MatRef<f64> c2, f64 wb,
                     MutMatRef<f64> out) noexcept {
    const usize rows = c1.rows();
    const usize k1 = c1.cols();
    const usize k2 = c2.cols();
    const usize max_k = max(k1, k2);
    if (rows == 0 || c2.rows() != rows || out.rows() != rows || out.cols() != max_k) {
        return ErrorCode::InvalidArgument;
    }
    const usize off1 = max_k - k1;
    const usize off2 = max_k - k2;
    for (usize m = 0; m < max_k; ++m) {
        const bool has1 = (m >= off1);
        const bool has2 = (m >= off2);
        for (usize r = 0; r < rows; ++r) {
            const f64 v1 = has1 ? wa * c1(r, m - off1) : 0.0;
            const f64 v2 = has2 ? wb * c2(r, m - off2) : 0.0;
            out(r, m) = v1 + v2;
        }
    }
    return Error::ok();
}

Error pp_mat_transform(MatRef<f64> A, MatRef<f64> coefs, usize dim, usize pieces,
                       MutMatRef<f64> out) noexcept {
    const usize out_dim = A.rows();
    const usize order = coefs.cols();
    if (out_dim == 0 || dim == 0 || pieces == 0 || order == 0 || A.cols() != dim ||
        coefs.rows() != dim * pieces || out.rows() != out_dim * pieces || out.cols() != order) {
        return ErrorCode::InvalidArgument;
    }
    for (usize col = 0; col < order; ++col) {
        for (usize j = 0; j < pieces; ++j) {
            for (usize o = 0; o < out_dim; ++o) {
                f64 acc = 0.0;
                for (usize r = 0; r < dim; ++r) {
                    acc += A(o, r) * coefs(r + j * dim, col);
                }
                out(o + j * out_dim, col) = acc;
            }
        }
    }
    return Error::ok();
}

Error csapi_1d_nd(ArrayRef<f64> x, MatRef<f64> y_d_by_n,
                  MutMatRef<f64> coefs_dL_by_4, Allocator* alloc) {
    const usize n = x.size();
    const usize d = y_d_by_n.rows();
    if (n < 2 || d == 0 || y_d_by_n.cols() != n || !is_strictly_increasing(x)) {
        return ErrorCode::InvalidArgument;
    }
    const usize L = n - 1;
    if (coefs_dL_by_4.rows() != d * L || coefs_dL_by_4.cols() != 4) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> yr(n, salloc);
    Array<f64> tmp(L * 4, salloc);
    MutMatRef<f64> tmp_mat(tmp.as_mut_ref(), L, 4);

    for (usize r = 0; r < d; ++r) {
        for (usize c = 0; c < n; ++c) yr[c] = y_d_by_n(r, c);
        KEEL_TRY(spline_pp_coefs(x, yr.as_ref(), tmp_mat, salloc));
        for (usize m = 0; m < 4; ++m) {
            for (usize j = 0; j < L; ++j) {
                coefs_dL_by_4(r + j * d, m) = tmp_mat(j, m);
            }
        }
    }
    return Error::ok();
}

Error csapi_2d(ArrayRef<f64> x1, ArrayRef<f64> x2, MatRef<f64> z_n1_by_n2,
               MutArrayRef<f64> coefs_L1_4_L2_4, Allocator* alloc) {
    const usize n1 = x1.size();
    const usize n2 = x2.size();
    if (n1 < 2 || n2 < 2 || z_n1_by_n2.rows() != n1 || z_n1_by_n2.cols() != n2 ||
        !is_strictly_increasing(x1) || !is_strictly_increasing(x2)) {
        return ErrorCode::InvalidArgument;
    }
    const usize L1 = n1 - 1;
    const usize L2 = n2 - 1;
    if (coefs_L1_4_L2_4.size() != L1 * 4 * L2 * 4) return ErrorCode::InvalidArgument;

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    Array<f64> col(n1, salloc);
    Array<f64> A(L1 * 4 * n2, salloc);
    Array<f64> tmp1(L1 * 4, salloc);
    MutMatRef<f64> tmp1_mat(tmp1.as_mut_ref(), L1, 4);

    for (usize c = 0; c < n2; ++c) {
        for (usize r = 0; r < n1; ++r) col[r] = z_n1_by_n2(r, c);
        KEEL_TRY(spline_pp_coefs(x1, col.as_ref(), tmp1_mat, salloc));
        for (usize m1 = 0; m1 < 4; ++m1) {
            for (usize j1 = 0; j1 < L1; ++j1) {
                A[(j1 + L1 * m1) + (L1 * 4) * c] = tmp1_mat(j1, m1);
            }
        }
    }

    Array<f64> slice(n2, salloc);
    Array<f64> tmp2(L2 * 4, salloc);
    MutMatRef<f64> tmp2_mat(tmp2.as_mut_ref(), L2, 4);
    for (usize j1 = 0; j1 < L1; ++j1) {
        for (usize m1 = 0; m1 < 4; ++m1) {
            const usize row = j1 + L1 * m1;
            for (usize c = 0; c < n2; ++c) {
                slice[c] = A[row + (L1 * 4) * c];
            }
            KEEL_TRY(spline_pp_coefs(x2, slice.as_ref(), tmp2_mat, salloc));
            for (usize m2 = 0; m2 < 4; ++m2) {
                for (usize j2 = 0; j2 < L2; ++j2) {
                    coefs_L1_4_L2_4[j1 + L1 * (m1 + 4 * (j2 + L2 * m2))] = tmp2_mat(j2, m2);
                }
            }
        }
    }
    return Error::ok();
}

Error ppval_2d_grid(ArrayRef<f64> b1, ArrayRef<f64> b2, ArrayRef<f64> coefs,
                    usize k1, usize k2, ArrayRef<f64> xq1, ArrayRef<f64> xq2,
                    bool left1, bool left2, MutMatRef<f64> out) noexcept {
    if (b1.size() < 2 || b2.size() < 2 || k1 == 0 || k2 == 0) return ErrorCode::InvalidArgument;
    const usize L1 = b1.size() - 1;
    const usize L2 = b2.size() - 1;
    if (coefs.size() != L1 * k1 * L2 * k2 || out.rows() != xq1.size() || out.cols() != xq2.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i2 = 0; i2 < xq2.size(); ++i2) {
        for (usize i1 = 0; i1 < xq1.size(); ++i1) {
            out(i1, i2) = eval_pp_2d_single(b1, b2, coefs, k1, k2, xq1[i1], xq2[i2], left1, left2);
        }
    }
    return Error::ok();
}

Error ppval_2d_pts(ArrayRef<f64> b1, ArrayRef<f64> b2, ArrayRef<f64> coefs,
                   usize k1, usize k2, ArrayRef<f64> xq1, ArrayRef<f64> xq2,
                   bool left1, bool left2, MutArrayRef<f64> out) noexcept {
    if (b1.size() < 2 || b2.size() < 2 || k1 == 0 || k2 == 0 || xq1.size() != xq2.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize L1 = b1.size() - 1;
    const usize L2 = b2.size() - 1;
    if (coefs.size() != L1 * k1 * L2 * k2 || out.size() != xq1.size()) {
        return ErrorCode::InvalidArgument;
    }
    for (usize p = 0; p < xq1.size(); ++p) {
        out[p] = eval_pp_2d_single(b1, b2, coefs, k1, k2, xq1[p], xq2[p], left1, left2);
    }
    return Error::ok();
}

Error pp_deriv_2d(ArrayRef<f64> coefs, usize L1, usize k1, usize L2, usize k2,
                  i32 d1, i32 d2, MutArrayRef<f64> out_coefs) noexcept {
    if (L1 == 0 || k1 == 0 || L2 == 0 || k2 == 0 || d1 < 0 || d2 < 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize nk1 = pp_deriv_order(k1, d1);
    const usize nk2 = pp_deriv_order(k2, d2);
    if (coefs.size() != L1 * k1 * L2 * k2 || out_coefs.size() != L1 * nk1 * L2 * nk2) {
        return ErrorCode::InvalidArgument;
    }
    if (as<usize>(d1) >= k1 || as<usize>(d2) >= k2) {
        fill_n(out_coefs.data(), out_coefs.size(), 0.0);
        return Error::ok();
    }
    const usize ud1 = as<usize>(d1);
    const usize ud2 = as<usize>(d2);
    for (usize m2 = 0; m2 < nk2; ++m2) {
        f64 f2 = 1.0;
        for (usize s = 0; s < ud2; ++s) f2 *= as<f64>(k2 - 1 - m2 - s);
        for (usize j2 = 0; j2 < L2; ++j2) {
            for (usize m1 = 0; m1 < nk1; ++m1) {
                f64 f1 = 1.0;
                for (usize s = 0; s < ud1; ++s) f1 *= as<f64>(k1 - 1 - m1 - s);
                const f64 factor = f1 * f2;
                for (usize j1 = 0; j1 < L1; ++j1) {
                    out_coefs[j1 + L1 * (m1 + nk1 * (j2 + L2 * m2))] =
                        coefs[j1 + L1 * (m1 + k1 * (j2 + L2 * m2))] * factor;
                }
            }
        }
    }
    return Error::ok();
}

Error csaps_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, f64 p_in,
                     ArrayRef<f64> weights, MutMatRef<f64> coefs,
                     f64* p_out, Allocator* alloc) {
    const usize n = x.size();
    if (n < 2 || y.size() != n || !is_strictly_increasing(x)) {
        return ErrorCode::InvalidArgument;
    }
    const usize nm1 = n - 1;
    if (coefs.rows() != nm1 || coefs.cols() != 4) return ErrorCode::InvalidArgument;
    if (!weights.empty()) {
        if (weights.size() != n) return ErrorCode::InvalidArgument;
        for (usize i = 0; i < n; ++i) {
            if (!(weights[i] > 0.0) || !is_finite(weights[i])) return ErrorCode::InvalidArgument;
        }
    }
    if (!is_nan(p_in) && p_in >= 0.0 && p_in > 1.0) return ErrorCode::InvalidArgument;

    if (n == 2) {
        const f64 p_used = (!is_nan(p_in) && p_in >= 0.0 && p_in <= 1.0) ? p_in : 1.0;
        if (p_out) *p_out = p_used;
        coefs(0, 0) = 0.0;
        coefs(0, 1) = 0.0;
        coefs(0, 2) = (y[1] - y[0]) / (x[1] - x[0]);
        coefs(0, 3) = y[0];
        return Error::ok();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();
    const usize m = n - 2;

    Array<f64> h(nm1, salloc);
    Array<f64> inv_h(nm1, salloc);
    for (usize i = 0; i < nm1; ++i) {
        h[i] = x[i + 1] - x[i];
        inv_h[i] = 1.0 / h[i];
    }
    Array<f64> inv_w(n, salloc);
    for (usize i = 0; i < n; ++i) {
        inv_w[i] = weights.empty() ? 1.0 : (1.0 / weights[i]);
    }

    Array<f64> r0(m, salloc);
    Array<f64> r1(m > 1 ? m - 1 : 1, 0.0, salloc);
    Array<f64> qtq0(m, salloc);
    Array<f64> qtq1(m > 1 ? m - 1 : 1, 0.0, salloc);
    Array<f64> qtq2(m > 2 ? m - 2 : 1, 0.0, salloc);
    Array<f64> rhs(m, salloc);

    f64 tr_r = 0.0;
    f64 tr_q = 0.0;
    for (usize j = 0; j < m; ++j) {
        const f64 q0 = inv_h[j];
        const f64 q2 = inv_h[j + 1];
        const f64 q1 = -(q0 + q2);
        r0[j] = (h[j] + h[j + 1]) / 3.0;
        qtq0[j] = q0 * q0 * inv_w[j] + q1 * q1 * inv_w[j + 1] + q2 * q2 * inv_w[j + 2];
        tr_r += r0[j];
        tr_q += qtq0[j];
        rhs[j] = (y[j + 2] - y[j + 1]) * inv_h[j + 1] - (y[j + 1] - y[j]) * inv_h[j];

        if (j + 1 < m) {
            const f64 nq0 = inv_h[j + 1];
            const f64 nq1 = -(nq0 + inv_h[j + 2]);
            r1[j] = h[j + 1] / 6.0;
            qtq1[j] = q1 * nq0 * inv_w[j + 1] + q2 * nq1 * inv_w[j + 2];
        }
        if (j + 2 < m) {
            const f64 nnq0 = inv_h[j + 2];
            qtq2[j] = q2 * nnq0 * inv_w[j + 2];
        }
    }

    f64 p = p_in;
    if (is_nan(p) || p < 0.0) {
        const f64 ratio = (tr_q > 0.0) ? (tr_r / tr_q) : 0.0;
        p = 1.0 / (1.0 + ratio);
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
    }
    if (p_out) *p_out = p;

    const f64 omp = 1.0 - p;
    Array<f64> D(m, salloc);
    Array<f64> L1(m > 1 ? m - 1 : 1, 0.0, salloc);
    Array<f64> L2(m > 2 ? m - 2 : 1, 0.0, salloc);

    for (usize j = 0; j < m; ++j) {
        f64 v0 = p * r0[j] + omp * qtq0[j];
        if (j >= 1) v0 -= L1[j - 1] * L1[j - 1] * D[j - 1];
        if (j >= 2) v0 -= L2[j - 2] * L2[j - 2] * D[j - 2];
        if (!(v0 > 0.0)) return ErrorCode::InvalidArgument;
        D[j] = v0;
        if (j + 1 < m) {
            f64 v1 = p * r1[j] + omp * qtq1[j];
            if (j >= 1) v1 -= L1[j - 1] * L2[j - 1] * D[j - 1];
            L1[j] = v1 / v0;
        }
        if (j + 2 < m) {
            L2[j] = (omp * qtq2[j]) / v0;
        }
    }

    Array<f64> z(m, salloc);
    for (usize j = 0; j < m; ++j) {
        f64 val = rhs[j];
        if (j >= 1) val -= L1[j - 1] * z[j - 1];
        if (j >= 2) val -= L2[j - 2] * z[j - 2];
        z[j] = val;
    }

    Array<f64> u(m, salloc);
    for (usize j = m; j-- > 0;) {
        f64 val = z[j] / D[j];
        if (j + 1 < m) val -= L1[j] * u[j + 1];
        if (j + 2 < m) val -= L2[j] * u[j + 2];
        u[j] = val;
    }

    Array<f64> M(n, 0.0, salloc);
    Array<f64> Qu(n, 0.0, salloc);
    for (usize j = 0; j < m; ++j) {
        M[j + 1] = p * u[j];
        const f64 q0 = inv_h[j];
        const f64 q2 = inv_h[j + 1];
        const f64 q1 = -(q0 + q2);
        Qu[j] += q0 * u[j];
        Qu[j + 1] += q1 * u[j];
        Qu[j + 2] += q2 * u[j];
    }

    Array<f64> a(n, salloc);
    for (usize i = 0; i < n; ++i) {
        a[i] = y[i] - omp * inv_w[i] * Qu[i];
    }

    for (usize i = 0; i < nm1; ++i) {
        const f64 hi = h[i];
        coefs(i, 0) = (M[i + 1] - M[i]) / (6.0 * hi);
        coefs(i, 1) = 0.5 * M[i];
        coefs(i, 2) = (a[i + 1] - a[i]) / hi - hi * (2.0 * M[i] + M[i + 1]) / 6.0;
        coefs(i, 3) = a[i];
    }
    return Error::ok();
}

Error pp_deriv_into(MatRef<f64> coefs, i32 deriv_order, MutMatRef<f64> out_coefs) noexcept {
    const usize rows = coefs.rows();
    const usize order = coefs.cols();
    if (rows == 0 || order == 0 || deriv_order < 0) return ErrorCode::InvalidArgument;
    const usize out_order = pp_deriv_order(order, deriv_order);
    if (out_coefs.rows() != rows || out_coefs.cols() != out_order) {
        return ErrorCode::InvalidArgument;
    }

    if (deriv_order == 0) {
        for (usize m = 0; m < order; ++m) {
            for (usize r = 0; r < rows; ++r) out_coefs(r, m) = coefs(r, m);
        }
        return Error::ok();
    }
    if (as<usize>(deriv_order) >= order) {
        for (usize r = 0; r < rows; ++r) out_coefs(r, 0) = 0.0;
        return Error::ok();
    }

    const usize d_ord = as<usize>(deriv_order);
    for (usize m = 0; m < out_order; ++m) {
        f64 factor = 1.0;
        const usize deg = order - 1 - m;
        for (usize s = 0; s < d_ord; ++s) {
            factor *= as<f64>(deg - s);
        }
        for (usize r = 0; r < rows; ++r) {
            out_coefs(r, m) = coefs(r, m) * factor;
        }
    }
    return Error::ok();
}

Result<PpDerivResult> pp_deriv(MatRef<f64> coefs, i32 deriv_order, Allocator* alloc) {
    const usize rows = coefs.rows();
    const usize order = coefs.cols();
    if (rows == 0 || order == 0 || deriv_order < 0) return ErrorCode::InvalidArgument;
    const usize out_order = pp_deriv_order(order, deriv_order);
    if (rows > Limits<usize>::kMax / out_order) return ErrorCode::InvalidArgument;

    PpDerivResult res{Array<f64>(rows * out_order, 0.0, alloc), rows, out_order};
    KEEL_TRY(pp_deriv_into(coefs, deriv_order,
                           MutMatRef<f64>(MutArrayRef<f64>(res.coefs), rows, out_order)));
    return res;
}

Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, MutMatRef<f64> out_coefs) noexcept {
    return pp_integ(breaks, coefs, 1, out_coefs);
}

Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
               MutMatRef<f64> out_coefs) noexcept {
    if (breaks.size() < 2 || dim == 0) return ErrorCode::InvalidArgument;
    const usize pieces = breaks.size() - 1;
    const usize order = coefs.cols();
    if (order == 0 || order == Limits<usize>::kMax || dim > Limits<usize>::kMax / pieces) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = dim * pieces;
    const usize new_order = order + 1;
    if (coefs.rows() != rows || out_coefs.rows() != rows || out_coefs.cols() != new_order ||
        !is_strictly_increasing(breaks)) {
        return ErrorCode::InvalidArgument;
    }
    for (usize r = 0; r < dim; ++r) {
        f64 prev_const = 0.0;
        for (usize j = 0; j < pieces; ++j) {
            const usize row = r + j * dim;
            for (usize m = 0; m < order; ++m) {
                out_coefs(row, m) = coefs(row, m) / as<f64>(order - m);
            }
            out_coefs(row, order) = prev_const;
            const f64 h = breaks[j + 1] - breaks[j];
            f64 y = out_coefs(row, 0);
            for (usize m = 1; m < order; ++m) {
                y = y * h + out_coefs(row, m);
            }
            prev_const += y * h;
        }
    }
    return Error::ok();
}

} // namespace stem::interp
