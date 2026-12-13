#include <stem/interp.h>
#include "keel/core.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/string.h"

namespace {

keel::i32 g_failed = 0;

void check(bool cond, const char* expr, keel::i32 line) {
    if (!cond) {
        keel::eprintln("FAIL [line %d]: %s", line, expr);
        ++g_failed;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* expr,
                keel::i32 line) {
    if (keel::is_nan(got) || keel::abs(got - expected) > tol) {
        keel::eprintln("FAIL [line %d]: %s (got %.15g, expected %.15g)", line, expr, got,
                       expected);
        ++g_failed;
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)
#define CHECK_NEAR(got, expected, tol) \
    check_near((got), (expected), (tol), #got " ~= " #expected, __LINE__)

void test_interp1_and_pp() {
    using stem::interp::ExtrapMode;
    using stem::interp::Interp1Method;
    using stem::interp::Interp1Options;

    const keel::f64 x[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    const keel::f64 y[5] = {0.0, 1.0, 4.0, 9.0, 16.0}; // y = x^2
    const keel::f64 xq[4] = {-1.0, 0.5, 2.5, 5.0};
    keel::f64 out[4] = {};

    // Linear default extrap -> NaN outside, linear inside.
    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, {out, 4}).is_ok());
    CHECK(keel::is_nan(out[0]));
    CHECK_NEAR(out[1], 0.5, 1e-14);
    CHECK_NEAR(out[2], 6.5, 1e-14);
    CHECK(keel::is_nan(out[3]));

    // Linear constant extrap.
    CHECK(stem::interp::interp1(
              {x, 5}, {y, 5}, {xq, 4},
              Interp1Options{Interp1Method::Linear, ExtrapMode::Constant, -99.0}, {out, 4})
              .is_ok());
    CHECK_NEAR(out[0], -99.0, 1e-14);
    CHECK_NEAR(out[3], -99.0, 1e-14);

    // Nearest tie-break rounds up to higher index.
    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, Interp1Options{Interp1Method::Nearest},
                                {out, 4})
              .is_ok());
    CHECK_NEAR(out[1], 1.0, 1e-14);
    CHECK_NEAR(out[2], 9.0, 1e-14);

    // Previous / Next.
    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4},
                                Interp1Options{Interp1Method::Previous, ExtrapMode::Method},
                                {out, 4})
              .is_ok());
    CHECK(keel::is_nan(out[0]));
    CHECK_NEAR(out[1], 0.0, 1e-14);
    CHECK_NEAR(out[3], 16.0, 1e-14);

    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4},
                                Interp1Options{Interp1Method::Next, ExtrapMode::Method}, {out, 4})
              .is_ok());
    CHECK_NEAR(out[0], 0.0, 1e-14);
    CHECK_NEAR(out[1], 1.0, 1e-14);
    CHECK(keel::is_nan(out[3]));

    // Not-a-knot cubic spline reproduces x^2 (and cubics!) EXACTLY, including extrapolation!
    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, Interp1Options{Interp1Method::Spline},
                                {out, 4})
              .is_ok());
    CHECK_NEAR(out[0], 1.0, 1e-12);
    CHECK_NEAR(out[1], 0.25, 1e-13);
    CHECK_NEAR(out[2], 6.25, 1e-13);
    CHECK_NEAR(out[3], 25.0, 1e-12);

    // PCHIP flat boundary intervals must NOT overshoot!
    const keel::f64 y_flat[5] = {1.0, 1.0, 5.0, 6.0, 6.0};
    const keel::f64 q_flat[4] = {0.25, 0.75, 3.25, 3.75};
    keel::f64 out_flat[4] = {};
    CHECK(stem::interp::interp1({x, 5}, {y_flat, 5}, {q_flat, 4},
                                Interp1Options{Interp1Method::Pchip}, {out_flat, 4})
              .is_ok());
    CHECK_NEAR(out_flat[0], 1.0, 1e-14);
    CHECK_NEAR(out_flat[1], 1.0, 1e-14);
    CHECK_NEAR(out_flat[2], 6.0, 1e-14);
    CHECK_NEAR(out_flat[3], 6.0, 1e-14);

    // Duplicate / non-increasing / NaN knots rejected.
    const keel::f64 x_dup[4] = {0.0, 1.0, 1.0, 2.0};
    const keel::f64 y4[4] = {0.0, 1.0, 2.0, 3.0};
    CHECK(!stem::interp::interp1({x_dup, 4}, {y4, 4}, {xq, 4},
                                 Interp1Options{Interp1Method::Spline}, {out, 4})
               .is_ok());
    const keel::f64 x_nan[3] = {0.0, keel::kNaN, 2.0};
    keel::f64 bad_coefs[8] = {};
    CHECK(!stem::interp::spline_pp_coefs({x_nan, 3}, {y4, 3}, keel::MutMatRef<keel::f64>(bad_coefs, 2, 4))
               .is_ok());

    // 3-point not-a-knot spline reproduces parabola x^2 exactly.
    keel::f64 out3[1] = {};
    const keel::f64 q3[1] = {1.5};
    CHECK(stem::interp::interp1({x, 3}, {y, 3}, {q3, 1}, Interp1Options{Interp1Method::Spline},
                                {out3, 1})
              .is_ok());
    CHECK_NEAR(out3[0], 2.25, 1e-13);

    // PP-form parity for spline, pchip, makima.
    keel::f64 coefs[4 * 4] = {};
    keel::MutMatRef<keel::f64> coefs_mut(coefs, 4, 4);
    keel::MatRef<keel::f64> coefs_ref(coefs, 4, 4);
    keel::f64 pp_out[4] = {};
    CHECK(stem::interp::spline_pp_coefs({x, 5}, {y, 5}, coefs_mut).is_ok());
    CHECK(stem::interp::ppval({x, 5}, coefs_ref, {xq, 4}, {pp_out, 4}).is_ok());
    for (keel::usize i = 0; i < 4; ++i) CHECK_NEAR(pp_out[i], out[i], 1e-12);

    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, Interp1Options{Interp1Method::Pchip},
                                {out, 4})
              .is_ok());
    CHECK(stem::interp::pchip_pp_coefs({x, 5}, {y, 5}, coefs_mut).is_ok());
    CHECK(stem::interp::ppval({x, 5}, coefs_ref, {xq, 4}, {pp_out, 4}).is_ok());
    for (keel::usize i = 0; i < 4; ++i) CHECK_NEAR(pp_out[i], out[i], 1e-12);

    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, Interp1Options{Interp1Method::Makima},
                                {out, 4})
              .is_ok());
    CHECK(stem::interp::makima_pp_coefs({x, 5}, {y, 5}, coefs_mut).is_ok());
    CHECK(stem::interp::ppval({x, 5}, coefs_ref, {xq, 4}, {pp_out, 4}).is_ok());
    for (keel::usize i = 0; i < 4; ++i) CHECK_NEAR(pp_out[i], out[i], 1e-12);

    // Keys cubic on uniform grid.
    CHECK(stem::interp::interp1({x, 5}, {y, 5}, {xq, 4}, Interp1Options{Interp1Method::Cubic},
                                {out, 4})
              .is_ok());
    CHECK(keel::is_nan(out[0]));
    CHECK_NEAR(out[1], 0.25, 1e-12);
    CHECK_NEAR(out[2], 6.25, 1e-12);
}

void test_interp2_and_interp3() {
    using stem::interp::Interp2Method;
    using stem::interp::Interp3Method;

    const keel::f64 xg[4] = {0.0, 1.0, 2.0, 3.0};
    const keel::f64 yg[4] = {0.0, 1.0, 2.0, 3.0};
    keel::f64 v2[16] = {};
    for (keel::usize j = 0; j < 4; ++j) {
        for (keel::usize i = 0; i < 4; ++i) {
            v2[j * 4 + i] = xg[j] * xg[j] + 2.0 * yg[i] * yg[i];
        }
    }
    const keel::MatRef<keel::f64> v2_ref(v2, 4, 4);

    const keel::f64 qx[2] = {1.5, 2.25};
    const keel::f64 qy[2] = {0.5, 1.75};
    keel::f64 out2[2] = {};

    // Reject degenerate 1-row/1-col grids cleanly (must not underflow find_interval).
    const keel::f64 g1[1] = {0.0};
    CHECK(!stem::interp::interp2_pointwise(keel::MatRef<keel::f64>(v2, 1, 4), {xg, 4}, {g1, 1},
                                           {qx, 2}, {qy, 2}, Interp2Method::Spline, {out2, 2})
               .is_ok());

    CHECK(stem::interp::interp2_pointwise(v2_ref, {xg, 4}, {yg, 4}, {qx, 2}, {qy, 2},
                                          Interp2Method::Spline, {out2, 2})
              .is_ok());
    CHECK_NEAR(out2[0], 1.5 * 1.5 + 2.0 * 0.5 * 0.5, 1e-12);
    CHECK_NEAR(out2[1], 2.25 * 2.25 + 2.0 * 1.75 * 1.75, 1e-12);

    CHECK(stem::interp::interp2_pointwise(v2_ref, {xg, 4}, {yg, 4}, {qx, 2}, {qy, 2},
                                          Interp2Method::Cubic, {out2, 2})
              .is_ok());
    CHECK_NEAR(out2[0], 1.5 * 1.5 + 2.0 * 0.5 * 0.5, 1e-12);
    CHECK_NEAR(out2[1], 2.25 * 2.25 + 2.0 * 1.75 * 1.75, 1e-12);

    keel::f64 grid_out[4] = {};
    CHECK(stem::interp::interp2_grid(v2_ref, {xg, 4}, {yg, 4}, {qx, 2}, {qy, 2},
                                     Interp2Method::Spline,
                                     keel::MutMatRef<keel::f64>(grid_out, 2, 2))
              .is_ok());
    CHECK_NEAR(grid_out[0], 1.5 * 1.5 + 2.0 * 0.5 * 0.5, 1e-12);
    CHECK_NEAR(grid_out[1], 1.5 * 1.5 + 2.0 * 1.75 * 1.75, 1e-12);
    CHECK_NEAR(grid_out[2], 2.25 * 2.25 + 2.0 * 0.5 * 0.5, 1e-12);
    CHECK_NEAR(grid_out[3], 2.25 * 2.25 + 2.0 * 1.75 * 1.75, 1e-12);

    // 3D trilinear on 2x2x2 cube f(x,y,z) = x + 2y + 3z.
    const keel::f64 g2[2] = {0.0, 1.0};
    keel::f64 v3[8] = {};
    for (keel::usize k = 0; k < 2; ++k) {
        for (keel::usize j = 0; j < 2; ++j) {
            for (keel::usize i = 0; i < 2; ++i) {
                v3[k * 4 + j * 2 + i] = g2[j] + 2.0 * g2[i] + 3.0 * g2[k];
            }
        }
    }
    const keel::VolRef<keel::f64> v3_ref(v3, 2, 2, 2);
    const keel::f64 q3x[1] = {0.25};
    const keel::f64 q3y[1] = {0.5};
    const keel::f64 q3z[1] = {0.75};
    keel::f64 out3[1] = {};
    CHECK(stem::interp::interp3_pointwise(v3_ref, {g2, 2}, {g2, 2}, {g2, 2}, {q3x, 1}, {q3y, 1},
                                          {q3z, 1}, Interp3Method::Linear, {out3, 1})
              .is_ok());
    CHECK_NEAR(out3[0], 0.25 + 2.0 * 0.5 + 3.0 * 0.75, 1e-14);
}

void test_spline_pp_calculus() {
    const keel::f64 t[6] = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};
    keel::f64 avg[3] = {};
    CHECK(stem::interp::aveknt({t, 6}, 3, {avg, 3}).is_ok());
    CHECK_NEAR(avg[0], 0.0, 1e-15);
    CHECK_NEAR(avg[1], 0.5, 1e-15);
    CHECK_NEAR(avg[2], 1.0, 1e-15);

    const keel::f64 br[3] = {0.0, 0.5, 1.0};
    keel::f64 aug[7] = {};
    CHECK(stem::interp::augknt({br, 3}, 3, {aug, 7}).is_ok());
    CHECK_NEAR(aug[0], 0.0, 1e-15);
    CHECK_NEAR(aug[2], 0.0, 1e-15);
    CHECK_NEAR(aug[3], 0.5, 1e-15);
    CHECK_NEAR(aug[4], 1.0, 1e-15);
    CHECK_NEAR(aug[6], 1.0, 1e-15);

    // Single-knot augknt must be rejected cleanly (no buffer overflow!).
    const keel::f64 br1[1] = {0.0};
    keel::f64 aug1[5] = {};
    CHECK(!stem::interp::augknt({br1, 1}, 3, {aug1, 5}).is_ok());

    const keel::usize mults[3] = {3, 1, 3};
    auto knots_res = stem::interp::brk2knt({br, 3}, {mults, 3});
    CHECK(knots_res.is_ok());
    CHECK(knots_res.value().size() == 7);
    auto kb = stem::interp::knt2brk(knots_res.value().as_ref());
    CHECK(kb.breaks.size() == 3);
    CHECK(kb.mults[0] == 3 && kb.mults[1] == 1 && kb.mults[2] == 3);

    const keel::f64 x[3] = {0.0, 1.0, 2.0};
    const keel::f64 y[3] = {0.0, 1.0, 4.0};
    keel::f64 coefs[2 * 4] = {};
    CHECK(stem::interp::spline_pp_coefs({x, 3}, {y, 3}, keel::MutMatRef<keel::f64>(coefs, 2, 4))
              .is_ok());

    const keel::MatRef<keel::f64> coefs_ref(coefs, 2, 4);
    auto dres = stem::interp::pp_deriv(coefs_ref, 1);
    CHECK(dres.is_ok());
    CHECK(dres.value().order == 3);
    const keel::f64 xq[2] = {0.5, 1.5};
    keel::f64 dy[2] = {};
    CHECK(stem::interp::ppval_nd({x, 3}, dres.value().view(), 1, {xq, 2},
                                 keel::MutMatRef<keel::f64>(dy, 1, 2))
              .is_ok());
    CHECK_NEAR(dy[0], 1.0, 1e-12);
    CHECK_NEAR(dy[1], 3.0, 1e-12);

    keel::f64 icoefs[2 * 5] = {};
    CHECK(stem::interp::pp_integ({x, 3}, coefs_ref, keel::MutMatRef<keel::f64>(icoefs, 2, 5))
              .is_ok());
    keel::f64 iy[2] = {};
    CHECK(stem::interp::ppval_nd({x, 3}, keel::MatRef<keel::f64>(icoefs, 2, 5), 1, {xq, 2},
                                 keel::MutMatRef<keel::f64>(iy, 1, 2))
              .is_ok());
    CHECK_NEAR(iy[0], 0.5 * 0.5 * 0.5 / 3.0, 1e-12);
    CHECK_NEAR(iy[1], 1.5 * 1.5 * 1.5 / 3.0, 1e-12);
}

void test_interp1_cols() {
    using stem::interp::ExtrapMode;
    using stem::interp::Interp1Method;
    using stem::interp::Interp1Options;

    // 1. Uniform grid f64 multi-column across Linear / Nearest / Previous / Next + extrap modes.
    const keel::f64 xu[4] = {0.0, 1.0, 2.0, 3.0};
    // Column 0: y = 2*x; Column 1: y = x^2
    const keel::f64 yu[8] = {0.0, 2.0, 4.0, 6.0, 0.0, 1.0, 4.0, 9.0};
    const keel::MatRef<keel::f64> yu_ref(yu, 4, 2);
    const keel::f64 xq[6] = {-0.5, 0.0, 1.5, 2.0, 3.0, 3.5};
    keel::f64 out[12] = {};
    keel::MutMatRef<keel::f64> out_ref(out, 6, 2);

    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6},
                                     Interp1Options{Interp1Method::Linear, ExtrapMode::Default},
                                     out_ref)
              .is_ok());
    CHECK(keel::is_nan(out_ref(0, 0)) && keel::is_nan(out_ref(0, 1)));
    CHECK_NEAR(out_ref(1, 0), 0.0, 1e-14);
    CHECK_NEAR(out_ref(2, 0), 3.0, 1e-14);
    CHECK_NEAR(out_ref(2, 1), 2.5, 1e-14);
    CHECK_NEAR(out_ref(4, 1), 9.0, 1e-14);
    CHECK(keel::is_nan(out_ref(5, 0)) && keel::is_nan(out_ref(5, 1)));

    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6},
                                     Interp1Options{Interp1Method::Linear, ExtrapMode::Method},
                                     out_ref)
              .is_ok());
    CHECK_NEAR(out_ref(0, 0), -1.0, 1e-14);
    CHECK_NEAR(out_ref(0, 1), -0.5, 1e-14);
    CHECK_NEAR(out_ref(5, 0), 7.0, 1e-14);
    CHECK_NEAR(out_ref(5, 1), 11.5, 1e-14);

    CHECK(stem::interp::interp1_cols(
              {xu, 4}, yu_ref, {xq, 6},
              Interp1Options{Interp1Method::Linear, ExtrapMode::Constant, -7.0}, out_ref)
              .is_ok());
    CHECK_NEAR(out_ref(0, 0), -7.0, 1e-14);
    CHECK_NEAR(out_ref(5, 1), -7.0, 1e-14);

    // Nearest tie-break at 1.5 -> index 2 (x = 2.0)
    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6},
                                     Interp1Options{Interp1Method::Nearest, ExtrapMode::Method},
                                     out_ref)
              .is_ok());
    CHECK_NEAR(out_ref(0, 1), 0.0, 1e-14);
    CHECK_NEAR(out_ref(2, 0), 4.0, 1e-14);
    CHECK_NEAR(out_ref(2, 1), 4.0, 1e-14);
    CHECK_NEAR(out_ref(5, 1), 9.0, 1e-14);

    // Previous / Next at knots and boundaries
    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6},
                                     Interp1Options{Interp1Method::Previous, ExtrapMode::Method},
                                     out_ref)
              .is_ok());
    CHECK(keel::is_nan(out_ref(0, 0)));
    CHECK_NEAR(out_ref(1, 0), 0.0, 1e-14);
    CHECK_NEAR(out_ref(2, 1), 1.0, 1e-14);
    CHECK_NEAR(out_ref(3, 1), 4.0, 1e-14);
    CHECK_NEAR(out_ref(4, 1), 9.0, 1e-14);
    CHECK_NEAR(out_ref(5, 1), 9.0, 1e-14);

    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6},
                                     Interp1Options{Interp1Method::Next, ExtrapMode::Method},
                                     out_ref)
              .is_ok());
    CHECK_NEAR(out_ref(0, 1), 0.0, 1e-14);
    CHECK_NEAR(out_ref(1, 1), 0.0, 1e-14);
    CHECK_NEAR(out_ref(2, 1), 4.0, 1e-14);
    CHECK_NEAR(out_ref(3, 1), 4.0, 1e-14);
    CHECK_NEAR(out_ref(4, 1), 9.0, 1e-14);
    CHECK(keel::is_nan(out_ref(5, 1)));

    // NaN query
    const keel::f64 xq_nan[2] = {1.0, keel::kNaN};
    keel::f64 out_nan[4] = {};
    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, {xq_nan, 2},
                                     Interp1Options{Interp1Method::Linear, ExtrapMode::Constant, 1.0},
                                     keel::MutMatRef<keel::f64>(out_nan, 2, 2))
              .is_ok());
    CHECK(keel::is_nan(out_nan[1]) && keel::is_nan(out_nan[3]));

    // 2. Non-uniform Spline multi-column f64
    const keel::f64 xnu[4] = {0.0, 0.5, 2.0, 3.0};
    keel::f64 ynu[8] = {};
    for (keel::usize i = 0; i < 4; ++i) {
        ynu[i] = xnu[i] * xnu[i];
        ynu[4 + i] = xnu[i] * xnu[i] * xnu[i];
    }
    const keel::f64 qnu[2] = {1.25, 2.5};
    keel::f64 onu[4] = {};
    keel::MutMatRef<keel::f64> onu_ref(onu, 2, 2);
    CHECK(stem::interp::interp1_cols({xnu, 4}, keel::MatRef<keel::f64>(ynu, 4, 2), {qnu, 2},
                                     Interp1Options{Interp1Method::Spline}, onu_ref)
              .is_ok());
    CHECK_NEAR(onu_ref(0, 0), 1.25 * 1.25, 1e-12);
    CHECK_NEAR(onu_ref(1, 0), 2.5 * 2.5, 1e-12);
    CHECK_NEAR(onu_ref(0, 1), 1.25 * 1.25 * 1.25, 1e-12);
    CHECK_NEAR(onu_ref(1, 1), 2.5 * 2.5 * 2.5, 1e-12);

    // 3. f32 uniform & non-uniform (including f64-intermediate rounding)
    const keel::f32 y32[8] = {1.0e7f, 1.0e7f + 1.0f, 1.0e7f + 2.0f, 1.0e7f + 3.0f,
                              0.0f, 2.0f, 4.0f, 6.0f};
    keel::f32 o32[4] = {};
    keel::MutMatRef<keel::f32> o32_ref(o32, 2, 2);
    const keel::f64 q32[2] = {0.5, 2.5};
    CHECK(stem::interp::interp1_cols_f32({xu, 4}, keel::MatRef<keel::f32>(y32, 4, 2), {q32, 2},
                                         Interp1Options{Interp1Method::Linear}, o32_ref)
              .is_ok());
    CHECK_NEAR(keel::as<keel::f64>(o32_ref(0, 0)), 1.0e7 + 0.5, 1.0);
    CHECK_NEAR(keel::as<keel::f64>(o32_ref(0, 1)), 1.0, 1e-6);
    CHECK_NEAR(keel::as<keel::f64>(o32_ref(1, 1)), 5.0, 1e-6);

    CHECK(stem::interp::interp1_cols_f32({xnu, 4}, keel::MatRef<keel::f32>(y32, 4, 2), {qnu, 2},
                                         Interp1Options{Interp1Method::Linear}, o32_ref)
              .is_ok());
    CHECK_NEAR(keel::as<keel::f64>(o32_ref(0, 1)), 3.0, 1e-5);
    CHECK_NEAR(keel::as<keel::f64>(o32_ref(1, 1)), 5.0, 1e-5);

    // 4. c64 uniform & non-uniform + Constant extrap + NaN query
    const keel::c64 yc[8] = {
        {0.0, 1.0}, {1.0, 3.0}, {2.0, 5.0}, {3.0, 7.0},
        {0.0, 0.0}, {1.0, -1.0}, {4.0, -4.0}, {9.0, -9.0},
    };
    keel::c64 oc[8] = {};
    keel::MutMatRef<keel::c64> oc_ref(oc, 4, 2);
    const keel::f64 qc[4] = {-1.0, 1.5, 2.5, keel::kNaN};
    CHECK(stem::interp::interp1_cols_c64(
              {xu, 4}, keel::MatRef<keel::c64>(yc, 4, 2), {qc, 4},
              Interp1Options{Interp1Method::Linear, ExtrapMode::Constant, 42.0}, oc_ref)
              .is_ok());
    CHECK_NEAR(oc_ref(0, 0).real(), 42.0, 1e-14);
    CHECK_NEAR(oc_ref(0, 0).imag(), 0.0, 1e-14);
    CHECK_NEAR(oc_ref(1, 0).real(), 1.5, 1e-14);
    CHECK_NEAR(oc_ref(1, 0).imag(), 4.0, 1e-14);
    CHECK(keel::is_nan(oc_ref(3, 0).real()) && keel::is_nan(oc_ref(3, 0).imag()));

    // Non-uniform c64 spline
    keel::c64 ycn[4] = {};
    for (keel::usize i = 0; i < 4; ++i) {
        ycn[i] = keel::c64(xnu[i] * xnu[i], -2.0 * xnu[i] * xnu[i]);
    }
    keel::c64 ocn[4] = {};
    keel::MutMatRef<keel::c64> ocn_ref(ocn, 4, 1);
    CHECK(stem::interp::interp1_cols_c64(
              {xnu, 4}, keel::MatRef<keel::c64>(ycn, 4, 1), {qc, 4},
              Interp1Options{Interp1Method::Spline, ExtrapMode::Constant, 5.0}, ocn_ref)
              .is_ok());
    CHECK_NEAR(ocn_ref(0, 0).real(), 5.0, 1e-12);
    CHECK_NEAR(ocn_ref(0, 0).imag(), 0.0, 1e-12);
    CHECK_NEAR(ocn_ref(1, 0).real(), 1.5 * 1.5, 1e-12);
    CHECK_NEAR(ocn_ref(1, 0).imag(), -2.0 * 1.5 * 1.5, 1e-12);

    // 5. Large parallel path (cols >= 2 && cols * nq >= 16384)
    {
        constexpr keel::usize kCols = 4;
        constexpr keel::usize kNq = 5000;
        keel::Array<keel::f64> yp(4 * kCols);
        for (keel::usize c = 0; c < kCols; ++c) {
            for (keel::usize r = 0; r < 4; ++r) {
                yp[c * 4 + r] = keel::as<keel::f64>(c + 1) * xu[r];
            }
        }
        keel::Array<keel::f64> xqp(kNq);
        for (keel::usize k = 0; k < kNq; ++k) {
            xqp[k] = 3.0 * (keel::as<keel::f64>(k) / keel::as<keel::f64>(kNq - 1));
        }
        keel::Array<keel::f64> op(kNq * kCols);
        keel::MutMatRef<keel::f64> op_ref(op.as_mut_ref(), kNq, kCols);
        CHECK(stem::interp::interp1_cols({xu, 4}, keel::MatRef<keel::f64>(yp.as_ref(), 4, kCols),
                                         xqp.as_ref(), Interp1Options{Interp1Method::Linear},
                                         op_ref)
                  .is_ok());
        CHECK_NEAR(op_ref(1234, 2), 3.0 * xqp[1234], 1e-12);
        CHECK(stem::interp::interp1_cols({xu, 4}, keel::MatRef<keel::f64>(yp.as_ref(), 4, kCols),
                                         xqp.as_ref(), Interp1Options{Interp1Method::Spline},
                                         op_ref)
                  .is_ok());
        CHECK_NEAR(op_ref(2345, 3), 4.0 * xqp[2345], 1e-12);
    }

    // 6. Empty & invalid cases
    const keel::f64 empty_q[1] = {0.0};
    CHECK(stem::interp::interp1_cols({xu, 4}, yu_ref, keel::ArrayRef<keel::f64>{},
                                     Interp1Options{}, keel::MutMatRef<keel::f64>{})
              .is_ok());
    CHECK(stem::interp::interp1_cols({xu, 4}, keel::MatRef<keel::f64>{}, {empty_q, 1},
                                     Interp1Options{}, keel::MutMatRef<keel::f64>{})
              .is_ok());
    CHECK(!stem::interp::interp1_cols({xu, 1}, yu_ref, {xq, 6}, Interp1Options{}, out_ref).is_ok());
    CHECK(!stem::interp::interp1_cols({xu, 3}, yu_ref, {xq, 6}, Interp1Options{}, out_ref).is_ok());
    CHECK(!stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 5}, Interp1Options{}, out_ref).is_ok());
    CHECK(!stem::interp::interp1_cols({xu, 4}, yu_ref, {xq, 6}, Interp1Options{},
                                      keel::MutMatRef<keel::f64>(out, 6, 1))
               .is_ok());
}

void test_grid_helpers_and_interpn() {
    // 1. fill_index_grid_1based
    keel::f64 idx_buf[5] = {};
    stem::interp::fill_index_grid_1based({idx_buf, 5});
    for (keel::usize i = 0; i < 5; ++i) {
        CHECK_NEAR(idx_buf[i], keel::as<keel::f64>(i + 1), 1e-15);
    }
    stem::interp::fill_index_grid_1based(keel::MutArrayRef<keel::f64>{});

    // 2. extract_grid_axis
    // 2D meshgrid: X varies along cols (dim 1), Y varies along rows (dim 0)
    // shape (rows=2, cols=3, pages=1)
    const keel::f64 mesh_x[6] = {10.0, 10.0, 20.0, 20.0, 30.0, 30.0};
    const keel::f64 mesh_y[6] = {1.0, 2.0, 1.0, 2.0, 1.0, 2.0};
    auto ax_x = stem::interp::extract_grid_axis({mesh_x, 6}, 2, 3, 1, 1);
    CHECK(ax_x.size() == 3);
    CHECK_NEAR(ax_x[0], 10.0, 1e-15);
    CHECK_NEAR(ax_x[1], 20.0, 1e-15);
    CHECK_NEAR(ax_x[2], 30.0, 1e-15);

    // Even with wrong preferred_axis=0, probes dim 1 and finds non-constant axis!
    auto ax_x_probe = stem::interp::extract_grid_axis({mesh_x, 6}, 2, 3, 1, 0);
    CHECK(ax_x_probe.size() == 3);
    CHECK_NEAR(ax_x_probe[2], 30.0, 1e-15);

    auto ax_y = stem::interp::extract_grid_axis({mesh_y, 6}, 2, 3, 1, -1);
    CHECK(ax_y.size() == 2);
    CHECK_NEAR(ax_y[0], 1.0, 1e-15);
    CHECK_NEAR(ax_y[1], 2.0, 1e-15);

    // 3D ndgrid Z varies along pages (dim 2), shape 2 x 2 x 3
    keel::f64 mesh_z[12] = {};
    for (keel::usize p = 0; p < 3; ++p) {
        for (keel::usize i = 0; i < 4; ++i) {
            mesh_z[p * 4 + i] = keel::as<keel::f64>((p + 1) * 100);
        }
    }
    auto ax_z = stem::interp::extract_grid_axis({mesh_z, 12}, 2, 2, 3, 2);
    CHECK(ax_z.size() == 3);
    CHECK_NEAR(ax_z[0], 100.0, 1e-15);
    CHECK_NEAR(ax_z[2], 300.0, 1e-15);

    // Undersized grid returns empty
    CHECK(stem::interp::extract_grid_axis({mesh_x, 3}, 2, 3, 1, 1).empty());

    // 3. interpn_pointwise on 4D tensor: f(x0,x1,x2,x3) = x0 + 2*x1 + 3*x2 + 4*x3
    const keel::usize shape4[4] = {2, 2, 2, 2};
    const keel::f64 g0[2] = {0.0, 1.0};
    const keel::f64 g1[2] = {10.0, 12.0};
    const keel::f64 g2[2] = {-1.0, 1.0};
    const keel::f64 g3[2] = {2.0, 6.0};
    keel::f64 v4[16] = {};
    for (keel::usize i3 = 0; i3 < 2; ++i3) {
        for (keel::usize i2 = 0; i2 < 2; ++i2) {
            for (keel::usize i1 = 0; i1 < 2; ++i1) {
                for (keel::usize i0 = 0; i0 < 2; ++i0) {
                    const keel::usize lin = i0 + 2 * i1 + 4 * i2 + 8 * i3;
                    v4[lin] = g0[i0] + 2.0 * g1[i1] + 3.0 * g2[i2] + 4.0 * g3[i3];
                }
            }
        }
    }
    const keel::ArrayRef<keel::f64> grids4[4] = {{g0, 2}, {g1, 2}, {g2, 2}, {g3, 2}};
    const keel::f64 q0[4] = {0.25, 0.5, -0.1, 0.5};
    const keel::f64 q1[4] = {11.0, 11.0, 11.0, keel::kNaN};
    const keel::f64 q2[1] = {0.0}; // scalar broadcast
    const keel::f64 q3[4] = {3.0, 4.0, 3.0, 3.0};
    const keel::ArrayRef<keel::f64> queries4[4] = {{q0, 4}, {q1, 4}, {q2, 1}, {q3, 4}};
    keel::f64 out4[4] = {};

    CHECK(stem::interp::interpn_pointwise({v4, 16}, {shape4, 4}, {grids4, 4}, {queries4, 4},
                                          stem::interp::InterpNMethod::Linear, {out4, 4})
              .is_ok());
    CHECK_NEAR(out4[0], 0.25 + 2.0 * 11.0 + 3.0 * 0.0 + 4.0 * 3.0, 1e-13);
    CHECK_NEAR(out4[1], 0.5 + 2.0 * 11.0 + 3.0 * 0.0 + 4.0 * 4.0, 1e-13);
    CHECK(keel::is_nan(out4[2]));
    CHECK(keel::is_nan(out4[3]));

    CHECK(stem::interp::interpn_pointwise({v4, 16}, {shape4, 4}, {grids4, 4}, {queries4, 4},
                                          stem::interp::InterpNMethod::Nearest, {out4, 4})
              .is_ok());
    // At q[1]: (0.5, 11.0, 0.0, 4.0) -> all midpoints round up to index 1 -> (1, 12, 1, 6)
    CHECK_NEAR(out4[1], 1.0 + 2.0 * 12.0 + 3.0 * 1.0 + 4.0 * 6.0, 1e-13);
    CHECK(keel::is_nan(out4[2]));

    // Empty output with valid shapes succeeds
    const keel::ArrayRef<keel::f64> eq4[4] = {{}, {}, {q2, 1}, {}};
    CHECK(stem::interp::interpn_pointwise({v4, 16}, {shape4, 4}, {grids4, 4}, {eq4, 4},
                                          stem::interp::InterpNMethod::Linear, {})
              .is_ok());

    // Invalid inputs rejected
    const keel::usize bad_shape[4] = {1, 2, 2, 2};
    CHECK(!stem::interp::interpn_pointwise({v4, 16}, {bad_shape, 4}, {grids4, 4}, {queries4, 4},
                                           stem::interp::InterpNMethod::Linear, {out4, 4})
               .is_ok());
    CHECK(!stem::interp::interpn_pointwise({v4, 15}, {shape4, 4}, {grids4, 4}, {queries4, 4},
                                           stem::interp::InterpNMethod::Linear, {out4, 4})
               .is_ok());
    const keel::f64 qbad[2] = {0.0, 0.5};
    const keel::ArrayRef<keel::f64> bad_q4[4] = {{q0, 4}, {qbad, 2}, {q2, 1}, {q3, 4}};
    CHECK(!stem::interp::interpn_pointwise({v4, 16}, {shape4, 4}, {grids4, 4}, {bad_q4, 4},
                                           stem::interp::InterpNMethod::Linear, {out4, 4})
               .is_ok());

    // meshgrid_expand_2d and extract_strided_grid_axis
    const keel::f64 xc[3] = {10.0, 20.0, 30.0};
    const keel::f64 yr[2] = {1.0, 2.0};
    keel::f64 xq2[6] = {};
    keel::f64 yq2[6] = {};
    CHECK(stem::interp::meshgrid_expand_2d(
              xc, yr, keel::MutMatRef<keel::f64>(xq2, 2, 3), keel::MutMatRef<keel::f64>(yq2, 2, 3))
              .is_ok());
    CHECK_NEAR(xq2[0], 10.0, 1e-14);
    CHECK_NEAR(xq2[1], 10.0, 1e-14);
    CHECK_NEAR(xq2[4], 30.0, 1e-14);
    CHECK_NEAR(yq2[0], 1.0, 1e-14);
    CHECK_NEAR(yq2[1], 2.0, 1e-14);
    CHECK_NEAR(yq2[5], 2.0, 1e-14);

    const keel::f64 flat_nd[6] = {100.0, 1.0, 200.0, 2.0, 300.0, 3.0};
    keel::f64 strided[3] = {};
    CHECK(stem::interp::extract_strided_grid_axis(flat_nd, 2, strided).is_ok());
    CHECK_NEAR(strided[0], 100.0, 1e-14);
    CHECK_NEAR(strided[1], 200.0, 1e-14);
    CHECK_NEAR(strided[2], 300.0, 1e-14);
}

void dump_f64_array(const char* name, keel::ArrayRef<keel::f64> v) {
    keel::print("%s:", name);
    for (keel::usize i = 0; i < v.size(); ++i) {
        keel::print(" %.17g", v[i]);
    }
    keel::println("");
}

void dump_reference() {
    using stem::interp::Interp1Method;
    using stem::interp::Interp1Options;
    using stem::interp::Interp2Method;
    using stem::interp::Interp3Method;

    // 1. Non-uniform 1D interpolation: spline, pchip, makima, linear, nearest
    const keel::f64 x_nu[5] = {0.0, 0.5, 2.0, 3.0, 5.0};
    const keel::f64 y_nu[5] = {0.0, 1.2, -0.5, 2.3, 1.0};
    const keel::f64 xq_nu[6] = {-0.5, 0.25, 1.1, 2.7, 4.2, 5.5};
    keel::f64 out6[6] = {};

    keel::discard(stem::interp::interp1({x_nu, 5}, {y_nu, 5}, {xq_nu, 6},
                                Interp1Options{Interp1Method::Spline}, {out6, 6}));
    dump_f64_array("spline_nu", out6);
    keel::discard(stem::interp::interp1({x_nu, 5}, {y_nu, 5}, {xq_nu, 6},
                                Interp1Options{Interp1Method::Pchip}, {out6, 6}));
    dump_f64_array("pchip_nu", out6);
    keel::discard(stem::interp::interp1({x_nu, 5}, {y_nu, 5}, {xq_nu, 6},
                                Interp1Options{Interp1Method::Makima}, {out6, 6}));
    dump_f64_array("makima_nu", out6);

    const keel::f64 xq_in[4] = {0.25, 1.1, 2.7, 4.2};
    keel::f64 out4[4] = {};
    keel::discard(stem::interp::interp1({x_nu, 5}, {y_nu, 5}, {xq_in, 4}, {out4, 4}));
    dump_f64_array("linear_nu", out4);

    // 2. Flat-boundary PCHIP & Makima
    const keel::f64 x_f[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    const keel::f64 y_f[5] = {1.0, 1.0, 5.0, 6.0, 6.0};
    const keel::f64 xq_f[6] = {0.25, 0.5, 0.75, 3.25, 3.5, 3.75};
    keel::discard(stem::interp::interp1({x_f, 5}, {y_f, 5}, {xq_f, 6},
                                Interp1Options{Interp1Method::Pchip}, {out6, 6}));
    dump_f64_array("pchip_flat", out6);
    keel::discard(stem::interp::interp1({x_f, 5}, {y_f, 5}, {xq_f, 6},
                                Interp1Options{Interp1Method::Makima}, {out6, 6}));
    dump_f64_array("makima_flat", out6);

    // 3. 2D gridded interpolation (non-uniform Linear + Spline, uniform Cubic)
    const keel::f64 xg[4] = {0.0, 0.7, 1.8, 3.0};
    const keel::f64 yg[4] = {-1.0, 0.2, 1.5, 2.5};
    keel::f64 v2[16] = {};
    for (keel::usize j = 0; j < 4; ++j) {
        for (keel::usize i = 0; i < 4; ++i) {
            v2[j * 4 + i] = keel::sin(xg[j]) * keel::cos(yg[i]) + 0.3 * xg[j] * yg[i];
        }
    }
    const keel::MatRef<keel::f64> v2_ref(v2, 4, 4);
    const keel::f64 q2x[3] = {0.35, 1.2, 2.4};
    const keel::f64 q2y[3] = {-0.4, 0.8, 2.1};
    keel::f64 out2[3] = {};
    keel::discard(stem::interp::interp2_pointwise(v2_ref, {xg, 4}, {yg, 4}, {q2x, 3}, {q2y, 3},
                                          Interp2Method::Linear, {out2, 3}));
    dump_f64_array("interp2_linear", out2);
    keel::discard(stem::interp::interp2_pointwise(v2_ref, {xg, 4}, {yg, 4}, {q2x, 3}, {q2y, 3},
                                          Interp2Method::Spline, {out2, 3}));
    dump_f64_array("interp2_spline", out2);

    // Uniform 2D cubic
    const keel::f64 ug[4] = {0.0, 1.0, 2.0, 3.0};
    keel::f64 v2u[16] = {};
    for (keel::usize j = 0; j < 4; ++j) {
        for (keel::usize i = 0; i < 4; ++i) {
            v2u[j * 4 + i] = keel::sin(ug[j]) + keel::cos(ug[i]);
        }
    }
    const keel::f64 qux[3] = {0.4, 1.3, 2.6};
    const keel::f64 quy[3] = {0.7, 1.8, 2.2};
    keel::discard(stem::interp::interp2_pointwise(keel::MatRef<keel::f64>(v2u, 4, 4), {ug, 4}, {ug, 4},
                                          {qux, 3}, {quy, 3}, Interp2Method::Cubic, {out2, 3}));
    dump_f64_array("interp2_cubic", out2);

    // 4. 3D trilinear
    const keel::f64 g3x[3] = {0.0, 1.0, 3.0};
    const keel::f64 g3y[3] = {-1.0, 0.5, 2.0};
    const keel::f64 g3z[2] = {0.0, 2.0};
    keel::f64 v3[18] = {};
    for (keel::usize k = 0; k < 2; ++k) {
        for (keel::usize j = 0; j < 3; ++j) {
            for (keel::usize i = 0; i < 3; ++i) {
                v3[k * 9 + j * 3 + i] =
                    2.0 * g3x[j] - g3y[i] + 0.5 * g3z[k] + g3x[j] * g3y[i] * g3z[k];
            }
        }
    }
    const keel::f64 q3x[2] = {0.5, 2.2};
    const keel::f64 q3y[2] = {0.0, 1.25};
    const keel::f64 q3z[2] = {0.8, 1.6};
    keel::f64 out3[2] = {};
    keel::discard(stem::interp::interp3_pointwise(keel::VolRef<keel::f64>(v3, 3, 3, 2), {g3x, 3},
                                          {g3y, 3}, {g3z, 2}, {q3x, 2}, {q3y, 2}, {q3z, 2},
                                          Interp3Method::Linear, {out3, 2}));
    dump_f64_array("interp3_linear", out3);

    // 5. pp_deriv & pp_integ on non-uniform not-a-knot cubic spline
    keel::f64 sp_coefs[4 * 4] = {};
    keel::discard(stem::interp::spline_pp_coefs({x_nu, 5}, {y_nu, 5},
                                        keel::MutMatRef<keel::f64>(sp_coefs, 4, 4)));
    const keel::MatRef<keel::f64> sp_ref(sp_coefs, 4, 4);
    auto dres = stem::interp::pp_deriv(sp_ref, 1);
    keel::discard(stem::interp::ppval_nd({x_nu, 5}, dres.value().view(), 1, {xq_in, 4},
                                 keel::MutMatRef<keel::f64>(out4, 1, 4)));
    dump_f64_array("pp_deriv1", out4);

    keel::f64 icoefs[4 * 5] = {};
    keel::discard(stem::interp::pp_integ({x_nu, 5}, sp_ref, keel::MutMatRef<keel::f64>(icoefs, 4, 5)));
    keel::discard(stem::interp::ppval_nd({x_nu, 5}, keel::MatRef<keel::f64>(icoefs, 4, 5), 1, {xq_in, 4},
                                 keel::MutMatRef<keel::f64>(out4, 1, 4)));
    dump_f64_array("pp_integ", out4);
}

void test_wave3b2_interp() {
    using stem::interp::Interp1Method;
    using stem::interp::InterpNMethod;

    // Clamped spline reproduces arbitrary cubic p(x) = x^3 - 2x^2 + 3x - 1 exactly.
    auto p = [](keel::f64 x) noexcept { return ((x - 2.0) * x + 3.0) * x - 1.0; };
    auto dp = [](keel::f64 x) noexcept { return (3.0 * x - 4.0) * x + 3.0; };
    const keel::f64 xc[4] = {0.0, 0.7, 1.9, 3.0};
    const keel::f64 yc[4] = {p(xc[0]), p(xc[1]), p(xc[2]), p(xc[3])};
    keel::f64 clamped_c[3 * 4] = {};
    CHECK(stem::interp::spline_clamped_pp_coefs(
              xc, yc, dp(xc[0]), dp(xc[3]), keel::MutMatRef<keel::f64>(clamped_c, 3, 4))
              .is_ok());
    const keel::f64 xqc[4] = {0.25, 1.1, 2.4, 2.9};
    keel::f64 yqc[4] = {};
    CHECK(stem::interp::ppval(xc, keel::MatRef<keel::f64>(clamped_c, 3, 4), xqc, yqc).is_ok());
    for (keel::usize i = 0; i < 4; ++i) {
        CHECK_NEAR(yqc[i], p(xqc[i]), 1e-13);
    }

    // interp1_pp multi-column check (dim = 2).
    const keel::f64 xm[4] = {0.0, 1.0, 2.0, 3.0};
    keel::f64 ym[8] = {};
    for (keel::usize i = 0; i < 4; ++i) {
        ym[i] = xm[i];
        ym[4 + i] = xm[i] * xm[i];
    }
    for (Interp1Method m : {Interp1Method::Linear, Interp1Method::Pchip,
                           Interp1Method::Makima, Interp1Method::Spline}) {
        auto pp = stem::interp::interp1_pp(xm, keel::MatRef<keel::f64>(ym, 4, 2), m);
        CHECK(pp.is_ok() && pp->dim == 2 && pp->pieces == 3);
        keel::f64 eval_m[4] = {};
        const keel::f64 xqm[2] = {0.5, 2.5};
        CHECK(stem::interp::ppval_nd(
                  xm, keel::MatRef<keel::f64>(pp->coefs.as_ref(), pp->dim * pp->pieces, pp->order),
                  pp->dim, xqm, keel::MutMatRef<keel::f64>(eval_m, 2, 2))
                  .is_ok());
        CHECK_NEAR(eval_m[0], 0.5, 1e-12);
        CHECK_NEAR(eval_m[2], 2.5, 1e-12);
    }

    // Chunked 3D interpn_pointwise with Spline/Cubic/Makima/Pchip & extrap control.
    const keel::f64 g[4] = {0.0, 1.0, 2.0, 3.0};
    keel::f64 v3[64] = {};
    for (keel::usize k = 0; k < 4; ++k) {
        for (keel::usize j = 0; j < 4; ++j) {
            for (keel::usize i = 0; i < 4; ++i) {
                v3[k * 16 + j * 4 + i] = 1.0 + 2.0 * g[i] - g[j] + 0.5 * g[k];
            }
        }
    }
    const keel::usize shape3[3] = {4, 4, 4};
    const keel::ArrayRef<keel::f64> grids3[3] = {g, g, g};
    const keel::f64 q0[3] = {0.5, 2.2, -1.0};
    const keel::f64 q1[3] = {1.5, 0.8, 1.0};
    const keel::f64 q2[3] = {2.5, 1.2, 1.0};
    const keel::ArrayRef<keel::f64> qs3[3] = {q0, q1, q2};
    for (InterpNMethod m : {InterpNMethod::Spline, InterpNMethod::Cubic,
                           InterpNMethod::Makima, InterpNMethod::Pchip}) {
        keel::f64 o[3] = {};
        CHECK(stem::interp::interpn_pointwise(v3, shape3, grids3, qs3, m, true, -42.0, o).is_ok());
        CHECK_NEAR(o[0], 1.0 + 2.0 * 0.5 - 1.5 + 0.5 * 2.5, 1e-12);
        CHECK_NEAR(o[1], 1.0 + 2.0 * 2.2 - 0.8 + 0.5 * 1.2, 1e-12);
        CHECK_NEAR(o[2], -42.0, 1e-14);
    }
    keel::f64 o_mak[3] = {};
    CHECK(stem::interp::interpn_pointwise(v3, shape3, grids3, qs3, InterpNMethod::Makima, false, 0.0, o_mak).is_ok());
    CHECK(keel::is_nan(o_mak[2]));
}

void test_wave3_1_interp_helpers() {
    // 1. expand_ndgrid_queries (3D: 2 x 3 x 2)
    const keel::f64 ax0[2] = {1.0, 2.0};
    const keel::f64 ax1[3] = {10.0, 20.0, 30.0};
    const keel::f64 ax2[2] = {100.0, 200.0};
    const keel::ArrayRef<keel::f64> axes[3] = {{ax0, 2}, {ax1, 3}, {ax2, 2}};
    keel::Array<keel::Array<keel::f64>> expanded;
    CHECK(stem::interp::expand_ndgrid_queries({axes, 3}, expanded).is_ok());
    CHECK(expanded.size() == 3);
    CHECK(expanded[0].size() == 12 && expanded[1].size() == 12 && expanded[2].size() == 12);
    for (keel::usize k = 0; k < 2; ++k) {
        for (keel::usize j = 0; j < 3; ++j) {
            for (keel::usize i = 0; i < 2; ++i) {
                const keel::usize idx = (k * 3 + j) * 2 + i;
                CHECK_NEAR(expanded[0][idx], ax0[i], 1e-15);
                CHECK_NEAR(expanded[1][idx], ax1[j], 1e-15);
                CHECK_NEAR(expanded[2][idx], ax2[k], 1e-15);
            }
        }
    }

    // Empty axis produces empty expanded arrays without error or div-by-zero
    const keel::ArrayRef<keel::f64> empty_axes[2] = {keel::ArrayRef<keel::f64>{}, {ax1, 3}};
    CHECK(stem::interp::expand_ndgrid_queries({empty_axes, 2}, expanded).is_ok());
    CHECK(expanded.size() == 2 && expanded[0].empty() && expanded[1].empty());

    // Zero dims produces empty outer array
    CHECK(stem::interp::expand_ndgrid_queries(keel::ArrayRef<keel::ArrayRef<keel::f64>>{}, expanded)
              .is_ok());
    CHECK(expanded.empty());

    // 2. expand_meshgrid_3d (y=2, x=3, z=2)
    const keel::f64 mx[3] = {10.0, 20.0, 30.0};
    const keel::f64 my[2] = {1.0, 2.0};
    const keel::f64 mz[2] = {100.0, 200.0};
    keel::f64 mxq[12] = {};
    keel::f64 myq[12] = {};
    keel::f64 mzq[12] = {};
    CHECK(stem::interp::expand_meshgrid_3d(mx, my, mz, mxq, myq, mzq).is_ok());
    for (keel::usize p = 0; p < 2; ++p) {
        for (keel::usize c = 0; c < 3; ++c) {
            for (keel::usize r = 0; r < 2; ++r) {
                const keel::usize idx = (p * 3 + c) * 2 + r;
                CHECK_NEAR(mxq[idx], mx[c], 1e-15);
                CHECK_NEAR(myq[idx], my[r], 1e-15);
                CHECK_NEAR(mzq[idx], mz[p], 1e-15);
            }
        }
    }
    CHECK(!stem::interp::expand_meshgrid_3d(mx, my, mz, {mxq, 11}, myq, mzq).is_ok());

    // 3. build_refined_grid_1based
    keel::Array<keel::f64> ref_grid;
    CHECK(stem::interp::build_refined_grid_1based(3, 2, ref_grid).is_ok());
    CHECK(ref_grid.size() == 9);
    for (keel::usize i = 0; i < 9; ++i) {
        CHECK_NEAR(ref_grid[i], 1.0 + 0.25 * keel::as<keel::f64>(i), 1e-15);
    }
    CHECK(stem::interp::build_refined_grid_1based(1, 3, ref_grid).is_ok());
    CHECK(ref_grid.size() == 1 && ref_grid[0] == 1.0);
    CHECK(!stem::interp::build_refined_grid_1based(0, 1, ref_grid).is_ok());
    CHECK(!stem::interp::build_refined_grid_1based(3, -1, ref_grid).is_ok());

    // 4. apply_extrap_2d (grid mode & pointwise mode + NaN propagation)
    const keel::f64 xg[2] = {0.0, 2.0};
    const keel::f64 yg[2] = {0.0, 3.0};
    const keel::f64 xq_g[3] = {-1.0, 1.0, keel::kNaN};
    const keel::f64 yq_g[2] = {1.5, 4.0};
    keel::f64 out_g[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    stem::interp::apply_extrap_2d(xg, yg, xq_g, yq_g, true, -99.0, out_g);
    CHECK_NEAR(out_g[0], -99.0, 1e-15);
    CHECK_NEAR(out_g[1], -99.0, 1e-15);
    CHECK_NEAR(out_g[2], 3.0, 1e-15);
    CHECK_NEAR(out_g[3], -99.0, 1e-15);
    CHECK(keel::is_nan(out_g[4]));
    CHECK(keel::is_nan(out_g[5]));

    const keel::f64 xq_p[4] = {-0.5, 1.0, 1.0, keel::kNaN};
    const keel::f64 yq_p[1] = {1.5};
    keel::f64 out_p[4] = {10.0, 20.0, 30.0, 40.0};
    stem::interp::apply_extrap_2d(xg, yg, xq_p, yq_p, false, -7.0, out_p);
    CHECK_NEAR(out_p[0], -7.0, 1e-15);
    CHECK_NEAR(out_p[1], 20.0, 1e-15);
    CHECK_NEAR(out_p[2], 30.0, 1e-15);
    CHECK(keel::is_nan(out_p[3]));
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_interp1_and_pp();
    test_interp2_and_interp3();
    test_spline_pp_calculus();
    test_interp1_cols();
    test_grid_helpers_and_interpn();
    test_wave3b2_interp();
    test_wave3_1_interp_helpers();

    if (g_failed != 0) {
        keel::eprintln("test_interp: %d failure(s)", g_failed);
        return 1;
    }
    keel::println("test_interp: all tests passed");
    return 0;
}
