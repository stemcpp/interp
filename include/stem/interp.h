#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::interp {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::as;
using keel::c64;
using keel::Error;
using keel::f32;
using keel::f64;
using keel::i32;
using keel::i64;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::u8;
using keel::usize;
using keel::VolRef;

// ============================================================================
// 1. Grid Validation Helpers
// ============================================================================

/// Returns true iff grid[i] > grid[i-1] for all i = 1..n-1 and all elements are finite.
[[nodiscard]] bool is_strictly_increasing(ArrayRef<f64> grid) noexcept;

/// Returns true iff grid spacing is uniform within relative tolerance 1e-10.
[[nodiscard]] bool is_uniform_grid(ArrayRef<f64> grid) noexcept;

// ============================================================================
// 2. 1D Interpolation
// ============================================================================

enum class Interp1Method : u8 {
    Linear = 0,
    Nearest = 1,
    Previous = 2,
    Next = 3,
    Spline = 4,
    Pchip = 5,
    Makima = 6,
    Cubic = 7, // Keys cubic convolution on uniform grid, spline fallback otherwise
};

enum class ExtrapMode : u8 {
    Default = 0,  // Spline/Pchip/Makima extrapolate; other methods yield NaN out-of-range
    Method = 1,   // Extrapolate using the method
    Constant = 2, // Fill out-of-range queries with `extrap_val`
};

struct Interp1Options {
    Interp1Method method = Interp1Method::Linear;
    ExtrapMode extrap = ExtrapMode::Default;
    f64 extrap_val = 0.0;
};

/// 1D interpolation on strictly increasing knots `x` (length >= 2) and values `y`.
/// Writes `xq.size()` interpolated values into `out`.
[[nodiscard]] Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq, MutArrayRef<f64> out,
                            Allocator* alloc = nullptr);

[[nodiscard]] Error interp1(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> xq,
                            const Interp1Options& opts, MutArrayRef<f64> out,
                            Allocator* alloc = nullptr);

/// Multi-column 1D interpolation on strictly increasing knots `x` (length >= 2) and column-major
/// values `y` of shape `(x.size() x cols)`. Writes `(xq.size() x cols)` into `out`.
[[nodiscard]] Error interp1_cols(ArrayRef<f64> x, MatRef<f64> y, ArrayRef<f64> xq,
                                 const Interp1Options& opts, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error interp1_cols_f32(ArrayRef<f64> x, MatRef<f32> y, ArrayRef<f64> xq,
                                     const Interp1Options& opts, MutMatRef<f32> out,
                                     Allocator* alloc = nullptr);

[[nodiscard]] Error interp1_cols_c64(ArrayRef<f64> x, MatRef<c64> y, ArrayRef<f64> xq,
                                     const Interp1Options& opts, MutMatRef<c64> out,
                                     Allocator* alloc = nullptr);

// ============================================================================
// 3. Piecewise Polynomial Builders & Evaluation (PP-Form)
// ============================================================================

/// Builds not-a-knot cubic spline coefficients in column-major `coefs` of shape `(pieces x 4)`,
/// where `pieces = x.size() - 1` and piece `i` evaluates `a*u^3 + b*u^2 + c*u + d` for `u = xq - x[i]`.
[[nodiscard]] Error spline_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                    Allocator* alloc = nullptr);

/// Builds clamped cubic spline coefficients with specified endpoint first derivatives `slope_left`, `slope_right`.
[[nodiscard]] Error spline_clamped_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, f64 slope_left,
                                            f64 slope_right, MutMatRef<f64> coefs,
                                            Allocator* alloc = nullptr);

struct Interp1PpResult {
    Array<f64> coefs;
    usize pieces = 0;
    usize order = 0;
    usize dim = 0;

    Interp1PpResult() noexcept = default;
    explicit Interp1PpResult(Allocator* alloc) noexcept : coefs(alloc) {}
};

/// Builds a piecewise-polynomial representation (`(dim * pieces) x order`) for `interp1(..., method, 'pp')`.
[[nodiscard]] Result<Interp1PpResult> interp1_pp(ArrayRef<f64> x, MatRef<f64> y, Interp1Method method,
                                                 Allocator* alloc = nullptr);

/// Builds shape-preserving PCHIP cubic coefficients in column-major `coefs` of shape `(pieces x 4)`.
[[nodiscard]] Error pchip_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                   Allocator* alloc = nullptr);

/// Builds Modified Akima (makima) cubic coefficients in column-major `coefs` of shape `(pieces x 4)`.
[[nodiscard]] Error makima_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, MutMatRef<f64> coefs,
                                    Allocator* alloc = nullptr);

/// Evaluates a 1D piecewise polynomial with `breaks` (length `pieces + 1`) and column-major
/// `coefs` of shape `(pieces x order)` (highest power first) at query points `xq`.
[[nodiscard]] Error ppval(ArrayRef<f64> breaks, MatRef<f64> coefs, ArrayRef<f64> xq,
                          MutArrayRef<f64> out) noexcept;

// ============================================================================
// 4. 2D & 3D Gridded Interpolation
// ============================================================================

enum class Interp2Method : u8 {
    Linear = 0,
    Nearest = 1,
    Cubic = 2,  // Keys bicubic convolution (requires uniform grid and rows,cols >= 3)
    Spline = 3, // Separable tensor-product not-a-knot cubic spline
};

enum class Interp3Method : u8 {
    Linear = 0,
    Nearest = 1,
};

/// 2D pointwise gridded interpolation on column-major `v` of shape `(rows x cols)` (`meshgrid`
/// convention: `v(row, col)` samples `(x_grid[col], y_grid[row])`, with `x_grid.size() == cols`
/// and `y_grid.size() == rows`).
[[nodiscard]] Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> xq, ArrayRef<f64> yq, MutArrayRef<f64> out,
                                      Allocator* alloc = nullptr);

[[nodiscard]] Error interp2_pointwise(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> xq, ArrayRef<f64> yq, Interp2Method method,
                                      MutArrayRef<f64> out, Allocator* alloc = nullptr);

/// 2D grid-expanded interpolation: evaluates at every `(xq_cols[col], yq_rows[row])` into
/// column-major `out` of shape `(yq_rows.size() x xq_cols.size())`.
[[nodiscard]] Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                 ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, MutMatRef<f64> out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error interp2_grid(MatRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                 ArrayRef<f64> xq_cols, ArrayRef<f64> yq_rows, Interp2Method method,
                                 MutMatRef<f64> out, Allocator* alloc = nullptr);

/// 3D pointwise gridded interpolation on column-major `v` of shape `(rows x cols x pages)`
/// (`meshgrid` convention: `v(row, col, page)` samples `(x_grid[col], y_grid[row], z_grid[page])`,
/// with `x_grid.size() == cols`, `y_grid.size() == rows`, `z_grid.size() == pages`).
[[nodiscard]] Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                                      ArrayRef<f64> zq, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error interp3_pointwise(VolRef<f64> v, ArrayRef<f64> x_grid, ArrayRef<f64> y_grid,
                                      ArrayRef<f64> z_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                                      ArrayRef<f64> zq, Interp3Method method,
                                      MutArrayRef<f64> out) noexcept;

/// Extracts a 1D coordinate axis vector from a vector or 2D/3D meshgrid/ndgrid array
/// stored in column-major order with shape `(rows x cols x pages)`.
[[nodiscard]] Array<f64> extract_grid_axis(ArrayRef<f64> grid, usize rows, usize cols, usize pages,
                                           i32 preferred_axis, Allocator* alloc = nullptr);

/// Fills `out` with 1-based index coordinates `1.0, 2.0, ..., out.size()`.
void fill_index_grid_1based(MutArrayRef<f64> out) noexcept;

/// Expands 1D coordinate vectors `x_cols` (length `cols`) and `y_rows` (length `rows`)
/// into column-major `xq_out` and `yq_out` matrices of shape `(rows x cols)`.
[[nodiscard]] Error meshgrid_expand_2d(ArrayRef<f64> x_cols, ArrayRef<f64> y_rows,
                                       MutMatRef<f64> xq_out, MutMatRef<f64> yq_out) noexcept;

/// Extracts `out.size()` elements spaced by `stride` starting at index 0 (`out[k] = src[k * stride]`).
[[nodiscard]] Error extract_strided_grid_axis(ArrayRef<f64> src, usize stride,
                                              MutArrayRef<f64> out) noexcept;

/// Given D 1D vectors `axis_vecs[0..D-1]`, builds D flattened column-major ndgrid coordinate
/// arrays of length `prod(axis_vecs[d].size())`.
[[nodiscard]] Error expand_ndgrid_queries(ArrayRef<ArrayRef<f64>> axis_vecs,
                                          Array<Array<f64>>& expanded_out,
                                          Allocator* alloc = nullptr);

/// Expands 1D coordinate vectors `x_vec` (length `nx`), `y_vec` (length `ny`), `z_vec`
/// (length `nz`) into flattened 3D column-major meshgrid arrays of length `ny * nx * nz`.
[[nodiscard]] Error expand_meshgrid_3d(ArrayRef<f64> x_vec, ArrayRef<f64> y_vec, ArrayRef<f64> z_vec,
                                       MutArrayRef<f64> xq_out, MutArrayRef<f64> yq_out,
                                       MutArrayRef<f64> zq_out) noexcept;

/// Constructs `(len - 1) * (1 << k_refine) + 1` refined 1-based grid values `1.0 + i / (1 << k_refine)`.
[[nodiscard]] Error build_refined_grid_1based(usize len, i32 k_refine, Array<f64>& out,
                                              Allocator* alloc = nullptr);

/// Applies out-of-range constant extrapolation (`extrap_val`) and NaN propagation to 2D
/// interpolation output `out` (either grid-expanded `(yq.size() x xq.size())` or pointwise).
void apply_extrap_2d(ArrayRef<f64> x_grid, ArrayRef<f64> y_grid, ArrayRef<f64> xq, ArrayRef<f64> yq,
                     bool is_grid, f64 extrap_val, MutArrayRef<f64> out) noexcept;

enum class InterpNMethod : u8 {
    Linear = 0,
    Nearest = 1,
    Spline = 2,
    Cubic = 3,
    Makima = 4,
    Pchip = 5,
};

/// Arbitrary N-D gridded pointwise interpolation on column-major `v` with extents `v_shape`
/// (each >= 2), strictly increasing axis grids `grids[d]` of length `v_shape[d]`, and query
/// coordinates `queries[d]` (each of length `out.size()` or `1` for scalar broadcast).
[[nodiscard]] Error interpn_pointwise(ArrayRef<f64> v, ArrayRef<usize> v_shape,
                                      ArrayRef<ArrayRef<f64>> grids,
                                      ArrayRef<ArrayRef<f64>> queries,
                                      InterpNMethod method, MutArrayRef<f64> out,
                                      Allocator* scratch_alloc = nullptr);

/// N-D gridded pointwise interpolation with explicit out-of-bounds fill control (`has_extrap_val`, `extrap_val`).
[[nodiscard]] Error interpn_pointwise(ArrayRef<f64> v, ArrayRef<usize> v_shape,
                                      ArrayRef<ArrayRef<f64>> grids,
                                      ArrayRef<ArrayRef<f64>> queries,
                                      InterpNMethod method, bool has_extrap_val,
                                      f64 extrap_val, MutArrayRef<f64> out,
                                      Allocator* scratch_alloc = nullptr);

// ============================================================================
// 5. B-Spline Knot Utilities & Piecewise Polynomial Calculus
// ============================================================================

struct KnotBreaks {
    Array<f64> breaks;
    Array<usize> mults;

    KnotBreaks() noexcept = default;
    explicit KnotBreaks(Allocator* alloc) noexcept : breaks(alloc), mults(alloc) {}
};

struct PpDerivResult {
    Array<f64> coefs;
    usize rows = 0;
    usize order = 0;

    PpDerivResult() noexcept = default;
    explicit PpDerivResult(Allocator* alloc) noexcept : coefs(alloc) {}
    PpDerivResult(Array<f64> coefs_in, usize rows_in, usize order_in) noexcept
        : coefs(keel::move(coefs_in)), rows(rows_in), order(order_in) {}

    [[nodiscard]] MatRef<f64> view() const noexcept KEEL_LIFETIMEBOUND {
        return MatRef<f64>(coefs.as_ref(), rows, order);
    }
};

struct AugkntResult {
    Array<f64> knots;
    i64 addl = 0;

    AugkntResult() noexcept = default;
    explicit AugkntResult(Allocator* alloc) noexcept : knots(alloc) {}
};

struct PpRestrictResult {
    Array<f64> breaks;
    Array<f64> coefs;
    usize pieces = 0;
    usize order = 0;

    PpRestrictResult() noexcept = default;
    explicit PpRestrictResult(Allocator* alloc) noexcept : breaks(alloc), coefs(alloc) {}
};

/// Greville knot averages: `out[i] = mean(t[i+1 .. i+k-1])` for `i = 0 .. t.size() - k - 1`.
/// Requires `2 <= k <= t.size()` and `out.size() >= t.size() - k`.
[[nodiscard]] Error aveknt(ArrayRef<f64> t, i32 k, MutArrayRef<f64> out) noexcept;

/// Augments knot sequence by replicating first and last knots to multiplicity `k`
/// (`out.size()` must be at least `knots.size() + 2 * (k - 1)`).
[[nodiscard]] Error augknt(ArrayRef<f64> knots, i32 k, MutArrayRef<f64> out) noexcept;

/// Augments knot sequence to end-knot multiplicity `k` with optional interior multiplicities
/// (`mults` empty preserves existing multiplicities; scalar sets all interior multiplicities;
/// vector must match interior break count). Also returns `addl = k - left_mult`.
[[nodiscard]] Result<AugkntResult> augknt_ex(ArrayRef<f64> knots, i32 k, ArrayRef<usize> mults,
                                             bool has_mults, Allocator* alloc = nullptr);

/// Expands breakpoints and multiplicities into a repeated knot sequence.
[[nodiscard]] Result<Array<f64>> brk2knt(ArrayRef<f64> breaks, ArrayRef<usize> mults,
                                         Allocator* alloc = nullptr);

/// Compresses a knot sequence into run-length encoded breakpoints and multiplicities.
[[nodiscard]] KnotBreaks knt2brk(ArrayRef<f64> knots, Allocator* alloc = nullptr);

/// Evaluates a `dim`-valued piecewise polynomial (`coefs` of shape `(dim * pieces) x order`,
/// highest power first, `breaks` of length `pieces + 1`) at query points `xq` into
/// column-major `out` of shape `(dim x xq.size())`.
[[nodiscard]] Error ppval_nd(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
                             MutMatRef<f64> out) noexcept;

/// Same as `ppval_nd`, with explicit `left_limit` flag (for strict `<` piece selection at knots).
[[nodiscard]] Error ppval_nd_ex(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim, ArrayRef<f64> xq,
                                bool left_limit, MutMatRef<f64> out) noexcept;

/// Restricts a 1D `dim`-valued PP to subinterval `[a, b]` (`a < b`) with Ruffini-Horner re-centering.
[[nodiscard]] Result<PpRestrictResult> pp_restrict(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                                                   f64 a, f64 b, Allocator* alloc = nullptr);

/// Extracts single 1-based piece `piece_idx` from a 1D `dim`-valued PP.
[[nodiscard]] Result<PpRestrictResult> pp_piece(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                                                usize piece_idx, Allocator* alloc = nullptr);

/// Multiplies two PPs on shared breaks/pieces/dim (`out` is `(dim * pieces) x (k1 + k2 - 1)`).
[[nodiscard]] Error pp_combine_mul(MatRef<f64> c1, MatRef<f64> c2, usize dim, usize pieces,
                                   MutMatRef<f64> out) noexcept;

/// Computes `wa * c1 + wb * c2` on shared breaks/pieces/dim, right-aligning polynomial powers
/// into `(dim * pieces) x max(c1.cols(), c2.cols())`.
[[nodiscard]] Error pp_combine_lin(MatRef<f64> c1, f64 wa, MatRef<f64> c2, f64 wb,
                                   MutMatRef<f64> out) noexcept;

/// Applies linear matrix transform `A` (`out_dim x dim`) to vector-valued PP coefs (`(dim * pieces) x order`)
/// into `out` (`(out_dim * pieces) x order`).
[[nodiscard]] Error pp_mat_transform(MatRef<f64> A, MatRef<f64> coefs, usize dim, usize pieces,
                                     MutMatRef<f64> out) noexcept;

/// Builds vector-valued not-a-knot cubic spline coefficients for `y_d_by_n` (`d x x.size()`)
/// into `coefs_dL_by_4` (`(d * pieces) x 4`).
[[nodiscard]] Error csapi_1d_nd(ArrayRef<f64> x, MatRef<f64> y_d_by_n,
                                MutMatRef<f64> coefs_dL_by_4, Allocator* alloc = nullptr);

/// Builds separable bivariate not-a-knot cubic spline coefficients on grid `(x1, x2)` for `z` (`n1 x n2`)
/// into 4D column-major `[L1, 4, L2, 4]` buffer.
[[nodiscard]] Error csapi_2d(ArrayRef<f64> x1, ArrayRef<f64> x2, MatRef<f64> z_n1_by_n2,
                             MutArrayRef<f64> coefs_L1_4_L2_4, Allocator* alloc = nullptr);

/// Evaluates 2D bivariate PP `[L1, k1, L2, k2]` on grid `xq1 x xq2` into `out` (`xq1.size() x xq2.size()`).
[[nodiscard]] Error ppval_2d_grid(ArrayRef<f64> b1, ArrayRef<f64> b2, ArrayRef<f64> coefs,
                                  usize k1, usize k2, ArrayRef<f64> xq1, ArrayRef<f64> xq2,
                                  bool left1, bool left2, MutMatRef<f64> out) noexcept;

/// Evaluates 2D bivariate PP `[L1, k1, L2, k2]` at scattered points `(xq1[p], xq2[p])`.
[[nodiscard]] Error ppval_2d_pts(ArrayRef<f64> b1, ArrayRef<f64> b2, ArrayRef<f64> coefs,
                                 usize k1, usize k2, ArrayRef<f64> xq1, ArrayRef<f64> xq2,
                                 bool left1, bool left2, MutArrayRef<f64> out) noexcept;

/// Partially differentiates 2D bivariate PP `[L1, k1, L2, k2]` by orders `(d1, d2)`
/// into `[L1, pp_deriv_order(k1, d1), L2, pp_deriv_order(k2, d2)]`.
[[nodiscard]] Error pp_deriv_2d(ArrayRef<f64> coefs, usize L1, usize k1, usize L2, usize k2,
                                i32 d1, i32 d2, MutArrayRef<f64> out_coefs) noexcept;

/// Builds Reinsch / de Boor cubic smoothing spline coefficients of shape `(n - 1) x 4`.
/// `p_in < 0` or `NaN` selects default smoothing parameter automatically.
[[nodiscard]] Error csaps_pp_coefs(ArrayRef<f64> x, ArrayRef<f64> y, f64 p_in,
                                   ArrayRef<f64> weights, MutMatRef<f64> coefs,
                                   f64* p_out = nullptr, Allocator* alloc = nullptr);

/// Computes the output polynomial order when differentiating a PP of `order` `deriv_order` times.
[[nodiscard]] constexpr usize pp_deriv_order(usize order, i32 deriv_order) noexcept {
    if (order == 0 || deriv_order < 0) return 0;
    const usize d = as<usize>(deriv_order);
    return (d >= order) ? 1 : (order - d);
}

/// Differentiates a piecewise polynomial `coefs` of shape `(rows x order)` `deriv_order` times (>= 0)
/// into preallocated `out_coefs` of shape `(rows x pp_deriv_order(order, deriv_order))`.
[[nodiscard]] Error pp_deriv_into(MatRef<f64> coefs, i32 deriv_order,
                                  MutMatRef<f64> out_coefs) noexcept;

/// Differentiates a piecewise polynomial `coefs` of shape `(rows x order)` `deriv_order` times (>= 0).
[[nodiscard]] Result<PpDerivResult> pp_deriv(MatRef<f64> coefs, i32 deriv_order,
                                             Allocator* alloc = nullptr);

/// Integrates a 1D piecewise polynomial (`dim = 1`) across `breaks` with zero constant at `breaks[0]`.
/// Writes column-major `pieces x (order + 1)` into `out_coefs`.
[[nodiscard]] Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs,
                             MutMatRef<f64> out_coefs) noexcept;

/// Integrates a `dim`-valued piecewise polynomial with continuity across `breaks` and zero constant
/// at `breaks[0]`. Writes column-major `(dim * pieces) x (order + 1)` into `out_coefs`.
[[nodiscard]] Error pp_integ(ArrayRef<f64> breaks, MatRef<f64> coefs, usize dim,
                             MutMatRef<f64> out_coefs) noexcept;

} // namespace stem::interp
