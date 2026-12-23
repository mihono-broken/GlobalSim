//! Eight float32 values, one for each race in lockstep, and the operations on
//! them. Each one is the scalar IEEE operation on every value, so a sequence of
//! them gives the bits that the same sequence of scalar operations gives.
//!
//! Only call these from functions with `#[target_feature(enable = "avx2")]`.
use std::arch::x86_64::*;
use std::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Not, Sub};

pub(crate) const LANES: usize = 8;

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct F(pub __m256);
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct I(pub __m256i);
/// All bits of a lane are set or none.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct M(pub __m256);
#[derive(Clone, Copy)]
pub(crate) struct D(pub __m256d, pub __m256d);

macro_rules! operator {
    ($type:ty, $trait:ident, $name:ident, |$a:ident, $b:ident| $value:expr) => {
        impl $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $name(self, other: Self) -> Self { let ($a, $b) = (self, other); unsafe { $value } }
        }
    };
}
operator!(F, Add, add, |a, b| F(_mm256_add_ps(a.0, b.0)));
operator!(F, Sub, sub, |a, b| F(_mm256_sub_ps(a.0, b.0)));
operator!(F, Mul, mul, |a, b| F(_mm256_mul_ps(a.0, b.0)));
operator!(F, Div, div, |a, b| F(_mm256_div_ps(a.0, b.0)));
operator!(D, Add, add, |a, b| D(_mm256_add_pd(a.0, b.0), _mm256_add_pd(a.1, b.1)));
operator!(D, Sub, sub, |a, b| D(_mm256_sub_pd(a.0, b.0), _mm256_sub_pd(a.1, b.1)));
operator!(D, Mul, mul, |a, b| D(_mm256_mul_pd(a.0, b.0), _mm256_mul_pd(a.1, b.1)));
operator!(D, Div, div, |a, b| D(_mm256_div_pd(a.0, b.0), _mm256_div_pd(a.1, b.1)));
operator!(M, BitAnd, bitand, |a, b| M(_mm256_and_ps(a.0, b.0)));
operator!(M, BitOr, bitor, |a, b| M(_mm256_or_ps(a.0, b.0)));
operator!(M, BitXor, bitxor, |a, b| M(_mm256_xor_ps(a.0, b.0)));
operator!(I, BitAnd, bitand, |a, b| I(_mm256_and_si256(a.0, b.0)));
operator!(I, BitOr, bitor, |a, b| I(_mm256_or_si256(a.0, b.0)));
operator!(I, Add, add, |a, b| I(_mm256_add_epi32(a.0, b.0)));
operator!(I, Sub, sub, |a, b| I(_mm256_sub_epi32(a.0, b.0)));

impl Not for M {
    type Output = M;
    #[inline(always)]
    fn not(self) -> M { unsafe { M(_mm256_xor_ps(self.0, _mm256_castsi256_ps(_mm256_set1_epi32(-1)))) } }
}

impl M {
    #[inline(always)]
    pub fn none() -> M { unsafe { M(_mm256_setzero_ps()) } }
    #[inline(always)]
    pub fn all() -> M { !M::none() }
    #[inline(always)]
    pub fn bits(self) -> u32 { unsafe { _mm256_movemask_ps(self.0) as u32 } }
    #[inline(always)]
    pub fn any(self) -> bool { self.bits() != 0 }
    #[inline(always)]
    pub fn from_bits(bits: u32) -> M {
        unsafe {
            let lane = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let set = _mm256_and_si256(_mm256_set1_epi32(bits as i32), lane);
            M(_mm256_castsi256_ps(_mm256_cmpeq_epi32(set, lane)))
        }
    }
    /// `self` and not `other`.
    #[inline(always)]
    pub fn except(self, other: M) -> M { unsafe { M(_mm256_andnot_ps(other.0, self.0)) } }
    #[inline(always)]
    pub fn pick(self, yes: F, no: F) -> F { unsafe { F(_mm256_blendv_ps(no.0, yes.0, self.0)) } }
    #[inline(always)]
    pub fn pick_i(self, yes: I, no: I) -> I {
        unsafe { I(_mm256_blendv_epi8(no.0, yes.0, _mm256_castps_si256(self.0))) }
    }
    #[inline(always)]
    pub fn pick_m(self, yes: M, no: M) -> M { unsafe { M(_mm256_blendv_ps(no.0, yes.0, self.0)) } }
    #[inline(always)]
    pub fn or_zero(self, value: F) -> F { unsafe { F(_mm256_and_ps(self.0, value.0)) } }
    #[inline(always)]
    pub fn or_zero_i(self, value: I) -> I { unsafe { I(_mm256_and_si256(_mm256_castps_si256(self.0), value.0)) } }
    /// Minus one where set.
    #[inline(always)]
    pub fn int(self) -> I { unsafe { I(_mm256_castps_si256(self.0)) } }
}

impl F {
    #[inline(always)]
    pub fn splat(v: f32) -> F { unsafe { F(_mm256_set1_ps(v)) } }
    #[inline(always)]
    pub fn zero() -> F { unsafe { F(_mm256_setzero_ps()) } }
    #[inline(always)]
    pub fn from(v: [f32; LANES]) -> F { unsafe { F(_mm256_loadu_ps(v.as_ptr())) } }
    #[inline(always)]
    pub fn min(self, o: F) -> F { unsafe { F(_mm256_min_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn max(self, o: F) -> F { unsafe { F(_mm256_max_ps(self.0, o.0)) } }
    #[inline(always)]
    pub fn abs(self) -> F { unsafe { F(_mm256_andnot_ps(_mm256_set1_ps(-0.), self.0)) } }
    #[inline(always)]
    pub fn neg(self) -> F { unsafe { F(_mm256_xor_ps(_mm256_set1_ps(-0.), self.0)) } }
    #[inline(always)]
    pub fn sqrt(self) -> F { unsafe { F(_mm256_sqrt_ps(self.0)) } }
    #[inline(always)]
    pub fn lt(self, o: F) -> M { unsafe { M(_mm256_cmp_ps::<_CMP_LT_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn le(self, o: F) -> M { unsafe { M(_mm256_cmp_ps::<_CMP_LE_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn gt(self, o: F) -> M { o.lt(self) }
    #[inline(always)]
    pub fn ge(self, o: F) -> M { o.le(self) }
    #[inline(always)]
    pub fn same(self, o: F) -> M { unsafe { M(_mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, o.0)) } }
    #[inline(always)]
    pub fn wide(self) -> D {
        unsafe { D(_mm256_cvtps_pd(_mm256_castps256_ps128(self.0)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(self.0))) }
    }
    #[inline(always)]
    pub fn truncated(self) -> I { unsafe { I(_mm256_cvttps_epi32(self.0)) } }
}

impl D {
    #[inline(always)]
    pub fn splat(v: f64) -> D { unsafe { D(_mm256_set1_pd(v), _mm256_set1_pd(v)) } }
    #[inline(always)]
    pub fn from(v: [f64; LANES]) -> D { unsafe { D(_mm256_loadu_pd(v.as_ptr()), _mm256_loadu_pd(v.as_ptr().add(4))) } }
    /// Rounded to float32.
    #[inline(always)]
    pub fn round(self) -> F { unsafe { F(_mm256_set_m128(_mm256_cvtpd_ps(self.1), _mm256_cvtpd_ps(self.0))) } }
    #[inline(always)]
    pub fn sqrt(self) -> D { unsafe { D(_mm256_sqrt_pd(self.0), _mm256_sqrt_pd(self.1)) } }
    /// One bit for each lane where `self` is greater.
    #[inline(always)]
    pub fn gt_bits(self, o: D) -> u32 {
        unsafe {
            (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(self.0, o.0))
                | _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(self.1, o.1)) << 4) as u32
        }
    }
}

impl I {
    #[inline(always)]
    pub fn splat(v: i32) -> I { unsafe { I(_mm256_set1_epi32(v)) } }
    #[inline(always)]
    pub fn zero() -> I { unsafe { I(_mm256_setzero_si256()) } }
    #[inline(always)]
    pub fn float(self) -> F { unsafe { F(_mm256_cvtepi32_ps(self.0)) } }
    #[inline(always)]
    pub fn same(self, o: I) -> M { unsafe { M(_mm256_castsi256_ps(_mm256_cmpeq_epi32(self.0, o.0))) } }
    #[inline(always)]
    pub fn nonzero(self) -> M { !self.same(I::zero()) }
    /// Where any bit of `bits` is set.
    #[inline(always)]
    pub fn has(self, bits: I) -> M { (self & bits).nonzero() }
    #[inline(always)]
    pub fn except(self, o: I) -> I { unsafe { I(_mm256_andnot_si256(o.0, self.0)) } }
    #[inline(always)]
    pub fn max(self, o: I) -> I { unsafe { I(_mm256_max_epi32(self.0, o.0)) } }
    /// `1 << self`
    #[inline(always)]
    pub fn bit(self) -> I { unsafe { I(_mm256_sllv_epi32(_mm256_set1_epi32(1), self.0)) } }
    #[inline(always)]
    pub fn array(self) -> [i32; LANES] { unsafe { std::mem::transmute(self.0) } }
    /// The bits set in any lane.
    #[inline(always)]
    pub fn union(self) -> u32 {
        unsafe {
            let half = _mm_or_si128(_mm256_castsi256_si128(self.0), _mm256_extracti128_si256::<1>(self.0));
            let quarter = _mm_or_si128(half, _mm_unpackhi_epi64(half, half));
            _mm_cvtsi128_si32(_mm_or_si128(quarter, _mm_shuffle_epi32::<1>(quarter))) as u32
        }
    }
}

/// Single lanes of rows of eight.
#[inline(always)]
pub(crate) fn at(rows: &[F]) -> &[[f32; LANES]] {
    // `F` has the size of eight float32 and a stricter alignment.
    unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len()) }
}
#[inline(always)]
pub(crate) fn at_mut(rows: &mut [F]) -> &mut [[f32; LANES]] {
    unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast(), rows.len()) }
}
#[inline(always)]
pub(crate) fn int_at(rows: &[I]) -> &[[u32; LANES]] {
    unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len()) }
}
#[inline(always)]
pub(crate) fn int_at_mut(rows: &mut [I]) -> &mut [[u32; LANES]] {
    unsafe { std::slice::from_raw_parts_mut(rows.as_mut_ptr().cast(), rows.len()) }
}
#[inline(always)]
pub(crate) fn mask_at(rows: &[M]) -> &[[u32; LANES]] {
    unsafe { std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len()) }
}
#[inline(always)]
pub(crate) fn set_mask(row: &mut M, lane: usize, value: bool) {
    let row: &mut [u32; LANES] = unsafe { &mut *(row as *mut M).cast() };
    row[lane] = if value { u32::MAX } else { 0 };
}

/// In each lane, the value of the row that `row` names there.
#[inline(always)]
pub(crate) fn gather(rows: &[F], row: I) -> F {
    unsafe {
        let index = _mm256_add_epi32(_mm256_slli_epi32::<3>(row.0), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        debug_assert!(row.array().iter().all(|&at| (at as usize) < rows.len()));
        F(_mm256_i32gather_ps::<4>(rows.as_ptr().cast(), index))
    }
}

/// The columns of eight rows of four float64.
#[inline(always)]
pub(crate) unsafe fn columns_f64(rows: [*const f64; LANES]) -> [D; 4] {
    macro_rules! half {
        ($k:expr) => {{
            let (a, b) = (_mm256_load_pd(rows[$k]), _mm256_load_pd(rows[$k + 1]));
            let (c, d) = (_mm256_load_pd(rows[$k + 2]), _mm256_load_pd(rows[$k + 3]));
            let (ab, ab2) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
            let (cd, cd2) = (_mm256_unpacklo_pd(c, d), _mm256_unpackhi_pd(c, d));
            (_mm256_permute2f128_pd::<0x20>(ab, cd), _mm256_permute2f128_pd::<0x20>(ab2, cd2),
                _mm256_permute2f128_pd::<0x31>(ab, cd), _mm256_permute2f128_pd::<0x31>(ab2, cd2))
        }};
    }
    let (a, b) = (half!(0), half!(4));
    [D(a.0, b.0), D(a.1, b.1), D(a.2, b.2), D(a.3, b.3)]
}

/// The columns of eight rows of eight float32.
#[inline(always)]
pub(crate) unsafe fn columns_f32(rows: [*const f32; LANES]) -> [F; 8] {
    macro_rules! pair {
        ($k:expr, $offset:expr) => {
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_load_ps(rows[$k].add($offset))), _mm_load_ps(rows[$k + 4].add($offset)))
        };
    }
    macro_rules! four {
        ($offset:expr) => {{
            let (a, b, c, d) = (pair!(0, $offset), pair!(1, $offset), pair!(2, $offset), pair!(3, $offset));
            let (ab, ab2) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            let (cd, cd2) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
            (F(_mm256_shuffle_ps::<0x44>(ab, cd)), F(_mm256_shuffle_ps::<0xee>(ab, cd)),
                F(_mm256_shuffle_ps::<0x44>(ab2, cd2)), F(_mm256_shuffle_ps::<0xee>(ab2, cd2)))
        }};
    }
    let (a, b) = (four!(0), four!(4));
    [a.0, a.1, a.2, a.3, b.0, b.1, b.2, b.3]
}
