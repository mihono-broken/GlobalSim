//! The field's positions, lanes and speeds side by side, to compare one
//! runner with all others four at a time.
//!
//! Every comparison is the float32 operation that a scan of single runners
//! does, so both find the same runners. Unused places hold NaN, for which all
//! comparisons are false.
use crate::retail_lane::{front_lane_limit, BlockParameters, BlockingSample, Horse, Row};

/// Runners that fit. Larger fields use the scans of single runners.
pub(crate) const CAPACITY: usize = 32;

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub(crate) struct Rows {
    pub position: [f32; CAPACITY],
    pub lane: [f32; CAPACITY],
    pub speed: [f32; CAPACITY],
    pub target: [f32; CAPACITY],
    pub n: usize,
}

impl Default for Rows {
    fn default() -> Self {
        let empty = [f32::NAN; CAPACITY];
        Rows { position: empty, lane: empty, speed: empty, target: empty, n: 0 }
    }
}

impl Rows {
    #[inline]
    pub fn set(&mut self, i: usize, horse: Horse) {
        self.position[i] = horse.point.position;
        self.lane[i] = horse.point.lane;
        self.speed[i] = horse.speed;
        self.target[i] = horse.target;
    }

    #[inline]
    pub fn point(&self, i: usize) -> Row { Row { position: self.position[i], lane: self.lane[i] } }

    pub fn finite(&self) -> bool {
        let limit = Four::splat(f32::INFINITY);
        let found = self.find(|k| Four::load(&self.position, k).abs().lt(limit)
            .and(Four::load(&self.lane, k).abs().lt(limit)));
        found.count_ones() as usize == self.n
    }

    /// Whether `resolve_overlaps_with_order` has nothing to move apart. False
    /// also if it takes that function to tell.
    pub fn no_overlaps(&self) -> bool {
        // Up to 16 runners in the first course width stay in their order.
        if self.n > 16 { return false; }
        let (one, distance, width) = (Four::splat(1.), Four::splat(0.4), Four::splat((0.4_f64 / 18.) as f32));
        let first = self.find(|k| Four::load(&self.lane, k).abs().lt(one));
        let overlaps = self.find(|k| {
            let gap = |values: &[f32; CAPACITY]| Four::load(values, k + 1).sub(Four::load(values, k)).abs();
            gap(&self.position).lt(distance).and(gap(&self.lane).lt(width))
        });
        first.count_ones() as usize == self.n && overlaps == 0
    }

    /// One bit for each runner that passes `test`, which gets the place of
    /// the first of four.
    #[inline(always)]
    pub fn find(&self, test: impl Fn(usize) -> Four) -> u32 {
        let mut found = 0;
        let mut k = 0;
        while k < self.n {
            found |= test(k).bits() << k;
            k += 4;
        }
        found
    }

    /// Whether `i` has a front blocker among the others, and which is the
    /// nearest, and whether a runner beside it blocks that side. `finished`
    /// runners block the front only.
    pub fn blocking(&self, i: usize, finished: u32, p: BlockParameters) -> BlockingSample {
        let owner = self.point(i);
        let (position, reach) = (Four::splat(owner.position), Four::splat(p.front_distance.max(p.side_distance)));
        let near = self.find(|k| Four::load(&self.position, k).sub(position).abs().lt(reach)) & !(1 << i);
        let mut front = None;
        let mut nearest = f32::INFINITY;
        let mut side = false;
        for j in ones(near) {
            let gap = self.position[j] - owner.position;
            let lane_gap = self.lane[j] - owner.lane;
            if gap > 0. && gap < p.front_distance && gap < nearest && lane_gap.abs() <= front_lane_limit(gap, p) {
                front = Some((j, gap));
                nearest = gap;
            }
            side |= finished >> j & 1 == 0 && gap.abs() < p.side_distance
                && lane_gap.abs() < p.side_lane && lane_gap != 0.;
        }
        (front, side)
    }
}

/// The places of the set bits, lowest first.
#[inline(always)]
pub(crate) fn ones(mut bits: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if bits == 0 { return None; }
        let i = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        Some(i)
    })
}

/// A runner's index among the others of `owner`, and back.
#[inline(always)]
pub(crate) fn among_others(i: usize, owner: usize) -> usize { i - usize::from(i > owner) }
#[inline(always)]
pub(crate) fn in_field(i: usize, owner: usize) -> usize { i + usize::from(i >= owner) }

pub(crate) use lanes::Four;

#[cfg(target_arch = "x86_64")]
mod lanes {
    use super::CAPACITY;
    use std::arch::x86_64::*;

    /// Four float32 values. SSE2 is part of every x86-64 processor.
    #[derive(Clone, Copy)]
    pub(crate) struct Four(__m128);

    #[allow(unused_unsafe)]
    impl Four {
        #[inline(always)]
        pub fn splat(v: f32) -> Self { unsafe { Four(_mm_set1_ps(v)) } }
        #[inline(always)]
        pub fn load(from: &[f32; CAPACITY], k: usize) -> Self {
            assert!(k + 4 <= CAPACITY);
            // The four values are inside the array.
            unsafe { Four(_mm_loadu_ps(from.as_ptr().add(k))) }
        }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self { unsafe { Four(_mm_sub_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self { unsafe { Four(_mm_add_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self { unsafe { Four(_mm_mul_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn div(self, o: Self) -> Self { unsafe { Four(_mm_div_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn abs(self) -> Self { unsafe { Four(_mm_andnot_ps(_mm_set1_ps(-0.), self.0)) } }
        #[inline(always)]
        pub fn lt(self, o: Self) -> Self { unsafe { Four(_mm_cmplt_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn le(self, o: Self) -> Self { unsafe { Four(_mm_cmple_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn and(self, o: Self) -> Self { unsafe { Four(_mm_and_ps(self.0, o.0)) } }
        #[inline(always)]
        pub fn bits(self) -> u32 { unsafe { _mm_movemask_ps(self.0) as u32 } }
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod lanes {
    use super::CAPACITY;

    #[derive(Clone, Copy)]
    pub(crate) struct Four([f32; 4]);

    impl Four {
        #[inline(always)]
        fn each(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
            Four(std::array::from_fn(|i| f(self.0[i], o.0[i])))
        }
        #[inline(always)]
        fn test(self, o: Self, f: impl Fn(f32, f32) -> bool) -> Self {
            self.each(o, |a, b| f32::from_bits(if f(a, b) { u32::MAX } else { 0 }))
        }
        #[inline(always)]
        pub fn splat(v: f32) -> Self { Four([v; 4]) }
        #[inline(always)]
        pub fn load(from: &[f32; CAPACITY], k: usize) -> Self { Four(std::array::from_fn(|i| from[k + i])) }
        #[inline(always)]
        pub fn sub(self, o: Self) -> Self { self.each(o, |a, b| a - b) }
        #[inline(always)]
        pub fn add(self, o: Self) -> Self { self.each(o, |a, b| a + b) }
        #[inline(always)]
        pub fn mul(self, o: Self) -> Self { self.each(o, |a, b| a * b) }
        #[inline(always)]
        pub fn div(self, o: Self) -> Self { self.each(o, |a, b| a / b) }
        #[inline(always)]
        pub fn abs(self) -> Self { Four(self.0.map(f32::abs)) }
        #[inline(always)]
        pub fn lt(self, o: Self) -> Self { self.test(o, |a, b| a < b) }
        #[inline(always)]
        pub fn le(self, o: Self) -> Self { self.test(o, |a, b| a <= b) }
        #[inline(always)]
        pub fn and(self, o: Self) -> Self { self.each(o, |a, b| f32::from_bits(a.to_bits() & b.to_bits())) }
        #[inline(always)]
        pub fn bits(self) -> u32 { (0..4).fold(0, |bits, i| bits | (self.0[i].to_bits() >> 31) << i) }
    }
}
