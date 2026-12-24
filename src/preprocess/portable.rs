use core::simd::{
	Simd,
	cmp::SimdOrd,
	i16x8, i32x4,
	num::{SimdFloat, SimdInt, SimdUint},
	simd_swizzle
};

use super::{CommonState, LOG2_SUB2_OFFSET, simd128::process};
use crate::{FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, portable_simd::f32x4};

type Vector = Simd<f32, 4>;

impl f32x4 for Vector {
	#[inline(always)]
	unsafe fn zero() -> Self {
		Simd::splat(0.0)
	}

	#[inline(always)]
	unsafe fn splat(x: f32) -> Self {
		Simd::splat(x)
	}

	#[inline(always)]
	unsafe fn load(p: *const f32) -> Self {
		unsafe { p.cast::<Self>().read_unaligned() }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut f32) {
		unsafe { p.cast::<Self>().write_unaligned(self) }
	}

	#[inline(always)]
	unsafe fn add(self, rhs: Self) -> Self {
		self + rhs
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: Self) -> Self {
		self - rhs
	}

	#[inline(always)]
	unsafe fn mul(self, rhs: Self) -> Self {
		self * rhs
	}

	#[inline(always)]
	unsafe fn neg(self) -> Self {
		-self
	}

	#[inline(always)]
	unsafe fn mul_add(a: Self, b: Self, c: Self) -> Self {
		// `StdFloat::mul_add` requires std, and calls out to libm on targets without FMA for whatever reason
		a * b + c
	}

	#[inline(always)]
	unsafe fn neg_mul_add(a: Self, b: Self, c: Self) -> Self {
		c - a * b
	}

	#[inline(always)]
	unsafe fn reverse(self) -> Self {
		simd_swizzle!(self, [3, 2, 1, 0])
	}

	#[inline(always)]
	unsafe fn transpose(x: [Self; 4]) -> [Self; 4] {
		let (t0, t1) = x[0].interleave(x[2]); // [00, 20, 01, 21], [02, 22, 03, 23]
		let (t2, t3) = x[1].interleave(x[3]); // [10, 30, 11, 31], [12, 32, 13, 33]
		let (y0, y1) = t0.interleave(t2);
		let (y2, y3) = t1.interleave(t3);
		[y0, y1, y2, y3]
	}

	#[inline(always)]
	unsafe fn shift_in(prev: Self, x: Self) -> Self {
		simd_swizzle!(prev, x, [3, 4, 5, 6])
	}

	#[inline(always)]
	unsafe fn load_samples(p: *const i16) -> (Self, Self) {
		let x = unsafe { p.cast::<i16x8>().read_unaligned() };
		(simd_swizzle!(x, [0, 2, 4, 6]).cast::<i32>().cast(), simd_swizzle!(x, [1, 3, 5, 7]).cast::<i32>().cast())
	}

	#[inline(always)]
	unsafe fn log2_features(self, out: *mut i32) {
		let x: i32x4 = (self.to_bits().cast::<i32>() >> Simd::splat(7)) - Simd::splat(LOG2_SUB2_OFFSET);
		unsafe { out.cast::<i32x4>().write_unaligned(x.simd_max(Simd::splat(FEATURE_MIN_Q16))) }
	}
}

#[derive(Clone)]
pub struct PortableSIMDPreprocessor(CommonState);

impl Default for PortableSIMDPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl PortableSIMDPreprocessor {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}
}

impl super::Preprocessor for PortableSIMDPreprocessor {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		unsafe { process::<Vector>(&mut self.0, samples, features) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	fn test_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::PortableSIMDPreprocessor::new(), 0);
	}
}
