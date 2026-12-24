use core::{
	mem::transmute,
	simd::{
		Simd,
		cmp::{SimdOrd, SimdPartialEq},
		i16x8, i32x4, i32x8,
		num::SimdInt,
		simd_swizzle
	}
};

use super::{simd128::predict, *};
use crate::portable_simd::v128;

#[inline(always)]
fn i32s(x: i16x8) -> i32x4 {
	unsafe { transmute(x) }
}
#[inline(always)]
fn i16s(x: i32x4) -> i16x8 {
	unsafe { transmute(x) }
}

impl v128 for i16x8 {
	#[inline(always)]
	unsafe fn zero() -> Self {
		Simd::splat(0)
	}

	#[inline(always)]
	unsafe fn splat32(x: i32) -> Self {
		i16s(Simd::splat(x))
	}

	#[inline(always)]
	unsafe fn load(p: *const i16) -> Self {
		unsafe { p.cast::<Self>().read_unaligned() }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut i16) {
		unsafe { p.cast::<Self>().write_unaligned(self) }
	}

	#[inline(always)]
	unsafe fn load_i8(p: *const i8) -> Self {
		unsafe { p.cast::<Simd<i8, 8>>().read_unaligned() }.cast()
	}

	#[inline(always)]
	unsafe fn add32(self, rhs: Self) -> Self {
		i16s(i32s(self) + i32s(rhs))
	}

	#[inline(always)]
	unsafe fn madd(self, rhs: Self) -> Self {
		// llvm can opt this to pmaddwd or equivalent
		let x: i32x8 = self.cast::<i32>() * rhs.cast::<i32>();
		i16s(simd_swizzle!(x, [0, 2, 4, 6]) + simd_swizzle!(x, [1, 3, 5, 7]))
	}

	#[inline(always)]
	unsafe fn srai32<const N: i32>(self) -> Self {
		i16s(i32s(self) >> Simd::splat(N))
	}

	#[inline(always)]
	unsafe fn clamp32_q15(self) -> Self {
		i16s(i32s(self).simd_clamp(Simd::splat(0), Simd::splat(32767)))
	}

	#[inline(always)]
	unsafe fn nonzero32(self) -> u32 {
		i32s(self).simd_ne(Simd::splat(0)).to_bitmask() as u32
	}

	#[inline(always)]
	unsafe fn hsum32(self) -> i32 {
		i32s(self).reduce_sum()
	}

	#[inline(always)]
	unsafe fn narrow(lo: Self, hi: Self) -> Self {
		let x: i32x8 = simd_swizzle!(i32s(lo), i32s(hi), [0, 1, 2, 3, 4, 5, 6, 7]);
		x.simd_clamp(Simd::splat(-32768), Simd::splat(32767)).cast()
	}

	#[inline(always)]
	unsafe fn max16(self, rhs: Self) -> Self {
		self.simd_max(rhs)
	}

	#[inline(always)]
	unsafe fn min16(self, rhs: Self) -> Self {
		self.simd_min(rhs)
	}

	#[inline(always)]
	unsafe fn adds16(self, rhs: Self) -> Self {
		self.saturating_add(rhs)
	}

	#[inline(always)]
	unsafe fn unpacklo16(self, rhs: Self) -> Self {
		simd_swizzle!(self, rhs, [0, 8, 1, 9, 2, 10, 3, 11])
	}

	#[inline(always)]
	unsafe fn unpackhi16(self, rhs: Self) -> Self {
		simd_swizzle!(self, rhs, [4, 12, 5, 13, 6, 14, 7, 15])
	}

	#[inline(always)]
	unsafe fn shift1(self, next: Self) -> Self {
		simd_swizzle!(self, next, [1, 2, 3, 4, 5, 6, 7, 8])
	}

	#[inline(always)]
	unsafe fn shift2(self, next: Self) -> Self {
		simd_swizzle!(self, next, [2, 3, 4, 5, 6, 7, 8, 9])
	}

	#[inline(always)]
	unsafe fn broadcast32<const I: i32>(self) -> Self {
		let x = i32s(self);
		i16s(match I {
			0 => simd_swizzle!(x, [0; 4]),
			1 => simd_swizzle!(x, [1; 4]),
			2 => simd_swizzle!(x, [2; 4]),
			_ => simd_swizzle!(x, [3; 4])
		})
	}
}

pub struct PortableSIMDPredictor {
	state: CommonState
}

impl PortableSIMDPredictor {
	pub const fn new() -> Self {
		Self { state: CommonState::new() }
	}
}

impl Predictor for PortableSIMDPredictor {
	fn reset(&mut self) {
		self.state.reset();
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		unsafe { predict::<i16x8>(&mut self.state, features.try_into().unwrap()) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::PortableSIMDPredictor::new);
	}
}
