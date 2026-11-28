use core::arch::wasm32::*;

use super::{simd128::predict, *};

impl crate::portable_simd::v128 for v128 {
	#[inline(always)]
	unsafe fn zero() -> Self {
		i32x4_splat(0)
	}

	#[inline(always)]
	unsafe fn splat32(x: i32) -> Self {
		i32x4_splat(x)
	}

	#[inline(always)]
	unsafe fn load(p: *const i16) -> Self {
		unsafe { v128_load(p.cast()) }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut i16) {
		unsafe { v128_store(p.cast(), self) }
	}

	#[inline(always)]
	unsafe fn load_i8(p: *const i8) -> Self {
		unsafe { i16x8_load_extend_i8x8(p) }
	}

	#[inline(always)]
	unsafe fn add32(self, rhs: Self) -> Self {
		i32x4_add(self, rhs)
	}

	#[inline(always)]
	unsafe fn madd(self, rhs: Self) -> Self {
		i32x4_dot_i16x8(self, rhs)
	}

	#[inline(always)]
	unsafe fn srai32<const N: i32>(self) -> Self {
		i32x4_shr(self, N as u32)
	}

	#[inline(always)]
	unsafe fn clamp32_q15(self) -> Self {
		i32x4_min(i32x4_max(self, i32x4_splat(0)), i32x4_splat(32767))
	}

	#[inline(always)]
	unsafe fn nonzero32(self) -> u32 {
		i32x4_bitmask(i32x4_ne(self, i32x4_splat(0))) as u32
	}

	#[inline(always)]
	unsafe fn hsum32(self) -> i32 {
		let x = i32x4_add(self, i32x4_shuffle::<2, 3, 0, 1>(self, self));
		let x = i32x4_add(x, i32x4_shuffle::<1, 0, 3, 2>(x, x));
		i32x4_extract_lane::<0>(x)
	}

	#[inline(always)]
	unsafe fn narrow(lo: Self, hi: Self) -> Self {
		i16x8_narrow_i32x4(lo, hi)
	}

	#[inline(always)]
	unsafe fn max16(self, rhs: Self) -> Self {
		i16x8_max(self, rhs)
	}

	#[inline(always)]
	unsafe fn min16(self, rhs: Self) -> Self {
		i16x8_min(self, rhs)
	}

	#[inline(always)]
	unsafe fn adds16(self, rhs: Self) -> Self {
		i16x8_add_sat(self, rhs)
	}

	#[inline(always)]
	unsafe fn unpacklo16(self, rhs: Self) -> Self {
		i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(self, rhs)
	}

	#[inline(always)]
	unsafe fn unpackhi16(self, rhs: Self) -> Self {
		i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(self, rhs)
	}

	#[inline(always)]
	unsafe fn shift1(self, next: Self) -> Self {
		i16x8_shuffle::<1, 2, 3, 4, 5, 6, 7, 8>(self, next)
	}

	#[inline(always)]
	unsafe fn shift2(self, next: Self) -> Self {
		i16x8_shuffle::<2, 3, 4, 5, 6, 7, 8, 9>(self, next)
	}

	#[inline(always)]
	unsafe fn broadcast32<const I: i32>(self) -> Self {
		match I {
			0 => i32x4_shuffle::<0, 0, 0, 0>(self, self),
			1 => i32x4_shuffle::<1, 1, 1, 1>(self, self),
			2 => i32x4_shuffle::<2, 2, 2, 2>(self, self),
			_ => i32x4_shuffle::<3, 3, 3, 3>(self, self)
		}
	}
}

pub struct WasmSIMDPredictor {
	state: CommonState
}

impl WasmSIMDPredictor {
	pub const fn new() -> Self {
		Self { state: CommonState::new() }
	}
}

impl Predictor for WasmSIMDPredictor {
	fn reset(&mut self) {
		self.state.reset();
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		#[target_feature(enable = "simd128")]
		fn predict_inner(state: &mut CommonState, features: [i32; N_MELS * CONTEXT_FRAMES]) -> Score {
			unsafe { predict::<v128>(state, &features) }
		}
		predict_inner(&mut self.state, features.try_into().unwrap())
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "simd128")]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::WasmSIMDPredictor::new);
	}
}
