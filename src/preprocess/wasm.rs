use core::arch::wasm32::*;

use super::{CommonState, LOG2_SUB2_OFFSET, simd128::process};
use crate::{FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, portable_simd::f32x4};

impl f32x4 for v128 {
	#[inline(always)]
	unsafe fn zero() -> Self {
		f32x4_splat(0.0)
	}

	#[inline(always)]
	unsafe fn splat(x: f32) -> Self {
		f32x4_splat(x)
	}

	#[inline(always)]
	unsafe fn load(p: *const f32) -> Self {
		unsafe { v128_load(p.cast()) }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut f32) {
		unsafe { v128_store(p.cast(), self) }
	}

	#[inline(always)]
	unsafe fn add(self, rhs: Self) -> Self {
		f32x4_add(self, rhs)
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: Self) -> Self {
		f32x4_sub(self, rhs)
	}

	#[inline(always)]
	unsafe fn mul(self, rhs: Self) -> Self {
		f32x4_mul(self, rhs)
	}

	#[inline(always)]
	unsafe fn neg(self) -> Self {
		f32x4_neg(self)
	}

	#[inline(always)]
	unsafe fn mul_add(a: Self, b: Self, c: Self) -> Self {
		// f32x4_relaxed_madd would probably be fine
		f32x4_add(f32x4_mul(a, b), c)
	}

	#[inline(always)]
	unsafe fn neg_mul_add(a: Self, b: Self, c: Self) -> Self {
		f32x4_sub(c, f32x4_mul(a, b))
	}

	#[inline(always)]
	unsafe fn reverse(self) -> Self {
		i32x4_shuffle::<3, 2, 1, 0>(self, self)
	}

	#[inline(always)]
	unsafe fn transpose(x: [Self; 4]) -> [Self; 4] {
		let t0 = i32x4_shuffle::<0, 4, 1, 5>(x[0], x[1]); // [00, 10, 01, 11]
		let t1 = i32x4_shuffle::<0, 4, 1, 5>(x[2], x[3]); // [20, 30, 21, 31]
		let t2 = i32x4_shuffle::<2, 6, 3, 7>(x[0], x[1]); // [02, 12, 03, 13]
		let t3 = i32x4_shuffle::<2, 6, 3, 7>(x[2], x[3]); // [22, 32, 23, 33]
		[
			i64x2_shuffle::<0, 2>(t0, t1),
			i64x2_shuffle::<1, 3>(t0, t1),
			i64x2_shuffle::<0, 2>(t2, t3),
			i64x2_shuffle::<1, 3>(t2, t3)
		]
	}

	#[inline(always)]
	unsafe fn shift_in(prev: Self, x: Self) -> Self {
		i32x4_shuffle::<3, 4, 5, 6>(prev, x)
	}

	#[inline(always)]
	unsafe fn load_samples(p: *const i16) -> (Self, Self) {
		let x = unsafe { v128_load(p.cast()) };
		(f32x4_convert_i32x4(i32x4_shr(i32x4_shl(x, 16), 16)), f32x4_convert_i32x4(i32x4_shr(x, 16)))
	}

	#[inline(always)]
	unsafe fn log2_features(self, out: *mut i32) {
		let x = i32x4_sub(i32x4_shr(self, 7), i32x4_splat(LOG2_SUB2_OFFSET));
		unsafe { v128_store(out.cast(), i32x4_max(x, i32x4_splat(FEATURE_MIN_Q16))) }
	}
}

#[derive(Clone)]
pub struct WasmSIMDPreprocessor(CommonState);

impl Default for WasmSIMDPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl WasmSIMDPreprocessor {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}
}

impl super::Preprocessor for WasmSIMDPreprocessor {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		#[target_feature(enable = "simd128")]
		fn process_inner(state: &mut CommonState, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
			unsafe { process::<v128>(state, samples, features) }
		}
		process_inner(&mut self.0, samples, features)
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "simd128")]
	fn test_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::WasmSIMDPreprocessor::new(), 0);
	}
}
