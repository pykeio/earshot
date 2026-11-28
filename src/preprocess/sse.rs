#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{CommonState, LOG2_SUB2_OFFSET, simd128::process};
use crate::{FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, portable_simd::f32x4};

impl f32x4 for __m128 {
	#[inline(always)]
	unsafe fn zero() -> Self {
		unsafe { _mm_setzero_ps() }
	}

	#[inline(always)]
	unsafe fn splat(x: f32) -> Self {
		unsafe { _mm_set1_ps(x) }
	}

	#[inline(always)]
	unsafe fn load(p: *const f32) -> Self {
		unsafe { _mm_loadu_ps(p) }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut f32) {
		unsafe { _mm_storeu_ps(p, self) }
	}

	#[inline(always)]
	unsafe fn add(self, rhs: Self) -> Self {
		unsafe { _mm_add_ps(self, rhs) }
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: Self) -> Self {
		unsafe { _mm_sub_ps(self, rhs) }
	}

	#[inline(always)]
	unsafe fn mul(self, rhs: Self) -> Self {
		unsafe { _mm_mul_ps(self, rhs) }
	}

	#[inline(always)]
	unsafe fn neg(self) -> Self {
		unsafe { _mm_xor_ps(self, _mm_set1_ps(-0.0)) }
	}

	#[inline(always)]
	unsafe fn mul_add(a: Self, b: Self, c: Self) -> Self {
		unsafe { _mm_add_ps(_mm_mul_ps(a, b), c) }
	}

	#[inline(always)]
	unsafe fn neg_mul_add(a: Self, b: Self, c: Self) -> Self {
		unsafe { _mm_sub_ps(c, _mm_mul_ps(a, b)) }
	}

	#[inline(always)]
	unsafe fn reverse(self) -> Self {
		unsafe { _mm_shuffle_ps::<0b00_01_10_11>(self, self) }
	}

	#[inline(always)]
	unsafe fn transpose(x: [Self; 4]) -> [Self; 4] {
		unsafe {
			let t0 = _mm_unpacklo_ps(x[0], x[1]);
			let t1 = _mm_unpacklo_ps(x[2], x[3]);
			let t2 = _mm_unpackhi_ps(x[0], x[1]);
			let t3 = _mm_unpackhi_ps(x[2], x[3]);
			[_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)]
		}
	}

	#[inline(always)]
	unsafe fn shift_in(prev: Self, x: Self) -> Self {
		unsafe {
			let (prev, x) = (_mm_castps_si128(prev), _mm_castps_si128(x));
			_mm_castsi128_ps(if cfg!(target_feature = "ssse3") {
				_mm_alignr_epi8::<12>(x, prev)
			} else {
				_mm_or_si128(_mm_slli_si128::<4>(x), _mm_srli_si128::<12>(prev))
			})
		}
	}

	#[inline(always)]
	unsafe fn load_samples(p: *const i16) -> (Self, Self) {
		unsafe {
			let x = _mm_loadu_si128(p.cast());
			let e = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(_mm_slli_epi32::<16>(x)));
			let o = _mm_cvtepi32_ps(_mm_srai_epi32::<16>(x));
			(e, o)
		}
	}

	#[inline(always)]
	unsafe fn log2_features(self, out: *mut i32) {
		unsafe {
			let x = _mm_sub_epi32(_mm_srai_epi32::<7>(_mm_castps_si128(self)), _mm_set1_epi32(LOG2_SUB2_OFFSET));
			let min = _mm_set1_epi32(FEATURE_MIN_Q16);
			let x = if cfg!(target_feature = "sse4.1") {
				_mm_max_epi32(x, min)
			} else {
				let gt = _mm_cmpgt_epi32(x, min);
				_mm_or_si128(_mm_and_si128(gt, x), _mm_andnot_si128(gt, min))
			};
			_mm_storeu_si128(out.cast(), x);
		}
	}
}

#[derive(Clone)]
pub struct SSEPreprocessor(CommonState);

impl Default for SSEPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl SSEPreprocessor {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}
}

impl super::Preprocessor for SSEPreprocessor {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		#[target_feature(enable = "sse2")]
		fn process_inner(state: &mut CommonState, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
			unsafe { process::<__m128>(state, samples, features) }
		}
		unsafe { process_inner(&mut self.0, samples, features) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "sse2")]
	fn test_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::SSEPreprocessor::new(), 0);
	}
}
