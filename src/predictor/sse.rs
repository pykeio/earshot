#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{simd128::predict, *};
use crate::portable_simd::v128;

impl v128 for __m128i {
	#[inline(always)]
	unsafe fn zero() -> Self {
		unsafe { _mm_setzero_si128() }
	}

	#[inline(always)]
	unsafe fn splat32(x: i32) -> Self {
		unsafe { _mm_set1_epi32(x) }
	}

	#[inline(always)]
	unsafe fn load(p: *const i16) -> Self {
		unsafe { _mm_loadu_si128(p.cast()) }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut i16) {
		unsafe { _mm_storeu_si128(p.cast(), self) }
	}

	#[inline(always)]
	unsafe fn load_i8(p: *const i8) -> Self {
		unsafe {
			let x = _mm_loadl_epi64(p.cast());
			if cfg!(target_feature = "sse4.1") {
				_mm_cvtepi8_epi16(x)
			} else {
				_mm_srai_epi16::<8>(_mm_unpacklo_epi8(x, x))
			}
		}
	}

	#[inline(always)]
	unsafe fn add32(self, rhs: Self) -> Self {
		unsafe { _mm_add_epi32(self, rhs) }
	}

	#[inline(always)]
	unsafe fn madd(self, rhs: Self) -> Self {
		unsafe { _mm_madd_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn srai32<const N: i32>(self) -> Self {
		unsafe { _mm_srai_epi32::<N>(self) }
	}

	#[inline(always)]
	unsafe fn clamp32_q15(self) -> Self {
		unsafe {
			if cfg!(target_feature = "sse4.1") {
				_mm_min_epi32(_mm_max_epi32(self, _mm_setzero_si128()), _mm_set1_epi32(32767))
			} else {
				let x = _mm_max_epi16(_mm_packs_epi32(self, self), _mm_setzero_si128());
				_mm_unpacklo_epi16(x, _mm_setzero_si128())
			}
		}
	}

	#[inline(always)]
	unsafe fn nonzero32(self) -> u32 {
		unsafe { !(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(self, _mm_setzero_si128()))) as u32) & 0xF }
	}

	#[inline(always)]
	unsafe fn hsum32(self) -> i32 {
		unsafe {
			let x = _mm_add_epi32(self, _mm_shuffle_epi32::<0b01_00_11_10>(self));
			let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0b10_11_00_01>(x));
			_mm_cvtsi128_si32(x)
		}
	}

	#[inline(always)]
	unsafe fn narrow(lo: Self, hi: Self) -> Self {
		unsafe { _mm_packs_epi32(lo, hi) }
	}

	#[inline(always)]
	unsafe fn max16(self, rhs: Self) -> Self {
		unsafe { _mm_max_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn min16(self, rhs: Self) -> Self {
		unsafe { _mm_min_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn adds16(self, rhs: Self) -> Self {
		unsafe { _mm_adds_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn unpacklo16(self, rhs: Self) -> Self {
		unsafe { _mm_unpacklo_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn unpackhi16(self, rhs: Self) -> Self {
		unsafe { _mm_unpackhi_epi16(self, rhs) }
	}

	#[inline(always)]
	unsafe fn shift1(self, next: Self) -> Self {
		unsafe {
			if cfg!(target_feature = "ssse3") {
				_mm_alignr_epi8::<2>(next, self)
			} else {
				_mm_or_si128(_mm_srli_si128::<2>(self), _mm_slli_si128::<14>(next))
			}
		}
	}

	#[inline(always)]
	unsafe fn shift2(self, next: Self) -> Self {
		unsafe {
			if cfg!(target_feature = "ssse3") {
				_mm_alignr_epi8::<4>(next, self)
			} else {
				_mm_or_si128(_mm_srli_si128::<4>(self), _mm_slli_si128::<12>(next))
			}
		}
	}

	#[inline(always)]
	unsafe fn broadcast32<const I: i32>(self) -> Self {
		unsafe {
			match I {
				0 => _mm_shuffle_epi32::<0x00>(self),
				1 => _mm_shuffle_epi32::<0x55>(self),
				2 => _mm_shuffle_epi32::<0xAA>(self),
				_ => _mm_shuffle_epi32::<0xFF>(self)
			}
		}
	}
}

pub struct SSEPredictor {
	state: CommonState
}

impl SSEPredictor {
	pub const fn new() -> Self {
		Self { state: CommonState::new() }
	}
}

impl Predictor for SSEPredictor {
	fn reset(&mut self) {
		self.state.reset();
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		#[target_feature(enable = "sse2")]
		fn predict_inner(state: &mut CommonState, features: [i32; N_MELS * CONTEXT_FRAMES]) -> Score {
			unsafe { predict::<__m128i>(state, &features) }
		}
		unsafe { predict_inner(&mut self.state, features.try_into().unwrap()) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "sse2")]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::SSEPredictor::new);
	}
}
