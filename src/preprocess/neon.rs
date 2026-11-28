use core::arch::aarch64::*;

use super::{CommonState, LOG2_SUB2_OFFSET, simd128::process};
use crate::{FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, portable_simd::f32x4};

impl f32x4 for float32x4_t {
	#[inline(always)]
	unsafe fn zero() -> Self {
		unsafe { vdupq_n_f32(0.0) }
	}

	#[inline(always)]
	unsafe fn splat(x: f32) -> Self {
		unsafe { vdupq_n_f32(x) }
	}

	#[inline(always)]
	unsafe fn load(p: *const f32) -> Self {
		unsafe { vld1q_f32(p) }
	}

	#[inline(always)]
	unsafe fn store(self, p: *mut f32) {
		unsafe { vst1q_f32(p, self) }
	}

	#[inline(always)]
	unsafe fn add(self, rhs: Self) -> Self {
		unsafe { vaddq_f32(self, rhs) }
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: Self) -> Self {
		unsafe { vsubq_f32(self, rhs) }
	}

	#[inline(always)]
	unsafe fn mul(self, rhs: Self) -> Self {
		unsafe { vmulq_f32(self, rhs) }
	}

	#[inline(always)]
	unsafe fn neg(self) -> Self {
		unsafe { vnegq_f32(self) }
	}

	#[inline(always)]
	unsafe fn mul_add(a: Self, b: Self, c: Self) -> Self {
		unsafe { vfmaq_f32(c, a, b) }
	}

	#[inline(always)]
	unsafe fn neg_mul_add(a: Self, b: Self, c: Self) -> Self {
		unsafe { vfmsq_f32(c, a, b) }
	}

	#[inline(always)]
	unsafe fn reverse(self) -> Self {
		unsafe {
			let x = vrev64q_f32(self); // [1, 0, 3, 2]
			vextq_f32::<2>(x, x)
		}
	}

	#[inline(always)]
	unsafe fn transpose(x: [Self; 4]) -> [Self; 4] {
		unsafe {
			let t0 = vreinterpretq_f64_f32(vtrn1q_f32(x[0], x[1])); // [00, 10, 02, 12]
			let t1 = vreinterpretq_f64_f32(vtrn2q_f32(x[0], x[1])); // [01, 11, 03, 13]
			let t2 = vreinterpretq_f64_f32(vtrn1q_f32(x[2], x[3])); // [20, 30, 22, 32]
			let t3 = vreinterpretq_f64_f32(vtrn2q_f32(x[2], x[3])); // [21, 31, 23, 33]
			[
				vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)),
				vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)),
				vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)),
				vreinterpretq_f32_f64(vtrn2q_f64(t1, t3))
			]
		}
	}

	#[inline(always)]
	unsafe fn shift_in(prev: Self, x: Self) -> Self {
		unsafe { vextq_f32::<3>(prev, x) }
	}

	#[inline(always)]
	unsafe fn load_samples(p: *const i16) -> (Self, Self) {
		unsafe {
			let x = vld2_s16(p);
			(vcvtq_f32_s32(vmovl_s16(x.0)), vcvtq_f32_s32(vmovl_s16(x.1)))
		}
	}

	#[inline(always)]
	unsafe fn log2_features(self, out: *mut i32) {
		unsafe {
			let x = vsubq_s32(vshrq_n_s32::<7>(vreinterpretq_s32_f32(self)), vdupq_n_s32(LOG2_SUB2_OFFSET));
			vst1q_s32(out, vmaxq_s32(x, vdupq_n_s32(FEATURE_MIN_Q16)));
		}
	}
}

#[derive(Clone)]
pub struct NEONPreprocessor(CommonState);

impl Default for NEONPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl NEONPreprocessor {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}
}

impl super::Preprocessor for NEONPreprocessor {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		#[target_feature(enable = "neon")]
		fn process_inner(state: &mut CommonState, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
			unsafe { process::<float32x4_t>(state, samples, features) }
		}
		unsafe { process_inner(&mut self.0, samples, features) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "neon")]
	fn test_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::NEONPreprocessor::new(), crate::test_util::FMA_TOLERANCE);
	}
}
