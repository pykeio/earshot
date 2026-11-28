use super::{
	N_PACKED,
	fft::{Complex, Real, power_spectrum},
	twiddles::{FftTwiddles, TWIDDLES_FIXED}
};
use crate::{
	CONTEXT_FRAMES, FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, PRE_EMPHASIS_COEFF_Q15,
	filters::{BIN_TO_MEL, HANN_WINDOW_FIXED, MEL_RISE_FIXED},
	util::{HAS_64BIT_MUL, round_to_i64}
};

#[inline(always)]
pub(crate) fn mul_q15(a: i32, b: i32) -> i32 {
	// safe if a/b fit in 30/15 bits
	if HAS_64BIT_MUL {
		((a as i64 * b as i64 + (1 << 14)) >> 15) as i32
	} else {
		let (hi, lo) = (a >> 16, a & 0xFFFF);
		((hi * b) << 1) + ((lo * b + (1 << 14)) >> 15)
	}
}

#[inline(always)]
pub(crate) fn mul_q30(a: i32, b: i32) -> i32 {
	// safe if a/b fit in 30 bits
	if HAS_64BIT_MUL {
		((a as i64 * b as i64 + (1 << 29)) >> 30) as i32
	} else {
		let b_hi = (b + (1 << 14)) >> 15;
		let b_lo = b - (b_hi << 15);
		let (a_hi, a_lo) = (a >> 16, a & 0xFFFF);
		let p = a_lo * b_hi;
		let (q, r) = (((a_hi * b_hi) << 1) + (p >> 15), p & 0x7FFF);
		let s = (a & 0x7FFF) * b_lo;
		let m = r + (a >> 15) * b_lo + (s >> 15);
		q + ((m + (1 << 14)) >> 15)
	}
}

#[inline]
pub(crate) fn square(x: i32) -> u64 {
	if HAS_64BIT_MUL {
		(x as i64 * x as i64) as u64
	} else {
		let x = x.unsigned_abs();
		let (hi, lo) = (x >> 16, x & 0xFFFF);
		(((hi * hi) as u64) << 32) + (((hi * lo) as u64) << 17) + (lo * lo) as u64
	}
}

#[inline(always)]
fn pre_emphasis(x: i16, x_prev: i16) -> i32 {
	((x as i32) << 15) - PRE_EMPHASIS_COEFF_Q15 * x_prev as i32
}

#[inline(always)]
fn mul_q15_u64(p: u64, r: u32) -> u64 {
	// safe if p/r fit in 62/15 bits
	if HAS_64BIT_MUL {
		let r = r as u64;
		r * (p >> 15) + ((r * (p & 0x7FFF)) >> 15)
	} else {
		let l = |i: u32| (p >> (16 * i)) as u32 & 0xFFFF;
		((r * l(0)) >> 15) as u64 + (((r * l(1)) as u64) << 1) + (((r * l(2)) as u64) << 17) + (((r * l(3)) as u64) << 33)
	}
}

#[inline(always)]
fn log2(x: u64) -> i32 {
	// Q16
	let exponent = 63 - x.leading_zeros();
	let fraction = ((x << (63 - exponent)) >> (63 - 16)) as u32 & 0xFFFF;
	((exponent as i32) << 16) | fraction as i32
}

pub(crate) const fn q30(x: f64) -> i32 {
	round_to_i64(x * (1 << 30) as f64) as i32
}

impl Real for i32 {
	type Coeff = i32;
	type Power = u64;

	const FRAC_1_SQRT_2: i32 = q30(core::f64::consts::FRAC_1_SQRT_2);
	const HALF_SQRT_3: i32 = q30(0.866_025_403_784_438_6);

	#[inline(always)]
	fn twiddles() -> &'static FftTwiddles<i32> {
		&TWIDDLES_FIXED
	}

	#[inline(always)]
	fn dot2(a: i32, x: i32, b: i32, y: i32) -> i32 {
		mul_q30(a, x) + mul_q30(b, y)
	}

	#[inline(always)]
	fn scale(self, y: i32) -> i32 {
		mul_q30(self, y)
	}

	#[inline(always)]
	fn half(self) -> i32 {
		(self + 1) >> 1
	}

	#[inline(always)]
	fn norm_sqr(re: i32, im: i32) -> u64 {
		square(re) + square(im)
	}
}

#[derive(Clone)]
pub struct FixedPreprocessor {
	even: [i16; N_PACKED],
	odd: [i16; N_PACKED + 1],
	frame_peaks: [u32; CONTEXT_FRAMES] // Q30 peaks after preemphasis
}

impl Default for FixedPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl FixedPreprocessor {
	pub const fn new() -> Self {
		Self {
			even: [0; N_PACKED],
			odd: [0; N_PACKED + 1],
			frame_peaks: [0; CONTEXT_FRAMES]
		}
	}
}

impl super::Preprocessor for FixedPreprocessor {
	fn reset(&mut self) {
		self.even.fill(0);
		self.odd.fill(0);
		self.frame_peaks.fill(0);
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		const NEW: usize = N_PACKED - FRAME_SIZE / 2;

		self.even.copy_within(FRAME_SIZE / 2.., 0);
		self.odd.copy_within(FRAME_SIZE / 2.., 0);
		for i in 0..FRAME_SIZE / 2 {
			self.even[NEW + i] = samples[2 * i];
			self.odd[NEW + 1 + i] = samples[2 * i + 1];
		}

		let mut peak = 0;
		for i in 0..FRAME_SIZE / 2 {
			peak = peak.max(pre_emphasis(self.even[NEW + i], self.odd[NEW + i]).unsigned_abs());
			peak = peak.max(pre_emphasis(self.odd[NEW + 1 + i], self.even[NEW + i]).unsigned_abs());
		}
		self.frame_peaks.copy_within(1.., 0);
		self.frame_peaks[CONTEXT_FRAMES - 1] = peak;

		// shift signal to fit in Q30 for mul_q15
		let peak = self.frame_peaks.iter().copied().max().unwrap_or_default();
		let norm = (u32::BITS - peak.leading_zeros()) as i32 - 30;
		let (norm_left, norm_right) = ((-norm).max(0), norm.max(0));
		let shift = norm + 26;

		let (window_re, window_im) = HANN_WINDOW_FIXED.split_at(N_PACKED);
		let windowed = |y: i32, w: i32| (mul_q15((y << norm_left) >> norm_right, w) + (1 << 10)) >> 11; // shift to <Q19 for fft
		let input = |i: usize| {
			let (y_even, y_odd) = (pre_emphasis(self.even[i], self.odd[i]), pre_emphasis(self.odd[i + 1], self.even[i]));
			Complex::new(windowed(y_even, window_re[i] as i32), windowed(y_odd, window_im[i] as i32))
		};

		// Q(45 - shift)
		let (mut all, mut rising) = ([0u64; N_MELS + 2], [0u64; N_MELS + 2]);
		power_spectrum(input, |k, p| {
			let (segment, r) = (BIN_TO_MEL[k] as usize, MEL_RISE_FIXED[k] as u32);
			all[segment] += p;
			rising[segment] += mul_q15_u64(p, r);
		});

		let exponent = (2 * shift - 92) << 16; // - 2 for power spectrum
		for (i, feature) in features.iter_mut().enumerate() {
			let energy = rising[i] + (all[i + 1] - rising[i + 1]);
			*feature = if energy == 0 { FEATURE_MIN_Q16 } else { (log2(energy) + exponent).max(FEATURE_MIN_Q16) };
		}
	}
}
