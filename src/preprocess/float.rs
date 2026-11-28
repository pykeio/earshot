use core::mem::MaybeUninit;

use super::{
	LOG2_SUB2_OFFSET, N_BINS, N_PACKED,
	fft::{Complex, Real, power_spectrum},
	twiddles::{FftTwiddles, TWIDDLES_FLOAT}
};
use crate::{
	FEATURE_MIN, FFT_SIZE, FRAME_SIZE, N_MELS, PRE_EMPHASIS_COEFF,
	filters::{HANN_WINDOW_FLOAT, MEL_RISE_FLOAT, MEL_SEGMENTS}
};

impl Real for f32 {
	type Coeff = f32;
	type Power = f32;

	const FRAC_1_SQRT_2: f32 = core::f32::consts::FRAC_1_SQRT_2;
	const HALF_SQRT_3: f32 = 0.866_025_4;

	#[inline(always)]
	fn twiddles() -> &'static FftTwiddles<f32> {
		&TWIDDLES_FLOAT
	}

	#[inline(always)]
	fn dot2(a: f32, ca: f32, b: f32, cb: f32) -> f32 {
		a * ca + b * cb
	}

	#[inline(always)]
	fn scale(self, c: f32) -> f32 {
		self * c
	}

	#[inline(always)]
	fn half(self) -> f32 {
		self * 0.5
	}

	#[inline(always)]
	fn norm_sqr(re: f32, im: f32) -> f32 {
		re * re + im * im
	}
}

#[derive(Clone)]
pub struct FloatPreprocessor {
	prev_sample: f32,
	window: [f32; FFT_SIZE] // planar even/odd
}

impl Default for FloatPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl FloatPreprocessor {
	pub const fn new() -> Self {
		Self {
			prev_sample: 0.0,
			window: [0.0; FFT_SIZE]
		}
	}
}

impl super::Preprocessor for FloatPreprocessor {
	fn reset(&mut self) {
		self.prev_sample = 0.0;
		self.window.fill(0.0);
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		const NEW: usize = N_PACKED - FRAME_SIZE / 2;

		let samples = samples.map(|s| s as f32 * const { 1.0 / 32768.0 });

		let (even, odd) = self.window.split_at_mut(N_PACKED);
		even.copy_within(FRAME_SIZE / 2.., 0);
		odd.copy_within(FRAME_SIZE / 2.., 0);

		let (even, odd) = (&mut even[NEW..], &mut odd[NEW..]);
		even[0] = samples[0] - PRE_EMPHASIS_COEFF * self.prev_sample;
		for i in 1..FRAME_SIZE / 2 {
			even[i] = samples[2 * i] - PRE_EMPHASIS_COEFF * samples[2 * i - 1];
		}
		for i in 0..FRAME_SIZE / 2 {
			odd[i] = samples[2 * i + 1] - PRE_EMPHASIS_COEFF * samples[2 * i];
		}
		self.prev_sample = samples[FRAME_SIZE - 1];

		let (re, im) = self.window.split_at(N_PACKED);
		let (window_re, window_im) = HANN_WINDOW_FLOAT.split_at(N_PACKED);
		let input = |i: usize| Complex::new(re[i] * window_re[i], im[i] * window_im[i]);

		let mut power = [const { MaybeUninit::uninit() }; N_BINS];
		power_spectrum(input, |k, p| power[k] = MaybeUninit::new(p));
		let power = unsafe { &*(&raw const power).cast::<[f32; N_BINS]>() };

		let mut segment_sums = [(0.0, 0.0); N_MELS + 1];
		for (i, sums) in segment_sums.iter_mut().enumerate() {
			let range = MEL_SEGMENTS[i] as usize..MEL_SEGMENTS[i + 1] as usize;
			let (power, rise) = (power[range.clone()].chunks_exact(4), MEL_RISE_FLOAT[range].chunks_exact(4));
			let (power_rem, rise_rem) = (power.remainder(), rise.remainder());
			let (mut all, mut rising) = ([0.0f32; 4], [0.0f32; 4]); // try to encourage better codegen...
			for (p, r) in power.zip(rise) {
				for l in 0..4 {
					all[l] += p[l];
					rising[l] += p[l] * r[l];
				}
			}
			for (l, (p, r)) in power_rem.iter().zip(rise_rem).enumerate() {
				all[l] += *p;
				rising[l] += *p * *r;
			}
			*sums = ((all[0] + all[1]) + (all[2] + all[3]), (rising[0] + rising[1]) + (rising[2] + rising[3]));
		}

		for (i, feature) in features.iter_mut().enumerate() {
			let energy = segment_sums[i].1 + (segment_sums[i + 1].0 - segment_sums[i + 1].1);
			*feature = log2_sub2(energy).max(FEATURE_MIN as i32 * 65536);
		}
	}
}

#[inline(always)]
fn log2_sub2(x: f32) -> i32 {
	(x.to_bits() as i32 >> 7) - LOG2_SUB2_OFFSET
}
