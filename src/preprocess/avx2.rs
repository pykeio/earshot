#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{
	CommonState, EIGHTH, LOG2_SUB2_OFFSET, N_BINS, N_PACKED, QUARTER, THIRD,
	fft::{Complex, Real, dft3, unpack_power},
	ring_offs,
	twiddles::TWIDDLES_FLOAT
};
use crate::{
	CONTEXT_FRAMES, FEATURE_MIN_Q16, FRAME_SIZE, N_MELS, PRE_EMPHASIS_COEFF,
	filters::{HANN_WINDOW_FLOAT, MEL_RISE_FLOAT, MEL_SEGMENTS},
	util::array_from_fn
};

pub(super) const STRIDE: usize = N_PACKED + 8;

#[repr(C, align(32))]
struct Aligned<T>(T);

#[derive(Clone, Copy)]
struct C8 {
	re: __m256,
	im: __m256
}

impl C8 {
	#[inline(always)]
	unsafe fn load(buf: *const f32, i: usize) -> Self {
		unsafe {
			C8 {
				re: _mm256_loadu_ps(buf.add(i)),
				im: _mm256_loadu_ps(buf.add(STRIDE + i))
			}
		}
	}

	#[inline(always)]
	unsafe fn store(self, buf: *mut f32, i: usize) {
		unsafe {
			_mm256_storeu_ps(buf.add(i), self.re);
			_mm256_storeu_ps(buf.add(STRIDE + i), self.im);
		}
	}

	#[inline(always)]
	unsafe fn add(self, rhs: C8) -> C8 {
		unsafe {
			C8 {
				re: _mm256_add_ps(self.re, rhs.re),
				im: _mm256_add_ps(self.im, rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: C8) -> C8 {
		unsafe {
			C8 {
				re: _mm256_sub_ps(self.re, rhs.re),
				im: _mm256_sub_ps(self.im, rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul_neg_i(self) -> C8 {
		unsafe { C8 { re: self.im, im: neg(self.re) } }
	}

	#[inline(always)]
	unsafe fn scale(self, c: __m256) -> C8 {
		unsafe {
			C8 {
				re: _mm256_mul_ps(self.re, c),
				im: _mm256_mul_ps(self.im, c)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul<const FMA: bool>(self, re: __m256, im: __m256) -> C8 {
		unsafe {
			if FMA {
				C8 {
					re: _mm256_fmsub_ps(self.re, re, _mm256_mul_ps(self.im, im)),
					im: _mm256_fmadd_ps(self.re, im, _mm256_mul_ps(self.im, re))
				}
			} else {
				C8 {
					re: _mm256_sub_ps(_mm256_mul_ps(self.re, re), _mm256_mul_ps(self.im, im)),
					im: _mm256_add_ps(_mm256_mul_ps(self.re, im), _mm256_mul_ps(self.im, re))
				}
			}
		}
	}

	#[inline(always)]
	unsafe fn norm_sqr<const FMA: bool>(self) -> __m256 {
		if FMA {
			unsafe { _mm256_fmadd_ps(self.re, self.re, _mm256_mul_ps(self.im, self.im)) }
		} else {
			unsafe { _mm256_add_ps(_mm256_mul_ps(self.re, self.re), _mm256_mul_ps(self.im, self.im)) }
		}
	}

	#[inline(always)]
	unsafe fn reverse(self) -> C8 {
		unsafe {
			C8 {
				re: reverse(self.re),
				im: reverse(self.im)
			}
		}
	}
}

#[inline(always)]
unsafe fn reverse(x: __m256) -> __m256 {
	unsafe { _mm256_permutevar8x32_ps(x, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)) }
}

#[inline(always)]
unsafe fn neg(x: __m256) -> __m256 {
	unsafe { _mm256_xor_ps(x, _mm256_set1_ps(-0.0)) }
}

#[inline(always)]
unsafe fn dft4(a: C8, b: C8, c: C8, d: C8) -> [C8; 4] {
	unsafe {
		let (apc, amc) = (a.add(c), a.sub(c));
		let (bpd, mjbmd) = (b.add(d), b.sub(d).mul_neg_i());
		[apc.add(bpd), amc.add(mjbmd), apc.sub(bpd), amc.sub(mjbmd)]
	}
}

#[inline(always)]
unsafe fn dft3_8(a: C8, b: C8, c: C8) -> [C8; 3] {
	unsafe {
		let bpc = b.add(c);
		let t = a.sub(bpc.scale(_mm256_set1_ps(0.5)));
		let u = b.sub(c).mul_neg_i().scale(_mm256_set1_ps(<f32 as Real>::HALF_SQRT_3));
		[a.add(bpc), t.add(u), t.sub(u)]
	}
}

#[inline(always)]
pub(super) unsafe fn transpose8(r: [__m256; 8]) -> [__m256; 8] {
	unsafe {
		let t0 = _mm256_unpacklo_ps(r[0], r[1]);
		let t1 = _mm256_unpackhi_ps(r[0], r[1]);
		let t2 = _mm256_unpacklo_ps(r[2], r[3]);
		let t3 = _mm256_unpackhi_ps(r[2], r[3]);
		let t4 = _mm256_unpacklo_ps(r[4], r[5]);
		let t5 = _mm256_unpackhi_ps(r[4], r[5]);
		let t6 = _mm256_unpacklo_ps(r[6], r[7]);
		let t7 = _mm256_unpackhi_ps(r[6], r[7]);
		let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
		let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
		let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
		let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
		let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
		let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
		let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
		let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
		[
			_mm256_permute2f128_ps::<0x20>(u0, u4),
			_mm256_permute2f128_ps::<0x20>(u1, u5),
			_mm256_permute2f128_ps::<0x20>(u2, u6),
			_mm256_permute2f128_ps::<0x20>(u3, u7),
			_mm256_permute2f128_ps::<0x31>(u0, u4),
			_mm256_permute2f128_ps::<0x31>(u1, u5),
			_mm256_permute2f128_ps::<0x31>(u2, u6),
			_mm256_permute2f128_ps::<0x31>(u3, u7)
		]
	}
}

#[inline(always)]
unsafe fn radix8_input<const FMA: bool>(window: &[f32; 2 * N_PACKED], head: usize, y: *mut f32) {
	let (re, im) = window.split_at(N_PACKED);
	let (window_re, window_im) = HANN_WINDOW_FLOAT.split_at(N_PACKED);
	let tw = &TWIDDLES_FLOAT.radix8_384;
	unsafe {
		let h = _mm256_set1_ps(<f32 as Real>::FRAC_1_SQRT_2);
		for p in (0..EIGHTH).step_by(8) {
			let a: [C8; 8] = array_from_fn!(8, |k| {
				let i = p + k * EIGHTH;
				let j = ring_offs(head, i / (FRAME_SIZE / 2)) + i % (FRAME_SIZE / 2);
				C8 {
					re: _mm256_mul_ps(_mm256_loadu_ps(re.as_ptr().add(j)), _mm256_loadu_ps(window_re.as_ptr().add(i))),
					im: _mm256_mul_ps(_mm256_loadu_ps(im.as_ptr().add(j)), _mm256_loadu_ps(window_im.as_ptr().add(i)))
				}
			});

			let b = [a[0].add(a[4]), a[1].add(a[5]), a[2].add(a[6]), a[3].add(a[7])];
			let (c1, c3) = (a[1].sub(a[5]), a[3].sub(a[7]));
			let c = [
				a[0].sub(a[4]),
				C8 {
					re: _mm256_add_ps(c1.re, c1.im),
					im: _mm256_sub_ps(c1.im, c1.re)
				}
				.scale(h),
				a[2].sub(a[6]).mul_neg_i(),
				C8 {
					re: _mm256_sub_ps(c3.im, c3.re),
					im: neg(_mm256_add_ps(c3.re, c3.im))
				}
				.scale(h)
			];
			let even = dft4(b[0], b[1], b[2], b[3]);
			let odd = dft4(c[0], c[1], c[2], c[3]);

			let v: [C8; 8] = array_from_fn!(8, |r| {
				let v = if r % 2 == 0 { even[r / 2] } else { odd[r / 2] };
				if r == 0 {
					v
				} else {
					v.mul::<FMA>(_mm256_loadu_ps(tw.re[r - 1].as_ptr().add(p)), _mm256_loadu_ps(tw.im[r - 1].as_ptr().add(p)))
				}
			});

			// lanes are p, but outputs are stored at 8 * p + r
			let (out_re, out_im) = (transpose8(array_from_fn!(8, |r| v[r].re)), transpose8(array_from_fn!(8, |r| v[r].im)));
			for l in 0..8 {
				C8 { re: out_re[l], im: out_im[l] }.store(y, 8 * (p + l));
			}
		}
	}
}

#[inline(always)]
pub(super) unsafe fn radix4<const FMA: bool, const S: usize, const M: usize>(x: *const f32, y: *mut f32, tw_re: &[[f32; M]; 3], tw_im: &[[f32; M]; 3]) {
	unsafe {
		for p in 0..M {
			let tw: [(__m256, __m256); 3] = array_from_fn!(3, |r| (_mm256_set1_ps(tw_re[r][p]), _mm256_set1_ps(tw_im[r][p])));
			for q in (0..S).step_by(8) {
				let i = q + S * p;
				let out = dft4(C8::load(x, i), C8::load(x, i + QUARTER), C8::load(x, i + 2 * QUARTER), C8::load(x, i + 3 * QUARTER));

				let o = q + S * 4 * p;
				out[0].store(y, o);
				for r in 1..4 {
					out[r].mul::<FMA>(tw[r - 1].0, tw[r - 1].1).store(y, o + r * S);
				}
			}
		}
	}
}

#[inline(always)]
unsafe fn radix3_power<const FMA: bool>(x: *mut f32, power: *mut f32) {
	let tw = &TWIDDLES_FLOAT.unpack;
	unsafe {
		// mirrored loads for q = 0 read the first element of padding
		_mm256_storeu_ps(x.add(N_PACKED), _mm256_setzero_ps());
		_mm256_storeu_ps(x.add(STRIDE + N_PACKED), _mm256_setzero_ps());

		#[inline(always)]
		unsafe fn butterfly8(x: *mut f32, q: usize) -> [C8; 3] {
			unsafe { dft3_8(C8::load(x, q), C8::load(x, q + THIRD), C8::load(x, q + 2 * THIRD)) }
		}

		// this also computes junk for q = 0, which is fixed later
		for q in (0..THIRD / 2).step_by(8) {
			let z = butterfly8(x, q);
			let z_mirror = butterfly8(x, THIRD - q - 7);
			let z_mirror = array_from_fn!(3, |r| z_mirror[r].reverse());
			for r in 0..3 {
				let k = q + THIRD * r;
				let (a, b) = (z[r], z_mirror[2 - r]);
				let b = C8 { re: b.re, im: neg(b.im) }; // conj
				let s = a.add(b);
				let t = a
					.sub(b)
					.mul_neg_i()
					.mul::<FMA>(_mm256_loadu_ps(tw.re[0].as_ptr().add(k)), _mm256_loadu_ps(tw.im[0].as_ptr().add(k)));
				_mm256_storeu_ps(power.add(k), s.add(t).norm_sqr::<FMA>());
				_mm256_storeu_ps(power.add(N_PACKED - k - 7), reverse(s.sub(t).norm_sqr::<FMA>()));
			}
		}

		let load = |i: usize| Complex::<f32>::new(*x.add(i), *x.add(STRIDE + i));
		let butterfly = |q: usize| dft3(load(q), load(q + THIRD), load(q + 2 * THIRD));

		let z = butterfly(THIRD / 2);
		let (p, p_mirror) = unpack_power(z[0], z[2], THIRD / 2, tw);
		*power.add(THIRD / 2) = p;
		*power.add(N_PACKED - THIRD / 2) = p_mirror;
		*power.add(N_PACKED / 2) = (z[1] + z[1]).norm_sqr();

		let z = butterfly(0);
		let (dc, nyquist) = (z[0].re + z[0].im, z[0].re - z[0].im);
		*power = <f32 as Real>::norm_sqr(dc + dc, 0.0);
		*power.add(N_PACKED) = <f32 as Real>::norm_sqr(nyquist + nyquist, 0.0);
		let (p, p_mirror) = unpack_power(z[1], z[2], THIRD, tw);
		*power.add(THIRD) = p;
		*power.add(N_PACKED - THIRD) = p_mirror;
	}
}

#[inline(always)]
unsafe fn segment_sums<const FMA: bool, const START: usize, const END: usize>(power: &[f32; N_BINS]) -> __m256 {
	unsafe {
		#[inline(always)]
		unsafe fn chunk(power: &[f32; N_BINS], j: usize) -> (__m256, __m256) {
			unsafe {
				let p = _mm256_broadcast_ps(&_mm_loadu_ps(power.as_ptr().add(j)));
				let r = _mm256_insertf128_ps::<1>(_mm256_set1_ps(1.0), _mm_loadu_ps(MEL_RISE_FLOAT.as_ptr().add(j)));
				(p, r)
			}
		}
		let mut acc = _mm256_setzero_ps();
		let mut j = START;
		while j + 4 <= END {
			let (p, r) = chunk(power, j);
			if FMA {
				acc = _mm256_fmadd_ps(p, r, acc);
			} else {
				acc = _mm256_add_ps(acc, _mm256_mul_ps(p, r));
			}
			j += 4;
		}
		if j < END {
			let (p, r) = chunk(power, j);
			let m = |l: i32| if (l as usize) < END - j { -1 } else { 0 };
			let mask = _mm256_castsi256_ps(_mm256_setr_epi32(m(0), m(1), m(2), m(3), m(0), m(1), m(2), m(3)));
			if FMA {
				acc = _mm256_fmadd_ps(_mm256_and_ps(p, mask), r, acc);
			} else {
				acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_and_ps(p, mask), r));
			}
		}
		acc
	}
}

#[inline(always)]
pub(super) unsafe fn mel_features<const FMA: bool>(power: &[f32; N_BINS], features: &mut [i32; N_MELS]) {
	const N_SEGMENTS: usize = N_MELS + 1;
	const PADDED: usize = N_SEGMENTS.div_ceil(8) * 8;

	unsafe {
		macro_rules! segment_sums {
			($($i:literal)*) => {
				[$(segment_sums::<FMA, { MEL_SEGMENTS[$i] as usize }, { MEL_SEGMENTS[$i + 1] as usize }>(power)),*]
			};
		}
		let sums: [__m256; N_SEGMENTS] =
			segment_sums!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40);
		let mut padded = [_mm256_setzero_ps(); PADDED];
		padded[..N_SEGMENTS].copy_from_slice(&sums);

		let mut all = Aligned([0.0f32; PADDED]);
		let mut rising = Aligned([0.0f32; PADDED]);
		for (i, s) in padded.chunks_exact(8).enumerate() {
			let lo = _mm256_hadd_ps(_mm256_hadd_ps(s[0], s[1]), _mm256_hadd_ps(s[2], s[3]));
			let hi = _mm256_hadd_ps(_mm256_hadd_ps(s[4], s[5]), _mm256_hadd_ps(s[6], s[7]));
			_mm256_store_ps(all.0.as_mut_ptr().add(i * 8), _mm256_permute2f128_ps::<0x20>(lo, hi));
			_mm256_store_ps(rising.0.as_mut_ptr().add(i * 8), _mm256_permute2f128_ps::<0x31>(lo, hi));
		}

		#[inline(always)]
		unsafe fn ld(x: &Aligned<[f32; PADDED]>, i: usize) -> __m256 {
			unsafe { _mm256_loadu_ps(x.0.as_ptr().add(i)) }
		}
		for i in (0..N_MELS).step_by(8) {
			let energy = _mm256_add_ps(ld(&rising, i), _mm256_sub_ps(ld(&all, i + 1), ld(&rising, i + 1)));
			let log2 = _mm256_sub_epi32(_mm256_srai_epi32::<7>(_mm256_castps_si256(energy)), _mm256_set1_epi32(LOG2_SUB2_OFFSET));
			let feature = _mm256_max_epi32(log2, _mm256_set1_epi32(FEATURE_MIN_Q16));
			_mm256_storeu_si256(features.as_mut_ptr().add(i).cast(), feature);
		}
	}
}

#[derive(Clone)]
pub struct AVX2Preprocessor<const FMA: bool>(CommonState);

impl<const FMA: bool> Default for AVX2Preprocessor<FMA> {
	fn default() -> Self {
		Self::new()
	}
}

impl<const FMA: bool> AVX2Preprocessor<FMA> {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}

	#[target_feature(enable = "avx2")]
	unsafe fn process_avx2(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		unsafe { self.process_inner(samples, features) }
	}

	#[target_feature(enable = "avx2,fma")]
	unsafe fn process_avx2_fma(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		unsafe { self.process_inner(samples, features) }
	}

	#[inline(always)]
	unsafe fn process_inner(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		let ring_offs = ring_offs(self.0.cursor, 0);
		let (even, odd) = self.0.window.split_at_mut(N_PACKED);
		let (even, odd) = (&mut even[ring_offs..][..FRAME_SIZE / 2], &mut odd[ring_offs..][..FRAME_SIZE / 2]);

		unsafe {
			let (scale, coeff) = (_mm256_set1_ps(1.0 / 32768.0), _mm256_set1_ps(PRE_EMPHASIS_COEFF));
			let rotate = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
			// lane 7 holds the previous odd sample
			let mut carry = _mm256_set1_ps(self.0.prev_sample);
			for b in 0..FRAME_SIZE / 16 {
				let x = _mm256_loadu_si256(samples.as_ptr().add(b * 16).cast());
				let e = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(_mm256_slli_epi32::<16>(x))), scale);
				let o = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(x)), scale);
				let o_prev = _mm256_blend_ps::<1>(_mm256_permutevar8x32_ps(o, rotate), _mm256_permutevar8x32_ps(carry, rotate));
				if FMA {
					_mm256_storeu_ps(even.as_mut_ptr().add(b * 8), _mm256_fmsub_ps(coeff, o_prev, e));
					_mm256_storeu_ps(odd.as_mut_ptr().add(b * 8), _mm256_fmsub_ps(coeff, e, o));
				} else {
					_mm256_storeu_ps(even.as_mut_ptr().add(b * 8), _mm256_sub_ps(e, _mm256_mul_ps(coeff, o_prev)));
					_mm256_storeu_ps(odd.as_mut_ptr().add(b * 8), _mm256_sub_ps(o, _mm256_mul_ps(coeff, e)));
				}
				carry = o;
			}
		}
		self.0.prev_sample = samples[FRAME_SIZE - 1] as f32 * const { 1.0 / 32768.0 };
		self.0.cursor = (self.0.cursor + 1) % CONTEXT_FRAMES;

		let mut a = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
		let mut b = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
		unsafe {
			let (a, b) = (a.0.as_mut_ptr().cast::<f32>(), b.0.as_mut_ptr().cast::<f32>());
			radix8_input::<FMA>(&self.0.window, self.0.cursor, a);
			radix4::<FMA, 8, 12>(a, b, &TWIDDLES_FLOAT.radix4_48.re, &TWIDDLES_FLOAT.radix4_48.im);
			radix4::<FMA, 32, 3>(b, a, &TWIDDLES_FLOAT.radix4_12.re, &TWIDDLES_FLOAT.radix4_12.im);
			radix3_power::<FMA>(a, b);
			mel_features::<FMA>(&*b.cast::<[f32; N_BINS]>(), features);
		}
	}
}

impl<const FMA: bool> super::Preprocessor for AVX2Preprocessor<FMA> {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		unsafe {
			if FMA {
				self.process_avx2_fma(samples, features)
			} else {
				self.process_avx2(samples, features)
			}
		}
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "avx2")]
	fn test_nofma_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::AVX2Preprocessor::<false>::new(), 0);
	}

	#[test]
	#[cfg(all(target_feature = "avx2", target_feature = "fma"))]
	fn test_fma_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::AVX2Preprocessor::<true>::new(), crate::test_util::FMA_TOLERANCE);
	}
}
