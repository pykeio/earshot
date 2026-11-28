#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::{
	CommonState, EIGHTH, N_BINS, N_PACKED, QUARTER, THIRD,
	avx2::{STRIDE, mel_features, radix4, transpose8},
	fft::{Complex, Real, dft3, unpack_power},
	ring_offs,
	twiddles::TWIDDLES_FLOAT
};
use crate::{CONTEXT_FRAMES, FRAME_SIZE, N_MELS, PRE_EMPHASIS_COEFF, filters::HANN_WINDOW_FLOAT, util::array_from_fn};

#[repr(C, align(64))]
struct Aligned<T>(T);

#[derive(Clone, Copy)]
struct C16 {
	re: __m512,
	im: __m512
}

impl C16 {
	#[inline(always)]
	unsafe fn load(buf: *const f32, i: usize) -> Self {
		unsafe {
			C16 {
				re: _mm512_loadu_ps(buf.add(i)),
				im: _mm512_loadu_ps(buf.add(STRIDE + i))
			}
		}
	}

	#[inline(always)]
	unsafe fn store(self, buf: *mut f32, i: usize) {
		unsafe {
			_mm512_storeu_ps(buf.add(i), self.re);
			_mm512_storeu_ps(buf.add(STRIDE + i), self.im);
		}
	}

	#[inline(always)]
	unsafe fn add(self, rhs: C16) -> C16 {
		unsafe {
			C16 {
				re: _mm512_add_ps(self.re, rhs.re),
				im: _mm512_add_ps(self.im, rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: C16) -> C16 {
		unsafe {
			C16 {
				re: _mm512_sub_ps(self.re, rhs.re),
				im: _mm512_sub_ps(self.im, rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul_neg_i(self) -> C16 {
		unsafe { C16 { re: self.im, im: neg(self.re) } }
	}

	#[inline(always)]
	unsafe fn scale(self, c: __m512) -> C16 {
		unsafe {
			C16 {
				re: _mm512_mul_ps(self.re, c),
				im: _mm512_mul_ps(self.im, c)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul(self, re: __m512, im: __m512) -> C16 {
		unsafe {
			C16 {
				re: _mm512_fmsub_ps(self.re, re, _mm512_mul_ps(self.im, im)),
				im: _mm512_fmadd_ps(self.re, im, _mm512_mul_ps(self.im, re))
			}
		}
	}

	#[inline(always)]
	unsafe fn norm_sqr(self) -> __m512 {
		unsafe { _mm512_fmadd_ps(self.re, self.re, _mm512_mul_ps(self.im, self.im)) }
	}

	#[inline(always)]
	unsafe fn reverse(self) -> C16 {
		unsafe {
			C16 {
				re: reverse(self.re),
				im: reverse(self.im)
			}
		}
	}
}

#[inline(always)]
unsafe fn reverse(x: __m512) -> __m512 {
	unsafe { _mm512_permutexvar_ps(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), x) }
}

#[inline(always)]
unsafe fn neg(x: __m512) -> __m512 {
	// TODO: maybe use _mm512_xor_ps w/ AVX512DQ
	unsafe { _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN))) }
}

#[inline(always)]
unsafe fn halves(x: __m512) -> (__m256, __m256) {
	// TODO: maybe use _mm512_extractf32x8_ps w/ AVX512DQ
	unsafe { (_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)))) }
}

#[inline(always)]
unsafe fn dft4(a: C16, b: C16, c: C16, d: C16) -> [C16; 4] {
	unsafe {
		let (apc, amc) = (a.add(c), a.sub(c));
		let (bpd, mjbmd) = (b.add(d), b.sub(d).mul_neg_i());
		[apc.add(bpd), amc.add(mjbmd), apc.sub(bpd), amc.sub(mjbmd)]
	}
}

#[inline(always)]
unsafe fn dft3_16(a: C16, b: C16, c: C16) -> [C16; 3] {
	unsafe {
		let bpc = b.add(c);
		let t = a.sub(bpc.scale(_mm512_set1_ps(0.5)));
		let u = b.sub(c).mul_neg_i().scale(_mm512_set1_ps(<f32 as Real>::HALF_SQRT_3));
		[a.add(bpc), t.add(u), t.sub(u)]
	}
}

#[inline(always)]
unsafe fn radix8_input(window: &[f32; 2 * N_PACKED], head: usize, y: *mut f32) {
	let (re, im) = window.split_at(N_PACKED);
	let (window_re, window_im) = HANN_WINDOW_FLOAT.split_at(N_PACKED);
	let tw = &TWIDDLES_FLOAT.radix8_384;
	unsafe {
		let h = _mm512_set1_ps(<f32 as Real>::FRAC_1_SQRT_2);
		for p in (0..EIGHTH).step_by(16) {
			let a: [C16; 8] = array_from_fn!(8, |k| {
				let i = p + k * EIGHTH;
				let j = ring_offs(head, i / (FRAME_SIZE / 2)) + i % (FRAME_SIZE / 2);
				C16 {
					re: _mm512_mul_ps(_mm512_loadu_ps(re.as_ptr().add(j)), _mm512_loadu_ps(window_re.as_ptr().add(i))),
					im: _mm512_mul_ps(_mm512_loadu_ps(im.as_ptr().add(j)), _mm512_loadu_ps(window_im.as_ptr().add(i)))
				}
			});

			let b = [a[0].add(a[4]), a[1].add(a[5]), a[2].add(a[6]), a[3].add(a[7])];
			let (c1, c3) = (a[1].sub(a[5]), a[3].sub(a[7]));
			let c = [
				a[0].sub(a[4]),
				C16 {
					re: _mm512_add_ps(c1.re, c1.im),
					im: _mm512_sub_ps(c1.im, c1.re)
				}
				.scale(h),
				a[2].sub(a[6]).mul_neg_i(),
				C16 {
					re: _mm512_sub_ps(c3.im, c3.re),
					im: neg(_mm512_add_ps(c3.re, c3.im))
				}
				.scale(h)
			];
			let even = dft4(b[0], b[1], b[2], b[3]);
			let odd = dft4(c[0], c[1], c[2], c[3]);

			let v: [C16; 8] = array_from_fn!(8, |r| {
				let v = if r % 2 == 0 { even[r / 2] } else { odd[r / 2] };
				if r == 0 {
					v
				} else {
					v.mul(_mm512_loadu_ps(tw.re[r - 1].as_ptr().add(p)), _mm512_loadu_ps(tw.im[r - 1].as_ptr().add(p)))
				}
			});

			// lanes are p, but outputs are stored at 8 * p + r
			// (each 8x8 half transposed separately)
			let (re_lo, re_hi): ([__m256; 8], [__m256; 8]) = (array_from_fn!(8, |r| halves(v[r].re).0), array_from_fn!(8, |r| halves(v[r].re).1));
			let (im_lo, im_hi): ([__m256; 8], [__m256; 8]) = (array_from_fn!(8, |r| halves(v[r].im).0), array_from_fn!(8, |r| halves(v[r].im).1));
			for (half, (re, im)) in [(re_lo, im_lo), (re_hi, im_hi)].into_iter().enumerate() {
				let (re, im) = (transpose8(re), transpose8(im));
				for l in 0..8 {
					let o = 8 * (p + half * 8 + l);
					_mm256_storeu_ps(y.add(o), re[l]);
					_mm256_storeu_ps(y.add(STRIDE + o), im[l]);
				}
			}
		}
	}
}

#[inline(always)]
unsafe fn radix4_16<const S: usize, const M: usize>(x: *const f32, y: *mut f32, tw_re: &[[f32; M]; 3], tw_im: &[[f32; M]; 3]) {
	unsafe {
		for p in 0..M {
			let tw: [(__m512, __m512); 3] = array_from_fn!(3, |r| (_mm512_set1_ps(tw_re[r][p]), _mm512_set1_ps(tw_im[r][p])));
			for q in (0..S).step_by(16) {
				let i = q + S * p;
				let out = dft4(C16::load(x, i), C16::load(x, i + QUARTER), C16::load(x, i + 2 * QUARTER), C16::load(x, i + 3 * QUARTER));

				let o = q + S * 4 * p;
				out[0].store(y, o);
				for r in 1..4 {
					out[r].mul(tw[r - 1].0, tw[r - 1].1).store(y, o + r * S);
				}
			}
		}
	}
}

#[inline(always)]
unsafe fn radix3_power(x: *mut f32, power: *mut f32) {
	let tw = &TWIDDLES_FLOAT.unpack;
	unsafe {
		// mirrored loads for q = 0 read the first element of padding
		*x.add(N_PACKED) = 0.0;
		*x.add(STRIDE + N_PACKED) = 0.0;

		#[inline(always)]
		unsafe fn butterfly16(x: *mut f32, q: usize) -> [C16; 3] {
			unsafe { dft3_16(C16::load(x, q), C16::load(x, q + THIRD), C16::load(x, q + 2 * THIRD)) }
		}

		// this also computes junk for q = 0, which is fixed later
		for q in (0..THIRD / 2).step_by(16) {
			let z = butterfly16(x, q);
			let z_mirror = butterfly16(x, THIRD - q - 15);
			let z_mirror = array_from_fn!(3, |r| z_mirror[r].reverse());
			for r in 0..3 {
				let k = q + THIRD * r;
				let (a, b) = (z[r], z_mirror[2 - r]);
				let b = C16 { re: b.re, im: neg(b.im) }; // conj
				let s = a.add(b);
				let t = a
					.sub(b)
					.mul_neg_i()
					.mul(_mm512_loadu_ps(tw.re[0].as_ptr().add(k)), _mm512_loadu_ps(tw.im[0].as_ptr().add(k)));
				_mm512_storeu_ps(power.add(k), s.add(t).norm_sqr());
				_mm512_storeu_ps(power.add(N_PACKED - k - 15), reverse(s.sub(t).norm_sqr()));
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

#[derive(Clone)]
pub struct AVX512Preprocessor(CommonState);

impl Default for AVX512Preprocessor {
	fn default() -> Self {
		Self::new()
	}
}

impl AVX512Preprocessor {
	pub const fn new() -> Self {
		Self(CommonState::new())
	}

	#[target_feature(enable = "avx512f,avx512bw")]
	unsafe fn process_inner(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		let ring_offs = ring_offs(self.0.cursor, 0);
		let (even, odd) = self.0.window.split_at_mut(N_PACKED);
		let (even, odd) = (&mut even[ring_offs..][..FRAME_SIZE / 2], &mut odd[ring_offs..][..FRAME_SIZE / 2]);

		unsafe {
			let (scale, coeff) = (_mm512_set1_ps(1.0 / 32768.0), _mm512_set1_ps(PRE_EMPHASIS_COEFF));
			let rotate = _mm512_setr_epi32(15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30);
			// lane 15 holds the previous odd sample
			let mut carry = _mm512_set1_ps(self.0.prev_sample);
			for b in 0..FRAME_SIZE / 32 {
				let x = _mm512_loadu_si512(samples.as_ptr().add(b * 32).cast());
				let e = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32::<16>(_mm512_slli_epi32::<16>(x))), scale);
				let o = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32::<16>(x)), scale);
				let o_prev = _mm512_permutex2var_ps(carry, rotate, o);
				_mm512_storeu_ps(even.as_mut_ptr().add(b * 16), _mm512_fnmadd_ps(coeff, o_prev, e));
				_mm512_storeu_ps(odd.as_mut_ptr().add(b * 16), _mm512_fnmadd_ps(coeff, e, o));
				carry = o;
			}
		}
		self.0.prev_sample = samples[FRAME_SIZE - 1] as f32 * const { 1.0 / 32768.0 };
		self.0.cursor = (self.0.cursor + 1) % CONTEXT_FRAMES;

		let mut a = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
		let mut b = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
		unsafe {
			let (a, b) = (a.0.as_mut_ptr().cast::<f32>(), b.0.as_mut_ptr().cast::<f32>());
			radix8_input(&self.0.window, self.0.cursor, a);
			radix4::<true, 8, 12>(a, b, &TWIDDLES_FLOAT.radix4_48.re, &TWIDDLES_FLOAT.radix4_48.im);
			radix4_16::<32, 3>(b, a, &TWIDDLES_FLOAT.radix4_12.re, &TWIDDLES_FLOAT.radix4_12.im);
			radix3_power(a, b);
			mel_features::<true>(&*b.cast::<[f32; N_BINS]>(), features);
		}
	}
}

impl super::Preprocessor for AVX512Preprocessor {
	fn reset(&mut self) {
		self.0.reset();
	}

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		unsafe { self.process_inner(samples, features) }
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
	fn test_matches_float() {
		crate::test_util::assert_preprocessor_matches_float(super::AVX512Preprocessor::new(), crate::test_util::FMA_TOLERANCE);
	}
}
