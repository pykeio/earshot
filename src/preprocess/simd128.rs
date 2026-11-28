use core::mem::MaybeUninit;

use super::{
	CommonState, EIGHTH, N_PACKED, QUARTER, THIRD,
	fft::{Complex, Real, dft3, unpack_power},
	ring_offs,
	twiddles::TWIDDLES_FLOAT
};
use crate::{
	CONTEXT_FRAMES, FRAME_SIZE, N_MELS, PRE_EMPHASIS_COEFF,
	filters::{HANN_WINDOW_FLOAT, MEL_RISE_FLOAT, MEL_SEGMENTS},
	portable_simd::f32x4,
	util::array_from_fn
};

const STRIDE: usize = N_PACKED + 4;

#[repr(C, align(16))]
struct Aligned<T>(T);

#[derive(Clone, Copy)]
struct C4<V> {
	re: V,
	im: V
}

impl<V: f32x4> C4<V> {
	#[inline(always)]
	unsafe fn load(buf: *const f32, i: usize) -> Self {
		unsafe {
			C4 {
				re: V::load(buf.add(i)),
				im: V::load(buf.add(STRIDE + i))
			}
		}
	}

	#[inline(always)]
	unsafe fn store(self, buf: *mut f32, i: usize) {
		unsafe {
			self.re.store(buf.add(i));
			self.im.store(buf.add(STRIDE + i));
		}
	}

	#[inline(always)]
	unsafe fn add(self, rhs: Self) -> Self {
		unsafe {
			C4 {
				re: self.re.add(rhs.re),
				im: self.im.add(rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn sub(self, rhs: Self) -> Self {
		unsafe {
			C4 {
				re: self.re.sub(rhs.re),
				im: self.im.sub(rhs.im)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul_neg_i(self) -> Self {
		unsafe { C4 { re: self.im, im: self.re.neg() } }
	}

	#[inline(always)]
	unsafe fn scale(self, c: V) -> Self {
		unsafe {
			C4 {
				re: self.re.mul(c),
				im: self.im.mul(c)
			}
		}
	}

	#[inline(always)]
	unsafe fn mul(self, re: V, im: V) -> Self {
		unsafe {
			C4 {
				re: V::neg_mul_add(self.im, im, self.re.mul(re)),
				im: V::mul_add(self.re, im, self.im.mul(re))
			}
		}
	}

	#[inline(always)]
	unsafe fn norm_sqr(self) -> V {
		unsafe { V::mul_add(self.re, self.re, self.im.mul(self.im)) }
	}

	#[inline(always)]
	unsafe fn reverse(self) -> Self {
		unsafe {
			C4 {
				re: self.re.reverse(),
				im: self.im.reverse()
			}
		}
	}
}

#[inline(always)]
unsafe fn dft4<V: f32x4>(a: C4<V>, b: C4<V>, c: C4<V>, d: C4<V>) -> [C4<V>; 4] {
	unsafe {
		let (apc, amc) = (a.add(c), a.sub(c));
		let (bpd, mjbmd) = (b.add(d), b.sub(d).mul_neg_i());
		[apc.add(bpd), amc.add(mjbmd), apc.sub(bpd), amc.sub(mjbmd)]
	}
}

#[inline(always)]
unsafe fn dft3_4<V: f32x4>(a: C4<V>, b: C4<V>, c: C4<V>) -> [C4<V>; 3] {
	unsafe {
		let bpc = b.add(c);
		let t = a.sub(bpc.scale(V::splat(0.5)));
		let u = b.sub(c).mul_neg_i().scale(V::splat(<f32 as Real>::HALF_SQRT_3));
		[a.add(bpc), t.add(u), t.sub(u)]
	}
}

#[inline(always)]
unsafe fn radix8_input<V: f32x4>(window: &[f32; 2 * N_PACKED], head: usize, y: *mut f32) {
	let (re, im) = window.split_at(N_PACKED);
	let (window_re, window_im) = HANN_WINDOW_FLOAT.split_at(N_PACKED);
	let tw = &TWIDDLES_FLOAT.radix8_384;
	unsafe {
		let h = V::splat(<f32 as Real>::FRAC_1_SQRT_2);
		for p in (0..EIGHTH).step_by(4) {
			let a: [C4<V>; 8] = array_from_fn!(8, |k| {
				let i = p + k * EIGHTH;
				let j = ring_offs(head, i / (FRAME_SIZE / 2)) + i % (FRAME_SIZE / 2);
				C4 {
					re: V::load(re.as_ptr().add(j)).mul(V::load(window_re.as_ptr().add(i))),
					im: V::load(im.as_ptr().add(j)).mul(V::load(window_im.as_ptr().add(i)))
				}
			});

			let b = [a[0].add(a[4]), a[1].add(a[5]), a[2].add(a[6]), a[3].add(a[7])];
			let (c1, c3) = (a[1].sub(a[5]), a[3].sub(a[7]));
			let c = [
				a[0].sub(a[4]),
				C4 {
					re: c1.re.add(c1.im),
					im: c1.im.sub(c1.re)
				}
				.scale(h),
				a[2].sub(a[6]).mul_neg_i(),
				C4 {
					re: c3.im.sub(c3.re),
					im: c3.re.add(c3.im).neg()
				}
				.scale(h)
			];
			let even = dft4(b[0], b[1], b[2], b[3]);
			let odd = dft4(c[0], c[1], c[2], c[3]);

			let v: [C4<V>; 8] = array_from_fn!(8, |r| {
				let v = if r % 2 == 0 { even[r / 2] } else { odd[r / 2] };
				if r == 0 {
					v
				} else {
					v.mul(V::load(tw.re[r - 1].as_ptr().add(p)), V::load(tw.im[r - 1].as_ptr().add(p)))
				}
			});

			// lanes are p, but outputs are stored at 8 * p + r
			for half in 0..2 {
				let re = V::transpose(array_from_fn!(4, |r| v[half * 4 + r].re));
				let im = V::transpose(array_from_fn!(4, |r| v[half * 4 + r].im));
				for l in 0..4 {
					C4 { re: re[l], im: im[l] }.store(y, 8 * (p + l) + half * 4);
				}
			}
		}
	}
}

#[inline(always)]
unsafe fn radix4<V: f32x4, const S: usize, const M: usize>(x: *const f32, y: *mut f32, tw_re: &[[f32; M]; 3], tw_im: &[[f32; M]; 3]) {
	unsafe {
		for p in 0..M {
			let tw: [(V, V); 3] = array_from_fn!(3, |r| (V::splat(tw_re[r][p]), V::splat(tw_im[r][p])));
			for q in (0..S).step_by(4) {
				let i = q + S * p;
				let out = dft4(C4::<V>::load(x, i), C4::load(x, i + QUARTER), C4::load(x, i + 2 * QUARTER), C4::load(x, i + 3 * QUARTER));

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
unsafe fn radix3_power<V: f32x4>(x: *mut f32, power: *mut f32) {
	let tw = &TWIDDLES_FLOAT.unpack;
	unsafe {
		// mirrored loads for q = 0 read the first element of padding
		V::zero().store(x.add(N_PACKED));
		V::zero().store(x.add(STRIDE + N_PACKED));

		#[inline(always)]
		unsafe fn butterfly4<V: f32x4>(x: *mut f32, q: usize) -> [C4<V>; 3] {
			unsafe { dft3_4(C4::<V>::load(x, q), C4::load(x, q + THIRD), C4::load(x, q + 2 * THIRD)) }
		}

		// this also computes junk for q = 0, which is fixed later
		for q in (0..THIRD / 2).step_by(4) {
			let z = butterfly4::<V>(x, q);
			let z_mirror = butterfly4::<V>(x, THIRD - q - 3);
			let z_mirror = array_from_fn!(3, |r| z_mirror[r].reverse());
			for r in 0..3 {
				let k = q + THIRD * r;
				let (a, b) = (z[r], z_mirror[2 - r]);
				let b = C4 { re: b.re, im: b.im.neg() }; // conj
				let s = a.add(b);
				let t = a
					.sub(b)
					.mul_neg_i()
					.mul(V::load(tw.re[0].as_ptr().add(k)), V::load(tw.im[0].as_ptr().add(k)));
				s.add(t).norm_sqr().store(power.add(k));
				s.sub(t).norm_sqr().reverse().store(power.add(N_PACKED - k - 3));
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
unsafe fn segment_sums<V: f32x4>(power: *const f32, start: usize, end: usize) -> (V, V) {
	static TAIL_MASK: [[f32; 4]; 4] = [[0.0; 4], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]];
	unsafe {
		let (mut all, mut rising) = (V::zero(), V::zero());
		let mut j = start;
		while j + 4 <= end {
			let (p, r) = (V::load(power.add(j)), V::load(MEL_RISE_FLOAT.as_ptr().add(j)));
			all = all.add(p);
			rising = V::mul_add(p, r, rising);
			j += 4;
		}
		if j < end {
			let mask = V::load(TAIL_MASK[end - j].as_ptr());
			let (p, r) = (V::load(power.add(j)).mul(mask), V::load(MEL_RISE_FLOAT.as_ptr().add(j)));
			all = all.add(p);
			rising = V::mul_add(p, r, rising);
		}
		(all, rising)
	}
}

#[inline(always)]
pub(crate) unsafe fn process<V: f32x4>(state: &mut CommonState, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
	let ring_offs = ring_offs(state.cursor, 0);
	let (even, odd) = state.window.split_at_mut(N_PACKED);
	let (even, odd) = (even[ring_offs..][..FRAME_SIZE / 2].as_mut_ptr(), odd[ring_offs..][..FRAME_SIZE / 2].as_mut_ptr());

	unsafe {
		let (scale, coeff) = (V::splat(1.0 / 32768.0), V::splat(PRE_EMPHASIS_COEFF));
		// lane 3 holds the previous odd sample
		let mut carry = V::splat(state.prev_sample);
		for b in 0..FRAME_SIZE / 8 {
			let (e, o) = V::load_samples(samples.as_ptr().add(b * 8));
			let (e, o) = (e.mul(scale), o.mul(scale));
			V::neg_mul_add(coeff, V::shift_in(carry, o), e).store(even.add(b * 4));
			V::neg_mul_add(coeff, e, o).store(odd.add(b * 4));
			carry = o;
		}
	}
	state.prev_sample = samples[FRAME_SIZE - 1] as f32 * const { 1.0 / 32768.0 };
	state.cursor = (state.cursor + 1) % CONTEXT_FRAMES;

	let mut a = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
	let mut b = Aligned([MaybeUninit::<f32>::uninit(); 2 * STRIDE]);
	let power = unsafe {
		let (a, b) = (a.0.as_mut_ptr().cast::<f32>(), b.0.as_mut_ptr().cast::<f32>());
		radix8_input::<V>(&state.window, state.cursor, a);
		radix4::<V, 8, 12>(a, b, &TWIDDLES_FLOAT.radix4_48.re, &TWIDDLES_FLOAT.radix4_48.im);
		radix4::<V, 32, 3>(b, a, &TWIDDLES_FLOAT.radix4_12.re, &TWIDDLES_FLOAT.radix4_12.im);
		radix3_power::<V>(a, b);
		b.cast_const()
	};

	const N_SEGMENTS: usize = N_MELS + 1;
	const PADDED: usize = N_SEGMENTS.div_ceil(4) * 4 + 4;
	#[inline(always)]
	unsafe fn hsum<V: f32x4>(x: [V; 4]) -> V {
		unsafe {
			let t = V::transpose(x);
			t[0].add(t[1]).add(t[2].add(t[3]))
		}
	}
	unsafe {
		let mut all = Aligned([0.0f32; PADDED]);
		let mut rising = Aligned([0.0f32; PADDED]);
		for i in (0..N_SEGMENTS).step_by(4) {
			let sums: [(V, V); 4] = array_from_fn!(4, |s| {
				if i + s < N_SEGMENTS {
					segment_sums::<V>(power, MEL_SEGMENTS[i + s] as usize, MEL_SEGMENTS[i + s + 1] as usize)
				} else {
					(V::zero(), V::zero())
				}
			});
			hsum(array_from_fn!(4, |s| sums[s].0)).store(all.0.as_mut_ptr().add(i));
			hsum(array_from_fn!(4, |s| sums[s].1)).store(rising.0.as_mut_ptr().add(i));
		}

		#[inline(always)]
		unsafe fn ld<V: f32x4>(x: &Aligned<[f32; PADDED]>, i: usize) -> V {
			unsafe { V::load(x.0.as_ptr().add(i)) }
		}
		for i in (0..N_MELS).step_by(4) {
			let energy = ld::<V>(&rising, i).add(ld::<V>(&all, i + 1).sub(ld(&rising, i + 1)));
			energy.log2_features(features.as_mut_ptr().add(i));
		}
	}
}
