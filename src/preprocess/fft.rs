use core::{
	mem::{self, MaybeUninit},
	ops::{Add, Mul, Neg, Sub}
};

use super::{
	N_BINS, N_PACKED,
	twiddles::{FftTwiddles, Twiddles}
};
use crate::FFT_SIZE;

const THIRD: usize = N_PACKED / 3;
const QUARTER: usize = N_PACKED / 4;
const EIGHTH: usize = N_PACKED / 8;

pub(crate) trait Real: Default + Copy + Add<Output = Self> + Sub<Output = Self> + Neg<Output = Self> {
	type Coeff: Copy + 'static;
	type Power: Copy;

	const FRAC_1_SQRT_2: Self::Coeff; // 1/sqrt(2)
	const HALF_SQRT_3: Self::Coeff; // sqrt(3)/2

	fn twiddles() -> &'static FftTwiddles<Self::Coeff>;

	fn dot2(a: Self, x: Self::Coeff, b: Self, y: Self::Coeff) -> Self; // ax + by
	fn scale(self, y: Self::Coeff) -> Self; // x*y
	fn half(self) -> Self; // x/2
	fn norm_sqr(re: Self, im: Self) -> Self::Power; // re^2 + im^2
}

#[derive(Clone, Copy)]
pub(crate) struct Complex<T> {
	pub(crate) re: T,
	pub(crate) im: T
}

impl<T: Real> Complex<T> {
	#[inline(always)]
	pub(crate) const fn new(re: T, im: T) -> Self {
		Self { re, im }
	}

	#[inline(always)]
	const fn new_coeff(re: T::Coeff, im: T::Coeff) -> Complex<T::Coeff> {
		Complex { re, im }
	}

	#[inline(always)]
	fn scale(self, c: T::Coeff) -> Self {
		Self::new(self.re.scale(c), self.im.scale(c))
	}

	#[inline(always)]
	fn mul_neg_i(self) -> Self {
		Self::new(self.im, -self.re)
	}

	#[inline(always)]
	fn conj(self) -> Self {
		Self::new(self.re, -self.im)
	}

	#[inline(always)]
	pub(crate) fn norm_sqr(self) -> T::Power {
		T::norm_sqr(self.re, self.im)
	}
}

impl<T: Real> Add<Complex<T>> for Complex<T> {
	type Output = Complex<T>;

	#[inline(always)]
	fn add(self, rhs: Complex<T>) -> Self::Output {
		Self::new(self.re + rhs.re, self.im + rhs.im)
	}
}
impl<T: Real> Sub<Complex<T>> for Complex<T> {
	type Output = Complex<T>;

	#[inline(always)]
	fn sub(self, rhs: Complex<T>) -> Self::Output {
		Self::new(self.re - rhs.re, self.im - rhs.im)
	}
}
impl<T: Real> Mul<Complex<T::Coeff>> for Complex<T> {
	type Output = Complex<T>;

	#[inline(always)]
	fn mul(self, rhs: Complex<T::Coeff>) -> Self::Output {
		Self::new(T::dot2(self.re, rhs.re, -self.im, rhs.im), T::dot2(self.re, rhs.im, self.im, rhs.re))
	}
}

#[inline(always)]
fn split_planar<T>(x: &[T; FFT_SIZE]) -> (&[T; N_PACKED], &[T; N_PACKED]) {
	let (re, im) = x.split_at(N_PACKED);
	(re.try_into().unwrap(), im.try_into().unwrap())
}

struct PlanarOutput<'a, T>(&'a mut [MaybeUninit<T>; N_PACKED], &'a mut [MaybeUninit<T>; N_PACKED]);

impl<'a, T: Real> PlanarOutput<'a, T> {
	#[inline(always)]
	fn new(out: &'a mut FftBuffer<T>) -> Self {
		let (re, im) = out.split_at_mut(N_PACKED);
		Self(re.try_into().unwrap(), im.try_into().unwrap())
	}

	#[inline(always)]
	fn set(&mut self, i: usize, v: Complex<T>) {
		self.0[i] = MaybeUninit::new(v.re);
		self.1[i] = MaybeUninit::new(v.im);
	}
}

type FftBuffer<T> = [MaybeUninit<T>; FFT_SIZE];

#[inline(always)]
fn dft4<T: Real>(a: Complex<T>, b: Complex<T>, c: Complex<T>, d: Complex<T>) -> [Complex<T>; 4] {
	let (apc, amc) = (a.add(c), a.sub(c));
	let (bpd, mjbmd) = (b.add(d), b.sub(d).mul_neg_i());
	[apc.add(bpd), amc.add(mjbmd), apc.sub(bpd), amc.sub(mjbmd)]
}

#[inline(always)]
pub(crate) fn dft3<T: Real>(a: Complex<T>, b: Complex<T>, c: Complex<T>) -> [Complex<T>; 3] {
	let bpc = b.add(c);
	let t = a.sub(Complex::new(bpc.re.half(), bpc.im.half()));
	let u = b.sub(c).mul_neg_i().scale(T::HALF_SQRT_3);
	[a.add(bpc), t.add(u), t.sub(u)]
}

#[inline(always)]
fn radix8_input<T: Real>(input: impl Fn(usize) -> Complex<T>, y: &mut FftBuffer<T>, tw: &Twiddles<T::Coeff, 7, EIGHTH>) {
	let h = T::FRAC_1_SQRT_2;
	let mut y = PlanarOutput::new(y);
	for p in 0..EIGHTH {
		let a: [Complex<T>; 8] = core::array::from_fn(|k| input(p + k * EIGHTH));

		let b = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
		let (c1, c3) = (a[1] - a[5], a[3] - a[7]);
		let c = [
			a[0] - a[4],
			Complex::new(c1.re + c1.im, c1.im - c1.re).scale(h),
			(a[2] - a[6]).mul_neg_i(),
			Complex::new(c3.im - c3.re, -(c3.re + c3.im)).scale(h)
		];
		let even = dft4(b[0], b[1], b[2], b[3]);
		let odd = dft4(c[0], c[1], c[2], c[3]);

		let o = 8 * p;
		y.set(o, even[0]);
		for r in 1..8 {
			let v = if r % 2 == 0 { even[r / 2] } else { odd[r / 2] };
			y.set(o + r, v * Complex::<T>::new_coeff(tw.re[r - 1][p], tw.im[r - 1][p]));
		}
	}
}

#[inline(always)]
fn radix4<T: Real, const S: usize, const M: usize>(x: &[T; FFT_SIZE], y: &mut FftBuffer<T>, tw: &Twiddles<T::Coeff, 3, M>) {
	const { assert!(S * M == QUARTER) };

	let (xr, xi) = split_planar(x);
	let mut y = PlanarOutput::new(y);
	for p in 0..M {
		for q in 0..S {
			let i = q + S * p;
			let load = |k: usize| Complex::new(xr[i + k * QUARTER], xi[i + k * QUARTER]);
			let out = dft4(load(0), load(1), load(2), load(3));

			let o = q + S * 4 * p;
			y.set(o, out[0]);
			for r in 1..4 {
				y.set(o + r * S, out[r] * Complex::<T>::new_coeff(tw.re[r - 1][p], tw.im[r - 1][p]));
			}
		}
	}
}

#[inline(always)]
pub(crate) fn unpack_power<T: Real>(z: Complex<T>, z_mirror: Complex<T>, k: usize, tw: &Twiddles<T::Coeff, 1, N_PACKED>) -> (T::Power, T::Power) {
	let (a, b) = (z, z_mirror.conj());
	let s = a + b;
	let t = (a - b).mul_neg_i() * Complex::<T>::new_coeff(tw.re[0][k], tw.im[0][k]);
	((s + t).norm_sqr(), (s - t).norm_sqr())
}

#[inline(always)]
fn radix3_power<T: Real>(x: &[T; FFT_SIZE], tw: &Twiddles<T::Coeff, 1, N_PACKED>, mut sink: impl FnMut(usize, T::Power)) {
	const { assert!(N_BINS == N_PACKED + 1) };

	let (xr, xi) = split_planar(x);
	let butterfly = |q: usize| {
		let load = |k: usize| Complex::new(xr[q + k * THIRD], xi[q + k * THIRD]);
		dft3(load(0), load(1), load(2))
	};

	for q in 1..THIRD / 2 {
		let (z, z_mirror) = (butterfly(q), butterfly(THIRD - q));
		for r in 0..3 {
			let k = q + THIRD * r;
			let (p, p_mirror) = unpack_power(z[r], z_mirror[2 - r], k, tw);
			sink(k, p);
			sink(N_PACKED - k, p_mirror);
		}
	}

	let z = butterfly(THIRD / 2);
	let (p, p_mirror) = unpack_power(z[0], z[2], THIRD / 2, tw);
	sink(THIRD / 2, p);
	sink(N_PACKED - THIRD / 2, p_mirror);
	sink(N_PACKED / 2, z[1].add(z[1]).norm_sqr());

	let z = butterfly(0);
	let (dc, nyquist) = (z[0].re + z[0].im, z[0].re - z[0].im);
	sink(0, T::norm_sqr(dc + dc, T::default()));
	sink(N_PACKED, T::norm_sqr(nyquist + nyquist, T::default()));
	let (p, p_mirror) = unpack_power(z[1], z[2], THIRD, tw);
	sink(THIRD, p);
	sink(N_PACKED - THIRD, p_mirror);
}

pub fn power_spectrum<T: Real>(input: impl Fn(usize) -> Complex<T>, sink: impl FnMut(usize, T::Power)) {
	let tw = T::twiddles();
	let (mut a, mut b): (FftBuffer<T>, FftBuffer<T>) = const { ([MaybeUninit::uninit(); FFT_SIZE], [MaybeUninit::uninit(); FFT_SIZE]) };
	unsafe {
		radix8_input(input, &mut a, &tw.radix8_384);
		radix4::<T, 8, 12>(mem::transmute(&a), &mut b, &tw.radix4_48);
		radix4::<T, 32, 3>(mem::transmute(&b), &mut a, &tw.radix4_12);
		radix3_power(mem::transmute::<&[MaybeUninit<T>; 768], &[T; 768]>(&a), &tw.unpack, sink);
	}
}
