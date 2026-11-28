use core::f64::consts::PI;

use super::N_PACKED;
use crate::preprocess::fixed::q30;

pub(crate) struct Twiddles<R, const K: usize, const M: usize> {
	pub re: [[R; M]; K],
	pub im: [[R; M]; K]
}

pub(crate) struct FftTwiddles<R> {
	pub radix8_384: Twiddles<R, 7, 48>,
	pub radix4_48: Twiddles<R, 3, 12>,
	pub radix4_12: Twiddles<R, 3, 3>,
	pub unpack: Twiddles<R, 1, N_PACKED>
}

const fn const_sin_cos(x: f64) -> (f64, f64) {
	let mut x = x % (2.0 * PI);
	if x >= PI {
		x -= 2.0 * PI;
	} else if x < -PI {
		x += 2.0 * PI;
	}
	let (mut sin, mut cos) = (0.0, 0.0);
	let (mut term_sin, mut term_cos) = (x, 1.0);
	let mut i = 0;
	while i < 20 {
		sin += term_sin;
		cos += term_cos;
		term_sin *= -x * x / ((2 * i + 2) * (2 * i + 3)) as f64;
		term_cos *= -x * x / ((2 * i + 1) * (2 * i + 2)) as f64;
		i += 1;
	}
	(sin, cos)
}

const fn twiddles<const K: usize, const M: usize>() -> Twiddles<f64, K, M> {
	let mut out = Twiddles { re: [[0.0; M]; K], im: [[0.0; M]; K] };
	let mut p = 0;
	while p < M {
		let mut k = 0;
		while k < K {
			let (sin, cos) = const_sin_cos(-2.0 * PI * (p * (k + 1)) as f64 / (M * (K + 1)) as f64);
			out.re[k][p] = cos;
			out.im[k][p] = sin;
			k += 1;
		}
		p += 1;
	}
	out
}

const fn as_f32<const K: usize, const M: usize>(t: Twiddles<f64, K, M>) -> Twiddles<f32, K, M> {
	let mut out = Twiddles { re: [[0.0; M]; K], im: [[0.0; M]; K] };
	let mut p = 0;
	while p < M {
		let mut k = 0;
		while k < K {
			(out.re[k][p], out.im[k][p]) = (t.re[k][p] as f32, t.im[k][p] as f32);
			k += 1;
		}
		p += 1;
	}
	out
}

const fn as_q30<const K: usize, const M: usize>(t: Twiddles<f64, K, M>) -> Twiddles<i32, K, M> {
	let mut out = Twiddles { re: [[0; M]; K], im: [[0; M]; K] };
	let mut p = 0;
	while p < M {
		let mut k = 0;
		while k < K {
			(out.re[k][p], out.im[k][p]) = (q30(t.re[k][p]), q30(t.im[k][p]));
			k += 1;
		}
		p += 1;
	}
	out
}

pub(crate) static TWIDDLES_FLOAT: FftTwiddles<f32> = FftTwiddles {
	radix8_384: as_f32(twiddles::<7, 48>()),
	radix4_48: as_f32(twiddles::<3, 12>()),
	radix4_12: as_f32(twiddles::<3, 3>()),
	unpack: as_f32(twiddles::<1, N_PACKED>())
};
pub(crate) static TWIDDLES_FIXED: FftTwiddles<i32> = FftTwiddles {
	radix8_384: as_q30(twiddles::<7, 48>()),
	radix4_48: as_q30(twiddles::<3, 12>()),
	radix4_12: as_q30(twiddles::<3, 3>()),
	unpack: as_q30(twiddles::<1, N_PACKED>())
};
