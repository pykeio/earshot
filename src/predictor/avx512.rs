#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::*;
use crate::util::array_from_fn;

const BLOCK: usize = 16;
const GATE_BLOCKS: usize = N_GATES / BLOCK;
const HEAD_BLOCKS: usize = HEAD_HIDDEN / BLOCK;
const _: () = assert!(GATE_BLOCKS == HEAD_BLOCKS); // head reuses the gates matrix-vector layout

#[repr(C, align(64))]
struct Aligned<T>(T);

const fn widen<const N: usize>(x: &[Weight; N]) -> Aligned<[i16; N]> {
	let mut out = [0; N];
	let mut i = 0;
	while i < N {
		out[i] = x[i] as i16;
		i += 1;
	}
	Aligned(out)
}
const fn widen32<const N: usize>(x: &[i16; N]) -> Aligned<[i32; N]> {
	let mut out = [0; N];
	let mut i = 0;
	while i < N {
		out[i] = x[i] as i32;
		i += 1;
	}
	Aligned(out)
}
const fn bias_q22<const N: usize>(x: &[Weight; N]) -> Aligned<[i32; N]> {
	let mut out = [0; N];
	let mut i = 0;
	while i < N {
		out[i] = (x[i] as i32) << 15;
		i += 1;
	}
	Aligned(out)
}
/// `[0][2c + s] = kernel[s][c]`, `[1][2c] = kernel[2][c]` (odd lanes are zero)
const fn depthwise_table(kernel: &[[Weight; CONV_CHANNELS]; 3]) -> Aligned<[[i16; 2 * CONV_CHANNELS]; 2]> {
	let mut out = [[0; 2 * CONV_CHANNELS]; 2];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[0][2 * c] = kernel[0][c] as i16;
		out[0][2 * c + 1] = kernel[1][c] as i16;
		out[1][2 * c] = kernel[2][c] as i16;
		c += 1;
	}
	Aligned(out)
}
/// `[pair][2 * c + s] = weight[c][2 * pair + s]`
const fn pointwise_table(weight: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS]) -> Aligned<[[i16; 2 * CONV_CHANNELS]; CONV_CHANNELS / 2]> {
	let mut out = [[0; 2 * CONV_CHANNELS]; CONV_CHANNELS / 2];
	let mut i = 0;
	while i < CONV_CHANNELS / 2 {
		let mut l = 0;
		while l < 2 * CONV_CHANNELS {
			out[i][l] = weight[l / 2][2 * i + l % 2] as i16;
			l += 1;
		}
		i += 1;
	}
	Aligned(out)
}
/// `[pair][block][2 * j + s] = gate[block * 16 + j][2 * pair + s]`
const fn gate_table<const IN: usize, const PAIRS: usize>(gate: &[Weight]) -> Aligned<[[[i8; 2 * BLOCK]; GATE_BLOCKS]; PAIRS]> {
	let mut out = [[[0; 2 * BLOCK]; GATE_BLOCKS]; PAIRS];
	let mut i = 0;
	while i < PAIRS {
		let mut block = 0;
		while block < GATE_BLOCKS {
			let mut l = 0;
			while l < 2 * BLOCK {
				out[i][block][l] = gate[(block * BLOCK + l / 2) * IN + 2 * i + l % 2] as i8;
				l += 1;
			}
			block += 1;
		}
		i += 1;
	}
	Aligned(out)
}
const fn hidden_table<const IN: usize>(weight: &[Weight]) -> Aligned<[[i8; IN]; HIDDEN]> {
	let mut out = [[0; IN]; HIDDEN];
	let mut i = 0;
	while i < HIDDEN * IN {
		out[i / IN][i % IN] = weight[i] as i8;
		i += 1;
	}
	Aligned(out)
}
/// `vpermt2w` indices selecting `[a[S..32], b[0..S]]`
const fn shift_idx<const S: usize>() -> Aligned<[i16; 32]> {
	let mut out = [0; 32];
	let mut i = 0;
	while i < 32 {
		out[i] = (i + S) as i16;
		i += 1;
	}
	Aligned(out)
}

static SHIFT1: Aligned<[i16; 32]> = shift_idx::<1>();
static SHIFT2: Aligned<[i16; 32]> = shift_idx::<2>();
static INTERLEAVE16: Aligned<[i16; 32]> = {
	let mut out = [0; 32];
	let mut i = 0;
	while i < 16 {
		out[2 * i] = i as i16;
		out[2 * i + 1] = 32 + i as i16;
		i += 1;
	}
	Aligned(out)
};
static POOL_PAIRS: Aligned<[i16; 32]> = {
	let mut out = [0; 32];
	let mut i = 0;
	while i < 16 {
		out[2 * i] = 2 * i as i16;
		out[2 * i + 1] = 32 + 2 * i as i16;
		i += 1;
	}
	Aligned(out)
};

static LAYER1_PAIRS: Aligned<[i16; 2 * CONV_CHANNELS]> = {
	let mut out = [0; 2 * CONV_CHANNELS];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[2 * c] = LAYER1_WEIGHT_SPLIT.0[c] as i16;
		out[2 * c + 1] = LAYER1_WEIGHT_SPLIT.1[c] as i16;
		c += 1;
	}
	Aligned(out)
};
static LAYER1_BIAS_Q22: Aligned<[i32; CONV_CHANNELS]> = bias_q22(LAYER1_BIAS);
static LAYER2_DEPTHWISE: Aligned<[[i16; 2 * CONV_CHANNELS]; 2]> = depthwise_table(LAYER2_KERNEL);
static LAYER2_POINTWISE: Aligned<[[i16; 2 * CONV_CHANNELS]; CONV_CHANNELS / 2]> = pointwise_table(LAYER2_WEIGHT);
static LAYER2_BIAS_Q15: Aligned<[i16; CONV_CHANNELS]> = {
	let mut out = [0; CONV_CHANNELS];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[c] = (LAYER2_BIAS[c] as i16) << 8;
		c += 1;
	}
	Aligned(out)
};
static LAYER3_DEPTHWISE: Aligned<[[i16; 2 * CONV_CHANNELS]; 2]> = depthwise_table(LAYER3_KERNEL);
static LAYER3_POINTWISE: Aligned<[[i16; 2 * CONV_CHANNELS]; CONV_CHANNELS / 2]> = pointwise_table(LAYER3_WEIGHT);

static RNN1_GATES: Aligned<[[[i8; 2 * BLOCK]; GATE_BLOCKS]; RNN1_IN / 2]> = gate_table::<RNN1_IN, { RNN1_IN / 2 }>(RNN1_GATE);
static RNN1_HIDDEN: Aligned<[[i8; RNN1_IN]; HIDDEN]> = hidden_table(RNN1_WEIGHT);
static RNN1_U16: Aligned<[i16; HIDDEN]> = widen(RNN1_U);
static RNN1_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN1_RATE);
static RNN2_GATES: Aligned<[[[i8; 2 * BLOCK]; GATE_BLOCKS]; HIDDEN / 2]> = gate_table::<HIDDEN, { HIDDEN / 2 }>(RNN2_GATE);
static RNN2_HIDDEN: Aligned<[[i8; HIDDEN]; HIDDEN]> = hidden_table(RNN2_WEIGHT);
static RNN2_U16: Aligned<[i16; HIDDEN]> = widen(RNN2_U);
static RNN2_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN2_RATE);

static HEAD1: Aligned<[[[i8; 2 * BLOCK]; HEAD_BLOCKS]; HIDDEN]> = {
	let mut out = [[[0; 2 * BLOCK]; HEAD_BLOCKS]; HIDDEN];
	let mut i = 0;
	while i < HIDDEN {
		let mut block = 0;
		while block < HEAD_BLOCKS {
			let mut l = 0;
			while l < 2 * BLOCK {
				out[i][block][l] = HEAD1_WEIGHT[(2 * i + l % 2) * HEAD_HIDDEN + block * BLOCK + l / 2] as i8;
				l += 1;
			}
			block += 1;
		}
		i += 1;
	}
	Aligned(out)
};
static HEAD1_BIAS_Q22: Aligned<[i32; HEAD_HIDDEN]> = bias_q22(HEAD1_BIAS);
static HEAD2: Aligned<[i32; HEAD_HIDDEN]> = {
	let mut out = [0; HEAD_HIDDEN];
	let mut i = 0;
	while i < HEAD_HIDDEN {
		out[i] = HEAD2_WEIGHT[i] as i32;
		i += 1;
	}
	Aligned(out)
};

pub struct AVX512Predictor {
	state: CommonState
}

impl AVX512Predictor {
	pub const fn new() -> Self {
		Self { state: CommonState::new() }
	}
}

impl Predictor for AVX512Predictor {
	fn reset(&mut self) {
		self.state.reset();
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		#[target_feature(enable = "avx512f,avx512bw")]
		fn predict_inner(state: &mut CommonState, features: [i32; N_MELS * CONTEXT_FRAMES]) -> Score {
			unsafe {
				let layer1 = input_layer1(&features);
				let layer2 = input_layer2(&layer1);
				let layer3 = input_layer3(&layer2);

				let (state1, state2) = state.0.split_at_mut(HIDDEN);
				let (state1, state2): (&mut [i16; HIDDEN], &mut [i16; HIDDEN]) = (state1.try_into().unwrap(), state2.try_into().unwrap());
				hru::<RNN1_IN, { RNN1_IN / 2 }>(&layer3.0, state1, &RNN1_GATES.0, &RNN1_HIDDEN.0, &RNN1_U16.0, &RNN1_RATE32.0);
				hru::<HIDDEN, { HIDDEN / 2 }>(state1, state2, &RNN2_GATES.0, &RNN2_HIDDEN.0, &RNN2_U16.0, &RNN2_RATE32.0);

				output(&state.0)
			}
		}
		unsafe { predict_inner(&mut self.state, features.try_into().unwrap()) }
	}
}

#[inline(always)]
unsafe fn input_layer1(features: &[i32; N_MELS * CONTEXT_FRAMES]) -> [__m256i; LAYER1_COLS + 2] {
	const ROW_LEN: usize = N_MELS - 2;
	const ROW_BLOCKS: usize = ROW_LEN.div_ceil(32);
	unsafe {
		let zero = _mm512_setzero_si512();
		let (shift1, shift2) = (load(&SHIFT1.0), load(&SHIFT2.0));
		#[inline(always)]
		unsafe fn shift(shifts: (__m512i, __m512i), s: usize, a: __m512i, next: __m512i) -> __m512i {
			unsafe {
				match s {
					0 => a,
					1 => _mm512_permutex2var_epi16(a, shifts.0, next),
					_ => _mm512_permutex2var_epi16(a, shifts.1, next)
				}
			}
		}
		let shifts = (shift1, shift2);

		let input: [[__m512i; ROW_BLOCKS + 1]; CONTEXT_FRAMES] = array_from_fn!(CONTEXT_FRAMES, |kh| {
			let p = features.as_ptr().add(kh * N_MELS);
			let lo = _mm512_cvtsepi32_epi16(_mm512_loadu_si512(p.cast()));
			let hi = _mm512_cvtsepi32_epi16(_mm512_loadu_si512(p.add(16).cast()));
			let tail = _mm512_cvtsepi32_epi16(_mm512_maskz_loadu_epi32(((1u32 << (N_MELS - 32)) - 1) as u16, p.add(32)));
			[_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi), _mm512_zextsi256_si512(tail), zero]
		});

		let mut row = [zero; ROW_BLOCKS + 1];
		for blk in 0..ROW_BLOCKS {
			let (mut lo, mut hi) = (zero, zero);
			for t in (0..9).step_by(2) {
				let a = shift(shifts, t % 3, input[t / 3][blk], input[t / 3][blk + 1]);
				let b = if t + 1 < 9 {
					shift(shifts, (t + 1) % 3, input[(t + 1) / 3][blk], input[(t + 1) / 3][blk + 1])
				} else {
					zero
				};
				let k = (LAYER1_KERNEL[t] as i16 as u16 as u32 | (if t + 1 < 9 { LAYER1_KERNEL[t + 1] as i16 as u16 as u32 } else { 0 }) << 16) as i32;
				let k = _mm512_set1_epi32(k);
				lo = dpwssd(lo, _mm512_unpacklo_epi16(a, b), k);
				hi = dpwssd(hi, _mm512_unpackhi_epi16(a, b), k);
			}
			// unpacklo/hi and packs both work within 128-bit lanes, so this restores the original order
			row[blk] = _mm512_packs_epi32(_mm512_srai_epi32::<7>(lo), _mm512_srai_epi32::<7>(hi));
		}

		// max/min pool as (max, min) pairs for the even positions so they can be fed straight into madd
		let pool_pairs = load(&POOL_PAIRS.0);
		let mut pooled = Aligned([0i32; ROW_BLOCKS * 16]);
		for blk in 0..ROW_BLOCKS {
			let (a, b, c) = (row[blk], shift(shifts, 1, row[blk], row[blk + 1]), shift(shifts, 2, row[blk], row[blk + 1]));
			let max = _mm512_max_epi16(_mm512_max_epi16(a, b), c);
			let min = _mm512_min_epi16(_mm512_min_epi16(a, b), c);
			_mm512_store_si512(pooled.0.as_mut_ptr().add(blk * 16).cast(), _mm512_permutex2var_epi16(max, pool_pairs, min));
		}

		let (w, bias) = (load(&LAYER1_PAIRS.0), load(&LAYER1_BIAS_Q22.0));
		let mut out = [_mm256_setzero_si256(); LAYER1_COLS + 2];
		for q in 0..LAYER1_COLS {
			let acc = dpwssd(bias, _mm512_set1_epi32(pooled.0[q]), w);
			out[q + 1] = _mm256_max_epi16(narrow::<7>(acc), _mm256_setzero_si256());
		}
		out
	}
}

#[inline(always)]
unsafe fn depthwise<const N_OUT: usize>(input: &[__m256i], kernel: &[[i16; 2 * CONV_CHANNELS]; 2]) -> [__m256i; N_OUT] {
	unsafe {
		let (k01, k2) = (load(&kernel[0]), load(&kernel[1]));
		let interleave = load(&INTERLEAVE16.0);
		array_from_fn!(N_OUT, |ox| {
			let (x0, x1, x2) = (input[ox * 2], input[ox * 2 + 1], input[ox * 2 + 2]);
			let x01 = _mm512_permutex2var_epi16(_mm512_castsi256_si512(x0), interleave, _mm512_castsi256_si512(x1));
			// the sign-extended upper halves are multiplied by zero
			let acc = _mm512_madd_epi16(_mm512_cvtepi16_epi32(x2), k2);
			narrow::<7>(dpwssd(acc, x01, k01))
		})
	}
}

#[inline(always)]
unsafe fn pointwise(x: __m256i, table: &[[i16; 2 * CONV_CHANNELS]; CONV_CHANNELS / 2]) -> __m256i {
	unsafe {
		let x = _mm512_castsi256_si512(x);
		let mut acc = _mm512_setzero_si512();
		macro_rules! unroll {
			($($i:literal)*) => {$(
				acc = dpwssd(acc, _mm512_permutexvar_epi32(_mm512_set1_epi32($i), x), load(&table[$i]));
			)*};
		}
		unroll!(0 1 2 3 4 5 6 7);
		narrow::<7>(acc)
	}
}

#[inline(always)]
unsafe fn input_layer2(input: &[__m256i; LAYER1_COLS + 2]) -> [__m256i; LAYER2_COLS + 2] {
	unsafe {
		let dw = depthwise::<LAYER2_COLS>(input, &LAYER2_DEPTHWISE.0);
		let bias = _mm256_load_si256(LAYER2_BIAS_Q15.0.as_ptr().cast());
		let mut out = [_mm256_setzero_si256(); LAYER2_COLS + 2];
		for (dw, out) in dw.iter().zip(&mut out[1..=LAYER2_COLS]) {
			*out = _mm256_max_epi16(_mm256_adds_epi16(pointwise(*dw, &LAYER2_POINTWISE.0), bias), _mm256_setzero_si256());
		}
		out
	}
}

#[inline(always)]
unsafe fn input_layer3(input: &[__m256i; LAYER2_COLS + 2]) -> Aligned<[i16; RNN1_IN]> {
	unsafe {
		let dw = depthwise::<LAYER3_COLS>(input, &LAYER3_DEPTHWISE.0);
		let mut out = Aligned([0; RNN1_IN]);
		for (i, dw) in dw.iter().enumerate() {
			_mm256_storeu_si256(out.0.as_mut_ptr().add(i * CONV_CHANNELS).cast(), pointwise(*dw, &LAYER3_POINTWISE.0));
		}
		out
	}
}

#[inline(always)]
unsafe fn matvec32<const PAIRS: usize>(x: &[i16], weights: &[[[i8; 2 * BLOCK]; GATE_BLOCKS]; PAIRS]) -> [__m512i; GATE_BLOCKS] {
	unsafe {
		let mut acc = [_mm512_setzero_si512(); GATE_BLOCKS];
		for (i, w) in weights.iter().enumerate() {
			let x = _mm512_set1_epi32(x.as_ptr().add(i * 2).cast::<i32>().read_unaligned());
			for (acc, w) in acc.iter_mut().zip(w) {
				*acc = dpwssd(*acc, x, _mm512_cvtepi8_epi16(_mm256_load_si256(w.as_ptr().cast())));
			}
		}
		acc
	}
}

#[inline(always)]
unsafe fn hru<const IN: usize, const PAIRS: usize>(
	features: &[i16; IN],
	h: &mut [i16; HIDDEN],
	gate_weights: &[[[i8; 2 * BLOCK]; GATE_BLOCKS]; PAIRS],
	hidden_weights: &[[i8; IN]; HIDDEN],
	u: &[i16; HIDDEN],
	rate: &[i32; N_GATES]
) {
	const MAX_CHUNKS: usize = RNN1_IN.div_ceil(32);
	unsafe {
		let acc = matvec32(features, gate_weights);

		let mut gates = Aligned([0i32; N_GATES]);
		let mut open = 0u32;
		for (b, acc) in acc.iter().enumerate() {
			let r = _mm512_madd_epi16(_mm512_loadu_si512(h.as_ptr().add(b * 32).cast()), _mm512_loadu_si512(u.as_ptr().add(b * 32).cast()));
			let z = relu_q15::<5>(_mm512_add_epi32(*acc, r));
			// z is in 0..=32767 so its upper i16 halves are zero, and `madd` acts as a 32-bit multiply
			let g = _mm512_srai_epi32::<15>(_mm512_madd_epi16(z, load16x32(rate, b)));
			_mm512_store_si512(gates.0.as_mut_ptr().add(b * 16).cast(), g);
			open |= (_mm512_test_epi32_mask(g, g) as u32) << (b * 16);
		}

		// the last chunk may only be half full (IN = 80)
		let x: [__m512i; MAX_CHUNKS] = array_from_fn!(MAX_CHUNKS, |k| {
			if k * 32 + 32 <= IN {
				_mm512_loadu_si512(features.as_ptr().add(k * 32).cast())
			} else if k * 32 < IN {
				_mm512_zextsi256_si512(_mm256_loadu_si256(features.as_ptr().add(k * 32).cast()))
			} else {
				_mm512_setzero_si512()
			}
		});
		#[inline(always)]
		unsafe fn dot<const IN: usize>(x: &[__m512i; MAX_CHUNKS], row: &[i8; IN]) -> i32 {
			unsafe {
				let mut acc = _mm512_setzero_si512();
				for (k, x) in x.iter().enumerate().take(IN.div_ceil(32)) {
					let w = if k * 32 + 32 <= IN {
						_mm256_loadu_si256(row.as_ptr().add(k * 32).cast())
					} else {
						_mm256_zextsi128_si256(_mm_loadu_si128(row.as_ptr().add(k * 32).cast()))
					};
					acc = dpwssd(acc, *x, _mm512_cvtepi8_epi16(w));
				}
				_mm512_reduce_add_epi32(acc)
			}
		}
		while open != 0 {
			let i = open.trailing_zeros() as usize;
			open &= open - 1;

			let g = gates.0[i];
			for j in i * 2..i * 2 + 2 {
				let n = (dot(&x, &hidden_weights[j]) >> 7).clamp(-32768, 32767);
				let hj = h[j] as i32;
				h[j] = (hj + ((g * (n - hj)) >> 15)).clamp(-32768, 32767) as i16;
			}
		}
	}
}

#[inline(always)]
unsafe fn output(state: &[i16; 2 * HIDDEN]) -> Score {
	unsafe {
		let acc = matvec32(state, &HEAD1.0);
		let mut sum = _mm512_setzero_si512();
		for (b, acc) in acc.iter().enumerate() {
			let hidden = relu_q15::<7>(_mm512_add_epi32(*acc, load16x32(&HEAD1_BIAS_Q22.0, b)));
			// again, hidden's upper halves are zero
			sum = dpwssd(sum, hidden, load16x32(&HEAD2.0, b));
		}
		Score(_mm512_reduce_add_epi32(sum) + ((HEAD2_BIAS as i32) << 15))
	}
}

#[inline(always)]
unsafe fn load<T>(p: &T) -> __m512i {
	unsafe { _mm512_load_si512((p as *const T).cast()) }
}
#[inline(always)]
unsafe fn load16x32(p: &[i32], block: usize) -> __m512i {
	unsafe { _mm512_load_si512(p.as_ptr().add(block * 16).cast()) }
}
#[inline(always)]
unsafe fn dpwssd(acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
	unsafe {
		if cfg!(target_feature = "avx512vnni") {
			_mm512_dpwssd_epi32(acc, a, b)
		} else {
			_mm512_add_epi32(acc, _mm512_madd_epi16(a, b))
		}
	}
}
#[inline(always)]
unsafe fn narrow<const SHIFT: u32>(x: __m512i) -> __m256i {
	unsafe { _mm512_cvtsepi32_epi16(_mm512_srai_epi32::<SHIFT>(x)) }
}
#[inline(always)]
unsafe fn relu_q15<const SHIFT: u32>(x: __m512i) -> __m512i {
	unsafe { _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32::<SHIFT>(x), _mm512_setzero_si512()), _mm512_set1_epi32(32767)) }
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(all(target_feature = "avx512f", target_feature = "avx512bw"))]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::AVX512Predictor::new);
	}
}
