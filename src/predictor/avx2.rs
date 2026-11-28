#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::*;
use crate::util::array_from_fn;

const GATE_BLOCKS: usize = N_GATES / 8;
const HEAD_BLOCKS: usize = HEAD_HIDDEN / 8;
const _: () = assert!(GATE_BLOCKS == HEAD_BLOCKS); // head reuses the gates matrix-vector layout

#[repr(C, align(32))]
struct Aligned<T>(T);

const fn packed_idx(half: usize, lane: usize) -> usize {
	(lane / 4) * 8 + half * 4 + lane % 4
}
const fn pointwise_table(weight: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS]) -> Aligned<[[[i16; 16]; 2]; CONV_CHANNELS / 2]> {
	let mut out = [[[0; 16]; 2]; CONV_CHANNELS / 2];
	let mut i = 0;
	while i < CONV_CHANNELS / 2 {
		let mut half = 0;
		while half < 2 {
			let mut l = 0;
			while l < 8 {
				let oc = packed_idx(half, l);
				out[i][half][2 * l] = weight[oc][2 * i] as i16;
				out[i][half][2 * l + 1] = weight[oc][2 * i + 1] as i16;
				l += 1;
			}
			half += 1;
		}
		i += 1;
	}
	Aligned(out)
}
const fn gate_table<const IN: usize, const PAIRS: usize>(gate: &[Weight]) -> Aligned<[[[i8; 16]; GATE_BLOCKS]; PAIRS]> {
	let mut out = [[[0; 16]; GATE_BLOCKS]; PAIRS];
	let mut i = 0;
	while i < PAIRS {
		let mut block = 0;
		while block < GATE_BLOCKS {
			let mut l = 0;
			while l < 16 {
				out[i][block][l] = gate[(block * 8 + l / 2) * IN + 2 * i + l % 2] as i8;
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

static LAYER1_PAIRS: Aligned<[[i16; 16]; 2]> = {
	let mut out = [[0; 16]; 2];
	let mut half = 0;
	while half < 2 {
		let mut l = 0;
		while l < 8 {
			let c = packed_idx(half, l);
			out[half][2 * l] = LAYER1_WEIGHT_SPLIT.0[c];
			out[half][2 * l + 1] = LAYER1_WEIGHT_SPLIT.1[c];
			l += 1;
		}
		half += 1;
	}
	Aligned(out)
};
static LAYER1_BIAS_Q22: Aligned<[[i32; 8]; 2]> = {
	let mut out = [[0; 8]; 2];
	let mut half = 0;
	while half < 2 {
		let mut l = 0;
		while l < 8 {
			out[half][l] = (LAYER1_BIAS[packed_idx(half, l)] as i32) << 15;
			l += 1;
		}
		half += 1;
	}
	Aligned(out)
};
static LAYER2_PAIRS: Aligned<[[[i16; 16]; 2]; CONV_CHANNELS / 2]> = pointwise_table(LAYER2_WEIGHT);
static LAYER2_BIAS_Q15: Aligned<[i16; CONV_CHANNELS]> = {
	let mut out = [0; CONV_CHANNELS];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[c] = LAYER2_BIAS[c] << 8;
		c += 1;
	}
	Aligned(out)
};
static LAYER3_PAIRS: Aligned<[[[i16; 16]; 2]; CONV_CHANNELS / 2]> = pointwise_table(LAYER3_WEIGHT);

static RNN1_GATES: Aligned<[[[i8; 16]; GATE_BLOCKS]; RNN1_IN / 2]> = gate_table::<RNN1_IN, { RNN1_IN / 2 }>(RNN1_GATE);
static RNN1_HIDDEN: Aligned<[[i8; RNN1_IN]; HIDDEN]> = hidden_table(RNN1_WEIGHT);
static RNN1_U16: Aligned<[i16; HIDDEN]> = widen(RNN1_U);
static RNN1_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN1_RATE);
static RNN2_GATES: Aligned<[[[i8; 16]; GATE_BLOCKS]; HIDDEN / 2]> = gate_table::<HIDDEN, { HIDDEN / 2 }>(RNN2_GATE);
static RNN2_HIDDEN: Aligned<[[i8; HIDDEN]; HIDDEN]> = hidden_table(RNN2_WEIGHT);
static RNN2_U16: Aligned<[i16; HIDDEN]> = widen(RNN2_U);
static RNN2_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN2_RATE);

static HEAD1: Aligned<[[[i8; 16]; HEAD_BLOCKS]; HIDDEN]> = {
	let mut out = [[[0; 16]; HEAD_BLOCKS]; HIDDEN];
	let mut i = 0;
	while i < HIDDEN {
		let mut block = 0;
		while block < HEAD_BLOCKS {
			let mut l = 0;
			while l < 16 {
				out[i][block][l] = HEAD1_WEIGHT[(2 * i + l % 2) * HEAD_HIDDEN + block * 8 + l / 2] as i8;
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

pub struct AVX2Predictor {
	state: [i16; 2 * HIDDEN]
}

impl AVX2Predictor {
	pub const fn new() -> Self {
		Self { state: INITIAL_STATE }
	}
}

impl Predictor for AVX2Predictor {
	fn reset(&mut self) {
		self.state = INITIAL_STATE;
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		#[target_feature(enable = "avx2")]
		unsafe fn predict_inner(state: &mut [i16; 2 * HIDDEN], features: &[i32; N_MELS * CONTEXT_FRAMES]) -> Score {
			unsafe {
				let layer1 = input_layer1(features);
				let layer2 = input_layer2(&layer1);
				let layer3 = input_layer3(&layer2);

				let (state1, state2) = state.split_at_mut(HIDDEN);
				let (state1, state2): (&mut [i16; HIDDEN], &mut [i16; HIDDEN]) = (state1.try_into().unwrap(), state2.try_into().unwrap());
				hru::<RNN1_IN, { RNN1_IN / 2 }>(&layer3.0, state1, &RNN1_GATES.0, &RNN1_HIDDEN.0, &RNN1_U16.0, &RNN1_RATE32.0);
				hru::<HIDDEN, { HIDDEN / 2 }>(state1, state2, &RNN2_GATES.0, &RNN2_HIDDEN.0, &RNN2_U16.0, &RNN2_RATE32.0);

				output(state)
			}
		}
		unsafe { predict_inner(&mut self.state, features.try_into().unwrap()) }
	}
}

#[inline(always)]
unsafe fn input_layer1(features: &[i32; N_MELS * CONTEXT_FRAMES]) -> [__m256i; LAYER1_COLS + 2] {
	const ROW_LEN: usize = N_MELS - 2;
	const ROW_BLOCKS: usize = ROW_LEN.div_ceil(16);
	unsafe {
		let zero = _mm256_setzero_si256();

		#[inline(always)]
		unsafe fn ld(features: &[i32; N_MELS * CONTEXT_FRAMES], kh: usize, m: usize) -> __m256i {
			if m * 8 < N_MELS {
				unsafe { _mm256_loadu_si256(features.as_ptr().add(kh * N_MELS + m * 8).cast()) }
			} else {
				unsafe { _mm256_setzero_si256() }
			}
		}
		let input: [[__m256i; ROW_BLOCKS + 1]; CONTEXT_FRAMES] = array_from_fn!(CONTEXT_FRAMES, |kh| {
			array_from_fn!(ROW_BLOCKS + 1, |b| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(
				ld(features, kh, b * 2),
				ld(features, kh, b * 2 + 1)
			)))
		});

		#[inline(always)]
		unsafe fn tap(input: &[[__m256i; ROW_BLOCKS + 1]; CONTEXT_FRAMES], blk: usize, t: usize) -> __m256i {
			let (a, next) = (input[t / 3][blk], input[t / 3][blk + 1]);
			unsafe {
				match t % 3 {
					0 => a,
					1 => shift::<2>(a, next),
					_ => shift::<4>(a, next)
				}
			}
		}
		let mut row = [zero; ROW_BLOCKS + 1];
		for blk in 0..ROW_BLOCKS {
			let (mut lo, mut hi) = (zero, zero);
			for t in (0..9).step_by(2) {
				let (a, b) = (tap(&input, blk, t), if t + 1 < 9 { tap(&input, blk, t + 1) } else { zero });
				let k = (LAYER1_KERNEL[t] as u16 as u32 | (if t + 1 < 9 { LAYER1_KERNEL[t + 1] as u16 as u32 } else { 0 }) << 16) as i32;
				let k = _mm256_set1_epi32(k);
				lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k));
				hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k));
			}
			row[blk] = narrow::<7>(lo, hi);
		}

		let mut pooled = Aligned([0u32; ROW_BLOCKS * 16]);
		for blk in 0..ROW_BLOCKS {
			let (a, b, c) = (row[blk], shift::<2>(row[blk], row[blk + 1]), shift::<4>(row[blk], row[blk + 1]));
			let max = _mm256_max_epi16(_mm256_max_epi16(a, b), c);
			let min = _mm256_min_epi16(_mm256_min_epi16(a, b), c);
			_mm256_store_si256(pooled.0.as_mut_ptr().add(blk * 16).cast(), _mm256_unpacklo_epi16(max, min));
			_mm256_store_si256(pooled.0.as_mut_ptr().add(blk * 16 + 8).cast(), _mm256_unpackhi_epi16(max, min));
		}

		let (w_lo, w_hi) = (load(&LAYER1_PAIRS.0[0]), load(&LAYER1_PAIRS.0[1]));
		let (b_lo, b_hi) = (load(&LAYER1_BIAS_Q22.0[0]), load(&LAYER1_BIAS_Q22.0[1]));
		let mut out = [_mm256_setzero_si256(); LAYER1_COLS + 2];
		for q in 0..LAYER1_COLS {
			let j = q * 2;
			let (blk, j) = (j / 16, j % 16);
			let idx = blk * 16 + (j % 8 / 4) * 8 + (j / 8) * 4 + j % 4;
			let x = _mm256_set1_epi32(pooled.0[idx] as i32);
			let lo = _mm256_add_epi32(_mm256_madd_epi16(x, w_lo), b_lo);
			let hi = _mm256_add_epi32(_mm256_madd_epi16(x, w_hi), b_hi);
			out[q + 1] = _mm256_max_epi16(narrow::<7>(lo, hi), _mm256_setzero_si256());
		}
		out
	}
}

#[inline(always)]
unsafe fn depthwise<const N_OUT: usize>(input: &[__m256i], kernel: &[[Weight; CONV_CHANNELS]; 3]) -> [__m256i; N_OUT] {
	unsafe {
		let zero = _mm256_setzero_si256();
		let k: [__m256i; 3] = array_from_fn!(3, |i| _mm256_loadu_si256(kernel[i].as_ptr().cast()));
		let (k01_lo, k01_hi) = (_mm256_unpacklo_epi16(k[0], k[1]), _mm256_unpackhi_epi16(k[0], k[1]));
		let (k2_lo, k2_hi) = (_mm256_unpacklo_epi16(k[2], zero), _mm256_unpackhi_epi16(k[2], zero));
		array_from_fn!(N_OUT, |ox| {
			let (x0, x1, x2) = (input[ox * 2], input[ox * 2 + 1], input[ox * 2 + 2]);
			let lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(x0, x1), k01_lo), _mm256_madd_epi16(_mm256_unpacklo_epi16(x2, zero), k2_lo));
			let hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(x0, x1), k01_hi), _mm256_madd_epi16(_mm256_unpackhi_epi16(x2, zero), k2_hi));
			narrow::<7>(lo, hi)
		})
	}
}

#[inline(always)]
unsafe fn input_layer2(input: &[__m256i; LAYER1_COLS + 2]) -> [__m256i; LAYER2_COLS + 2] {
	unsafe {
		let dw = depthwise::<LAYER2_COLS>(input, LAYER2_KERNEL);
		let bias = load(&LAYER2_BIAS_Q15.0);
		let mut out = [_mm256_setzero_si256(); LAYER2_COLS + 2];
		for (dw, out) in dw.iter().zip(&mut out[1..=LAYER2_COLS]) {
			let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
			macro_rules! unroll {
				($($i:literal)*) => {$(
					let x = broadcast32::<$i>(*dw);
					lo = _mm256_add_epi32(lo, _mm256_madd_epi16(x, load(&LAYER2_PAIRS.0[$i][0])));
					hi = _mm256_add_epi32(hi, _mm256_madd_epi16(x, load(&LAYER2_PAIRS.0[$i][1])));
				)*};
			}
			unroll!(0 1 2 3 4 5 6 7);
			*out = _mm256_max_epi16(_mm256_adds_epi16(narrow::<7>(lo, hi), bias), _mm256_setzero_si256());
		}
		out
	}
}

#[inline(always)]
unsafe fn input_layer3(input: &[__m256i; LAYER2_COLS + 2]) -> Aligned<[i16; RNN1_IN]> {
	unsafe {
		let dw = depthwise::<LAYER3_COLS>(input, LAYER3_KERNEL);
		let mut out = Aligned([0; RNN1_IN]);
		for (i, dw) in dw.iter().enumerate() {
			let (mut lo, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
			macro_rules! unroll {
				($($i:literal)*) => {$(
					let x = broadcast32::<$i>(*dw);
					lo = _mm256_add_epi32(lo, _mm256_madd_epi16(x, load(&LAYER3_PAIRS.0[$i][0])));
					hi = _mm256_add_epi32(hi, _mm256_madd_epi16(x, load(&LAYER3_PAIRS.0[$i][1])));
				)*};
			}
			unroll!(0 1 2 3 4 5 6 7);
			_mm256_store_si256(out.0.as_mut_ptr().add(i * CONV_CHANNELS).cast(), narrow::<7>(lo, hi));
		}
		out
	}
}

#[inline(always)]
unsafe fn hru<const IN: usize, const PAIRS: usize>(
	features: &[i16; IN],
	h: &mut [i16; HIDDEN],
	gate_weights: &[[[i8; 16]; GATE_BLOCKS]; PAIRS],
	hidden_weights: &[[i8; IN]; HIDDEN],
	u: &[i16; HIDDEN],
	rate: &[i32; N_GATES]
) {
	const MAX_CHUNKS: usize = RNN1_IN / 16;
	unsafe {
		let zero = _mm256_setzero_si256();

		let acc = matvec32(features, gate_weights);

		let mut gates = Aligned([0i32; N_GATES]);
		let mut open = 0u32;
		for (b, acc) in acc.iter().enumerate() {
			let r = _mm256_madd_epi16(_mm256_loadu_si256(h.as_ptr().add(b * 16).cast()), _mm256_loadu_si256(u.as_ptr().add(b * 16).cast()));
			let z = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32::<5>(_mm256_add_epi32(*acc, r)), zero), _mm256_set1_epi32(32767));
			let g = _mm256_srai_epi32::<15>(_mm256_mullo_epi32(z, load8x32(rate, b)));
			_mm256_store_si256(gates.0.as_mut_ptr().add(b * 8).cast(), g);
			open |= (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(g, zero))) as u32) << (b * 8);
		}

		let x: [__m256i; MAX_CHUNKS] =
			array_from_fn!(MAX_CHUNKS, |k| if k < IN / 16 { _mm256_loadu_si256(features.as_ptr().add(k * 16).cast()) } else { zero });
		#[inline(always)]
		unsafe fn dot<const IN: usize>(x: &[__m256i; MAX_CHUNKS], row: &[i8; IN]) -> __m256i {
			unsafe {
				let mut acc = _mm256_setzero_si256();
				for (k, x) in x.iter().enumerate().take(IN / 16) {
					acc = _mm256_add_epi32(acc, _mm256_madd_epi16(*x, _mm256_cvtepi8_epi16(_mm_load_si128(row.as_ptr().add(k * 16).cast()))));
				}
				acc
			}
		}
		while open != 0 {
			let i = open.trailing_zeros() as usize;
			open &= open - 1;

			let t = _mm256_hadd_epi32(dot(&x, &hidden_weights[i * 2]), dot(&x, &hidden_weights[i * 2 + 1]));
			let t = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
			let t = _mm_hadd_epi32(t, t);

			let h_ptr = h.as_mut_ptr().add(i * 2).cast::<i32>();
			let hv = _mm_cvtepi16_epi32(_mm_cvtsi32_si128(h_ptr.read_unaligned()));
			let n = _mm_min_epi32(_mm_max_epi32(_mm_srai_epi32::<7>(t), _mm_set1_epi32(-32768)), _mm_set1_epi32(32767));
			let g = _mm_set1_epi32(gates.0[i]);
			let y = _mm_add_epi32(hv, _mm_srai_epi32::<15>(_mm_mullo_epi32(g, _mm_sub_epi32(n, hv))));
			h_ptr.write_unaligned(_mm_cvtsi128_si32(_mm_packs_epi32(y, y)));
		}
	}
}

#[inline(always)]
unsafe fn output(state: &[i16; 2 * HIDDEN]) -> Score {
	unsafe {
		let acc = matvec32(state, &HEAD1.0);
		let mut sum = _mm256_setzero_si256();
		for (b, acc) in acc.iter().enumerate() {
			let hidden = _mm256_srai_epi32::<7>(_mm256_add_epi32(*acc, load8x32(&HEAD1_BIAS_Q22.0, b)));
			let hidden = _mm256_min_epi32(_mm256_max_epi32(hidden, _mm256_setzero_si256()), _mm256_set1_epi32(32767));
			sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(hidden, load8x32(&HEAD2.0, b)));
		}
		let acc = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
		let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b01_00_11_10>(acc));
		let acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b10_11_00_01>(acc));
		Score(_mm_cvtsi128_si32(acc) + ((HEAD2_BIAS as i32) << 15))
	}
}

#[inline(always)]
unsafe fn load<T>(p: &T) -> __m256i {
	unsafe { _mm256_load_si256((p as *const T).cast()) }
}
#[inline(always)]
unsafe fn load8x32(p: &[i32], block: usize) -> __m256i {
	unsafe { _mm256_load_si256(p.as_ptr().add(block * 8).cast()) }
}
#[inline(always)]
unsafe fn narrow<const SHIFT: i32>(lo: __m256i, hi: __m256i) -> __m256i {
	unsafe { _mm256_packs_epi32(_mm256_srai_epi32::<SHIFT>(lo), _mm256_srai_epi32::<SHIFT>(hi)) }
}
#[inline(always)]
unsafe fn shift<const BYTES: i32>(a: __m256i, next: __m256i) -> __m256i {
	unsafe { _mm256_alignr_epi8::<BYTES>(_mm256_permute2x128_si256::<0x21>(a, next), a) }
}
#[inline(always)]
unsafe fn broadcast32<const I: i32>(x: __m256i) -> __m256i {
	unsafe { _mm256_permutevar8x32_epi32(x, _mm256_set1_epi32(I)) }
}
#[inline(always)]
unsafe fn matvec32<const PAIRS: usize>(x: &[i16], weights: &[[[i8; 16]; GATE_BLOCKS]; PAIRS]) -> [__m256i; GATE_BLOCKS] {
	unsafe {
		let mut acc = [_mm256_setzero_si256(); GATE_BLOCKS];
		for (i, w) in weights.iter().enumerate() {
			let x = _mm256_set1_epi32(x.as_ptr().add(i * 2).cast::<i32>().read_unaligned());
			for (acc, w) in acc.iter_mut().zip(w) {
				*acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(x, _mm256_cvtepi8_epi16(_mm_load_si128(w.as_ptr().cast()))));
			}
		}
		acc
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "avx2")]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::AVX2Predictor::new);
	}
}
