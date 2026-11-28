use core::arch::aarch64::*;

use super::*;
use crate::util::array_from_fn;

#[repr(C, align(16))]
struct Aligned<T>(T);

type Column = [int16x8_t; CONV_CHANNELS / 8];

const fn widen<const N: usize>(x: &[Weight; N]) -> Aligned<[i16; N]> {
	let mut out = [0; N];
	let mut i = 0;
	while i < N {
		out[i] = x[i] as i16;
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
const fn kernel16(kernel: &[[Weight; CONV_CHANNELS]; 3]) -> Aligned<[[i16; CONV_CHANNELS]; 3]> {
	let mut out = [[0; CONV_CHANNELS]; 3];
	let mut i = 0;
	while i < 3 * CONV_CHANNELS {
		out[i / CONV_CHANNELS][i % CONV_CHANNELS] = kernel[i / CONV_CHANNELS][i % CONV_CHANNELS] as i16;
		i += 1;
	}
	Aligned(out)
}
/// `[in][out]`
const fn pointwise_table(weight: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS]) -> Aligned<[[i16; CONV_CHANNELS]; CONV_CHANNELS]> {
	let mut out = [[0; CONV_CHANNELS]; CONV_CHANNELS];
	let mut i = 0;
	while i < CONV_CHANNELS * CONV_CHANNELS {
		let (c_in, c_out) = (i / CONV_CHANNELS, i % CONV_CHANNELS);
		out[c_in][c_out] = weight[c_out][c_in] as i16;
		i += 1;
	}
	Aligned(out)
}
/// `[in][gate]`
const fn gate_table<const IN: usize>(gate: &[Weight]) -> Aligned<[[i8; N_GATES]; IN]> {
	let mut out = [[0; N_GATES]; IN];
	let mut i = 0;
	while i < IN * N_GATES {
		let (x, g) = (i / N_GATES, i % N_GATES);
		out[x][g] = gate[g * IN + x] as i8;
		i += 1;
	}
	Aligned(out)
}

static LAYER1_W_POS: Aligned<[i16; CONV_CHANNELS]> = widen(&LAYER1_WEIGHT_SPLIT.0);
static LAYER1_W_NEG: Aligned<[i16; CONV_CHANNELS]> = widen(&LAYER1_WEIGHT_SPLIT.1);
static LAYER1_BIAS_Q22: Aligned<[i32; CONV_CHANNELS]> = bias_q22(LAYER1_BIAS);
static LAYER2_KERNEL16: Aligned<[[i16; CONV_CHANNELS]; 3]> = kernel16(LAYER2_KERNEL);
static LAYER2_POINTWISE: Aligned<[[i16; CONV_CHANNELS]; CONV_CHANNELS]> = pointwise_table(LAYER2_WEIGHT);
static LAYER2_BIAS_Q15: Aligned<[i16; CONV_CHANNELS]> = {
	let mut out = [0; CONV_CHANNELS];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[c] = (LAYER2_BIAS[c] as i16) << 8;
		c += 1;
	}
	Aligned(out)
};
static LAYER3_KERNEL16: Aligned<[[i16; CONV_CHANNELS]; 3]> = kernel16(LAYER3_KERNEL);
static LAYER3_POINTWISE: Aligned<[[i16; CONV_CHANNELS]; CONV_CHANNELS]> = pointwise_table(LAYER3_WEIGHT);

static RNN1_GATES: Aligned<[[i8; N_GATES]; RNN1_IN]> = gate_table(RNN1_GATE);
static RNN1_U16: Aligned<[i16; HIDDEN]> = widen(RNN1_U);
static RNN2_GATES: Aligned<[[i8; N_GATES]; HIDDEN]> = gate_table(RNN2_GATE);
static RNN2_U16: Aligned<[i16; HIDDEN]> = widen(RNN2_U);

static HEAD1_BIAS_Q22: Aligned<[i32; HEAD_HIDDEN]> = bias_q22(HEAD1_BIAS);
static HEAD2_16: Aligned<[i16; HEAD_HIDDEN]> = widen(HEAD2_WEIGHT);

pub struct NEONPredictor {
	state: CommonState
}

impl NEONPredictor {
	pub const fn new() -> Self {
		Self { state: CommonState::new() }
	}
}

impl Predictor for NEONPredictor {
	fn reset(&mut self) {
		self.state.reset();
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], _buffer: &mut [i16]) -> Score {
		#[target_feature(enable = "neon")]
		fn predict_inner(state: &mut CommonState, features: [i32; N_MELS * CONTEXT_FRAMES]) -> Score {
			unsafe { predict(state, &features) }
		}
		unsafe { predict_inner(&mut self.state, features.try_into().unwrap()) }
	}
}

#[inline(always)]
unsafe fn predict(state: &mut CommonState, features: &[i32; N_MELS * CONTEXT_FRAMES]) -> Score {
	unsafe {
		let layer1 = input_layer1(features);
		let layer2 = input_layer2(&layer1);
		let layer3 = input_layer3(&layer2);

		let (state1, state2) = state.0.split_at_mut(HIDDEN);
		let (state1, state2): (&mut [i16; HIDDEN], &mut [i16; HIDDEN]) = (state1.try_into().unwrap(), state2.try_into().unwrap());
		hru::<RNN1_IN>(&layer3.0, state1, &RNN1_GATES.0, RNN1_WEIGHT, &RNN1_U16.0, RNN1_RATE);
		hru::<HIDDEN>(state1, state2, &RNN2_GATES.0, RNN2_WEIGHT, &RNN2_U16.0, RNN2_RATE);

		output(&state.0)
	}
}

#[inline(always)]
unsafe fn narrow<const SHIFT: i32>(lo: int32x4_t, hi: int32x4_t) -> int16x8_t {
	unsafe { vqshrn_high_n_s32::<SHIFT>(vqshrn_n_s32::<SHIFT>(lo), hi) }
}

#[inline(always)]
unsafe fn input_layer1(features: &[i32; N_MELS * CONTEXT_FRAMES]) -> [Column; LAYER1_COLS + 2] {
	const ROW_LEN: usize = N_MELS - 2;
	const ROW_BLOCKS: usize = ROW_LEN.div_ceil(8);

	unsafe {
		let zero = vdupq_n_s16(0);

		let input: [[int16x8_t; ROW_BLOCKS + 1]; CONTEXT_FRAMES] = array_from_fn!(CONTEXT_FRAMES, |kh| {
			array_from_fn!(ROW_BLOCKS + 1, |b| {
				if b * 8 < N_MELS {
					let p = features.as_ptr().add(kh * N_MELS + b * 8);
					vqmovn_high_s32(vqmovn_s32(vld1q_s32(p)), vld1q_s32(p.add(4)))
				} else {
					zero
				}
			})
		});

		// depthwise conv
		let mut row = [zero; ROW_BLOCKS + 1];
		for blk in 0..ROW_BLOCKS {
			let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
			for t in 0..9 {
				let (a, next) = (input[t / 3][blk], input[t / 3][blk + 1]);
				let x = match t % 3 {
					0 => a,
					1 => vextq_s16::<1>(a, next),
					_ => vextq_s16::<2>(a, next)
				};
				let k = LAYER1_KERNEL[t] as i16;
				lo = vmlal_n_s16(lo, vget_low_s16(x), k);
				hi = vmlal_high_n_s16(hi, x, k);
			}
			row[blk] = narrow::<7>(lo, hi);
		}

		// max/min pool
		let mut max = Aligned([0i16; ROW_BLOCKS * 8]);
		let mut min = Aligned([0i16; ROW_BLOCKS * 8]);
		for blk in 0..ROW_BLOCKS {
			let (a, next) = (row[blk], row[blk + 1]);
			let (b, c) = (vextq_s16::<1>(a, next), vextq_s16::<2>(a, next));
			vst1q_s16(max.0.as_mut_ptr().add(blk * 8), vmaxq_s16(vmaxq_s16(a, b), c));
			vst1q_s16(min.0.as_mut_ptr().add(blk * 8), vminq_s16(vminq_s16(a, b), c));
		}

		let w_pos: Column = [vld1q_s16(LAYER1_W_POS.0.as_ptr()), vld1q_s16(LAYER1_W_POS.0.as_ptr().add(8))];
		let w_neg: Column = [vld1q_s16(LAYER1_W_NEG.0.as_ptr()), vld1q_s16(LAYER1_W_NEG.0.as_ptr().add(8))];
		let bias: [int32x4_t; 4] = array_from_fn!(4, |i| vld1q_s32(LAYER1_BIAS_Q22.0.as_ptr().add(i * 4)));
		let mut out = [[zero; 2]; LAYER1_COLS + 2];
		for q in 0..LAYER1_COLS {
			let (max, min) = (max.0[q * 2], min.0[q * 2]);
			out[q + 1] = array_from_fn!(CONV_CHANNELS / 8, |h| {
				let lo = vmlal_n_s16(vmlal_n_s16(bias[h * 2], vget_low_s16(w_pos[h]), max), vget_low_s16(w_neg[h]), min);
				let hi = vmlal_high_n_s16(vmlal_high_n_s16(bias[h * 2 + 1], w_pos[h], max), w_neg[h], min);
				vmaxq_s16(narrow::<7>(lo, hi), zero)
			});
		}
		out
	}
}

#[inline(always)]
unsafe fn depthwise<const N_OUT: usize>(input: &[Column], kernel: &[[i16; CONV_CHANNELS]; 3]) -> [Column; N_OUT] {
	unsafe {
		let k: [Column; 3] = array_from_fn!(3, |i| [vld1q_s16(kernel[i].as_ptr()), vld1q_s16(kernel[i].as_ptr().add(8))]);
		array_from_fn!(N_OUT, |ox| {
			array_from_fn!(CONV_CHANNELS / 8, |h| {
				let (x0, x1, x2) = (input[ox * 2][h], input[ox * 2 + 1][h], input[ox * 2 + 2][h]);
				let lo = vmull_s16(vget_low_s16(x0), vget_low_s16(k[0][h]));
				let lo = vmlal_s16(lo, vget_low_s16(x1), vget_low_s16(k[1][h]));
				let lo = vmlal_s16(lo, vget_low_s16(x2), vget_low_s16(k[2][h]));
				let hi = vmull_high_s16(x0, k[0][h]);
				let hi = vmlal_high_s16(hi, x1, k[1][h]);
				let hi = vmlal_high_s16(hi, x2, k[2][h]);
				narrow::<7>(lo, hi)
			})
		})
	}
}

#[inline(always)]
unsafe fn pointwise(x: &Column, table: &[[i16; CONV_CHANNELS]; CONV_CHANNELS]) -> Column {
	unsafe {
		let mut acc = [vdupq_n_s32(0); 4];
		macro_rules! unroll {
			($($c:literal)*) => {$(
				let w0 = vld1q_s16(table[$c].as_ptr());
				let w1 = vld1q_s16(table[$c].as_ptr().add(8));
				let xc = x[$c / 8];
				acc[0] = vmlal_laneq_s16::<{ $c % 8 }>(acc[0], vget_low_s16(w0), xc);
				acc[1] = vmlal_high_laneq_s16::<{ $c % 8 }>(acc[1], w0, xc);
				acc[2] = vmlal_laneq_s16::<{ $c % 8 }>(acc[2], vget_low_s16(w1), xc);
				acc[3] = vmlal_high_laneq_s16::<{ $c % 8 }>(acc[3], w1, xc);
			)*};
		}
		unroll!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
		[narrow::<7>(acc[0], acc[1]), narrow::<7>(acc[2], acc[3])]
	}
}

#[inline(always)]
unsafe fn input_layer2(input: &[Column; LAYER1_COLS + 2]) -> [Column; LAYER2_COLS + 2] {
	unsafe {
		let zero = vdupq_n_s16(0);
		let dw = depthwise::<LAYER2_COLS>(input, &LAYER2_KERNEL16.0);
		let bias: Column = [vld1q_s16(LAYER2_BIAS_Q15.0.as_ptr()), vld1q_s16(LAYER2_BIAS_Q15.0.as_ptr().add(8))];
		let mut out = [[zero; 2]; LAYER2_COLS + 2];
		for (dw, out) in dw.iter().zip(&mut out[1..=LAYER2_COLS]) {
			let x = pointwise(dw, &LAYER2_POINTWISE.0);
			*out = [vmaxq_s16(vqaddq_s16(x[0], bias[0]), zero), vmaxq_s16(vqaddq_s16(x[1], bias[1]), zero)];
		}
		out
	}
}

#[inline(always)]
unsafe fn input_layer3(input: &[Column; LAYER2_COLS + 2]) -> Aligned<[i16; RNN1_IN]> {
	unsafe {
		let dw = depthwise::<LAYER3_COLS>(input, &LAYER3_KERNEL16.0);
		let mut out = Aligned([0; RNN1_IN]);
		for (i, dw) in dw.iter().enumerate() {
			let x = pointwise(dw, &LAYER3_POINTWISE.0);
			vst1q_s16(out.0.as_mut_ptr().add(i * CONV_CHANNELS), x[0]);
			vst1q_s16(out.0.as_mut_ptr().add(i * CONV_CHANNELS + 8), x[1]);
		}
		out
	}
}

#[inline(always)]
unsafe fn matvec32(x: &[i16], w: &[[i8; 32]]) -> [int32x4_t; 8] {
	unsafe {
		let mut acc = [vdupq_n_s32(0); 8];
		for (&x, w) in x.iter().zip(w) {
			let (w0, w1) = (vld1q_s8(w.as_ptr()), vld1q_s8(w.as_ptr().add(16)));
			let w = [vmovl_s8(vget_low_s8(w0)), vmovl_high_s8(w0), vmovl_s8(vget_low_s8(w1)), vmovl_high_s8(w1)];
			for (i, w) in w.iter().enumerate() {
				acc[i * 2] = vmlal_n_s16(acc[i * 2], vget_low_s16(*w), x);
				acc[i * 2 + 1] = vmlal_high_n_s16(acc[i * 2 + 1], *w, x);
			}
		}
		acc
	}
}

#[inline(always)]
unsafe fn hru<const IN: usize>(
	features: &[i16; IN],
	h: &mut [i16; HIDDEN],
	gate_weights: &[[i8; N_GATES]; IN],
	hidden_weights: &[Weight],
	u: &[i16; HIDDEN],
	rate: &[i16; N_GATES]
) {
	const MAX_CHUNKS: usize = RNN1_IN / 8;
	unsafe {
		let acc = matvec32(features, gate_weights);

		let mut gates = Aligned([0i16; N_GATES]);
		let mut open = 0u32;
		let bits = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
		for b in 0..N_GATES / 8 {
			// r = h[2g] * u[2g] + h[2g + 1] * u[2g + 1] for gates 8b..8b+8
			let r: [int32x4_t; 2] = array_from_fn!(2, |i| {
				let (h, u) = (vld1q_s16(h.as_ptr().add(b * 16 + i * 8)), vld1q_s16(u.as_ptr().add(b * 16 + i * 8)));
				vpaddq_s32(vmull_s16(vget_low_s16(h), vget_low_s16(u)), vmull_high_s16(h, u))
			});
			let z = narrow::<5>(vaddq_s32(acc[b * 2], r[0]), vaddq_s32(acc[b * 2 + 1], r[1]));
			let z = vmaxq_s16(z, vdupq_n_s16(0));
			// z >= 0, so the doubling multiply never saturates, and (2 * z * r) >> 16 == (z * r) >> 15
			let g = vqdmulhq_s16(z, vld1q_s16(rate.as_ptr().add(b * 8)));
			vst1q_s16(gates.0.as_mut_ptr().add(b * 8), g);
			open |= (vaddvq_u16(vandq_u16(vtstq_s16(g, g), bits)) as u32) << (b * 8);
		}

		let x: [int16x8_t; MAX_CHUNKS] = array_from_fn!(MAX_CHUNKS, |k| if k < IN / 8 { vld1q_s16(features.as_ptr().add(k * 8)) } else { vdupq_n_s16(0) });
		#[inline(always)]
		unsafe fn dot<const IN: usize>(x: &[int16x8_t; MAX_CHUNKS], row: *const i8) -> i32 {
			unsafe {
				let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
				for k in 0..IN / 16 {
					let w = vld1q_s8(row.add(k * 16));
					let (lo, hi) = (vmovl_s8(vget_low_s8(w)), vmovl_high_s8(w));
					a = vmlal_s16(a, vget_low_s16(lo), vget_low_s16(x[k * 2]));
					b = vmlal_high_s16(b, lo, x[k * 2]);
					a = vmlal_s16(a, vget_low_s16(hi), vget_low_s16(x[k * 2 + 1]));
					b = vmlal_high_s16(b, hi, x[k * 2 + 1]);
				}
				vaddvq_s32(vaddq_s32(a, b))
			}
		}
		while open != 0 {
			let i = open.trailing_zeros() as usize;
			open &= open - 1;

			let g = gates.0[i] as i32;
			for j in i * 2..i * 2 + 2 {
				let n = (dot::<IN>(&x, hidden_weights.as_ptr().add(j * IN).cast()) >> 7).clamp(-32768, 32767);
				let hj = h[j] as i32;
				h[j] = (hj + ((g * (n - hj)) >> 15)).clamp(-32768, 32767) as i16;
			}
		}
	}
}

#[inline(always)]
unsafe fn output(state: &[i16; 2 * HIDDEN]) -> Score {
	unsafe {
		let head1: &[[i8; HEAD_HIDDEN]; 2 * HIDDEN] = &*HEAD1_WEIGHT.as_ptr().cast();
		let acc = matvec32(state, head1);
		let mut sum = vdupq_n_s32(0);
		for (b, acc) in acc.iter().enumerate() {
			let hidden = vqshrn_n_s32::<7>(vaddq_s32(*acc, vld1q_s32(HEAD1_BIAS_Q22.0.as_ptr().add(b * 4))));
			let hidden = vmax_s16(hidden, vdup_n_s16(0));
			sum = vmlal_s16(sum, hidden, vld1_s16(HEAD2_16.0.as_ptr().add(b * 4)));
		}
		Score(vaddvq_s32(sum) + ((HEAD2_BIAS as i32) << 15))
	}
}

#[cfg(test)]
mod tests {
	#[test]
	#[cfg(target_feature = "neon")]
	fn test_matches_scalar() {
		crate::test_util::assert_predictor_matches_scalar(super::NEONPredictor::new);
	}
}
