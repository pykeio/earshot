use super::*;
use crate::{portable_simd::v128, util::array_from_fn};

const BLOCK: usize = 4;
const GATE_BLOCKS: usize = N_GATES / BLOCK;
const HEAD_BLOCKS: usize = HEAD_HIDDEN / BLOCK;
const _: () = assert!(GATE_BLOCKS == HEAD_BLOCKS); // head reuses the gates matrix-vector layout

#[repr(C, align(16))]
struct Aligned<T>(T);

type Column<V> = [V; CONV_CHANNELS / 8];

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
const fn kernel16(kernel: &[[Weight; CONV_CHANNELS]; 3]) -> Aligned<[[i16; CONV_CHANNELS]; 3]> {
	let mut out = [[0; CONV_CHANNELS]; 3];
	let mut i = 0;
	while i < 3 * CONV_CHANNELS {
		out[i / CONV_CHANNELS][i % CONV_CHANNELS] = kernel[i / CONV_CHANNELS][i % CONV_CHANNELS] as i16;
		i += 1;
	}
	Aligned(out)
}
/// `[pair][quarter][2 * j + s] = weight[4 * quarter + j][2 * pair + s]`
const fn pointwise_table(weight: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS]) -> Aligned<[[[i16; 8]; 4]; CONV_CHANNELS / 2]> {
	let mut out = [[[0; 8]; 4]; CONV_CHANNELS / 2];
	let mut i = 0;
	while i < CONV_CHANNELS / 2 {
		let mut l = 0;
		while l < CONV_CHANNELS * 2 {
			let (quarter, j, s) = (l / 8, l % 8 / 2, l % 2);
			out[i][quarter][l % 8] = weight[4 * quarter + j][2 * i + s] as i16;
			l += 1;
		}
		i += 1;
	}
	Aligned(out)
}
/// `[pair][block][2 * j + s] = gate[block * 4 + j][2 * pair + s]`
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

static LAYER1_PAIRS: Aligned<[[i16; 8]; 4]> = {
	let mut out = [[0; 8]; 4];
	let mut c = 0;
	while c < CONV_CHANNELS {
		out[c / 4][2 * (c % 4)] = LAYER1_WEIGHT_SPLIT.0[c] as i16;
		out[c / 4][2 * (c % 4) + 1] = LAYER1_WEIGHT_SPLIT.1[c] as i16;
		c += 1;
	}
	Aligned(out)
};
static LAYER1_BIAS_Q22: Aligned<[i32; CONV_CHANNELS]> = bias_q22(LAYER1_BIAS);
static LAYER2_KERNEL16: Aligned<[[i16; CONV_CHANNELS]; 3]> = kernel16(LAYER2_KERNEL);
static LAYER2_PAIRS: Aligned<[[[i16; 8]; 4]; CONV_CHANNELS / 2]> = pointwise_table(LAYER2_WEIGHT);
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
static LAYER3_PAIRS: Aligned<[[[i16; 8]; 4]; CONV_CHANNELS / 2]> = pointwise_table(LAYER3_WEIGHT);

static RNN1_GATES: Aligned<[[[i8; 2 * BLOCK]; GATE_BLOCKS]; RNN1_IN / 2]> = gate_table::<RNN1_IN, { RNN1_IN / 2 }>(RNN1_GATE);
static RNN1_HIDDEN: Aligned<[[i8; RNN1_IN]; HIDDEN]> = hidden_table(RNN1_WEIGHT);
static RNN1_U16: Aligned<[i16; HIDDEN]> = widen(RNN1_U);
static RNN1_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN1_RATE);
static RNN2_GATES: Aligned<[[[i8; 2 * BLOCK]; GATE_BLOCKS]; HIDDEN / 2]> = gate_table::<HIDDEN, { HIDDEN / 2 }>(RNN2_GATE);
static RNN2_HIDDEN: Aligned<[[i8; HIDDEN]; HIDDEN]> = hidden_table(RNN2_WEIGHT);
static RNN2_U16: Aligned<[i16; HIDDEN]> = widen(RNN2_U);
static RNN2_RATE32: Aligned<[i32; N_GATES]> = widen32(RNN2_RATE);

/// `[pair][block][2 * j + s] = head[2 * pair + s][block * 4 + j]`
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

#[inline(always)]
pub(crate) unsafe fn predict<V: v128>(state: &mut CommonState, features: &[i32; N_MELS * CONTEXT_FRAMES]) -> Score {
	unsafe {
		let layer1 = input_layer1::<V>(features);
		let layer2 = input_layer2::<V>(&layer1);
		let layer3 = input_layer3::<V>(&layer2);

		let (state1, state2) = state.0.split_at_mut(HIDDEN);
		let (state1, state2): (&mut [i16; HIDDEN], &mut [i16; HIDDEN]) = (state1.try_into().unwrap(), state2.try_into().unwrap());
		hru::<V, RNN1_IN, { RNN1_IN / 2 }>(&layer3.0, state1, &RNN1_GATES.0, &RNN1_HIDDEN.0, &RNN1_U16.0, &RNN1_RATE32.0);
		hru::<V, HIDDEN, { HIDDEN / 2 }>(state1, state2, &RNN2_GATES.0, &RNN2_HIDDEN.0, &RNN2_U16.0, &RNN2_RATE32.0);

		output::<V>(&state.0)
	}
}

#[inline(always)]
unsafe fn input_layer1<V: v128>(features: &[i32; N_MELS * CONTEXT_FRAMES]) -> [Column<V>; LAYER1_COLS + 2] {
	const ROW_LEN: usize = N_MELS - 2;
	const ROW_BLOCKS: usize = ROW_LEN.div_ceil(8);
	unsafe {
		let zero = V::zero();

		let input: [[V; ROW_BLOCKS + 1]; CONTEXT_FRAMES] = array_from_fn!(CONTEXT_FRAMES, |kh| {
			array_from_fn!(ROW_BLOCKS + 1, |b| {
				if b * 8 < N_MELS {
					let p = features.as_ptr().add(kh * N_MELS + b * 8);
					V::narrow(V::load(p.cast()), V::load(p.add(4).cast()))
				} else {
					zero
				}
			})
		});

		// depthwise conv
		#[inline(always)]
		unsafe fn tap<V: v128>(input: &[[V; ROW_BLOCKS + 1]; CONTEXT_FRAMES], blk: usize, t: usize) -> V {
			let (a, next) = (input[t / 3][blk], input[t / 3][blk + 1]);
			unsafe {
				match t % 3 {
					0 => a,
					1 => a.shift1(next),
					_ => a.shift2(next)
				}
			}
		}
		let mut row = [zero; ROW_BLOCKS + 1];
		for blk in 0..ROW_BLOCKS {
			let (mut lo, mut hi) = (zero, zero);
			for t in (0..9).step_by(2) {
				let (a, b) = (tap(&input, blk, t), if t + 1 < 9 { tap(&input, blk, t + 1) } else { zero });
				let k = transmute::<[i16; 2], i32>([LAYER1_KERNEL[t] as i16, if t + 1 < 9 { LAYER1_KERNEL[t + 1] as i16 } else { 0 }]);
				let k = V::splat32(k);
				lo = lo.add32(a.unpacklo16(b).madd(k));
				hi = hi.add32(a.unpackhi16(b).madd(k));
			}
			row[blk] = narrow::<V, 7>(lo, hi);
		}

		// max/min pool interleaved as (max, min) pairs so they can be fed straight into madd
		let mut pooled = Aligned([0i32; ROW_BLOCKS * 8]);
		for blk in 0..ROW_BLOCKS {
			let (a, next) = (row[blk], row[blk + 1]);
			let (b, c) = (a.shift1(next), a.shift2(next));
			let max = a.max16(b).max16(c);
			let min = a.min16(b).min16(c);
			max.unpacklo16(min).store(pooled.0.as_mut_ptr().add(blk * 8).cast());
			max.unpackhi16(min).store(pooled.0.as_mut_ptr().add(blk * 8 + 4).cast());
		}

		let w: [V; 4] = array_from_fn!(4, |i| ld(&LAYER1_PAIRS.0[i]));
		let bias: [V; 4] = array_from_fn!(4, |i| ld32(&LAYER1_BIAS_Q22.0, i * 4));
		let mut out = [[zero; 2]; LAYER1_COLS + 2];
		for q in 0..LAYER1_COLS {
			let x = V::splat32(pooled.0[q * 2]);
			let acc: [V; 4] = array_from_fn!(4, |i| x.madd(w[i]).add32(bias[i]));
			out[q + 1] = [narrow::<V, 7>(acc[0], acc[1]).max16(zero), narrow::<V, 7>(acc[2], acc[3]).max16(zero)];
		}
		out
	}
}

#[inline(always)]
unsafe fn depthwise<V: v128, const N_OUT: usize>(input: &[Column<V>], kernel: &[[i16; CONV_CHANNELS]; 3]) -> [Column<V>; N_OUT] {
	unsafe {
		let zero = V::zero();
		let k: [[V; 4]; 2] = array_from_fn!(2, |h| {
			let (k0, k1, k2) = (V::load(kernel[0].as_ptr().add(h * 8)), V::load(kernel[1].as_ptr().add(h * 8)), V::load(kernel[2].as_ptr().add(h * 8)));
			[k0.unpacklo16(k1), k0.unpackhi16(k1), k2.unpacklo16(zero), k2.unpackhi16(zero)]
		});
		array_from_fn!(N_OUT, |ox| {
			array_from_fn!(CONV_CHANNELS / 8, |h| {
				let (x0, x1, x2) = (input[ox * 2][h], input[ox * 2 + 1][h], input[ox * 2 + 2][h]);
				let [k01_lo, k01_hi, k2_lo, k2_hi] = k[h];
				let lo = x0.unpacklo16(x1).madd(k01_lo).add32(x2.unpacklo16(zero).madd(k2_lo));
				let hi = x0.unpackhi16(x1).madd(k01_hi).add32(x2.unpackhi16(zero).madd(k2_hi));
				narrow::<V, 7>(lo, hi)
			})
		})
	}
}

#[inline(always)]
unsafe fn pointwise<V: v128>(x: &Column<V>, table: &[[[i16; 8]; 4]; CONV_CHANNELS / 2]) -> Column<V> {
	unsafe {
		let mut acc = [V::zero(); 4];
		macro_rules! unroll {
			($($i:literal)*) => {$(
				let pair = x[$i / 4].broadcast32::<{ $i % 4 }>();
				for (q, acc) in acc.iter_mut().enumerate() {
					*acc = acc.add32(pair.madd(ld(&table[$i][q])));
				}
			)*};
		}
		unroll!(0 1 2 3 4 5 6 7);
		[narrow::<V, 7>(acc[0], acc[1]), narrow::<V, 7>(acc[2], acc[3])]
	}
}

#[inline(always)]
unsafe fn input_layer2<V: v128>(input: &[Column<V>; LAYER1_COLS + 2]) -> [Column<V>; LAYER2_COLS + 2] {
	unsafe {
		let zero = V::zero();
		let dw = depthwise::<V, LAYER2_COLS>(input, &LAYER2_KERNEL16.0);
		let bias: Column<V> = [V::load(LAYER2_BIAS_Q15.0.as_ptr()), V::load(LAYER2_BIAS_Q15.0.as_ptr().add(8))];
		let mut out = [[zero; 2]; LAYER2_COLS + 2];
		for (dw, out) in dw.iter().zip(&mut out[1..=LAYER2_COLS]) {
			let x = pointwise(dw, &LAYER2_PAIRS.0);
			*out = [x[0].adds16(bias[0]).max16(zero), x[1].adds16(bias[1]).max16(zero)];
		}
		out
	}
}

#[inline(always)]
unsafe fn input_layer3<V: v128>(input: &[Column<V>; LAYER2_COLS + 2]) -> Aligned<[i16; RNN1_IN]> {
	unsafe {
		let dw = depthwise::<V, LAYER3_COLS>(input, &LAYER3_KERNEL16.0);
		let mut out = Aligned([0; RNN1_IN]);
		for (i, dw) in dw.iter().enumerate() {
			let x = pointwise(dw, &LAYER3_PAIRS.0);
			x[0].store(out.0.as_mut_ptr().add(i * CONV_CHANNELS));
			x[1].store(out.0.as_mut_ptr().add(i * CONV_CHANNELS + 8));
		}
		out
	}
}

#[inline(always)]
unsafe fn matvec32<V: v128, const PAIRS: usize>(x: &[i16], weights: &[[[i8; 2 * BLOCK]; GATE_BLOCKS]; PAIRS]) -> [V; GATE_BLOCKS] {
	unsafe {
		let mut acc = [V::zero(); GATE_BLOCKS];
		for (i, w) in weights.iter().enumerate() {
			let x = V::splat32(x.as_ptr().add(i * 2).cast::<i32>().read_unaligned());
			for (acc, w) in acc.iter_mut().zip(w) {
				*acc = acc.add32(x.madd(V::load_i8(w.as_ptr())));
			}
		}
		acc
	}
}

#[inline(always)]
unsafe fn hru<V: v128, const IN: usize, const PAIRS: usize>(
	features: &[i16; IN],
	h: &mut [i16; HIDDEN],
	gate_weights: &[[[i8; 2 * BLOCK]; GATE_BLOCKS]; PAIRS],
	hidden_weights: &[[i8; IN]; HIDDEN],
	u: &[i16; HIDDEN],
	rate: &[i32; N_GATES]
) {
	const MAX_CHUNKS: usize = RNN1_IN / 8;
	unsafe {
		let acc = matvec32::<V, PAIRS>(features, gate_weights);

		let mut gates = Aligned([0i32; N_GATES]);
		let mut open = 0u32;
		for (b, acc) in acc.iter().enumerate() {
			let r = V::load(h.as_ptr().add(b * 8)).madd(V::load(u.as_ptr().add(b * 8)));
			let z = acc.add32(r).srai32::<5>().clamp32_q15();
			// z is in 0..=32767 so its upper i16 halves are zero, and `madd` acts as a 32-bit multiply
			let g = z.madd(ld32(rate, b * 4)).srai32::<15>();
			g.store(gates.0.as_mut_ptr().add(b * 4).cast());
			open |= g.nonzero32() << (b * 4);
		}

		let x: [V; MAX_CHUNKS] = array_from_fn!(MAX_CHUNKS, |k| if k < IN / 8 { V::load(features.as_ptr().add(k * 8)) } else { V::zero() });
		#[inline(always)]
		unsafe fn dot<V: v128, const IN: usize>(x: &[V; MAX_CHUNKS], row: &[i8; IN]) -> i32 {
			unsafe {
				let mut acc = V::zero();
				for (k, x) in x.iter().enumerate().take(IN / 8) {
					acc = acc.add32(x.madd(V::load_i8(row.as_ptr().add(k * 8))));
				}
				acc.hsum32()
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
unsafe fn output<V: v128>(state: &[i16; 2 * HIDDEN]) -> Score {
	unsafe {
		let acc = matvec32::<V, HIDDEN>(state, &HEAD1.0);
		let mut sum = V::zero();
		for (b, acc) in acc.iter().enumerate() {
			let hidden = acc.add32(ld32(&HEAD1_BIAS_Q22.0, b * 4)).srai32::<7>().clamp32_q15();
			// again, hidden's upper halves are zero
			sum = sum.add32(hidden.madd(ld32(&HEAD2.0, b * 4)));
		}
		Score(sum.hsum32() + ((HEAD2_BIAS as i32) << 15))
	}
}

#[inline(always)]
unsafe fn ld<V: v128, T>(p: &T) -> V {
	unsafe { V::load((p as *const T).cast()) }
}
#[inline(always)]
unsafe fn ld32<V: v128>(p: &[i32], i: usize) -> V {
	unsafe { V::load(p.as_ptr().add(i).cast()) }
}
#[inline(always)]
unsafe fn narrow<V: v128, const SHIFT: i32>(lo: V, hi: V) -> V {
	unsafe { V::narrow(lo.srai32::<SHIFT>(), hi.srai32::<SHIFT>()) }
}
