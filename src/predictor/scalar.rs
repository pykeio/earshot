use core::hint::black_box;

use super::*;
use crate::Score;

const INITIAL_HEAD: [i32; HEAD_HIDDEN] = {
	let mut out = [0; HEAD_HIDDEN];
	let mut k = 0;
	while k < HIDDEN * 2 {
		let mut j = 0;
		while j < HEAD_HIDDEN {
			out[j] += INITIAL_STATE[k] as i32 * HEAD1_WEIGHT[k * HEAD_HIDDEN + j] as i32;
			j += 1;
		}
		k += 1;
	}
	out
};

pub struct ScalarPredictor {
	state: CommonState,
	head: [i32; HEAD_HIDDEN]
}

impl ScalarPredictor {
	pub const fn new() -> Self {
		Self {
			state: CommonState::new(),
			head: INITIAL_HEAD
		}
	}
}

impl Predictor for ScalarPredictor {
	fn reset(&mut self) {
		self.state.reset();
		self.head = INITIAL_HEAD;
	}

	fn normalize(&self, features: &mut [i32]) {
		normalize(features);
	}

	fn predict(&mut self, features: &[i32], buffer: &mut [i16]) -> Score {
		fn take_columns<const N: usize>(buffer: &mut [i16]) -> (&mut [[i16; CONV_CHANNELS]; N], &mut [i16]) {
			let (cols, rest) = buffer.split_at_mut(N * CONV_CHANNELS);
			(unsafe { &mut *cols.as_mut_ptr().cast::<[[i16; CONV_CHANNELS]; N]>() }, rest)
		}

		let (layer1_out, buffer) = take_columns::<{ LAYER1_COLS + 2 }>(buffer);
		let (layer2_out, _) = take_columns::<{ LAYER2_COLS + 2 }>(buffer);
		let mut layer3_out = [0; RNN1_IN];

		input_layer1(features.try_into().unwrap(), layer1_out);
		input_layer2(layer1_out, layer2_out);
		input_layer3(layer2_out, &mut layer3_out);

		let (state1, state2) = self.state.0.split_at_mut(HIDDEN);
		let (state1, state2): (&mut [i16; HIDDEN], &mut [i16; HIDDEN]) = (state1.try_into().unwrap(), state2.try_into().unwrap());
		let (head1, head2) = HEAD1_WEIGHT.split_at(HIDDEN * HEAD_HIDDEN);
		hru(&layer3_out, state1, RNN1_WEIGHT, RNN1_GATE, RNN1_U, RNN1_RATE, head1, &mut self.head);
		hru(state1, state2, RNN2_WEIGHT, RNN2_GATE, RNN2_U, RNN2_RATE, head2, &mut self.head);

		output(&self.head)
	}
}

fn input_layer1(features: &[i32; 120], output: &mut [[i16; CONV_CHANNELS]; LAYER1_COLS + 2]) {
	const KERNEL_SIZE: usize = 3;
	const POOL_KERNEL_SIZE: usize = 3;
	const POOL_STRIDE: usize = 2;
	const DEPTHWISE_NUM_FEATURES: usize = (N_MELS - KERNEL_SIZE) / 1 + 1;
	const {
		assert!((CONTEXT_FRAMES - KERNEL_SIZE) / 1 + 1 == 1);
		const POOLED_NUM_FEATURES: usize = (DEPTHWISE_NUM_FEATURES - POOL_KERNEL_SIZE) / POOL_STRIDE + 1;
		assert!(POOLED_NUM_FEATURES == LAYER1_COLS);
	};

	// features are clamped to i16 after norm; i16 muls seem to be universally faster
	let features: [i16; CONTEXT_FRAMES * N_MELS] = features.map(|x| x as i16);

	// for some reason, layer 1 in particular hates constant folding, so we have to black_box everything...
	let (kernel, (w_pos, w_neg), bias) = (black_box(LAYER1_KERNEL), black_box(&LAYER1_WEIGHT_SPLIT), black_box(LAYER1_BIAS));

	// depthwise conv
	let mut row = [0i32; DEPTHWISE_NUM_FEATURES];
	for kh in 0..KERNEL_SIZE {
		for kw in 0..KERNEL_SIZE {
			let k = kernel[(kh * KERNEL_SIZE) + kw] as i32;
			let input = &features[(kh * N_MELS) + kw..][..DEPTHWISE_NUM_FEATURES];
			for (sum, x) in row.iter_mut().zip(input) {
				*sum += *x as i32 * k; // Q15 * Q7 = Q22
			}
		}
	}
	let row: [i16; DEPTHWISE_NUM_FEATURES] = row.map(|x| (x >> 7).clamp(-32768, 32767) as i16); // Q22 -> Q15

	// pre-pad
	output[0] = [0; CONV_CHANNELS];
	output[LAYER1_COLS + 1] = [0; CONV_CHANNELS];
	for (q, out) in output[1..=LAYER1_COLS].iter_mut().enumerate() {
		let window = &row[q * POOL_STRIDE..][..POOL_KERNEL_SIZE];
		let max = window[0].max(window[1]).max(window[2]) as i32;
		let min = window[0].min(window[1]).min(window[2]) as i32;
		for c in 0..CONV_CHANNELS {
			// for each channel, either `w_pos` or `w_neg` are zero
			let o = (w_pos[c] as i32 * max + w_neg[c] as i32 * min) + ((bias[c] as i32) << 15); // Q15 * Q7 = Q22
			out[c] = (o >> 7).clamp(0, 32767) as i16; // Q22 -> Q15 + ReLU
		}
	}
}

#[inline(always)]
fn depthwise<const N_OUT: usize>(input: &[[i16; CONV_CHANNELS]], kernel: &[[Weight; CONV_CHANNELS]; 3]) -> [[i16; CONV_CHANNELS]; N_OUT] {
	let mut dw = [[0i32; CONV_CHANNELS]; N_OUT];
	for (ox, dw) in dw.iter_mut().enumerate() {
		for kw in 0..3 {
			let x = &input[ox * 2 + kw];
			for c in 0..CONV_CHANNELS {
				dw[c] += x[c] as i32 * kernel[kw][c] as i32; // Q15 * Q7 = Q22
			}
		}
	}
	dw.map(|col| col.map(|x| (x >> 7).clamp(-32768, 32767) as i16)) // Q22 -> Q15
}

#[inline(always)]
fn dot<const N: usize>(a: &[i16; N], b: &[Weight]) -> i32 {
	let b: &[Weight; N] = b[..N].try_into().unwrap();
	a.iter().zip(b).map(|(&a, &b)| a as i32 * b as i32).sum()
}

#[inline(always)]
fn pointwise(x: &[i16; CONV_CHANNELS], weight: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS]) -> [i16; CONV_CHANNELS] {
	weight.map(|w| (dot(x, &w) >> 7).clamp(-32768, 32767) as i16) // Q15 * Q7 = you get the point by now
}

fn input_layer2(input: &[[i16; CONV_CHANNELS]; LAYER1_COLS + 2], output: &mut [[i16; CONV_CHANNELS]; LAYER2_COLS + 2]) {
	output[0] = [0; CONV_CHANNELS];
	output[LAYER2_COLS + 1] = [0; CONV_CHANNELS];
	let dw = depthwise::<LAYER2_COLS>(input, &LAYER2_KERNEL);
	for (dw, out) in dw.iter().zip(&mut output[1..=LAYER2_COLS]) {
		let ic = pointwise(dw, LAYER2_WEIGHT);
		for oc in 0..CONV_CHANNELS {
			out[oc] = (ic[oc] as i32 + ((LAYER2_BIAS[oc] as i32) << 8)).clamp(0, 32767) as i16; // ReLU
		}
	}
}

fn input_layer3(input: &[[i16; CONV_CHANNELS]; LAYER2_COLS + 2], output: &mut [i16; RNN1_IN]) {
	let dw = depthwise::<LAYER3_COLS>(input, &LAYER3_KERNEL);
	for (dw, out) in dw.iter().zip(output.chunks_exact_mut(CONV_CHANNELS)) {
		// note: transposed, no ReLU or bias
		out.copy_from_slice(&pointwise(dw, LAYER3_WEIGHT));
	}
}

fn hru<const IN_DIM: usize>(
	features: &[i16; IN_DIM],
	h: &mut [i16; HIDDEN],
	weight: &[Weight],
	gate_weight: &[Weight],
	u: &[Weight; HIDDEN],
	rate: &[i16; N_GATES],
	head_weight: &[Weight],
	head: &mut [i32; HEAD_HIDDEN]
) {
	// HRU:
	// z_t = G@x_t + U * h_t-1
	// g_t = R * sigmoid(z_t)                  for fixed point sigmoid is clamp(4x, 0, 1)
	// h_t = (1 - g_t) * h_t-1 + g_t * H@x_t
	//     = h_t-1 + (g_t * (H@x_t - h_t-1))   to avoid 64 bit mul

	// only need to update hiddens if their gates aren't closed
	let mut gates = [0; N_GATES];
	let mut open = [0u8; N_GATES];
	let mut n_open = 0;
	for i in 0..N_GATES {
		let r = h[i * 2] as i32 * u[i * 2] as i32 + h[i * 2 + 1] as i32 * u[i * 2 + 1] as i32;
		let z = ((dot(features, &gate_weight[i * IN_DIM..]) + r) >> 5).clamp(0, 32767); // Q22 -> Q15 (mul'd by 4)
		let g = (z * rate[i] as i32) >> 15; // Q15 * Q15 = Q30 -> Q15

		gates[i] = g as i16;
		open[n_open] = i as u8;
		n_open += (g != 0) as usize; // no branching!
	}

	for &i in &open[..n_open] {
		let g = gates[i as usize] as i32;
		for i in i as usize * 2..i as usize * 2 + 2 {
			let n = (dot(features, &weight[i * IN_DIM..]) >> 7).clamp(-32768, 32767);
			let hi = h[i] as i32;
			let y = (hi as i32 + ((g * (n - hi)) >> 15)).clamp(-32768, 32767);
			h[i] = y as i16;

			// head only needs to reaccumulate hidden states that changed (note this hurts perf in SIMD)
			let delta = y - hi;
			for (acc, &w) in head.iter_mut().zip(&head_weight[i * HEAD_HIDDEN..][..HEAD_HIDDEN]) {
				*acc += w as i32 * delta;
			}
		}
	}
}

fn output(head: &[i32; HEAD_HIDDEN]) -> Score {
	let mut out = (HEAD2_BIAS as i32) << 15;
	for j in 0..HEAD_HIDDEN {
		let hidden = ((head[j] + ((HEAD1_BIAS[j] as i32) << 15)) >> 7).clamp(0, 32767); // ReLU
		out += hidden * HEAD2_WEIGHT[j] as i32;
	}
	Score(out)
}
