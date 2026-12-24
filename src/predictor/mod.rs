use core::mem::transmute;

use crate::{CONTEXT_FRAMES, N_MELS, Score, util::Weight};

const CONV_CHANNELS: usize = 16;
const LAYER1_COLS: usize = 18;
const LAYER2_COLS: usize = 9;
const LAYER3_COLS: usize = 5;
const HIDDEN: usize = 64;
const N_GATES: usize = HIDDEN / 2;
const RNN1_IN: usize = LAYER3_COLS * CONV_CHANNELS;
const HEAD_HIDDEN: usize = 32;

const RAW_WEIGHTS: &[u8] = include_bytes!("weights.bin");
const _NUM_WEIGHTS_Q15: usize = 272;
const _NUM_WEIGHTS: usize = RAW_WEIGHTS.len() - _NUM_WEIGHTS_Q15 * 2;
const _: () = assert!(_NUM_WEIGHTS == 18778);

static WEIGHTS_Q15: [i16; _NUM_WEIGHTS_Q15] = {
	let mut weights = [0; _NUM_WEIGHTS_Q15];
	let mut i = 0;
	while i < _NUM_WEIGHTS_Q15 {
		weights[i] = i16::from_le_bytes([RAW_WEIGHTS[i * 2], RAW_WEIGHTS[i * 2 + 1]]);
		i += 1;
	}
	weights
};
static WEIGHTS: [Weight; _NUM_WEIGHTS] = {
	let mut weights = [0; _NUM_WEIGHTS];
	let mut i = 0;
	while i < _NUM_WEIGHTS {
		weights[i] = RAW_WEIGHTS[_NUM_WEIGHTS_Q15 * 2 + i] as i8 as Weight;
		i += 1;
	}
	weights
};

const fn weight<'a, const SIZE: usize>(offset: usize) -> &'a [Weight; SIZE] {
	assert!(offset + SIZE <= _NUM_WEIGHTS);
	unsafe { &*(WEIGHTS.as_ptr().add(offset) as *const [_; SIZE]) }
}
const fn weight_q15<'a, const SIZE: usize>(offset: usize) -> &'a [i16; SIZE] {
	assert!(offset + SIZE <= _NUM_WEIGHTS_Q15);
	unsafe { &*(WEIGHTS_Q15.as_ptr().add(offset) as *const [_; SIZE]) }
}

// Q7
const LAYER1_KERNEL: &[Weight; 9] = weight(0);
const LAYER1_WEIGHT: &[Weight; CONV_CHANNELS] = weight(9);
static LAYER1_WEIGHT_SPLIT: ([Weight; CONV_CHANNELS], [Weight; CONV_CHANNELS]) = {
	let mut out = ([0; CONV_CHANNELS], [0; CONV_CHANNELS]);
	let mut c = 0;
	while c < CONV_CHANNELS {
		let w = LAYER1_WEIGHT[c];
		if w >= 0 {
			out.0[c] = w;
		} else {
			out.1[c] = w;
		}
		c += 1;
	}
	out
};
const LAYER1_BIAS: &[Weight; CONV_CHANNELS] = weight(25);
const LAYER2_KERNEL: &[[Weight; CONV_CHANNELS]; 3] = unsafe { transmute(weight::<{ CONV_CHANNELS * 3 }>(41)) };
const LAYER2_WEIGHT: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS] = unsafe { transmute(weight::<{ CONV_CHANNELS * CONV_CHANNELS }>(89)) };
const LAYER2_BIAS: &[Weight; CONV_CHANNELS] = weight(345);
const LAYER3_KERNEL: &[[Weight; CONV_CHANNELS]; 3] = unsafe { transmute(weight::<{ CONV_CHANNELS * 3 }>(361)) };
const LAYER3_WEIGHT: &[[Weight; CONV_CHANNELS]; CONV_CHANNELS] = unsafe { transmute(weight::<{ CONV_CHANNELS * CONV_CHANNELS }>(409)) };
const RNN1_WEIGHT: &[Weight; HIDDEN * RNN1_IN] = weight(665);
const RNN1_GATE: &[Weight; N_GATES * RNN1_IN] = weight(5785);
const RNN1_U: &[Weight; HIDDEN] = weight(8345);
const RNN2_WEIGHT: &[Weight; HIDDEN * HIDDEN] = weight(8409);
const RNN2_GATE: &[Weight; N_GATES * HIDDEN] = weight(12505);
const RNN2_U: &[Weight; HIDDEN] = weight(14553);
const HEAD1_WEIGHT: &[Weight; 2 * HIDDEN * HEAD_HIDDEN] = weight(14617);
const HEAD1_BIAS: &[Weight; HEAD_HIDDEN] = weight(18713);
const HEAD2_WEIGHT: &[Weight; HEAD_HIDDEN] = weight(18745);
const HEAD2_BIAS: Weight = weight::<1>(18777)[0];

// Q15
const NORM_WEIGHT: &[i16; 40] = weight_q15(0);
const NORM_BIAS: &[i16; 40] = weight_q15(40);
const RNN1_RATE: &[i16; N_GATES] = weight_q15(80);
const RNN1_H0: &[i16; HIDDEN] = weight_q15(112);
const RNN2_RATE: &[i16; N_GATES] = weight_q15(176);
const RNN2_H0: &[i16; HIDDEN] = weight_q15(208);

const INITIAL_STATE: [i16; HIDDEN * 2] = {
	let mut out = [0; HIDDEN * 2];
	let mut i = 0;
	while i < HIDDEN {
		out[i] = RNN1_H0[i];
		out[HIDDEN + i] = RNN2_H0[i];
		i += 1;
	}
	out
};

/// Used by [`Detector`][crate::Detector] to predict the VAD score of a frame based on extracted features.
///
/// # Stability
/// If you wish to implement `Predictor` yourself, note that **the API is unstable and subject to change!**
pub trait Predictor {
	#[doc(hidden)]
	fn reset(&mut self);

	#[doc(hidden)]
	fn normalize(&self, features: &mut [i32]);

	#[doc(hidden)]
	fn predict(&mut self, features: &[i32], buffer: &mut [i16]) -> Score;
}

#[inline(always)]
pub(crate) fn normalize(features: &mut [i32]) {
	for (i, x) in features.iter_mut().enumerate() {
		let w = NORM_WEIGHT[i] as i32;
		// product needs ~38 bits; (x & 0xFFFF) * w + 2^15 is within +-(65535 * 32768 + 2^15) < 2^31
		let y = (*x >> 16) * w + (((*x & 0xFFFF) * w + (1 << 15)) >> 16) - NORM_BIAS[i] as i32;
		*x = y.clamp(-32768, 32767);
	}
}

pub(crate) struct CommonState([i16; 2 * HIDDEN]);

impl CommonState {
	pub const fn new() -> Self {
		Self(INITIAL_STATE)
	}

	pub const fn reset(&mut self) {
		self.0 = INITIAL_STATE;
	}
}

#[cfg(any(
	all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")),
	all(target_arch = "wasm32", target_feature = "simd128"),
	feature = "portable-simd"
))]
pub(crate) mod simd128;

mod scalar;
pub use self::scalar::ScalarPredictor;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "avx2")))]
mod avx2;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "avx2")))]
pub use self::avx2::AVX2Predictor;
#[cfg(all(
	any(target_arch = "x86", target_arch = "x86_64"),
	any(feature = "runtime-detection", all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
mod avx512;
#[cfg(all(
	any(target_arch = "x86", target_arch = "x86_64"),
	any(feature = "runtime-detection", all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub use self::avx512::AVX512Predictor;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")))]
mod sse;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")))]
pub use self::sse::SSEPredictor;
#[cfg(all(target_arch = "aarch64", any(feature = "runtime-detection", target_feature = "neon")))]
mod neon;
#[cfg(all(target_arch = "aarch64", any(feature = "runtime-detection", target_feature = "neon")))]
pub use self::neon::NEONPredictor;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use self::wasm::WasmSIMDPredictor;
#[cfg(feature = "portable-simd")]
mod portable;
#[cfg(feature = "portable-simd")]
pub use self::portable::PortableSIMDPredictor;

#[cfg(feature = "runtime-detection")]
pub enum RuntimeDetectedPredictor {
	Scalar(ScalarPredictor),

	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	AVX2(AVX2Predictor),
	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	SSE(SSEPredictor),
	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	AVX512(AVX512Predictor),

	#[cfg(target_arch = "aarch64")]
	NEON(NEONPredictor),

	#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
	WASM(WasmSIMDPredictor),

	#[cfg(feature = "portable-simd")]
	Portable(PortableSIMDPredictor)
}

#[cfg(feature = "runtime-detection")]
impl Default for RuntimeDetectedPredictor {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(feature = "runtime-detection")]
impl RuntimeDetectedPredictor {
	pub fn new() -> Self {
		#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
		if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
			return Self::AVX512(AVX512Predictor::new());
		} else if std::arch::is_x86_feature_detected!("avx2") {
			return Self::AVX2(AVX2Predictor::new());
		} else if std::arch::is_x86_feature_detected!("sse2") {
			return Self::SSE(SSEPredictor::new());
		}

		#[cfg(target_arch = "aarch64")]
		if std::arch::is_aarch64_feature_detected!("neon") {
			return Self::NEON(NEONPredictor::new());
		}

		#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
		return Self::WASM(WasmSIMDPredictor::new());

		#[cfg(all(
			feature = "portable-simd",
			any(
				all(target_arch = "arm", target_feature = "neon"),
				all(any(target_arch = "powerpc", target_arch = "powerpc64"), target_feature = "altivec"),
				all(any(target_arch = "riscv32", target_arch = "riscv64"), target_feature = "v"),
				all(target_arch = "loongarch64", target_feature = "lsx"),
				all(target_arch = "s390x", target_feature = "vector")
			)
		))]
		return Self::Portable(PortableSIMDPredictor::new());

		#[allow(unreachable_code)]
		Self::Scalar(ScalarPredictor::new())
	}
}

#[cfg(feature = "runtime-detection")]
impl Predictor for RuntimeDetectedPredictor {
	fn reset(&mut self) {
		match self {
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2(p) => p.reset(),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::SSE(p) => p.reset(),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX512(p) => p.reset(),

			#[cfg(target_arch = "aarch64")]
			Self::NEON(p) => p.reset(),

			#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
			Self::WASM(p) => p.reset(),

			#[cfg(feature = "portable-simd")]
			Self::Portable(p) => p.reset(),

			Self::Scalar(p) => p.reset()
		}
	}

	fn normalize(&self, features: &mut [i32]) {
		match self {
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2(p) => p.normalize(features),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::SSE(p) => p.normalize(features),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX512(p) => p.normalize(features),

			#[cfg(target_arch = "aarch64")]
			Self::NEON(p) => p.normalize(features),

			#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
			Self::WASM(p) => p.normalize(features),

			#[cfg(feature = "portable-simd")]
			Self::Portable(p) => p.normalize(features),

			Self::Scalar(p) => p.normalize(features)
		}
	}

	fn predict(&mut self, features: &[i32], buffer: &mut [i16]) -> Score {
		match self {
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2(p) => p.predict(features, buffer),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::SSE(p) => p.predict(features, buffer),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX512(p) => p.predict(features, buffer),

			#[cfg(target_arch = "aarch64")]
			Self::NEON(p) => p.predict(features, buffer),

			#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
			Self::WASM(p) => p.predict(features, buffer),

			#[cfg(feature = "portable-simd")]
			Self::Portable(p) => p.predict(features, buffer),

			Self::Scalar(p) => p.predict(features, buffer)
		}
	}
}

pub type DefaultPredictor = cfg_select! {
	feature = "runtime-detection" => RuntimeDetectedPredictor,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx512f", target_feature = "avx512bw") => AVX512Predictor,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2") => AVX2Predictor,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => SSEPredictor,
	all(target_arch = "aarch64", target_feature = "neon") => NEONPredictor,
	all(target_arch = "wasm32", target_feature = "simd128") => WasmSIMDPredictor,
	all(
		feature = "portable-simd",
		any(
			all(target_arch = "arm", target_feature = "neon"),
			all(any(target_arch = "powerpc", target_arch = "powerpc64"), target_feature = "altivec"),
			all(any(target_arch = "riscv32", target_arch = "riscv64"), target_feature = "v"),
			all(target_arch = "loongarch64", target_feature = "lsx"),
			all(target_arch = "s390x", target_feature = "vector")
		)
	) => PortableSIMDPredictor,
	_ => ScalarPredictor
};
