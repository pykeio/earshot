use crate::{CONTEXT_FRAMES, FFT_SIZE, FRAME_SIZE, N_MELS};

const N_PACKED: usize = FFT_SIZE / 2;
const N_BINS: usize = FFT_SIZE / 2 + 1;
const QUARTER: usize = N_PACKED / 4;
const THIRD: usize = N_PACKED / 3;
const EIGHTH: usize = N_PACKED / 8;

const LOG2_SUB2_OFFSET: i32 = (127 << 16) + (2 << 16); // ~log2(x) - 2 (power spectrum)

mod fft;
mod fixed;
mod float;
mod twiddles;
pub use self::{fixed::FixedPreprocessor, float::FloatPreprocessor};

pub trait Preprocessor {
	fn reset(&mut self);

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]);
}

#[derive(Clone)]
#[allow(unused)] // scalar preprocessors dont use the ringbuf for now
pub(crate) struct CommonState {
	prev_sample: f32,
	window: [f32; FFT_SIZE], // planar even/odd ring buffer
	cursor: usize
}

#[allow(unused)]
impl CommonState {
	pub const fn new() -> Self {
		Self {
			prev_sample: 0.0,
			window: [0.0; FFT_SIZE],
			cursor: 0
		}
	}

	pub fn reset(&mut self) {
		*self = Self::new();
	}
}

#[allow(dead_code)]
#[inline(always)]
const fn ring_offs(head: usize, i: usize) -> usize {
	((head + i) % CONTEXT_FRAMES) * (FRAME_SIZE / 2)
}

#[cfg(any(
	all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")),
	all(target_arch = "aarch64", any(feature = "runtime-detection", target_feature = "neon")),
	all(target_arch = "wasm32", target_feature = "simd128"),
	feature = "portable-simd"
))]
pub(crate) mod simd128;

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "avx2")))]
mod avx2;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "avx2")))]
pub use self::avx2::AVX2Preprocessor;
#[cfg(all(
	any(target_arch = "x86", target_arch = "x86_64"),
	any(feature = "runtime-detection", all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
mod avx512;
#[cfg(all(
	any(target_arch = "x86", target_arch = "x86_64"),
	any(feature = "runtime-detection", all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
pub use self::avx512::AVX512Preprocessor;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")))]
mod sse;
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "runtime-detection", target_feature = "sse2")))]
pub use self::sse::SSEPreprocessor;
#[cfg(all(target_arch = "aarch64", any(feature = "runtime-detection", target_feature = "neon")))]
mod neon;
#[cfg(all(target_arch = "aarch64", any(feature = "runtime-detection", target_feature = "neon")))]
pub use self::neon::NEONPreprocessor;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use self::wasm::WasmSIMDPreprocessor;
#[cfg(feature = "portable-simd")]
mod portable;
#[cfg(feature = "portable-simd")]
pub use self::portable::PortableSIMDPreprocessor;

#[cfg(feature = "runtime-detection")]
pub enum RuntimeDetectedPreprocessor {
	Scalar(FloatPreprocessor),

	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	AVX2(AVX2Preprocessor<false>),
	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	AVX2FMA(AVX2Preprocessor<true>),
	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	SSE(SSEPreprocessor),
	#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
	AVX512(AVX512Preprocessor),

	#[cfg(target_arch = "aarch64")]
	NEON(NEONPreprocessor),

	#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
	WASM(WasmSIMDPreprocessor),

	#[cfg(feature = "portable-simd")]
	Portable(PortableSIMDPreprocessor)
}

#[cfg(feature = "runtime-detection")]
impl Default for RuntimeDetectedPreprocessor {
	fn default() -> Self {
		Self::new()
	}
}

#[cfg(feature = "runtime-detection")]
impl RuntimeDetectedPreprocessor {
	pub fn new() -> Self {
		#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
		if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
			return Self::AVX512(AVX512Preprocessor::new());
		} else if std::arch::is_x86_feature_detected!("avx2") {
			if std::arch::is_x86_feature_detected!("fma") {
				return Self::AVX2FMA(AVX2Preprocessor::<true>::new());
			} else {
				return Self::AVX2(AVX2Preprocessor::<false>::new());
			}
		} else if std::arch::is_x86_feature_detected!("sse2") {
			return Self::SSE(SSEPreprocessor::new());
		}

		#[cfg(target_arch = "aarch64")]
		if std::arch::is_aarch64_feature_detected!("neon") {
			return Self::NEON(NEONPreprocessor::new());
		}

		#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
		return Self::WASM(WasmSIMDPreprocessor::new());

		#[cfg(all(
			feature = "portable-simd",
			any(
				all(target_arch = "arm", target_feature = "neon"),
				all(any(target_arch = "powerpc", target_arch = "powerpc64"), target_feature = "altivec"),
				all(any(target_arch = "riscv32", target_arch = "riscv64"), target_feature = "v"),
				all(target_arch = "loongarch64", target_feature = "lsx"),
				all(target_arch = "s390x", target_feature = "vector-enhancements-1")
			)
		))]
		return Self::Portable(PortableSIMDPreprocessor::new());

		#[allow(unreachable_code)]
		Self::Scalar(FloatPreprocessor::new())
	}
}

#[cfg(feature = "runtime-detection")]
impl Preprocessor for RuntimeDetectedPreprocessor {
	fn reset(&mut self) {
		match self {
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2(p) => p.reset(),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2FMA(p) => p.reset(),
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

	fn process(&mut self, samples: &[i16; FRAME_SIZE], features: &mut [i32; N_MELS]) {
		match self {
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2(p) => p.process(samples, features),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX2FMA(p) => p.process(samples, features),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::SSE(p) => p.process(samples, features),
			#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
			Self::AVX512(p) => p.process(samples, features),

			#[cfg(target_arch = "aarch64")]
			Self::NEON(p) => p.process(samples, features),

			#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
			Self::WASM(p) => p.process(samples, features),

			#[cfg(feature = "portable-simd")]
			Self::Portable(p) => p.process(samples, features),

			Self::Scalar(p) => p.process(samples, features)
		}
	}
}

pub type DefaultPreprocessor = cfg_select! {
	feature = "runtime-detection" => RuntimeDetectedPreprocessor,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx512f", target_feature = "avx512bw") => AVX512Preprocessor,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2", target_feature = "fma") => AVX2Preprocessor::<true>,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2") => AVX2Preprocessor::<false>,
	all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2") => SSEPreprocessor,
	all(target_arch = "aarch64", target_feature = "neon") => NEONPreprocessor,
	all(target_arch = "wasm32", target_feature = "simd128") => WasmSIMDPreprocessor,
	all(
		feature = "portable-simd",
		any(
			all(target_arch = "arm", target_feature = "neon"),
			all(any(target_arch = "powerpc", target_arch = "powerpc64"), target_feature = "altivec"),
			all(any(target_arch = "riscv32", target_arch = "riscv64"), target_feature = "v"),
			all(target_arch = "loongarch64", target_feature = "lsx"),
			all(target_arch = "s390x", target_feature = "vector-enhancements-1")
		)
	) => PortableSIMDPreprocessor,
	// FloatPreprocessor is definitely faster than fixed on x64, unsure about ARM
	any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64") => FloatPreprocessor,
	_ => FixedPreprocessor
};
