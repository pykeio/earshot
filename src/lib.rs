//! Earshot is a ridiculously fast & accurate [voice activity detector](https://en.wikipedia.org/wiki/Voice_activity_detection).
//!
//! Earshot operates on 16 millisecond frames of mono/stereo audio sampled at 16000 Hz & supports streaming. Earshot
//! detects voice in any language and is resilient to most kinds of environmental noise & recording setups (including
//! upsampled G.711).
//!
//! ## Streaming usage
//! ```
//! use earshot::Detector;
//! # fn get_frame_receiver() -> impl Iterator<Item = &'static [f32]> { core::iter::once([0.0f32; earshot::FRAME_SIZE].as_ref()) }
//!
//! let mut detector = Detector::default();
//!
//! // Get a stream of frames from a microphone or the network or something
//! let mut frame_receiver = get_frame_receiver();
//!
//! while let Some(frame) = frame_receiver.next() {
//! 	// Frames must be exactly `earshot::FRAME_SIZE` in length (256 samples/16ms).
//! 	// They can be given as slices of either i16 or f32.
//! 	// Mono audio is expected by default. You can wrap frames in `earshot::Stereo(frame)` to use interleaved stereo audio.
//!
//! 	let score = detector.predict(frame);
//! 	if score.is_voice() {
//! 		println!("Voice detected! Confidence: {:.1}%", score.as_f32() * 100.);
//! 	}
//! }
//! ```
//!
//! ## Segmentation
//! [`segments`] returns all speech segments in a complete audio buffer, like Silero VAD's `get_speech_timestamps`.
//! Unlike [`Detector`], which only gives you raw per-frame scores, `segments` includes smoothing, minimum segment
//! duration, etc.
//!
//! ```
//! use earshot::{SegmenterOptions, segments};
//!
//! # let file = std::fs::read("testdata/testset-audio-01.wav").unwrap();
//! # let audio = unsafe { std::slice::from_raw_parts(file.as_ptr().add(44).cast::<i16>(), file.len() / 2) };
//! #
//! for segment in segments(audio, &SegmenterOptions::default()) {
//! 	println!(
//! 		"Voice detected from {:.2}s - {:.2}s ({:.2}s)",
//! 		segment.start_secs(),
//! 		segment.end_secs(),
//! 		segment.duration_secs()
//! 	);
//! }
//! ```

#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(feature = "portable-simd", feature(portable_simd))]

#[cfg(feature = "alloc")]
extern crate alloc;

use core::f32;

#[cfg(feature = "__ffi")]
mod c;
mod filters;
mod frame;
#[allow(unused)]
mod portable_simd;
mod predictor;
mod preprocess;
mod segments;
#[cfg(test)]
mod test_util;
mod util;

pub use self::{
	frame::{FRAME_SIZE, Frame, Stereo},
	predictor::*,
	preprocess::*,
	segments::{ExactChunks, IntoFrames, Segment, SegmenterOptions, segments, segments_with_detector}
};
use crate::filters::SIGMOID_TABLE;

pub const SAMPLE_RATE: usize = 16_000;
const CONTEXT_FRAMES: usize = 3;
const FFT_SIZE: usize = FRAME_SIZE * CONTEXT_FRAMES;
const N_MELS: usize = 40;
const N_FEATURES: usize = N_MELS;
const PRE_EMPHASIS_COEFF: f32 = 0.97;
const PRE_EMPHASIS_COEFF_Q15: i32 = (crate::PRE_EMPHASIS_COEFF * 32768.0 + 0.5) as i32;
const FEATURE_MIN: f32 = -40.0;
const FEATURE_MIN_Q16: i32 = (crate::FEATURE_MIN * 65536.0 - 0.5) as i32;

/// A streaming voice activity detector. Create one per separate audio stream.
///
/// # Stack size
/// `Detector` is a fairly large object, as it allocates its state (about 5 KiB by default) on the stack. If stack space
/// is a concern, create a `Box<Detector>` with [`Detector::default_boxed`]/[`Detector::new_boxed`] instead. (Maps or
/// vectors of `Detector`s shouldn't need to worry about this).
pub struct Detector<P = DefaultPredictor, Q = DefaultPreprocessor> {
	predictor: P,
	preprocessor: Q,
	features: [i32; N_FEATURES * CONTEXT_FRAMES],
	buffer: [i16; 512],
	primed: bool
}

impl Default for Detector {
	fn default() -> Self {
		Self::new(DefaultPredictor::new())
	}
}

impl Detector {
	/// Creates a new `Detector` directly on the heap, without ever allocating the large amount of stack space that
	/// `Detector` normally uses.
	///
	/// This is preferred over `Box::<Detector>::default()`, since that creates the detector on the stack before moving
	/// it to the heap.
	#[cfg(feature = "alloc")]
	#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
	pub fn default_boxed() -> Box<Self> {
		let mut boxed = alloc::boxed::Box::<Self>::new_uninit();
		unsafe {
			let boxed_ptr = boxed.as_mut_ptr();
			core::ptr::write(&raw mut (*boxed_ptr).predictor, DefaultPredictor::new());
			core::ptr::write(&raw mut (*boxed_ptr).preprocessor, DefaultPreprocessor::new());
			core::ptr::write_bytes(&raw mut (*boxed_ptr).features, 0, 1);
			core::ptr::write_bytes(&raw mut (*boxed_ptr).buffer, 0, 1);
			core::ptr::write(&raw mut (*boxed_ptr).primed, false);
			boxed.assume_init()
		}
	}
}

impl<P: Predictor> Detector<P> {
	/// Creates a new `Detector` on the stack.
	///
	/// To create directly on the heap, see [`Detector::new_boxed`] instead.
	#[inline]
	pub fn new(predictor: P) -> Self {
		Self::with_preprocessor(predictor, DefaultPreprocessor::new())
	}

	/// Creates a new `Detector` directly on the heap.
	///
	/// This is more efficient than `Box::new(Detector::new(predictor))`, since that creates the detector on the stack
	/// before moving it to the heap.
	#[cfg(feature = "alloc")]
	#[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
	#[inline]
	pub fn new_boxed(predictor: P) -> Box<Self> {
		let mut boxed = alloc::boxed::Box::<Self>::new_uninit();
		unsafe {
			let boxed_ptr = boxed.as_mut_ptr();
			core::ptr::write(&raw mut (*boxed_ptr).predictor, predictor);
			core::ptr::write(&raw mut (*boxed_ptr).preprocessor, DefaultPreprocessor::new());
			core::ptr::write_bytes(&raw mut (*boxed_ptr).features, 0, 1);
			core::ptr::write_bytes(&raw mut (*boxed_ptr).buffer, 0, 1);
			core::ptr::write(&raw mut (*boxed_ptr).primed, false);
			boxed.assume_init()
		}
	}
}

impl<P: Predictor, Q: Preprocessor> Detector<P, Q> {
	/// Creates a new `Detector` on the stack using a custom [`Predictor`] & [`Preprocessor`].
	#[inline]
	pub const fn with_preprocessor(predictor: P, preprocessor: Q) -> Self {
		Self {
			predictor,
			preprocessor,
			features: [0; N_FEATURES * CONTEXT_FRAMES],
			buffer: [0; 512],
			primed: false
		}
	}

	/// Resets the internal state of the voice activity detector.
	#[inline]
	pub fn reset(&mut self) {
		self.predictor.reset();
		self.preprocessor.reset();
		self.primed = false;
	}

	/// Detect voice in a single frame of a 16 KHz PCM audio stream.
	///
	/// The frame must be exactly [`FRAME_SIZE`] samples in length (or `FRAME_SIZE * 2` if [`Stereo`] is used).
	///
	/// ```
	/// let mut detector = earshot::Detector::default();
	/// # let frame = [0.0_f32; earshot::FRAME_SIZE].as_ref();
	/// if detector.predict(frame).is_voice() {
	/// 	// ...
	/// }
	/// ```
	pub fn predict<F: Frame>(&mut self, frame: F) -> Score {
		debug_assert_eq!(frame.len(), FRAME_SIZE, "frame should be exactly {FRAME_SIZE} samples");
		if frame.len() != FRAME_SIZE {
			return Score(0);
		}

		let mut samples = [0; FRAME_SIZE];
		for (dst, sample) in samples.iter_mut().zip(frame.samples()) {
			*dst = sample;
		}

		// no const fn in traits strikes again
		if !self.primed {
			let mut empty_frame = [0; N_FEATURES];
			self.predictor.normalize(&mut empty_frame);
			for features in self.features.chunks_exact_mut(N_FEATURES) {
				features.copy_from_slice(&empty_frame);
			}
			self.primed = true;
		}

		// slide to the left!
		self.features
			.copy_within(N_FEATURES..const { N_FEATURES + N_FEATURES * (CONTEXT_FRAMES - 1) }, 0);

		let cur_frame_features: &mut [i32; N_FEATURES] = (&mut self.features[(N_FEATURES * (CONTEXT_FRAMES - 1))..]).try_into().unwrap();
		self.preprocessor.process(&samples, cur_frame_features);
		self.predictor.normalize(cur_frame_features);

		self.predictor.predict(&self.features, &mut self.buffer)
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct Score(pub(crate) i32);

impl Score {
	pub const fn as_q15(&self) -> u16 {
		let x = self.0.unsigned_abs();
		let i = (x >> 18) as usize;
		let y = if i + 1 < SIGMOID_TABLE.len() {
			let (a, b) = (SIGMOID_TABLE[i] as u32, SIGMOID_TABLE[i + 1] as u32);
			let frac = x & ((1 << 18) - 1);
			// the table's steps are at most 512, so this fits in 32 bits
			a + (((b - a) * frac + (1 << (18 - 1))) >> 18)
		} else {
			SIGMOID_TABLE[SIGMOID_TABLE.len() - 1] as u32
		};
		(if self.0 < 0 { 32768 - y } else { y }) as u16
	}

	#[inline]
	pub const fn as_f32(&self) -> f32 {
		// construct directly from q15 to avoid pulling in libm
		let x = self.as_q15() as u32;
		if x == 0 {
			return 0.0;
		}
		let msb = 31 - x.leading_zeros();
		let mantissa = (x << (23 - msb)) & 0x7F_FFFF;
		f32::from_bits(((msb + 127 - 15) << 23) | mantissa)
	}

	#[inline]
	pub const fn is_voice(&self) -> bool {
		self.0 >= 0
	}

	#[inline]
	pub const fn is_silence(&self) -> bool {
		self.0 < 0
	}
}
