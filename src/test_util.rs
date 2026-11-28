use core::{array, f32::consts::TAU};
use std::{io::Cursor, println, vec::Vec};

use crate::{CONTEXT_FRAMES, Detector, FRAME_SIZE, FloatPreprocessor, N_MELS, Predictor, Preprocessor, ScalarPredictor};

#[allow(dead_code)]
pub const FMA_TOLERANCE: i32 = 1 << 11; // Q16 (log2 units)

pub struct W1rand(pub(crate) u64);

impl W1rand {
	pub fn next(&mut self) -> u64 {
		const C: u64 = 0xD07E_BC63_2746_54C7;
		self.0 = self.0.wrapping_add(C);
		let t = self.0 as u128 * (self.0 ^ C) as u128;
		(t >> 64) as u64 ^ t as u64
	}
}

pub fn synthetic_audio(frames: usize) -> Vec<i16> {
	let mut rand = W1rand(0xDEADBEEF);
	(0..FRAME_SIZE * frames)
		.map(|i| {
			let noise = ((rand.next() >> 48) as i16 as f32) * 0.05;
			let t = i as f32 / 16000.;
			let on = ((t * 0.7).sin() > 0.) as u8 as f32;
			let f0 = 120. + 40. * (t * 0.3).sin();
			let tone = (1..6).map(|k| (TAU * f0 * k as f32 * t).sin() / k as f32).sum::<f32>();
			(noise + on * tone * 6000.).clamp(-32768., 32767.) as i16
		})
		.collect()
}

pub fn real_speech() -> Vec<i16> {
	const WAV: &[u8] = include_bytes!("../testdata/testset-audio-01.wav");
	hound::WavReader::new(Cursor::new(WAV))
		.unwrap()
		.samples::<i16>()
		.map(Result::unwrap)
		.collect()
}

pub fn clipping_audio(frames: usize) -> Vec<i16> {
	let mut rand = W1rand(0xCAFEBABE);
	(0..FRAME_SIZE * frames)
		.map(|i| {
			let k = rand.next();
			match (i / (FRAME_SIZE * 50)) % 3 {
				0 => (k >> 48) as i16,
				1 => {
					if (i / 9) % 2 == 0 {
						i16::MAX
					} else {
						i16::MIN
					}
				}
				_ => 0
			}
		})
		.collect()
}

pub fn assert_predictor_matches_scalar<P: Predictor>(new: impl Fn() -> P) {
	for (name, audio) in [("synthetic", synthetic_audio(3000)), ("speech", real_speech()), ("clipping", clipping_audio(600))] {
		let mut reference = Detector::with_preprocessor(ScalarPredictor::new(), FloatPreprocessor::new());
		let mut simd = Detector::with_preprocessor(new(), FloatPreprocessor::new());
		let n_frames = audio.len() / FRAME_SIZE;
		for (i, frame) in audio.chunks_exact(FRAME_SIZE).enumerate() {
			if i == n_frames / 2 {
				reference.reset();
				simd.reset();
			}
			assert_eq!(reference.predict(frame), simd.predict(frame), "{name} frame {i}");
		}
	}

	let mut rand = W1rand(0x13370420);
	let (mut reference, mut simd) = (ScalarPredictor::new(), new());
	let mut buffer = [0; 512];
	for i in 0..2000 {
		let features: [i32; N_MELS * CONTEXT_FRAMES] = array::from_fn(|_| {
			let x = (rand.next() >> 48) as i16 as i32;
			if i % 4 == 0 { x.signum() * 32767.min(x.abs() * 4) } else { x }
		});
		let a = reference.predict(&features, &mut buffer);
		let b = simd.predict(&features, &mut buffer);
		assert_eq!(a, b, "random features {i}");
	}
}

pub fn assert_preprocessor_matches_float<Q: Preprocessor>(mut simd: Q, tolerance: i32) {
	for (name, audio) in [("synthetic", synthetic_audio(1000)), ("speech", real_speech()), ("clipping", clipping_audio(300))] {
		let mut reference = FloatPreprocessor::new();
		simd.reset();
		let n_frames = audio.len() / FRAME_SIZE;
		let mut max_diff = 0;
		for (i, frame) in audio.chunks_exact(FRAME_SIZE).enumerate() {
			if i == n_frames / 2 {
				reference.reset();
				simd.reset();
			}
			let frame: &[i16; FRAME_SIZE] = frame.try_into().unwrap();
			let (mut a, mut b) = ([0; N_MELS], [0; N_MELS]);
			reference.process(frame, &mut a);
			simd.process(frame, &mut b);
			for (m, (a, b)) in a.iter().zip(&b).enumerate() {
				let diff = (a - b).abs();
				max_diff = max_diff.max(diff);
				assert!(diff <= tolerance, "{name} frame {i} mel {m}: expected {a}, got {b} (diff {diff} > {tolerance})");
			}
		}
		println!("{name}: max diff {max_diff}");
	}
}
