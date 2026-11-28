/// Length of a single frame, in samples at [`SAMPLE_RATE`][crate::SAMPLE_RATE] (16,000 Hz).
pub const FRAME_SIZE: usize = 256;

/// A single frame of audio: [`FRAME_SIZE`] (256) samples of mono PCM sampled at [`SAMPLE_RATE`][crate::SAMPLE_RATE]
/// (16,000 Hz).
pub trait Frame {
	/// The length of the frame in samples; must match [`FRAME_SIZE`].
	fn len(&self) -> usize;

	/// Returns an iterator over this frame's samples.
	fn samples(self) -> impl ExactSizeIterator<Item = i16>;
}

// more vectorizable than `as` cast at least on x86
#[inline(always)]
fn f32_to_i16(x: f32) -> i16 {
	let shifted = (x * 32768.0).clamp(-32768.0, 32767.0) + 12582912.0; // 1.5 * 2^23
	(shifted.to_bits() as i32 - 0x4B40_0000) as i16
}

impl Frame for &[f32] {
	#[inline]
	fn len(&self) -> usize {
		<[f32]>::len(*self)
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		<[f32]>::iter(self).map(|x| f32_to_i16(*x))
	}
}

#[cfg(feature = "alloc")]
impl Frame for &alloc::vec::Vec<f32> {
	#[inline]
	fn len(&self) -> usize {
		alloc::vec::Vec::len(self)
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		<[f32]>::iter(self).map(|x| f32_to_i16(*x))
	}
}

impl Frame for [f32; 256] {
	#[inline]
	fn len(&self) -> usize {
		256
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		IntoIterator::into_iter(self).map(f32_to_i16)
	}
}

impl Frame for &[i16] {
	#[inline]
	fn len(&self) -> usize {
		<[i16]>::len(*self)
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		<[i16]>::iter(self).copied()
	}
}

#[cfg(feature = "alloc")]
impl Frame for &alloc::vec::Vec<i16> {
	#[inline]
	fn len(&self) -> usize {
		alloc::vec::Vec::len(self)
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		<[i16]>::iter(self).copied()
	}
}

impl Frame for [i16; 256] {
	#[inline]
	fn len(&self) -> usize {
		256
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		IntoIterator::into_iter(self)
	}
}

/// A [`Frame`] originating from interleaved stereo audio. The inner audio frame will be mixed down to mono so it can be
/// used for VAD.
pub struct Stereo<F>(pub F);

impl<F: Frame> Frame for Stereo<F> {
	fn len(&self) -> usize {
		self.0.len() / 2
	}

	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		StereoIter { iter: self.0.samples() }
	}
}

impl Frame for Stereo<[f32; 512]> {
	#[inline]
	fn len(&self) -> usize {
		256
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		StereoIter {
			iter: IntoIterator::into_iter(self.0).map(f32_to_i16)
		}
	}
}

impl Frame for Stereo<[i16; 512]> {
	#[inline]
	fn len(&self) -> usize {
		256
	}

	#[inline]
	fn samples(self) -> impl ExactSizeIterator<Item = i16> {
		StereoIter {
			iter: IntoIterator::into_iter(self.0)
		}
	}
}

struct StereoIter<I> {
	iter: I
}

impl<I: Iterator<Item = i16>> Iterator for StereoIter<I> {
	type Item = i16;

	fn next(&mut self) -> Option<Self::Item> {
		let iter = self.iter.by_ref();
		let a = iter.next()? as i32;
		let b = iter.next()? as i32;
		Some(((a + b) >> 1) as i16)
	}
}

impl<I: Iterator<Item = i16> + ExactSizeIterator> ExactSizeIterator for StereoIter<I> {
	fn len(&self) -> usize {
		self.iter.len() / 2
	}
}
