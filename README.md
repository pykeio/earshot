# Earshot
Ridiculously fast & accurate streaming voice activity detection, written in pure Rust and also available for [Python](https://pypi.org/project/earshot/) & [C/C++](https://github.com/pykeio/earshot/blob/main/bindings/c/earshot.h).

On Ryzen 7 5800X with [SIMD](#simd) on a single thread, Earshot achieves an RTF of 0.00005 (**20,000x real time**): **106x faster** than Silero VAD & 125x faster than TEN VAD. It's even ~15% faster than WebRTC's VAD. Like WebRTC, it's [*tiny*](#binary--memory-size) and doesn't need floating-point math, so it even runs on microcontrollers.

Despite its ludicrous speed, Earshot is still quite accurate:
| **Dataset** |   **VAD**   | **AUROC** ↑ | **FPR** ↓ <sub>(80% recall)</sub> |
|:------------|:-----------:|:---------:|:--------|
| AISHELL-4   | WebRTC      | 0.74      | - |
|             | Silero v6   | 0.94      | 4.3% |
|             | TEN VAD     | 0.93      | 6.2% |
|             | **Earshot** | 0.93      | 5.8% |
| VoxConverse | WebRTC      | 0.65      | - |
|             | Silero v6   | 0.95      | 4.5% |
|             | TEN VAD     | 0.93      | 7.2% |
|             | **Earshot** | 0.94      | 6.6% |

<sup>too lazy to do WebRTC FPR tests, sorry. it's very high, though.</sup>

Earshot operates on 16 millisecond frames of mono/stereo audio sampled at 16000 Hz & supports streaming. Earshot detects voice in any language and is resilient to most kinds of environmental noise & recording setups (including upsampled G.711).

> If you find Earshot useful, please consider [sponsoring pyke.io](https://opencollective.com/pyke-osai).

## Usage
- **Python**: [`pip install earshot`](https://pypi.org/project/earshot/)
- **C/C++**: [`earshot.h`](https://github.com/pykeio/earshot/blob/main/bindings/c/earshot.h)
	* Precompiled dylibs are available in [releases](https://github.com/pykeio/earshot/releases)
	* Alternatively, build Earshot yourself with `cargo build --release --features __ffi`

### Rust
> [`cargo add earshot`](https://crates.io/crates/earshot)

```rs
// Get per-frame probabilities from a real-time audio stream:
let mut detector = earshot::Detector::default();
let mut frame_receiver = ...
while let Some(frame) = frame_receiver.recv() {
	// `frame` is Vec<i16> with length 256.
	// Each frame passed to the detector must be exactly 256 samples (16ms) @ 16 KHz sample rate.
	// f32 [-1, 1] slices/vecs are also supported here.
	let score = detector.predict(&frame);
	if score.is_voice() {
		println!("Voice detected! Score: {:.1}%", score.as_f32() * 100.);
	}

	// If the frame is interleaved stereo, use the Stereo wrapper:
	let score = detector.predict(earshot::Stereo(&frame));
}

// Get segments from a full audio buffer:
for segment in earshot::segments(audio, &earshot::SegmenterOptions::default()) {
	println!(
		"Voice detected from {:.2}s - {:.2}s ({:.2}s)",
		segment.start_secs(),
		segment.end_secs(),
		segment.duration_secs()
	);
}
```

## SIMD
Earshot has specialized SIMD implementations for SSE2, AVX2, AVX-512, NEON, and WASM. `default-features = true` enables the `runtime-detection` feature, which automatically selects a SIMD implementation at runtime. `runtime-detection` requires `std`; in a `#![no_std]` build, implementations are selected at *compile time* based on the target's enabled features, so for the best performance, compile with a `target-cpu`, e.g. `RUSTFLAGS="-C target-cpu=native"`.

The C/C++ & Python bindings always use runtime detection, so you'll always get the fastest implementation.

On nightly Rust, the `portable-simd` feature adds an implementation based on [`#![feature(portable_simd)]`](https://doc.rust-lang.org/nightly/core/simd/index.html) for other targets.

## Binary & memory size
Each instance of `Detector` uses ~5 KiB of memory to store the audio buffer & neural network state. It uses an additional 4 KiB of stack at each `predict` call.

On x86 with `runtime-detection` disabled & only AVX2 enabled, binary footprint is ~58 KiB. On a Cortex-M0 microcontroller, it's 56.2 KiB when optimizing for speed or 43.4 KiB when optimizing for size. The neural network's weights are 19 KiB of that.

In contrast, Silero's model is 2.2 MiB, TEN's is 308 KiB, but both require ONNX Runtime, which adds at least an additional 8 MB to your binary (+ a whole lot more memory).

## `#![no_std]`
Earshot supports `#![no_std]`. The `std` feature is enabled by default, so add `default-features = false` to enable `#![no_std]`.
