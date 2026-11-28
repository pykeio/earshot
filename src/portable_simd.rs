#![allow(non_camel_case_types)]

pub(crate) trait f32x4: Copy {
	unsafe fn zero() -> Self;
	unsafe fn splat(x: f32) -> Self;
	// both unaligned
	unsafe fn load(p: *const f32) -> Self;
	unsafe fn store(self, p: *mut f32);

	unsafe fn add(self, rhs: Self) -> Self;
	unsafe fn sub(self, rhs: Self) -> Self;
	unsafe fn mul(self, rhs: Self) -> Self;
	unsafe fn neg(self) -> Self;
	unsafe fn mul_add(a: Self, b: Self, c: Self) -> Self; // a * b + c
	unsafe fn neg_mul_add(a: Self, b: Self, c: Self) -> Self; // c - a * b

	unsafe fn reverse(self) -> Self;
	unsafe fn transpose(x: [Self; 4]) -> [Self; 4]; // transpose 4x4 mat
	unsafe fn shift_in(prev: Self, x: Self) -> Self; // `[prev[3], x[0], x[1], x[2]]`

	unsafe fn load_samples(p: *const i16) -> (Self, Self); // load i16x8, convert to f32 unscaled, deinterleaved `(even, odd)`
	unsafe fn log2_features(self, out: *mut i32); // write `(log2(self) - 2).max(FEATURE_MIN)` (Q16) to `out[0..4]`
}

pub(crate) trait v128: Copy {
	unsafe fn zero() -> Self;
	unsafe fn splat32(x: i32) -> Self; // as i32x4
	// all 3 unaligned
	unsafe fn load(p: *const i16) -> Self;
	unsafe fn store(self, p: *mut i16);
	unsafe fn load_i8(p: *const i8) -> Self; // load i8x8 sign extended to i16x8

	unsafe fn add32(self, rhs: Self) -> Self; // as i32x4
	unsafe fn madd(self, rhs: Self) -> Self; // i16x8 mul in 32 bits adding adjacent pairs (pmaddwd)
	unsafe fn srai32<const N: i32>(self) -> Self; // i32x4 right arithmetic shift
	unsafe fn clamp32_q15(self) -> Self; // clamp i32x4 to 0-32767
	unsafe fn nonzero32(self) -> u32; // i32x4 bitmask of nonzero lanes
	unsafe fn hsum32(self) -> i32; // i32x4 horizontal sum

	unsafe fn narrow(lo: Self, hi: Self) -> Self; // saturating 2x i32x4 -> 1x i16x8
	unsafe fn max16(self, rhs: Self) -> Self;
	unsafe fn min16(self, rhs: Self) -> Self;
	unsafe fn adds16(self, rhs: Self) -> Self; // i16x8 saturating add
	unsafe fn unpacklo16(self, rhs: Self) -> Self;
	unsafe fn unpackhi16(self, rhs: Self) -> Self;
	unsafe fn shift1(self, next: Self) -> Self; // i16x8 [self[1..8], next[0]]
	unsafe fn shift2(self, next: Self) -> Self; // i16x8 [self[2..8], next[0..2]]
	unsafe fn broadcast32<const I: i32>(self) -> Self; // broadcast lane I to all (i32x4) lanes
}
