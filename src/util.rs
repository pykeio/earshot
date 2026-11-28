use core::mem::MaybeUninit;

pub const HAS_64BIT_MUL: bool = !cfg!(all(target_arch = "arm", not(target_feature = "thumb2")));

// i16 x i8 mul is suuuuper slow on x86 so we convert weights to i16 first
#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
pub type Weight = i8;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub type Weight = i16;

pub const fn round_to_i64(x: f64) -> i64 {
	(x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64
}

// like [`core::array::from_fn`], but expands to a plain loop instead of calling a closure, since closures dont inherit
// `#[target_feature]`s
#[allow(unused_macros)]
macro_rules! array_from_fn {
	($n:expr, |$i:ident| $body:expr) => {{
		let mut out = [const { ::core::mem::MaybeUninit::uninit() }; $n];
		for $i in 0..$n {
			out[$i] = ::core::mem::MaybeUninit::new($body);
		}
		#[allow(unused_unsafe)]
		unsafe {
			$crate::util::assume_init_array(out)
		}
	}};
}
#[allow(unused_imports)]
pub(crate) use array_from_fn;

#[allow(dead_code)]
#[inline(always)]
pub(crate) const unsafe fn assume_init_array<T: Copy, const N: usize>(x: [MaybeUninit<T>; N]) -> [T; N] {
	unsafe { (&raw const x).cast::<[T; N]>().read() }
}
