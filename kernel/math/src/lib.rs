//! The math functions of the kernel under C names, for a model printed as C++ (`cgen`): what the
//! interpreter calls for an instruction is what `pesk_<name>` computes.
#![no_std]

#[panic_handler]
fn never(_: &core::panic::PanicInfo) -> ! { loop {} }

/// What the core library names for unwinding, which nothing here does: a panic stops (`panic = "abort"`).
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

macro_rules! one { ($($name:ident => $f:expr),*) => { $(#[unsafe(no_mangle)] pub extern "C" fn $name(x: f64) -> f64 { $f(x) })* }; }
macro_rules! two { ($($name:ident => $f:expr),*) => { $(#[unsafe(no_mangle)] pub extern "C" fn $name(x: f64, y: f64) -> f64 { $f(x, y) })* }; }
one!(pesk_sin => libm::sin, pesk_cos => libm::cos, pesk_tan => libm::tan, pesk_exp => libm::exp, pesk_expm1 => libm::expm1, pesk_log => libm::log,
     pesk_atan => libm::atan, pesk_asin => libm::asin, pesk_acos => libm::acos, pesk_sinh => libm::sinh,
     pesk_cosh => libm::cosh, pesk_tanh => libm::tanh, pesk_log10 => libm::log10);
two!(pesk_atan2 => libm::atan2, pesk_pow => libm::pow, pesk_hypot => libm::hypot, pesk_fmod => libm::fmod,
     pesk_remainder => libm::remainder);

/// The sine; the cosine through a pointer (how two numbers are returned differs between platforms).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pesk_sincos(x: f64, cosine: *mut f64) -> f64 {
    let (s, c) = libm::sincos(x);
    unsafe { *cosine = c; }
    s
}
