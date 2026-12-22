//! The Westmere CPU engine, ported from the project's XCL copy (`src/xcl`, GPL-3.0-or-later,
//! as VODKA): the title's AVX, AVX2, FMA, F16C and BMI instructions on a processor that has
//! SSE4.2 and none of those.
//!
//! - the illegal-instruction front (`eh`): one vectored entry for the engine's handlers, and
//!   with `XCL_WESTMERE_FAST_UD=1` the faulting instruction emulated before Windows walks its
//!   handler lists;
//! - hot regions (`westmere_dispatch::install_hot_regions`, `XCL_WESTMERE_HOT_REGIONS`): whole
//!   title functions replaced by SSE4.2 code made from a reviewed list, so their VEX
//!   instructions do not trap at all;
//! - VEX trap stubs (`westmere_vex_trap`), soft FMA, the upper-YMM bank per thread
//!   (`eh::selective_avx`).
//!
//! The files are XCL's; what they took from XCL's runtime (logging, the module list, code
//! memory near an image, the TLS slot) is given here by `log`, `modules`, `stubs` and `tls`.

#![allow(dead_code, unused_imports, unused_unsafe, clippy::all)]

#[macro_export]
macro_rules! xlog_error { ($($a:tt)*) => { ::tracing::error!(target: "westmere", "{}", format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_warn { ($($a:tt)*) => { ::tracing::warn!(target: "westmere", "{}", format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_info { ($($a:tt)*) => { ::tracing::info!(target: "westmere", "{}", format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_debug { ($($a:tt)*) => { ::tracing::debug!(target: "westmere", "{}", format_args!($($a)*)) } }
#[macro_export]
macro_rules! xlog_trace { ($($a:tt)*) => { ::tracing::trace!(target: "westmere", "{}", format_args!($($a)*)) } }

pub mod log {
    /// The host's log flush (queued lines written out now), set by the host at startup.
    pub static FLUSH: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

    pub fn flush() {
        if let Some(f) = FLUSH.get() {
            f();
        }
    }
}

mod compat;
pub use compat::{gpu, hle, hooks, report, util, vfs_write_scope};
pub mod eh;
pub mod insn;
pub mod modules;
pub mod pe;
pub mod stubs;
pub mod tls;
mod westmere_aot;
pub mod westmere_bmi_stub;
pub mod westmere_block;
pub mod westmere_code_cache;
pub mod westmere_dispatch;
pub mod westmere_framed;
pub mod westmere_hot_region;
pub mod westmere_inplace;
pub mod westmere_soft_fma;
pub mod westmere_teb;
pub mod westmere_vex_lower;
pub mod westmere_vex_trap;
pub mod larp;
