//! # regexp — ECMAScript regular expressions, pure Rust
//!
//! Recursive-descent pattern parser building a node arena, matched by a CPS
//! backtracking matcher (captures passed by value ⇒ backtracking = next
//! branch, no undo log). Semantics + documented limits in [`engine`].
//!
//! ## Capture layout
//! [`MatchInfo::caps`] = one entry per group: index 0 = whole match, index
//! `k` = group `k`, `None` when the group did not participate.

mod engine;
mod sequence_tables;
mod unicode;

use std::fmt;

pub use engine::RegExpData;

/// Parsed flag string (`gimsuy` + `v` recognized; others ignored).
#[derive(Clone, Debug)]
pub struct LreFlags {
    pub has_indices: bool,
    pub ignore_case: bool,
    pub global: bool,
    pub multiline: bool,
    pub sticky: bool,
    pub unicode: bool,
    pub unicode_sets: bool,
    pub dot_all: bool,
}

impl LreFlags {
    /// full-unicode semantics: `v` implies everything `u` does (ng
    /// `is_unicode = u || v`); the STORED bits stay raw so `.unicode` and
    /// `.flags` observe the literal flag list
    pub fn full_unicode(&self) -> bool {
        self.unicode || self.unicode_sets
    }
}

impl LreFlags {
    pub fn parse(flags: &str) -> LreFlags {
        LreFlags {
            has_indices: flags.contains('d'),
            ignore_case: flags.contains('i'),
            global: flags.contains('g'),
            multiline: flags.contains('m'),
            sticky: flags.contains('y'),
            unicode: flags.contains('u'),
            unicode_sets: flags.contains('v'),
            dot_all: flags.contains('s'),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompileError {
    pub message: String,
    /// offset in *chars* into the pattern source
    pub offset_chars: usize,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "syntax error at offset {}: {}", self.offset_chars, self.message)
    }
}

impl std::error::Error for CompileError {}

/// One capture slot span (code-unit indices, half-open).
#[derive(Clone, Copy, Debug)]
pub struct Capture {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug)]
pub struct MatchInfo {
    pub caps: Vec<Option<Capture>>,
}

pub fn compile(pattern: &str, flags: LreFlags) -> Result<RegExpData, CompileError> {
    RegExpData::compile(pattern, flags)
}

pub fn utf16_of(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

pub fn str_of(v: &[u16]) -> String {
    String::from_utf16_lossy(v)
}
