//! # regexp — self-contained ECMAScript regular expression engine
//!
//! Clean-room port of the QuickJS `libregexp` semantics: a recursive-descent
//! parser compiling to a flat instruction stream, executed by an iterative
//! backtracking VM (no host recursion) with an undo log for captures and a
//! global step budget against ReDoS blowups.
//!
//! ## Public surface
//! See this module's items: [`RegExpData::compile`]/[`compile`] +
//! [`RegExpData::execute`], [`LreFlags`], [`MatchInfo`] and the UTF-16
//! helpers [`utf16_of`]/[`str_of`].
//!
//! ## Capture layout
//! [`MatchInfo::caps`] has one entry per capture group, index 0 = the whole
//! match, index `k` = group `k` (`None` when unmatched). This is the
//! "one group per entry" layout (`caps[k] == (start,end)` of group `k`).
//!
//! ## Documented limits
//! - `\p{...}` supports the categories listed in [`unicode::unicode_property`]
//!   (general categories + derived Any/Alpha/Digit/Space/Word/White_Space).
//!   Unknown names are a [`CompileError`].
//! - Case folding is simple (single code point); 'ß' never matches "ss".
//! - `v` (unicode-sets) flag: unsupported constructs inside classes
//!   (`&&`, `--`, `~~`, `\q{...}`) and double-punctuators are rejected with
//!   [`CompileError`]; plain classes still work under `v`.
//! - Nested named-group scoping is global: a name is visible to any backref
//!   later in the pattern (superset of spec); duplicates are rejected.
//! - Match step budget is 1e9 VM steps (see [`flat::STEP_BUDGET`]-like
//!   limit); exceeding it returns no-match rather than looping forever.

mod compile;
mod flat;
mod unicode;
mod vm;

pub use flat::STEP_BUDGET;

/// Parse flags string: any of `igmsuyv`; unknown characters are ignored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LreFlags {
    pub ignore_case: bool,
    pub global: bool,
    pub multiline: bool,
    pub sticky: bool,
    pub unicode: bool,
    pub unicode_sets: bool,
    pub dot_all: bool,
}

impl LreFlags {
    pub fn parse(flags: &str) -> LreFlags {
        let mut f = LreFlags::default();
        for c in flags.chars() {
            match c {
                'i' => f.ignore_case = true,
                'g' => f.global = true,
                'm' => f.multiline = true,
                's' => f.dot_all = true,
                'u' => f.unicode = true,
                'y' => f.sticky = true,
                'v' => f.unicode_sets = true,
                _ => {}
            }
        }
        f
    }
}

/// Compile-time syntax error with a code-point offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileError {
    pub message: String,
    /// Offset measured in Unicode code points (not UTF-16 units).
    pub offset_chars: usize,
}

impl CompileError {
    pub(crate) fn new(offset_chars: usize, message: &str) -> Self {
        CompileError { message: message.to_string(), offset_chars }
    }
}

impl core::fmt::Display for CompileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "syntax error at offset {}: {}", self.offset_chars, self.message)
    }
}

impl std::error::Error for CompileError {}

/// Start/end (in UTF-16 code units) of one capture group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capture {
    pub start: usize,
    pub end: usize,
}

/// Successful match result. Layout: one entry per capture group;
/// `caps[0]` = whole match, `caps[k]` = group k (`None` if unmatched).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchInfo {
    pub caps: Vec<Option<Capture>>,
}

impl MatchInfo {
    /// Whole-match range shorthand.
    pub fn whole(&self) -> Capture {
        self.caps[0].unwrap_or(Capture { start: 0, end: 0 })
    }
}

/// Compiled regular expression.
pub struct RegExpData {
    prog: flat::Prog,
    source: String,
    flags: LreFlags,
}

impl RegExpData {
    pub fn compile(pattern: &str, flags: LreFlags) -> Result<RegExpData, CompileError> {
        let src = utf16_of(pattern);
        let prog = compile::compile(&src, flags)?;
        Ok(RegExpData { prog, source: pattern.to_string(), flags })
    }

    /// Run the engine at `start` (UTF-16 unit index). Returns `None` on
    /// mismatch or when the step budget is exhausted (ReDoS guard).
    pub fn execute(&self, input: &[u16], start: usize) -> Option<MatchInfo> {
        vm::exec(&self.prog, input, start)
    }

    /// Capture group count *including* group 0.
    pub fn capture_count(&self) -> usize {
        self.prog.capture_count
    }

    /// Name of capture group `idx` (1-based), if named.
    pub fn group_name(&self, idx: usize) -> Option<&str> {
        self.prog
            .names
            .iter()
            .find(|(_, i)| *i == idx)
            .map(|(n, _)| n.as_str())
    }

    /// Index of the named capture group `name`.
    pub fn group_index(&self, name: &str) -> Option<usize> {
        self.prog.names.iter().find(|(n, _)| n == name).map(|(_, i)| *i)
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn flags(&self) -> LreFlags {
        self.flags
    }
}

/// Free-function entry point (delegates to [`RegExpData::compile`]).
pub fn compile(pattern: &str, flags: LreFlags) -> Result<RegExpData, CompileError> {
    RegExpData::compile(pattern, flags)
}

/// UTF-8 -> UTF-16 code units.
pub fn utf16_of(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// UTF-16 code units -> String (unpaired surrogates become U+FFFD).
pub fn str_of(v: &[u16]) -> String {
    String::from_utf16_lossy(v)
}
