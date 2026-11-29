//! Flat instruction set + program containers.
//!
//! A program is a flat `Vec<Inst>`; every instruction carries its own
//! `next` continuation index (absolute, so appends never invalidate earlier
//! code). Quantifier cycles are created by reserving the loop-head slot
//! before emitting the body (see `compile.rs`), lookaround bodies are
//! compiled with a special `EndAt` terminator and run by the VM as isolated
//! sub-matches (`vm.rs`), so no backward-mode opcodes are required.

/// Group-index sentinel ("none").
pub const ANY_GROUP: u8 = 0xFF;
/// Quantifier upper bound meaning infinity.
pub const INF: u32 = u32::MAX;
/// Capture group cap (group numbers fit a byte alongside ANY_GROUP).
pub const MAX_CAPTURES: usize = 99;
/// Parser nesting cap.
pub const MAX_DEPTH: u32 = 200;
/// ReDoS guard: total VM instruction steps before the run aborts no-match.
pub const STEP_BUDGET: u64 = 1_000_000_000;
/// Register slot marker used for the lookaround anchor position slot.
pub const REG_ANY: u8 = 0xFF;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Inst {
    /// Consume one UTF-16 code unit exactly (astral literals in non-unicode
    /// mode compile to two `Unit`s; unicode-mode literals are `Char`).
    Unit { u: u16, ci: bool, next: u32 },
    /// Consume one code point; surrogate pairs consume two units (unicode).
    Char { c: u32, ci: bool, next: u32 },
    /// Sorted merged code-point ranges `chars[start..start+len]`; `ci`
    /// compares `canonicalize(input)`; `neg` complements.
    Range { start: u32, len: u32, ci: bool, neg: bool, next: u32 },
    /// `.` — any code point except line terminators (`s` folds to `Any`).
    Dot { next: u32 },
    /// Any code point.
    Any { next: u32 },
    /// `\s` / `\S`.
    Space { neg: bool, next: u32 },
    /// `\w` / `\W` (`prog.unicode` selects the class).
    Word { neg: bool, next: u32 },
    /// `^` (multiline variant from `prog.multiline`).
    Bol { next: u32 },
    /// `$` (multiline variant from `prog.multiline`).
    Eol { next: u32 },
    /// `\b` / `\B`.
    WordB { neg: bool, next: u32 },
    /// Record group `n` start (undo-tracked).
    Save { n: u8, next: u32 },
    /// Record group `n` end (undo-tracked).
    SaveEnd { n: u8, next: u32 },
    /// Greedy alternative: `first` preferred, `second` fallback.
    Alt { first: u32, second: u32, next: u32 },
    /// Lazy alternative (quantified-lazy path): `second` preferred.
    AltLazy { first: u32, second: u32, next: u32 },
    /// Unconditional jump (loops).
    Jump { target: u32 },
    /// Zero-width assertion: `neg`/`back` kind, body = program region
    /// `[self.head, self.end)` terminated by `EndAt`; `next` continues.
    Look {
        neg: bool,
        back: bool,
        head: u32,
        end: u32,
        /// capture group range recorded by the body (inner groups)
        cap_lo: u8,
        cap_hi: u8,
        next: u32,
    },
    /// Body terminator for lookaround regions; the VM treats reaching it as
    /// sub-match success (pos must equal the recorded anchor).
    EndAt { next: u32 },
    /// Back-reference to group `n`: unset groups fail to match (reference
    /// engine behavior).
    Backref { n: u8, ci: bool, next: u32 },
    /// Never-match marker (empty class / `{0}` quantifier).
    Never { next: u32 },
    /// Match success.
    Match,
}

pub struct Prog {
    pub code: Vec<Inst>,
    /// Code-point range tables (sorted, merged) shared by Range insts.
    pub chars: Vec<(u32, u32)>,
    /// Capture group count including group 0.
    pub capture_count: usize,
    pub has_lookbehind: bool,
    /// Named capture groups (name, 1-based group index).
    pub names: Vec<(String, usize)>,
    pub unicode: bool,
    pub ignore_case: bool,
    pub multiline: bool,
    pub dot_all: bool,
}
