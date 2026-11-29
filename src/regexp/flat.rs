//! Flat instruction set + program container.
//!
//! Absolute instruction indices; code is append-only. Lowering threads a
//! continuation (`cont`) through every node, so each instruction's `next`
//! is known at emission. Bounded quantifiers unroll into nested
//! `Alt`/`AltLazy` chains (matching the reference engine's expansion, which
//! is what makes capture backtracking semantics exact); unbounded
//! quantifiers form a runtime cycle whose head is a reserved slot patched
//! after the region is emitted. A `Guard` slot prevents empty iterations.
//! Lookaround bodies compile to isolated regions ending at `LookEnd`, run by
//! the VM as anchored sub-matches (`vm.rs`).

/// Register sentinel ("none").
pub const NONE: u8 = 0xFF;
/// Capture group cap (numbered 0..=MAX_CAPTURES-1, fits a byte with NONE).
pub const MAX_CAPTURES: usize = 99;
/// Parser nesting cap.
pub const MAX_DEPTH: u32 = 200;
/// ReDoS guard: total VM instruction steps before the run aborts no-match.
pub const STEP_BUDGET: u64 = 1_000_000_000;
/// Bounded-quantifier unroll cap (a {n,m} with m above this errors).
pub const MAX_REPEAT: u32 = 4096;

#[derive(Clone, Copy, Debug)]
pub enum Inst {
    /// Consume one code point (surrogate pair = one code point, two units).
    /// `ci` compares canonicalized values.
    Char { c: u32, ci: bool, next: u32 },
    /// Consume one UTF-16 code unit exactly (astral literal in non-unicode
    /// mode compiles to two units; `\uD800` stays a unit).
    Unit { u: u16, ci: bool, next: u32 },
    /// Sorted merged code-point ranges `chars[start..start+len]`; members
    /// pre-canonicalized when `ci`; `neg` complements.
    Range { start: u32, len: u32, ci: bool, neg: bool, next: u32 },
    /// `.` — any code point except line terminators (`s` lowers to `Any`).
    Dot { next: u32 },
    /// Any code point.
    Any { next: u32 },
    /// `\w` / `\W` (`prog.unicode` selects the class).
    Word { neg: bool, next: u32 },
    /// `^` (multiline semantics from `prog.multiline`).
    Bol { next: u32 },
    /// `$` (multiline semantics from `prog.multiline`).
    Eol { next: u32 },
    /// `\b` / `\B`.
    WordB { neg: bool, next: u32 },
    /// Record group `n` start (undo-tracked slot write).
    Save { n: u8, next: u32 },
    /// Record group `n` end (undo-tracked slot write).
    SaveEnd { n: u8, next: u32 },
    /// Greedy alternative: `first` preferred, `second` fallback.
    Alt { first: u32, second: u32, next: u32 },
    /// Lazy alternative: `second` preferred, `first` fallback.
    AltLazy { first: u32, second: u32, next: u32 },
    /// Unconditional jump.
    Jump { target: u32 },
    /// Zero-advance guard: pass if `pos != slots[slot]` (and record pos);
    /// fail otherwise — prevents empty quantifier iterations.
    Guard { slot: u8, next: u32 },
    /// Zero-width assertion; body region = [head, `end`] terminated by
    /// `LookEnd`. `back` = lookbehind (iterative forward-anchored scan).
    Look { neg: bool, back: bool, head: u32, end: u32, next: u32 },
    /// Region terminator: unwinds to the enclosing `Look` frame.
    LookEnd { next: u32 },
    /// Back-reference to group `n`; unset reference matches empty (reference
    /// behavior). `ci` folds comparison.
    Backref { n: u8, ci: bool, next: u32 },
    /// Never-match marker (empty class).
    Never { next: u32 },
    /// Match success; capture slots finalize.
    Match,
}

pub struct Prog {
    pub code: Vec<Inst>,
    /// Sorted, merged code-point range tables (shared by Range insts).
    pub chars: Vec<(u32, u32)>,
    /// Capture group count including group 0.
    pub capture_count: usize,
    /// Guard slots allocated.
    pub guards: u8,
    pub has_lookbehind: bool,
    /// Named capture groups (name, 1-based group index).
    pub names: Vec<(String, usize)>,
    pub unicode: bool,
    pub ignore_case: bool,
    pub multiline: bool,
    pub dot_all: bool,
}

impl Prog {
    /// Total runtime slot count: capture pairs followed by guard slots.
    pub fn slot_count(&self) -> usize {
        2 * self.capture_count + self.guards as usize
    }
}
