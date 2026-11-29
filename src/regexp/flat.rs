//! Flat instruction set + program container.
//!
//! Absolute instruction indices everywhere (code is append-only). Compilation
//! threads a continuation (`cont`) through every node; quantifiers reserve
//! their loop-head slot before lowering the body, and lookaround bodies end
//! at a reserved `LookEnd`. The VM (`vm.rs`) is a fully iterative
//! backtracker: capture-slot undo log + explicit frame stack, iterative
//! forward-anchored scan for lookbehinds, and a step budget as a ReDoS
//! guard.

/// Group/register sentinel ("none").
pub const NONE: u8 = 0xFF;
/// Capture group cap (group numbers fit a byte alongside `NONE`).
pub const MAX_CAPTURES: usize = 99;
/// Quantifier slot cap.
pub const MAX_SLOTS: usize = 96;
/// Parser nesting cap.
pub const MAX_DEPTH: u32 = 200;
/// ReDoS guard: total VM instruction steps before the run aborts no-match.
pub const STEP_BUDGET: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug)]
pub enum Inst {
    /// Consume one code point (surrogate pair = one code point, two units).
    /// `ci` compares canonicalized values.
    Char { c: u32, ci: bool, next: u32 },
    /// Consume one UTF-16 code unit exactly (astral literals in non-unicode
    /// mode compile to two units; `\uD800` stays a unit).
    Unit { u: u16, ci: bool, next: u32 },
    /// Sorted merged code-point ranges `chars[start..start+len]`; members
    /// stored canonical when `ci`; `neg` complements.
    Range { start: u32, len: u32, ci: bool, neg: bool, next: u32 },
    /// `.` — any code point except line terminators (`s` compiles to `Any`).
    Dot { next: u32 },
    /// Any code point.
    Any { next: u32 },
    /// `\s` / `\S`.
    Space { neg: bool, next: u32 },
    /// `\w` / `\W` (`prog.unicode` selects the class).
    Word { neg: bool, next: u32 },
    /// `^` (multiline semantics from `prog.multiline`).
    Bol { next: u32 },
    /// `$` (multiline semantics from `prog.multiline`).
    Eol { next: u32 },
    /// `\b` / `\B`.
    WordB { neg: bool, next: u32 },
    /// Record group `n` start (undo-tracked).
    Save { n: u8, next: u32 },
    /// Record group `n` end (undo-tracked).
    SaveEnd { n: u8, next: u32 },
    /// Unset captures `lo..=hi` (undo-tracked; quantifier iteration reset).
    Clear { lo: u8, hi: u8, next: u32 },
    /// Counter init: `slots[cnt] = v` (undo-tracked).
    SetCnt { cnt: u8, v: i64, next: u32 },
    /// Loop head. `cnt != NONE` bounded loop: remaining iterations live in
    /// `slots[cnt]`; `exit_min` = counter value at/below which exiting is
    /// allowed. `pos != NONE`: zero-advance guard slot. `unbounded`: the
    /// `{0,}`/`{1,}` fast form (no counter).
    Loop {
        cnt: u8,
        exit_min: i64,
        pos: u8,
        greedy: bool,
        target: u32,
        next: u32,
    },
    /// Greedy alternative: `first` preferred, `second` fallback, then `next`.
    Alt { first: u32, second: u32, next: u32 },
    /// Lazy alternative: `second` preferred, `first` fallback.
    AltLazy { first: u32, second: u32, next: u32 },
    /// Unconditional jump.
    Jump { target: u32 },
    /// Zero-width assertion. Body region: [self.head, `end`]; `end` holds
    /// the reserved `LookEnd`. `back` = lookbehind (iterative anchored scan).
    Look {
        neg: bool,
        back: bool,
        head: u32,
        end: u32,
        cap_lo: u8,
        cap_hi: u8,
        next: u32,
    },
    /// Region terminator: unwinds to the enclosing `Look` frame.
    LookEnd { next: u32 },
    /// Back-reference to group `n` (unset reference fails; `ci` folded).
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
    /// Quantifier slots allocated (each: counter + optional guard pos).
    pub slots: u8,
    pub has_lookbehind: bool,
    /// Named capture groups (name, 1-based group index).
    pub names: Vec<(String, usize)>,
    pub unicode: bool,
    pub ignore_case: bool,
    pub multiline: bool,
    pub dot_all: bool,
}

impl Prog {
    /// Total slot count: capture pairs followed by quantifier slots.
    pub fn slot_count(&self) -> usize {
        2 * self.capture_count + 2 * self.slots as usize
    }
}
