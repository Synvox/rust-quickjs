//! Flat program encoding: instruction set with absolute-index targets.
//!
//! Follows the reference engine's structure (flat instruction array, capture
//! slots, undo log, explicit backtrack frame stack). Zero-width assertions run
//! their bodies as isolated anchored sub-matches (forward scan for
//! lookbehinds), so no backward-mode opcodes are required.

/// Group-index sentinel ("none").
pub const ANY_GROUP: u8 = 0xFF;
/// Quantifier upper bound meaning infinity.
pub const INF: u32 = u32::MAX;
/// Capture group cap (group numbers fit a byte alongside ANY_GROUP).
pub const MAX_CAPTURES: usize = 99;
/// Parser nesting cap.
pub const MAX_DEPTH: u32 = 200;
/// ReDoS guard: VM instruction steps before the engine gives up (no-match).
pub const STEP_BUDGET: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// Consume one code point (astral consumes a surrogate pair).
    /// a = code point, b = ci flag.
    Char,
    /// Consume one UTF-16 code unit (astral literals in non-unicode mode).
    /// a = unit, b = ci flag.
    Unit,
    /// Sorted merged code-point ranges `chars[a..a+b]`; b_len in `len`.
    /// ci compares canonicalized input.
    Range,
    /// `.` — any code point except line terminators.
    Dot,
    /// Any code point.
    Any,
    /// `[\t\n\v\f\r ]` + u-mode extras (b!=0 => unicode set).
    Space,
    /// negated `\s`.
    NotSpace,
    /// `\w` (b!=0 => unicode Word; else ASCII word).
    Word,
    /// negated `\w`.
    NotWord,
    /// `^`; a!=0 multiline.
    Bol,
    /// `$`; a!=0 multiline.
    Eol,
    /// `\b`; a!=0 => `\B` (ASCII word classes, as in the reference engine).
    WordB,
    /// Save capture group `a` start at current position.
    Save,
    /// Unset capture group `a` (quantifier iteration reset).
    Clear,
    /// Register init: `regs[a] = b` (undo-tracked).
    SetReg,
    /// Counted loop head (reference-engine loop semantics).
    Loop,
    /// Alternative branch point: first branch `x`, second `y`, continuation
    /// `next`; `b != 0` => second branch preferred (lazy alternatives).
    Alt,
    /// Unconditional jump to `x`.
    Jump,
    /// Hit-marker placed at the close of a lookaround body: unwinds the
    /// enclosing look frame (success path).
    LookHit,
    /// Zero-width assertion: body is the region `(self, x)`; on success the
    /// machine continues at `next`. `b != 0` negated, `c-ish` via `y`:
    /// y = body region end. `a` bit0 = negated, bit1 = lookbehind
    /// (forward-scan anchored).
    Look,
    /// Back-reference to capture group `a` (empty match when unset, as in
    /// the reference engine); b!=0 ci.
    Backref,
    /// Never-matching class (empty class after complement analysis).
    ClassNever,
    /// Successful match: finalizes capture slots (group 0 start comes from
    /// the run origin).
    Match,
}

/// One instruction word. `next` = continuation.
#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub op: Op,
    pub a: u32,
    pub b: u32,
    pub x: u32,
    pub y: u32,
    pub next: u32,
}

impl Inst {
    #[inline]
    pub fn new(op: Op, a: u32, b: u32, x: u32, y: u32) -> Inst {
        Inst { op, a, b, x, y, next: 0 }
    }
    #[inline]
    pub fn simple(op: Op) -> Inst {
        Inst { op, a: 0, b: 0, x: 0, y: 0, next: 0 }
    }
}

pub struct Prog {
    pub code: Vec<Inst>,
    /// Code-point range tables (sorted, merged) shared by `Range` insts.
    pub chars: Vec<(u32, u32)>,
    /// Capture group count including group 0.
    pub capture_count: usize,
    /// Quantifier registers (counter + guard-pos pair each).
    pub reg_count: u32,
    pub has_lookbehind: bool,
    /// Named capture groups (name, 1-based group index).
    pub names: Vec<(String, usize)>,
    /// Mode flags resolved at compile time.
    pub unicode: bool,
    pub ignore_case: bool,
    pub multiline: bool,
    pub dot_all: bool,
}
