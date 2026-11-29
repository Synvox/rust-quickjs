//! Flat program encoding: instruction set + builder used by the VM.
//!
//! Structure follows the reference engine (flat instruction array, capture
//! slots + undo log, explicit backtrack frame stack). Zero-width assertions
//! run their bodies as isolated sub-matches (see `vm.rs`), so no
//! backward-mode opcodes are needed.

/// Group-index sentinel ("none").
pub const ANY_GROUP: u8 = 0xFF;
/// Quantifier upper bound meaning infinity.
pub const INF: u32 = u32::MAX;
/// Capture group cap (group numbers fit a byte alongside ANY_GROUP).
pub const MAX_CAPTURES: usize = 99;
/// Parser nesting cap.
pub const MAX_DEPTH: u32 = 200;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// Consume one code point (astral consumes a surrogate pair).
    Char,
    /// Consume one UTF-16 code unit.
    Unit,
    /// Sorted merged code-point ranges in `chars[start..start+len]`.
    Range,
    /// `.` (non-dotAll: excludes line terminators).
    Dot,
    /// Any code point.
    Any,
    Space,
    NotSpace,
    Word,
    NotWord,
    /// `^` (multiline variant selectable by operand).
    Bol,
    /// `$` (multiline variant selectable by operand).
    Eol,
    /// `\b` (neg operand = `\B`).
    WordB,
    /// Record capture `n` open.
    Save,
    /// Unset capture `n`.
    Clear,
    /// Initialize quantifier register.
    SetReg,
    /// Counted iteration head (greedy/lazy).
    Loop,
    /// Alternative branch point.
    Alt,
    /// Unconditional jump.
    Jump,
    /// Zero-width assertion (kinds in operand).
    Look,
    /// Back-reference to capture `n`.
    Backref,
    Match,
}

/// One instruction word.
///
/// Operand meanings per opcode:
/// - `Char`/`Unit`: a = code point/unit; ci via op variant (b unused).
/// - `Range`: a = chars index, b = len (neg/ci encoded in op variant).
/// - `Bol`: b!=0 => multiline. `Eol`: same. `WordB`: b!=0 => \B.
/// - `Space`/`NotSpace`/`Word`/`NotWord` are separate variants.
/// - `Dot`: none. `Any`: none.
/// - `Save`/`Clear`/`Backref`: a = group n; ci variant for backref.
/// - `SetReg`: a = reg, b = value.
/// - `Loop`: a = reg, b = min; c-ish fields via second word? — use struct.
#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub op: Op,
    /// inline operand 1 (group / reg / char / reg-min)
    pub a: u32,
    /// inline operand 2 (value / len / flags)
    pub b: u32,
    /// branch target (Alt: first branch)
    pub x: u32,
    /// branch target 2 (Alt: second branch / Loop exit)
    pub y: u32,
    /// continuation after this instruction
    pub next: u32,
}

impl Inst {
    #[inline]
    pub fn new(op: Op, a: u32, b: u32, x: u32, y: u32, next: u32) -> Inst {
        Inst { op, a, b, x, y, next }
    }
    #[inline]
    pub fn simple(op: Op, next: u32) -> Inst {
        Inst { op, a: 0, b: 0, x: 0, y: 0, next }
    }
}

pub struct Prog {
    pub code: Vec<Inst>,
    /// Code-point range tables (sorted, merged) for `Range` instructions.
    pub chars: Vec<(u32, u32)>,
    /// Capture group count including group 0.
    pub capture_count: usize,
    /// Quantifier registers.
    pub reg_count: u32,
    /// True when any lookbehind exists (affects capture latching).
    pub has_lookbehind: bool,
    /// Pattern source (UTF-16 units) for `.source`-driven named groups.
    pub names: Vec<(String, usize)>,
}
