//! Bytecode opcodes for the regexp VM.
//!
//! The numeric values match the ordering of the reference C engine's
//! opcode list so that serialized bytecode produced by either engine is
//! interchangeable.

#![allow(dead_code)]

pub const INVALID: u8 = 0;
pub const CHAR: u8 = 1;
pub const CHAR_I: u8 = 2;
pub const CHAR32: u8 = 3;
pub const CHAR32_I: u8 = 4;
pub const DOT: u8 = 5;
pub const ANY: u8 = 6;
pub const SPACE: u8 = 7;
pub const NOT_SPACE: u8 = 8;
pub const LINE_START: u8 = 9;
pub const LINE_START_M: u8 = 10;
pub const LINE_END: u8 = 11;
pub const LINE_END_M: u8 = 12;
pub const GOTO: u8 = 13;
pub const SPLIT_GOTO_FIRST: u8 = 14;
pub const SPLIT_NEXT_FIRST: u8 = 15;
pub const MATCH: u8 = 16;
pub const LOOKAHEAD_MATCH: u8 = 17;
pub const NEGATIVE_LOOKAHEAD_MATCH: u8 = 18;
pub const SAVE_START: u8 = 19;
pub const SAVE_END: u8 = 20;
pub const SAVE_RESET: u8 = 21;
pub const LOOP: u8 = 22;
pub const LOOP_SPLIT_GOTO_FIRST: u8 = 23;
pub const LOOP_SPLIT_NEXT_FIRST: u8 = 24;
pub const LOOP_CHECK_ADV_SPLIT_GOTO_FIRST: u8 = 25;
pub const LOOP_CHECK_ADV_SPLIT_NEXT_FIRST: u8 = 26;
pub const SET_I32: u8 = 27;
pub const WORD_BOUNDARY: u8 = 28;
pub const WORD_BOUNDARY_I: u8 = 29;
pub const NOT_WORD_BOUNDARY: u8 = 30;
pub const NOT_WORD_BOUNDARY_I: u8 = 31;
pub const BACK_REFERENCE: u8 = 32;
pub const BACK_REFERENCE_I: u8 = 33;
pub const BACKWARD_BACK_REFERENCE: u8 = 34;
pub const BACKWARD_BACK_REFERENCE_I: u8 = 35;
pub const RANGE: u8 = 36;
pub const RANGE_I: u8 = 37;
pub const RANGE32: u8 = 38;
pub const RANGE32_I: u8 = 39;
pub const LOOKAHEAD: u8 = 40;
pub const NEGATIVE_LOOKAHEAD: u8 = 41;
pub const SET_CHAR_POS: u8 = 42;
pub const CHECK_ADVANCE: u8 = 43;
pub const PREV: u8 = 44;
/// Extension opcode: `\p{...}` unicode property test, operand is a
/// `PropertyID` (see [`crate::regexp::unicode`]). `prop_i` tests the
/// folded class (spec-faithful fallback for categories whose case
/// folding is not representable as char ranges).
pub const PROPERTY: u8 = 45;
pub const PROPERTY_I: u8 = 46;

/// Backtracking step budget. Exceeding it aborts execution (ReDoS guard);
/// the reference engine uses an interrupt callback instead.
pub const MAX_BACKTRACK_STEPS: u64 = 1_000_000_000;

/// Absolute cap on the explicit backtracking stack size (in entries).
pub const MAX_STACK_ENTRIES: usize = 32 * 1024 * 1024;

/// Branch/undo stack entry. Either a backtracking frame (a pending
/// continuation: pc + position + saved `bp`) or a restore record for one
/// capture slot / register slot.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    /// Frame: next pc. Undo: previous slot value.
    pub a: u32,
    /// Frame: saved `bp` index (low 30 bits) + state (top 2 bits).
    /// Undo: the slot value (capture position or register value).
    pub b: u32,
    /// Frame: char position. Undo: index (capture or register slot).
    pub c: u32,
}

// Frame states stored in the high bits of `Entry::b`.
pub(crate) const STATE_SPLIT: u32 = 0;
pub(crate) const STATE_LOOKAHEAD: u32 = 1;
pub(crate) const STATE_NEG_LOOKAHEAD: u32 = 2;

pub(crate) const STATE_SHIFT: u32 = 30;
pub(crate) const BP_MASK: u32 = (1 << STATE_SHIFT) - 1;

impl Entry {
    #[inline(always)]
    pub(crate) fn frame(pc: u32, cptr: u32, bp: u32, state: u32) -> Self {
        Entry { a: pc, c: cptr, b: bp | (state << STATE_SHIFT) }
    }
    #[inline(always)]
    pub(crate) fn undo(idx: u32, value: u32) -> Self {
        Entry { a: NOT_SAVED, b: value, c: idx }
    }
    #[inline(always)]
    pub(crate) fn is_frame(&self) -> bool {
        self.a != NOT_SAVED
    }
    #[inline(always)]
    pub(crate) fn pc(&self) -> usize {
        self.a as usize
    }
    #[inline(always)]
    pub(crate) fn cptr(&self) -> usize {
        self.c as usize
    }
    #[inline(always)]
    pub(crate) fn bp(&self) -> usize {
        (self.b & BP_MASK) as usize
    }
    #[inline(always)]
    pub(crate) fn state(&self) -> u32 {
        self.b >> STATE_SHIFT
    }
    #[inline(always)]
    pub(crate) fn idx(&self) -> usize {
        self.c as usize
    }
    #[inline(always)]
    pub(crate) fn value(&self) -> u32 {
        self.b
    }
}

/// Sentinel for "capture slot not set" inside the undo stack (and for
/// distinguishing frames from undo records via `Entry::a`).
pub(crate) const NOT_SAVED: u32 = u32::MAX;
