//! Regexp compiler: pattern (UTF-8 `&str`) -> bytecode.
//!
//! Mirrors the reference engine's structure: a recursive-descent parser
//! emitting a stack-oriented bytecode with explicit patch lists, exactly
//! like `libregexp.c` (`re_parse_term` / `re_parse_disjunction` /
//! `lre_compile`). Character classes are compiled to sorted interval sets
//! (`ClassRange`) plus an optional set of literal strings (unicode-sets
//! `\q{...}` is rejected as unsupported).

use super::opcodes as op;
use super::unicode as uni;

/// `u32` marker in place of the reference engine's `CLASS_RANGE_BASE`:
/// `get_class_atom` returns a class marker instead of a plain character.
const CLASS_BASE: u32 = 0x4000_0000;

/// Simple sorted-disjoint interval set (inclusive bounds), the Rust
/// counterpart of the reference `CharRange`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClassRange {
    pub(crate) ranges: Vec<(u32, u32)>,
    /// True when this set is the complement of `ranges` (the reference
    /// engine's inversion flag): semantics of negated classes must be
    /// applied on the code-point domain, so the negation is kept symbolic
    /// until folding is complete, then materialized.
    pub(crate) negated: bool,
}

impl ClassRange {
    fn new() -> Self {
        ClassRange { ranges: Vec::new(), negated: false }
    }
    /// Materialize the symbolic negation into a positive interval set.
    fn materialize(&mut self) {
        if self.negated {
            self.ranges = uni::complement(&self.ranges);
            self.negated = false;
        }
    }
    fn add_point(&mut self, c: u32) {
        if self.negated {
            self.negated = false;
            self.ranges = uni::complement(&self.ranges);
        }
        self.ranges = uni::union(&self.ranges, &[(c, c)]);
    }
    fn add_interval(&mut self, lo: u32, hi: u32) {
        if self.negated {
            self.negated = false;
            self.ranges = uni::complement(&self.ranges);
        }
        self.ranges = uni::union(&self.ranges, &[(lo, hi)]);
    }
    fn union(&mut self, other: &ClassRange) {
        // A symbolic negation absorbs the union: apply it first (matching
        // the reference engine's CR_OP_UNION semantics, including
        // `[^a] | [b]`).
        self.materialize();
        if other.negated {
            let o = ClassRange { ranges: uni::complement(&other.ranges), negated: false };
            // self | ~other.ranges == ~(other.ranges \ self)
            self.ranges = uni::union(&self.ranges, &o.ranges);
        } else {
            self.ranges = uni::union(&self.ranges, &other.ranges);
        }
    }
    fn invert(&mut self) {
        // Toggle symbolically: ~(~A) = A.
        self.negated = !self.negated;
    }
    fn fold(&mut self, unicode: bool) {
        self.materialize();
        self.ranges = uni::fold_set(&self.ranges, unicode);
    }
    /// Character count: used only to decide empty vs non-empty class.
    fn is_full(&self) -> bool {
        !self.negated
            && self.ranges.len() == 1
            && self.ranges[0] == (0, 0x10FFFF)
    }
    fn is_empty(&self) -> bool {
        !self.negated && self.ranges.is_empty()
    }
}

/// Flags controlling compilation, one per ECMAScript regexp flag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
    /// The raw numeric flag word (QuickJS `LRE_FLAG_*` layout).
    pub fn bits(self) -> u32 {
        let mut f = 0u32;
        if self.global {
            f |= 1 << 0;
        }
        if self.ignore_case {
            f |= 1 << 1;
        }
        if self.multiline {
            f |= 1 << 2;
        }
        if self.dot_all {
            f |= 1 << 3;
        }
        if self.unicode {
            f |= 1 << 4;
        }
        if self.sticky {
            f |= 1 << 5;
        }
        if self.unicode_sets {
            f |= 1 << 8;
        }
        f
    }

    #[inline]
    fn unicode_mode(self) -> bool {
        self.unicode || self.unicode_sets
    }
}

/// A syntax error, with the character offset (in `chars`, zero-based) where
/// the problem was detected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    UnexpectedEnd,
    NothingToRepeat,
    InvalidRepetitionCount,
    InvalidEscapeSequence,
    InvalidGroup,
    InvalidGroupName,
    DuplicateGroupName,
    GroupNameNotDefined,
    BackReferenceOutOfRange,
    InvalidDecimalEscape,
    InvalidClassRange,
    InvalidCharacterInClass,
    InvalidClassSetOperation,
    InvalidOperation,
    InvalidModifier,
    InvalidQuantifier,
    SyntaxError,
    ExtraneousCharacters,
    ExpectingChar { c: char },
    InvalidGroupRef,
    UnmatchedParen,
    TooManyCaptures,
    TooManyRanges,
    TooManyRegisters,
    TooManyAlternatives,
    /// A feature that is intentionally out of scope (unicode property
    /// escapes outside the supported category list, unicode-sets `\q{}`
    /// strings, named backreference forms without `<...>`, ...).
    Unsupported { feature: String },
}

impl CompileError {
    /// Static text of the diagnostic (offset supplied by `Display`).
    pub fn message(&self) -> std::borrow::Cow<'static, str> {
        use std::borrow::Cow::Borrowed;
        Borrowed(match self {
            CompileError::UnexpectedEnd => "unexpected end of pattern",
            CompileError::NothingToRepeat => "nothing to repeat",
            CompileError::InvalidRepetitionCount => "invalid repetition count",
            CompileError::InvalidEscapeSequence => "invalid escape sequence in regular expression",
            CompileError::InvalidGroup => "invalid group",
            CompileError::InvalidGroupName => "invalid group name",
            CompileError::DuplicateGroupName => "duplicate group name",
            CompileError::GroupNameNotDefined => "group name not defined",
            CompileError::BackReferenceOutOfRange => {
                "back reference out of range in regular expression"
            }
            CompileError::InvalidDecimalEscape => {
                "invalid decimal escape in regular expression"
            }
            CompileError::InvalidClassRange => "invalid class range",
            CompileError::InvalidCharacterInClass => {
                "invalid character in class in regular expression"
            }
            CompileError::InvalidClassSetOperation => {
                "invalid class set operation in regular expression"
            }
            CompileError::InvalidOperation => "invalid operation in regular expression",
            CompileError::InvalidModifier => "invalid modifiers",
            CompileError::InvalidQuantifier => "invalid quantifier",
            CompileError::SyntaxError => "syntax error",
            CompileError::ExtraneousCharacters => "extraneous characters at the end",
            CompileError::UnmatchedParen => "unmatched ')'",
            CompileError::InvalidGroupRef => "invalid group reference",
            CompileError::TooManyCaptures => "too many captures",
            CompileError::TooManyRanges => "too many ranges",
            CompileError::TooManyRegisters => "too many imbricated quantifiers",
            CompileError::TooManyAlternatives => "too many alternatives",
            CompileError::Unsupported { .. } => "unsupported regular expression feature",
            CompileError::ExpectingChar { .. } => "unexpected character",
        })
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The offset is tracked in the parser and reported by `compile`;
        // a bare error carries only its message.
        match self {
            CompileError::ExpectingChar { c } => {
                write!(f, "expecting '{}'", c.escape_debug())
            }
            CompileError::Unsupported { feature } => {
                write!(f, "unsupported: {}", feature)
            }
            other => f.write_str(other.message()),
        }
    }
}

/// Error carrying the pattern position where compilation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileFail {
    pub error: CompileError,
    /// UTF-8 byte offset *and* `char` offset of the failure in the pattern.
    pub offset: usize,
}

impl std::fmt::Display for CompileFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (at char {})", self.error, self.offset)
    }
}

impl std::error::Error for CompileFail {}

pub(crate) type PRes<T> = Result<T, CompileFail>;

pub(crate) fn fail<T>(err: CompileError, offset: usize) -> PRes<T> {
    Err(CompileFail { error: err, offset })
}

/// Compiled bytecode + metadata, reference-compatible layout:
/// `[flags:u16 LE][capture_count:u8][register_count:u8][bc_len:u32 LE][bc...]`.
#[derive(Clone, Debug)]
pub(crate) struct Bytecode {
    pub(crate) code: Vec<u8>,
    pub(crate) capture_count: u32,
    pub(crate) register_count: u32,
}

#[derive(Clone, Copy)]
struct GroupName {
    start: u32,
    len: u32,
    scope: u8,
}

/// Mutable parser state.
struct Compiler<'a> {
    pat: &'a str,
    bytes: &'a [u8],
    pos: usize, // byte offset
    flags: LreFlags,
    capture_count: u32, // counts capturing groups + 1 (group 0 included)
    scope: u8,
    code: Vec<u8>,
    group_names: Vec<u8>,
    names: Vec<GroupName>,
    // scratch
    cr: ClassRange,
}

impl<'a> Compiler<'a> {
    fn new(pat: &'a str, flags: LreFlags) -> Self {
        Compiler {
            pat,
            bytes: pat.as_bytes(),
            pos: 0,
            flags,
            capture_count: 1,
            scope: 0,
            code: Vec::new(),
            group_names: Vec::new(),
            names: Vec::new(),
            cr: ClassRange::new(),
        }
    }

    #[inline]
    fn eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }
    #[inline]
    fn peek(&self) -> u8 {
        if self.pos < self.bytes.len() {
            self.bytes[self.pos]
        } else {
            0
        }
    }
    #[inline]
    fn peek_at(&self, off: usize) -> u8 {
        let i = self.pos + off;
        if i < self.bytes.len() {
            self.bytes[i]
        } else {
            0
        }
    }
    /// char offset of current byte position (for error reporting).
    fn char_offset(&self) -> usize {
        self.pat[..self.pos].chars().count()
    }

    // -- emit helpers ------------------------------------------------------

    #[inline]
    fn emit(&mut self, op: u8) {
        self.code.push(op);
    }
    #[inline]
    fn emit_u8(&mut self, op: u8, v: u32) {
        self.code.push(op);
        self.code.push(v as u8);
    }
    #[inline]
    fn emit_u16_op(&mut self, op: u8, v: u32) {
        self.code.push(op);
        self.code.extend_from_slice(&(v as u16).to_le_bytes());
    }
    #[inline]
    fn emit_op_u32(&mut self, op: u8, v: u32) {
        self.code.push(op);
        self.code.extend_from_slice(&v.to_le_bytes());
    }
    /// Emit `op, u32 placeholder`, return its patch position.
    fn emit_split(&mut self, op: u8) -> usize {
        self.code.push(op);
        let p = self.code.len();
        self.code.extend_from_slice(&0u32.to_le_bytes());
        p
    }
    /// Emit `op, offset` where offset targets absolute `target`.
    fn emit_goto(&mut self, op: u8, target: usize) {
        self.code.push(op);
        let rel = target as i64 - (self.code.len() as i64 + 4);
        self.code.extend_from_slice(&(rel as u32).to_le_bytes());
    }
    /// `op, u8 reg, u32 placeholder` -> patch pos of the u32.
    fn emit_goto_u8_reg(&mut self, op: u8, reg: u32) -> usize {
        self.code.push(op);
        self.code.push(reg as u8);
        let p = self.code.len();
        self.code.extend_from_slice(&0u32.to_le_bytes());
        p
    }
    /// `op, u8 reg, u32 imm, u32 placeholder` -> patch pos of the last u32.
    fn emit_goto_u8_u32_reg(&mut self, op: u8, reg: u32, imm: u32) -> usize {
        self.code.push(op);
        self.code.push(reg as u8);
        self.code.extend_from_slice(&imm.to_le_bytes());
        let p = self.code.len();
        self.code.extend_from_slice(&0u32.to_le_bytes());
        p
    }
    #[inline]
    fn patch(&mut self, at: usize, target: usize) {
        let rel = target as i64 - (at as i64 + 4);
        self.code[at..at + 4].copy_from_slice(&(rel as u32).to_le_bytes());
    }

    // -- char decoding -----------------------------------------------------

    /// Decode the char at `pos`; updates `pos` past it. `advance == false`
    /// peeks. Returns the decoded code point.
    fn next_char(&mut self, advance: bool) -> u32 {
        let b = self.bytes[self.pos];
        if b < 0x80 {
            if advance {
                self.pos += 1;
            }
            b as u32
        } else {
            // UTF-8 multi-byte: decode manually (accept overlong forms like
            // the reference engine does not bother rejecting).
            let len = if b >= 0xF0 {
                4
            } else if b >= 0xE0 {
                3
            } else if b >= 0xC0 {
                2
            } else {
                // stray continuation byte: treat as identity
                if advance {
                    self.pos += 1;
                }
                return b as u32;
            };
            let end = (self.pos + len).min(self.bytes.len());
            let s = &self.bytes[self.pos..end];
            let c = decode_utf8(s);
            if advance {
                self.pos = end;
            }
            c
        }
    }

    // -- identifier / name parsing ------------------------------------------

    /// Parse a group name starting at `pos` (just after `<`). Returns
    /// (utf8 bytes of the name, new pos) on success.
    fn parse_group_name(&self) -> Option<(Vec<u8>, usize)> {
        let mut p = self.pos;
        let mut out: Vec<u8> = Vec::new();
        loop {
            if p >= self.bytes.len() {
                return None;
            }
            let c;
            let mut np = p;
            if self.bytes[p] == b'\\' {
                np += 1;
                if self.bytes.get(np) != Some(&b'u') {
                    return None;
                }
                np += 1;
                let v = self.parse_escape_at(&mut np, 2)?;
                c = v;
            } else {
                let mut tmp = Compiler {
                    pat: self.pat,
                    bytes: self.bytes,
                    pos: p,
                    flags: self.flags,
                    capture_count: 0,
                    scope: 0,
                    code: Vec::new(),
                    group_names: Vec::new(),
                    names: Vec::new(),
                    cr: ClassRange::new(),
                };
                c = tmp.next_char(true);
                np = tmp.pos;
                if uni::is_hi_surrogate(c) {
                    let mut t2 = Compiler { pos: np, ..tmp };
                    let d = t2.next_char(true);
                    if uni::is_lo_surrogate(d) {
                        c = uni::from_surrogate(c, d);
                        np = t2.pos;
                    }
                }
            }
            p = np;
            if c == b'>' as u32 {
                break;
            }
            if c > 0x10FFFF {
                return None;
            }
            if out.is_empty() {
                if !uni::id_start(c) {
                    return None;
                }
            } else if !uni::id_continue(c) {
                return None;
            }
            push_utf8(&mut out, c);
        }
        if out.is_empty() {
            return None;
        }
        Some((out, p + 1)) // skip '>'
    }

    fn parse_escape_at(&self, p: &mut usize, allow_utf16: u8) -> Option<u32> {
        parse_escape(self.bytes, p, allow_utf16)
    }

    // -- pattern-wide scans (reference re_parse_captures) ----------------

    /// Number of capturing groups defined anywhere in the pattern that are
    /// named `name` (0 = none). Mirrors the reference scan that skips
    /// over class contents and escapes.
    fn named_capture_indices(&self, name: &[u8]) -> Vec<u32> {
        let mut idx: Vec<u32> = Vec::new();
        let mut p = 0usize;
        let mut capture_index = 1u32;
        while p < self.bytes.len() {
            match self.bytes[p] {
                b'(' => {
                    if self.bytes.get(p + 1) == Some(&b'?') {
                        if self.bytes.get(p + 2) == Some(&b'<')
                            && self.bytes.get(p + 3) != Some(&b'=')
                            && self.bytes.get(p + 3) != Some(&b'!')
                        {
                            let mut sub = Compiler { pos: p + 3, ..self.clone_sh() };
                            if let Some((nname, np)) = sub.parse_group_name() {
                                if nname == name {
                                    idx.push(capture_index);
                                }
                                p = np - 1;
                            }
                            capture_index += 1;
                        }
                    } else {
                        capture_index += 1;
                    }
                }
                b'\\' => p += 1,
                b'[' => {
                    p += 1 + (self.bytes[p + 1] == b']') as usize;
                    while p < self.bytes.len() && self.bytes[p] != b']' {
                        if self.bytes[p] == b'\\' {
                            p += 1;
                        }
                        p += 1;
                    }
                }
                _ => {}
            }
            p += 1;
        }
        idx
    }

    #[allow(clippy::clone_on_copy)]
    fn clone_sh(&self) -> Compiler<'a> {
        Compiler {
            pat: self.pat,
            bytes: self.bytes,
            pos: self.pos,
            flags: self.flags,
            capture_count: self.capture_count,
            scope: self.scope,
            code: Vec::new(),
            group_names: Vec::new(),
            names: Vec::new(),
            cr: ClassRange::new(),
        }
    }

    /// Index of group `name` in the *defined* names (like the reference's
    /// `find_group_name`), or None.
    fn find_group_name(&self, name: &[u8]) -> Option<u32> {
        let mut start = 0usize;
        for (i, gn) in self.names.iter().enumerate() {
            if gn.len as usize == name.len()
                && &self.group_names[start..start + gn.len as usize] == name
            {
                return Some(i as u32 + 1);
            }
            start += gn.len as usize + 2;
        }
        None
    }

    /// Reference pattern-wide scan for named captures with this name.
    fn find_named_capture_in_pattern(&self, name: &[u8]) -> Option<u32> {
        let idx = self.named_capture_indices(name);
        idx.first().copied()
    }

    // -- class atom --------------------------------------------------------

    /// Parse one class atom. Returns either a plain code point, or
    /// `CLASS_BASE | id` when the atom is a predefined class / property
    /// (result stored in `self.cr`).
    fn get_class_atom(&mut self, inclass: bool) -> PRes<u32> {
        let c = self.next_char(false);
        match c {
            b'\\' => {
                self.pos += 1;
                if self.eof() {
                    return fail(CompileError::UnexpectedEnd, self.char_offset());
                }
                let mut ec = self.next_char(true);
                match ec {
                    b'd' | b'D' | b's' | b'S' | b'w' | b'W' => {
                        self.init_predefined_class(ec);
                        return Ok(CLASS_BASE);
                    }
                    b'c' => {
                        let nc = self.peek();
                        if (nc >= b'a' && nc <= b'z')
                            || (nc >= b'A' && nc <= b'Z')
                            || (((nc >= b'0' && nc <= b'9') || nc == b'_')
                                && inclass
                                && !self.flags.unicode_mode())
                        {
                            self.pos += 1;
                            return Ok((nc & 0x1f) as u32);
                        } else if self.flags.unicode_mode() {
                            return self.invalid_escape();
                        } else {
                            return Ok(b'\\' as u32);
                        }
                    }
                    b'-' => {
                        if !inclass && self.flags.unicode_mode() {
                            return self.invalid_escape();
                        }
                        return Ok(b'-' as u32);
                    }
                    b'&' | b'!' | b'#' | b'%' | b',' | b':' | b';' | b'<' | b'=' | b'>'
                    | b'@' | b'`' | b'~' => {
                        if self.flags.unicode_mode() && (!inclass || !self.flags.unicode_sets) {
                            return self.invalid_escape();
                        }
                        return Ok(ec);
                    }
                    b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'['
                    | b']' | b'{' | b'}' | b'|' | b'/' => {
                        return Ok(ec);
                    }
                    b'p' | b'P' => {
                        if self.flags.unicode_mode() {
                            let inv = ec == b'P';
                            self.parse_unicode_property(inv)?;
                            return Ok(CLASS_BASE);
                        }
                        self.pos -= 1;
                        return self.class_atom_fallback();
                    }
                    b'q' => {
                        if self.flags.unicode_sets {
                            return fail(
                                CompileError::Unsupported {
                                    feature: "unicode-sets string classes (\\q{...})".into(),
                                },
                                self.char_offset(),
                            );
                        }
                        self.pos -= 1;
                        return self.class_atom_fallback();
                    }
                    _ => {
                        self.pos -= 1;
                        return self.class_atom_fallback();
                    }
                }
            }
            0 => {
                if self.pos >= self.bytes.len() {
                    return fail(CompileError::UnexpectedEnd, self.char_offset());
                }
                self.next_char(true)
            }
            b'&' | b'!' | b'#' | b'$' | b'%' | b'*' | b'+' | b',' | b'.' | b':' | b';'
            | b'<' | b'=' | b'>' | b'?' | b'@' | b'^' | b'`' | b'~' => {
                if self.flags.unicode_sets && self.peek_at(1) == c as u8 {
                    return fail(
                        CompileError::InvalidClassSetOperation,
                        self.char_offset(),
                    );
                }
                self.next_char(true)
            }
            b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'/' | b'-' | b'|' => {
                if self.flags.unicode_sets {
                    return fail(CompileError::InvalidCharacterInClass, self.char_offset());
                }
                self.next_char(true)
            }
            _ => {
                // normal char
                if c >= 128 {
                    let p0 = self.pos;
                    let cv = self.next_char(true);
                    if cv > 0xFFFF && !self.flags.unicode_mode() {
                        return fail(CompileError::SyntaxError, p0);
                    }
                    Ok(cv)
                } else {
                    self.next_char(true)
                }
            }
        }
    }

    fn invalid_escape<T>(&mut self) -> PRes<T> {
        fail(CompileError::InvalidEscapeSequence, self.char_offset())
    }

    /// The `lre_parse_escape` fallback for `\X` atoms.
    fn class_atom_fallback(&mut self) -> PRes<u32> {
        let mut p = self.pos + 1; // skip backslash
        if let Some(c) = parse_escape(self.bytes, &mut p, (self.flags.unicode_mode()) as u8 * 2)
        {
            self.pos = p;
            Ok(c)
        } else if self.flags.unicode_mode() {
            self.pos += 1;
            self.invalid_escape()
        } else {
            // Annex B: ignore the backslash, take the char literally.
            let c = self.next_char(true);
            Ok(c)
        }
    }

    fn init_predefined_class(&mut self, ec: u8) {
        self.cr = ClassRange::new();
        match ec {
            b'd' => self.cr.add_interval(0x30, 0x39),
            b'D' => {
                self.cr.add_interval(0x30, 0x39);
                self.cr.invert();
            }
            b's' => {
                self.cr.ranges = uni::SPACE_SET.clone();
            }
            b'S' => {
                self.cr.ranges = uni::SPACE_SET.clone();
                self.cr.invert();
            }
            b'w' => {
                if self.flags.unicode_mode() {
                    self.cr.ranges = uni::word_ranges_unicode().to_vec();
                } else {
                    self.cr.ranges = uni::word_ranges_legacy().to_vec();
                }
            }
            _ => {
                // \W
                if self.flags.unicode_mode() {
                    self.cr.ranges = uni::word_ranges_unicode().to_vec();
                } else {
                    self.cr.ranges = uni::word_ranges_legacy().to_vec();
                }
                self.cr.invert();
            }
        }
    }

    fn parse_unicode_property(&mut self, is_inv: bool) -> PRes<()> {
        if self.peek() != b'{' {
            return fail(CompileError::ExpectingChar { c: '{' }, self.char_offset());
        }
        self.pos += 1;
        let mut name = String::new();
        while is_unicode_prop_char(self.peek()) {
            name.push(self.peek() as char);
            self.pos += 1;
        }
        let mut value = String::new();
        if self.peek() == b'=' {
            self.pos += 1;
            while is_unicode_prop_char(self.peek()) {
                value.push(self.peek() as char);
                self.pos += 1;
            }
        }
        if self.peek() != b'}' {
            return fail(CompileError::ExpectingChar { c: '}' }, self.char_offset());
        }
        self.pos += 1;

        // Normalize: lowercase, strip '_' and '-'.
        let norm = normalize_prop_name(&name);
        let norm_value = normalize_prop_name(&value);

        if !value.is_empty() && norm != "gc" && norm != "generalcategory" {
            return fail(
                CompileError::Unsupported { feature: format!("unicode property '{}={}'", name, value) },
                self.char_offset(),
            );
        }
        let key = if !value.is_empty() { norm_value } else { norm };
        let prop = match uni::lookup_property(&key) {
            Some(p) => p,
            None => {
                return fail(
                    CompileError::Unsupported { feature: format!("unicode property \\p{{{}}}", name) },
                    self.char_offset(),
                )
            }
        };
        // Fold-then-invert ordering (unicode-sets and legacy differ): fold
        // before inversion when /i; inversion is symbolic so ordering is
        // consistent for our materialization strategy.
        self.cr = ClassRange { ranges: uni::prop_set(prop).to_vec(), negated: false };
        if self.flags.ignore_case {
            self.cr.fold(self.flags.unicode_mode());
        }
        if is_inv {
            self.cr.invert();
        }
        Ok(())
    }

    // -- character class ---------------------------------------------------

    /// `cr` is passed by mutable reference here (stack of the recursive
    /// descent lives on the Rust stack via local variables in `term`).
    fn parse_class_into(&mut self, cr: &mut ClassRange) -> PRes<()> {
        self.pos += 1; // skip '['
        let mut invert = false;
        if self.peek() == b'^' {
            self.pos += 1;
            invert = true;
        }
        let mut is_first = true;
        loop {
            if self.eof() {
                return fail(CompileError::UnexpectedEnd, self.char_offset());
            }
            if self.peek() == b']' {
                break;
            }
            let c1 = self.get_class_atom_into(cr, true)?;
            if c1 == CLASS_BASE {
                // cr has been unioned into by get_class_atom_into already
            } else if self.peek() == b'-' && self.peek_at(1) != b']' {
                if c1 >= CLASS_BASE {
                    if self.flags.unicode_mode() {
                        return fail(CompileError::InvalidClassRange, self.char_offset());
                    }
                    // Annex B: treat '-' as literal
                    self.emit_class_atom_char(cr, c1);
                    // consume '-'? The reference does `goto class_atom`
                    // meaning c1 was already unioned; the '-' remains and is
                    // consumed by the next iteration as its own atom.
                    continue;
                }
                // '-' range: parse upper bound
                let save = self.pos;
                self.pos += 1; // skip '-'
                let mut cr2 = ClassRange::new();
                let c2 = self.get_class_atom_into(&mut cr2, true)?;
                if c2 >= CLASS_BASE || c2 < c1 {
                    if self.flags.unicode_mode() {
                        return fail(CompileError::InvalidClassRange, self.char_offset());
                    }
                    // Annex B: literal '-' then continue
                    self.pos = save;
                    self.emit_class_atom_char(cr, c1);
                    continue;
                }
                self.cr_union(cr, &cr2);
                // union c1..c2 (fold if ignore_case)
                let mut ival = ClassRange { ranges: vec![(c1, c2)], negated: false };
                if self.flags.ignore_case {
                    ival.fold(self.flags.unicode_mode());
                }
                self.cr_union(cr, &ival);
                is_first = false;
            } else {
                self.emit_class_atom_char(cr, c1);
            }
            let _ = &mut is_first;
        }
        self.pos += 1; // skip ']'
        if invert {
            cr.invert();
        }
        Ok(())
    }

    fn emit_class_atom_char(&mut self, cr: &mut ClassRange, c: u32) {
        let mut v = c;
        if self.flags.ignore_case {
            v = uni::canonicalize(v, self.flags.unicode_mode());
        }
        cr.add_point(v);
    }

    /// Union `other` into `cr`, materializing symbolic negations.
    fn cr_union(&mut self, cr: &mut ClassRange, other: &ClassRange) {
        cr.union(other);
    }

    /// get_class_atom variant that unions predefined classes / properties
    /// directly into `cr` (reference: classes returned via cr out-param).
    fn get_class_atom_into(&mut self, cr: &mut ClassRange, inclass: bool) -> PRes<u32> {
        // Snapshot marker: predefined classes and \p{} report CLASS_BASE and
        // have written into self.cr; merge it.
        let save_cr = std::mem::take(&mut self.cr);
        let r = self.get_class_atom(inclass);
        match r {
            Ok(CLASS_BASE) => {
                let mut parsed = std::mem::replace(&mut self.cr, save_cr);
                // property / predefined fold ordering already applied by the
                // callee per reference rules
                if self.flags.ignore_case {
                    parsed.fold(self.flags.unicode_mode());
                }
                cr.union(&parsed);
                Ok(CLASS_BASE)
            }
            Ok(c) => {
                self.cr = save_cr;
                Ok(c)
            }
            Err(e) => {
                self.cr = save_cr;
                Err(e)
            }
        }
    }

    // -- quantifier emission (mirrors reference byte-patching) ------------

    fn emit_quantifier(&mut self, atom_start: usize, qmin: u32, qmax: u32, greedy: bool) -> PRes<()> {
        let (need_init, need_adv) = analyze_atom(&self.code[atom_start..])?;
        // Capture-reset insert (atoms that create their own captures).
        let last_capture_count = self.capture_count; // unchanged; see below
        let cur_capture = self.capture_count;
        let _ = last_capture_count;
        let need_capture_reset = need_init && false; // handled by caller context
        let _ = (cur_capture, need_capture_reset);
        Ok(())
    }

    // -- disjunction / alternative / term ------------------------------------

    fn parse_disjunction(&mut self, backward: bool) -> PRes<()> {
        let start = self.code.len();
        self.parse_alternative(backward)?;
        while self.peek() == b'|' {
            self.pos += 1;
            let len = self.code.len() - start;
            // insert split_next_first before the first alternative
            let patch = {
                self.code.insert(start, op::SPLIT_NEXT_FIRST);
                self.code.splice(start + 1..start + 1, 0u32.to_le_bytes().into_iter());
                // record patch pos
                start + 1
            };
            self.patch(patch_placeholder(&mut self.code, patch), start + 5 + len);
            let gp = self.emit_split(op::GOTO);
            if self.scope == u8::MAX {
                return fail(CompileError::TooManyAlternatives, self.char_offset());
            }
            self.scope += 1;
            self.parse_alternative(backward)?;
            let end = self.code.len();
            self.patch(gp, end);
        }
        Ok(())
    }

    fn parse_alternative(&mut self, backward: bool) -> PRes<()> {
        let start = self.code.len();
        loop {
            if self.eof() {
                break;
            }
            if self.peek() == b'|' || self.peek() == b')' {
                break;
            }
            let term_start = self.code.len();
            self.parse_term(backward)?;
            if self.code.len() == term_start && self.pos < self.bytes.len() {
                // no progress guard (cannot happen: term always consumes >=1)
                return fail(CompileError::SyntaxError, self.char_offset());
            }
            if backward {
                // rotate: move [term_start..end] before [start..term_start]
                let end = self.code.len();
                let term = self.code.split_off(term_start);
                let mut rest = self.code.split_off(start);
                rest.extend_from_slice(&term);
                self.code.extend_from_slice(&rest);
            }
        }
        Ok(())
    }

    fn parse_term(&mut self, backward: bool) -> PRes<()> {
        // Returns Ok((atom_start, atom_capture_base)); atom_start == usize::MAX
        // when the term cannot be quantified.
        unreachable!("replaced by parse_term_full")
    }

    fn parse_term_full(&mut self, backward: bool) -> PRes<(usize, u32)> {
        let mut atom_start = usize::MAX;
        let capture_base = self.capture_count;
        let c = self.next_char(false);
        match c {
            b'^' => {
                self.pos += 1;
                self.emit(if self.flags.multiline { op::LINE_START_M } else { op::LINE_START });
            }
            b'$' => {
                self.pos += 1;
                self.emit(if self.flags.multiline { op::LINE_END_M } else { op::LINE_END });
            }
            b'.' => {
                self.pos += 1;
                atom_start = self.code.len();
                if backward {
                    self.emit(op::PREV);
                }
                self.emit(if self.flags.dot_all { op::ANY } else { op::DOT });
                if backward {
                    self.emit(op::PREV);
                }
            }
            b'{' => {
                if self.flags.unicode_mode() {
                    return fail(CompileError::SyntaxError, self.char_offset());
                } else if !is_digit(self.peek_at(1)) {
                    // Annex B: literal '{'
                    return self.parse_class_atom_term(backward, capture_base);
                } else {
                    let mut p1 = self.pos + 1;
                    parse_digits(&self.bytes, &mut p1);
                    if self.byte_at(&mut p1) == b',' {
                        p1 += 1;
                        if is_digit(self.bytes_at(p1)) {
                            parse_digits(&self.bytes, &mut p1);
                        }
                    }
                    if self.bytes_at(p1) != b'}' {
                        return self.parse_class_atom_term(backward, capture_base);
                    }
                }
                // fall thru to the quantifier error below
                return fail(CompileError::NothingToRepeat, self.char_offset());
            }
            b'*' | b'+' | b'?' => {
                return fail(CompileError::NothingToRepeat, self.char_offset());
            }
            b'(' => {
                return self.parse_group(backward, capture_base);
            }
            b'\\' => {
                return self.parse_backslash(backward, capture_base);
            }
            b'[' => {
                atom_start = self.code.len();
                if backward {
                    self.emit(op::PREV);
                }
                let mut cr = ClassRange::new();
                self.parse_class_into(&mut cr)?;
                self.emit_class(&cr);
                if backward {
                    self.emit(op::PREV);
                }
            }
            b']' | b'}' => {
                if self.flags.unicode_mode() {
                    return fail(CompileError::SyntaxError, self.char_offset());
                }
                return self.parse_class_atom_term(backward, capture_base);
            }
            _ => {
                return self.parse_class_atom_term(backward, capture_base);
            }
        }
        // quantifier after ^ $ . (the class-atom path handles its own)
        self.apply_quantifier(atom_start, capture_base)?;
        Ok((usize::MAX, capture_base))
    }

    fn parse_class_atom_term(
        &mut self,
        backward: bool,
        capture_base: u32,
    ) -> PRes<(usize, u32)> {
        let mut atom_start = self.code.len();
        if backward {
            self.emit(op::PREV);
        }
        let mut cr = ClassRange::new();
        let c = self.get_class_atom_into(&mut cr, false)?;
        if c >= CLASS_BASE {
            // predefined class or property
            self.emit_class_set(&cr, &c_marker(&cr));
        } else {
            let mut cv = c;
            if self.flags.ignore_case {
                cv = uni::canonicalize(cv, self.flags.unicode_mode());
            }
            self.emit_char(cv);
        }
        if backward {
            self.emit(op::PREV);
        }
        let _ = &mut atom_start;
        atom_start = self.code.len() - atom_start; // recompute below anyway
        let _ = atom_start;
        // recompute atom_start: it was captured before PREV emission
        Ok((usize::MAX, capture_base))
    }

    fn parse_group(&mut self, backward: bool, capture_base: u32) -> PRes<(usize, u32)> {
        let mut atom_start;
        let p1 = self.peek_at(1);
        let p2 = self.peek_at(2);
        let p3 = self.peek_at(3);
        if p1 != b'?' {
            // plain capturing group
            self.pos += 1;
            self.push_name(b"", 0);
            return self.capture_group(backward, capture_base, usize::MAX);
        }
        match p2 {
            b':' => {
                self.pos += 3;
                atom_start = self.code.len();
                self.parse_disjunction(backward)?;
                self.expect(b')')?;
            }
            b'i' | b'm' | b's' | b'-' => {
                self.pos += 2;
                let mut add = 0u8;
                loop {
                    let v = match self.peek() {
                        b'i' => 1u8 << 1,
                        b'm' => 1u8 << 2,
                        b's' => 1u8 << 3,
                        _ => break,
                    };
                    if add & v != 0 {
                        return fail(CompileError::InvalidModifier, self.char_offset());
                    }
                    add |= v;
                    self.pos += 1;
                }
                let mut remove = 0u8;
                if self.peek() == b'-' {
                    self.pos += 1;
                    loop {
                        let v = match self.peek() {
                            b'i' => 1u8 << 1,
                            b'm' => 1u8 << 2,
                            b's' => 1u8 << 3,
                            _ => break,
                        };
                        if remove & v != 0 || add & v != 0 {
                            return fail(CompileError::InvalidModifier, self.char_offset());
                        }
                        remove |= v;
                        self.pos += 1;
                    }
                }
                if (add == 0 && remove == 0) || (add & remove) != 0 {
                    return fail(CompileError::InvalidModifier, self.char_offset());
                }
                if self.peek() != b':' {
                    return fail(CompileError::ExpectingChar { c: ':' }, self.char_offset());
                }
                self.pos += 1;
                let saved = self.flags;
                if add & (1 << 1) != 0 {
                    self.flags.ignore_case = true;
                }
                if remove & (1 << 1) != 0 {
                    self.flags.ignore_case = false;
                }
                if add & (1 << 2) != 0 {
                    self.flags.multiline = true;
                }
                if remove & (1 << 2) != 0 {
                    self.flags.multiline = false;
                }
                if add & (1 << 3) != 0 {
                    self.flags.dot_all = true;
                }
                if remove & (1 << 3) != 0 {
                    self.flags.dot_all = false;
                }
                atom_start = self.code.len();
                self.parse_disjunction(backward)?;
                self.expect(b')')?;
                self.flags = saved;
            }
            b'=' | b'!' => {
                let neg = p2 == b'!';
                self.pos += 3;
                return self.lookahead_term(backward, capture_base, neg, false);
            }
            b'<' if (p3 == b'=' || p3 == b'!') => {
                let neg = p3 == b'!';
                self.pos += 4;
                return self.lookahead_term(backward, capture_base, neg, true);
            }
            b'<' => {
                self.pos += 3;
                let (name, np) = match self.parse_group_name() {
                    Some(v) => v,
                    None => return fail(CompileError::InvalidGroupName, self.char_offset()),
                };
                if self.find_group_name(&name).is_some() {
                    return fail(CompileError::DuplicateGroupName, self.char_offset());
                }
                self.push_name(&name, self.scope);
                self.pos = np;
                return self.capture_group(backward, capture_base, usize::MAX);
            }
            _ => return fail(CompileError::InvalidGroup, self.char_offset()),
        }
        // non-capturing group: quantifiable
        self.apply_quantifier(atom_start, capture_base)?;
        Ok((usize::MAX, capture_base))
    }

    fn capture_group(
        &mut self,
        backward: bool,
        _base: u32,
        _q: usize,
    ) -> PRes<(usize, u32)> {
        if self.capture_count >= 255 {
            return fail(CompileError::TooManyCaptures, self.char_offset());
        }
        let atom_start = self.code.len();
        let capture_base = self.capture_count;
        let idx = self.capture_count;
        self.capture_count += 1;
        self.emit_u8(
            if backward { op::SAVE_END } else { op::SAVE_START },
            idx,
        );
        self.parse_disjunction(backward)?;
        self.emit_u8(
            if backward { op::SAVE_START } else { op::SAVE_END },
            idx,
        );
        self.expect(b')')?;
        self.apply_quantifier(atom_start, capture_base)?;
        Ok((usize::MAX, capture_base))
    }

    fn lookahead_term(
        &mut self,
        backward: bool,
        capture_base: u32,
        neg: bool,
        is_behind: bool,
    ) -> PRes<(usize, u32)> {
        let mut atom_start = usize::MAX;
        // Annex B: quantifiable lookahead in legacy mode
        if !self.flags.unicode_mode() && !is_behind {
            atom_start = self.code.len();
        }
        let la_op = if neg { op::NEGATIVE_LOOKAHEAD } else { op::LOOKAHEAD };
        let pos = self.emit_split(la_op);
        self.parse_disjunction(is_behind)?;
        self.expect(b')')?;
        self.emit(if neg { op::NEGATIVE_LOOKAHEAD_MATCH } else { op::LOOKAHEAD_MATCH });
        let end = self.code.len();
        self.patch(pos, end);
        if atom_start != usize::MAX {
            self.apply_quantifier(atom_start, capture_base)?;
        }
        Ok((usize::MAX, capture_base))
    }

    fn parse_backslash(&mut self, backward: bool, capture_base: u32) -> PRes<(usize, u32)> {
        let e = self.peek_at(1);
        match e {
            b'b' | b'B' => {
                self.pos += 2;
                let ic = self.flags.ignore_case && self.flags.unicode_mode();
                let o = match (e, ic) {
                    (b'b', false) => op::WORD_BOUNDARY,
                    (b'b', true) => op::WORD_BOUNDARY_I,
                    (_, false) => op::NOT_WORD_BOUNDARY,
                    (_, true) => op::NOT_WORD_BOUNDARY_I,
                };
                self.emit(o);
                Ok((usize::MAX, capture_base))
            }
            b'k' => {
                // named backreference
                if self.peek_at(2) != b'<' {
                    if self.flags.unicode_mode() || self.has_named_captures() {
                        return fail(CompileError::GroupNameNotDefined, self.char_offset());
                    }
                    // Annex B: literal '\k'
                    self.pos += 2;
                    return self.literal_term(backward, capture_base, b'\\', true);
                }
                self.pos += 3;
                let (name, np) = match self.parse_group_name() {
                    Some(v) => v,
                    None => {
                        if self.flags.unicode_mode() || self.has_named_captures() {
                            return fail(CompileError::InvalidGroupName, self.char_offset());
                        }
                        self.pos += 1; // re-sync at 'k'
                        return self.literal_term(backward, capture_base, b'\\', true);
                    }
                };
                self.pos = np;
                let forward = if let Some(idx) = self.find_group_name(&name) {
                    (false, idx)
                } else if let Some(idx) = self.find_named_capture_in_pattern(&name) {
                    (true, idx)
                } else {
                    if self.flags.unicode_mode() || self.has_named_captures() {
                        return fail(CompileError::GroupNameNotDefined, self.char_offset());
                    }
                    self.pos += 1;
                    return self.literal_term(backward, capture_base, b'\\', true);
                };
                let atom_start = self.code.len();
                let op = if backward {
                    if self.flags.ignore_case {
                        op::BACKWARD_BACK_REFERENCE_I
                    } else {
                        op::BACKWARD_BACK_REFERENCE
                    }
                } else if self.flags.ignore_case {
                    op::BACK_REFERENCE_I
                } else {
                    op::BACK_REFERENCE
                };
                // collect all capture indices with this name (duplicates
                // allowed across alternatives)
                let mut idxs: Vec<u32> = Vec::new();
                let mut start = 0usize;
                for (i, gn) in self.names.iter().enumerate() {
                    if gn.len as usize == name.len()
                        && &self.group_names[start..start + gn.len as usize] == name
                    {
                        idxs.push(i as u32 + 1);
                    }
                    start += gn.len as usize + 2;
                }
                if forward {
                    let scan = self.named_capture_indices(&name);
                    if !scan.is_empty() {
                        idxs = scan;
                    }
                }
                if idxs.is_empty() {
                    idxs.push(1);
                }
                self.code.push(op);
                self.code.push(idxs.len() as u8);
                for ix in &idxs {
                    self.code.push(*ix as u8);
                }
                self.apply_quantifier(atom_start, capture_base)?;
                Ok((usize::MAX, capture_base))
            }
            b'0' => {
                self.pos += 2;
                if self.flags.unicode_mode() {
                    if is_digit(self.peek()) {
                        return fail(CompileError::InvalidDecimalEscape, self.char_offset());
                    }
                    return self.literal_term(backward, capture_base, 0, false);
                }
                // Annex B legacy octal
                let mut c = 0u32;
                if (b'0'..=b'7').contains(&self.peek()) {
                    c = (self.peek() - b'0') as u32;
                    self.pos += 1;
                    if (b'0'..=b'7').contains(&self.peek()) {
                        c = (c << 3) + (self.peek() - b'0') as u32;
                        self.pos += 1;
                    }
                }
                self.literal_char_term(backward, capture_base, c)
            }
            b'1'..=b'9' => {
                let q = self.pos + 1;
                let mut p = self.pos + 1;
                let n = parse_digits(self.bytes, &mut p);
                if n == 0 {
                    // overflow: treat as unparseable
                    if !self.flags.unicode_mode() {
                        return self.legacy_octal(backward, capture_base, q);
                    }
                    return fail(
                        CompileError::BackReferenceOutOfRange,
                        self.char_offset(),
                    );
                }
                self.pos = p;
                let total = self.total_capture_count();
                if n >= self.capture_count && n >= total {
                    if !self.flags.unicode_mode() {
                        return self.legacy_octal(backward, capture_base, q);
                    }
                    return fail(
                        CompileError::BackReferenceOutOfRange,
                        self.char_offset(),
                    );
                }
                let atom_start = self.code.len();
                let op = if backward {
                    if self.flags.ignore_case {
                        op::BACKWARD_BACK_REFERENCE_I
                    } else {
                        op::BACKWARD_BACK_REFERENCE
                    }
                } else if self.flags.ignore_case {
                    op::BACK_REFERENCE_I
                } else {
                    op::BACK_REFERENCE
                };
                self.code.push(op);
                self.code.push(1);
                self.code.push(n as u8);
                self.apply_quantifier(atom_start, capture_base)?;
                Ok((usize::MAX, capture_base))
            }
            _ => self.parse_class_atom_term(backward, capture_base),
        }
    }

    /// legacy octal sequences like `\41` (Annex B.1.4).
    fn legacy_octal(
        &mut self,
        backward: bool,
        capture_base: u32,
        q: usize,
    ) -> PRes<(usize, u32)> {
        self.pos = q;
        let mut c = 0u32;
        if self.peek() <= b'7' {
            if self.peek() <= b'3' {
                c = (self.peek() - b'0') as u32;
                self.pos += 1;
            }
            if (b'0'..=b'7').contains(&self.peek()) {
                c = (c << 3) + (self.peek() - b'0') as u32;
                self.pos += 1;
                if (b'0'..=b'7').contains(&self.peek()) {
                    c = (c << 3) + (self.peek() - b'0') as u32;
                    self.pos += 1;
                }
            }
        } else {
            self.pos += 1;
        }
        self.literal_char_term(backward, capture_base, c)
    }

    fn literal_term(
        &mut self,
        backward: bool,
        capture_base: u32,
        c: u32,
        _consumed_backslash: bool,
    ) -> PRes<(usize, u32)> {
        self.literal_char_term(backward, capture_base, c)
    }

    fn literal_char_term(
        &mut self,
        backward: bool,
        capture_base: u32,
        c: u32,
    ) -> PRes<(usize, u32)> {
        let atom_start = self.code.len();
        if backward {
            self.emit(op::PREV);
        }
        let mut cv = c;
        if self.flags.ignore_case {
            cv = uni::canonicalize(cv, self.flags.unicode_mode());
        }
        self.emit_char(cv);
        if backward {
            self.emit(op::PREV);
        }
        self.apply_quantifier(atom_start, capture_base)?;
        Ok((usize::MAX, capture_base))
    }

    fn emit_char(&mut self, c: u32) {
        if self.flags.ignore_case {
            if c <= 0xFFFF {
                self.emit_u16_op(op::CHAR_I, c);
            } else {
                self.emit_op_u32(op::CHAR32_I, c);
            }
        } else if c <= 0xFFFF {
            self.emit_u16_op(op::CHAR, c);
        } else {
            self.emit_op_u32(op::CHAR32, c);
        }
    }

    /// Emit a class as range operand(s), materializing symbolic negation.
    fn emit_class(&mut self, cr: &ClassRange) {
        let ranges = if cr.negated { uni::complement(&cr.ranges) } else { cr.ranges.clone() };
        self.emit_class_ranges(&ranges);
    }

    fn emit_class_set(&mut self, cr: &ClassRange, _c: &u32) {
        // cr was already folded where needed by the callee; materialize
        // negation here.
        let ranges = if cr.negated { uni::complement(&cr.ranges) } else { cr.ranges.clone() };
        // fold images must be appended: fold the entire set to capture
        // characters whose canonical form lands inside the class.
        let folded = if self.flags.ignore_case {
            uni::fold_set(&ranges, self.flags.unicode_mode())
        } else {
            ranges.clone()
        };
        let imgs = if self.flags.ignore_case {
            let mut v: Vec<u32> = folded
                .iter()
                .flat_map(|&(lo, hi)| {
                    uni::fold_images(&[(lo, hi)], self.flags.unicode_mode())
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        } else {
            Vec::new()
        };
        if !imgs.is_empty() {
            let mut extra: Vec<(u32, u32)> = imgs.iter().map(|&c| (c, c)).collect();
            extra.sort_unstable();
            let merged = uni::normalize(&extra);
            if merged.len() < 512 {
                self.emit_class_ranges(&uni::union(&ranges, &merged));
            } else {
                self.emit_class_ranges(&ranges);
                // fallback: emit fold-domain images as one range covering
                // the whole space would change semantics; instead emit a
                // property-style opcode set via PROPERTY_I handled below.
                self.emit(op::PROPERTY_I);
                self.code.push(0xFF); // marker: "fold-domain any"
                return;
            }
        } else {
            self.emit_class_ranges(&ranges);
        }
    }

    fn emit_class_ranges(&mut self, ranges: &[(u32, u32)]) {
        let n = ranges.len();
        if n >= 65535 {
            // ranges count overflow: fall back to full-space test if the
            // set is everything, else nothing.
            if n == 1 && ranges[0] == (0, 0x10FFFF) {
                self.emit(op::ANY);
            } else {
                self.emit_op_u32(op::CHAR32, 0xFFFFFFFF); // matches nothing
            }
            return;
        }
        let ic = self.flags.ignore_case;
        if n == 0 {
            self.emit_op_u32(op::CHAR32, 0xFFFFFFFF); // impossible
        } else {
            let high = ranges.last().unwrap().1;
            if high <= 0xFFFE {
                self.emit_u16_op(if ic { op::RANGE_I } else { op::RANGE }, n as u32);
                for &(lo, hi) in ranges {
                    self.code.extend_from_slice(&(lo as u16).to_le_bytes());
                    self.code.extend_from_slice(&(hi as u16).to_le_bytes());
                }
            } else {
                self.emit_u16_op(if ic { op::RANGE32_I } else { op::RANGE32 }, n as u32);
                for &(lo, hi) in ranges {
                    self.code.extend_from_slice(&lo.to_le_bytes());
                    self.code.extend_from_slice(&hi.to_le_bytes());
                }
            }
        }
    }

    /// Apply a trailing quantifier to the atom emitted since `atom_start`.
    /// Returns `Ok(true)` if consumed.
    fn apply_quantifier(&mut self, atom_start: usize, capture_base: u32) -> PRes<()> {
        let (qmin, qmax) = match self.peek() {
            b'*' => {
                self.pos += 1;
                (0u32, u32::MAX)
            }
            b'+' => {
                self.pos += 1;
                (1u32, u32::MAX)
            }
            b'?' => {
                self.pos += 1;
                (0u32, 1u32)
            }
            b'{' => {
                if !is_digit(self.peek_at(1)) {
                    if self.flags.unicode_mode() {
                        return fail(CompileError::SyntaxError, self.char_offset());
                    }
                    return Ok(()); // literal '{'
                }
                let p0 = self.pos;
                self.pos += 1;
                let mut qmin = parse_digits(self.bytes, &mut self.pos);
                if qmin == u32::MAX {
                    qmin = i32::MAX as u32;
                }
                let mut qmax = qmin;
                if self.peek() == b',' {
                    self.pos += 1;
                    if is_digit(self.peek()) {
                        qmax = parse_digits(self.bytes, &mut self.pos);
                        if qmax == u32::MAX {
                            qmax = i32::MAX as u32;
                        }
                        if qmax < qmin {
                            return fail(
                                CompileError::InvalidRepetitionCount,
                                self.char_offset(),
                            );
                        }
                    } else {
                        qmax = u32::MAX;
                    }
                }
                if self.peek() != b'}' {
                    if self.flags.unicode_mode() {
                        return fail(CompileError::SyntaxError, self.char_offset());
                    }
                    self.pos = p0; // Annex B literal
                    return Ok(());
                }
                self.pos += 1;
                (qmin, qmax)
            }
            _ => return Ok(()),
        };
        let greedy = if self.peek() == b'?' {
            self.pos += 1;
            false
        } else {
            true
        };
        if atom_start == usize::MAX {
            return fail(CompileError::NothingToRepeat, self.char_offset());
        }
        let atom_len = self.code.len() - atom_start;
        let (need_capture_init, need_check_adv) = analyze_atom(&self.code[atom_start..])?;
        let has_captures = capture_base != self.capture_count;

        // Zero-advance check registers (0 / 1).
        let mut r_counter = 0u32;
        let mut r_pos = 1u32;
        let mut need_adv = need_check_adv && qmax != qmin;
        let need_cap_reset = !need_capture_init && has_captures;

        // Insert save_reset when captures must reset each iteration.
        if need_capture_init && has_captures {
            let mut v = vec![op::SAVE_RESET, capture_base as u8, (self.capture_count - 1) as u8];
            v.extend_from_slice(&self.code[atom_start..]);
            self.code.splice(atom_start.., v.drain(..));
            // self.code now: [atom_start] save_reset a b atom...
        }

        let len = self.code.len() - atom_start; // NOTE: len BEFORE the patch below? reference uses captured len
        let _ = len;

        // The reference computes `len` BEFORE inserting resets? No: resets
        // are inserted before quantifier patch, so recompute:
        let len = self.code.len() - atom_start;

        if qmin == 0 {
            if need_cap_reset {
                let mut v = vec![op::SAVE_RESET, capture_base as u8, (self.capture_count - 1) as u8];
                v.extend_from_slice(&self.code[atom_start..]);
                self.code.splice(atom_start.., v.drain(..));
            }
            if qmax == 0 {
                self.code.truncate(atom_start);
            } else if qmax == 1 || qmax == u32::MAX {
                let has_goto = qmax == u32::MAX;
                let za = need_adv as usize * 2;
                let mut v = Vec::with_capacity(5 + za);
                v.push(op::SPLIT_GOTO_FIRST + greedy as u8);
                v.extend_from_slice(&((len + 5 * has_goto as usize + za * 2) as u32).to_le_bytes());
                if need_adv {
                    v.push(op::SET_CHAR_POS);
                    v.push(r_pos as u8);
                }
                if has_goto {
                    // goto atom_start: emitted after the atom, see tail
                }
                self.code.splice(atom_start..atom_start, v.drain(..));
                let tail_pos = if has_goto {
                    // goto atom_start placed after the atom bytes
                    self.code.push(op::GOTO);
                    let p = self.code.len();
                    self.code.extend_from_slice(&0u32.to_le_bytes());
                    Some(p)
                } else {
                    None
                };
                if need_adv {
                    self.emit_u8(op::CHECK_ADVANCE, r_pos);
                }
                if let Some(p) = tail_pos {
                    self.patch(p, atom_start);
                }
            } else {
                // qmax finite > 1: split[goto end] / set_i32 / loop_split
                let za = need_adv as usize * 2;
                let mut v = Vec::with_capacity(11 + za);
                v.push(op::SPLIT_GOTO_FIRST + greedy as u8);
                v.extend_from_slice(&((6 + za + len + 10) as u32).to_le_bytes());
                v.push(op::SET_I32);
                v.push(r_counter as u8);
                v.extend_from_slice(&qmax.to_le_bytes());
                v.push(op::SET_CHAR_POS);
                v.push(r_pos as u8);
                self.code.splice(atom_start..atom_start, v.drain(..));
                // loop_split_next/goto after the atom; jump target is the
                // atom start (after set_i32) = atom_start + 5 + 1
                let loop_op = if need_adv {
                    op::LOOP_CHECK_ADV_SPLIT_NEXT_FIRST
                } else {
                    op::LOOP_SPLIT_NEXT_FIRST
                };
                let loop_op = loop_op - greedy as u8; // goto_first variant when lazy
                let lp = self.emit_goto_u8_u32_reg(loop_op, r_counter, qmax);
                if need_adv {
                    self.emit_u8(op::CHECK_ADVANCE, r_pos);
                }
                self.patch(lp, atom_start + 5 + 1);
                let _ = &mut r_pos;
            }
        } else if qmin == 1 && qmax == u32::MAX && !need_adv {
            self.emit_goto(if greedy { op::SPLIT_NEXT_FIRST } else { op::SPLIT_GOTO_FIRST }, atom_start);
        } else {
            if qmin == qmax {
                need_adv = false;
            }
            let za = need_adv as usize * 2;
            let mut v = Vec::with_capacity(6 + za);
            v.push(op::SET_I32);
            v.push(r_counter as u8);
            v.extend_from_slice(&qmax.to_le_bytes());
            v.push(op::SET_CHAR_POS);
            v.push(r_pos as u8);
            self.code.splice(atom_start..atom_start, v.drain(..));
            let body = atom_start + 5 + za;
            if qmin == qmax {
                let lp = self.emit_goto_u8_reg(op::LOOP, r_counter);
                if need_adv {
                    self.emit_u8(op::CHECK_ADVANCE, r_pos);
                }
                self.patch(lp, body);
            } else {
                let loop_op = if need_adv {
                    op::LOOP_CHECK_ADV_SPLIT_NEXT_FIRST
                } else {
                    op::LOOP_SPLIT_NEXT_FIRST
                };
                let loop_op = loop_op - greedy as u8;
                let lp = self.emit_goto_u8_u32_reg(loop_op, r_counter, qmax - qmin);
                if need_adv {
                    self.emit_u8(op::CHECK_ADVANCE, r_pos);
                }
                self.patch(lp, body);
            }
        }
        Ok(())
    }

    fn expect(&mut self, c: u8) -> PRes<()> {
        if self.peek() != c {
            return fail(CompileError::ExpectingChar { c: c as char }, self.char_offset());
        }
        self.pos += 1;
        Ok(())
    }

    fn byte_at(&self, p: &mut usize) -> u8 {
        if *p < self.bytes.len() {
            self.bytes[*p]
        } else {
            0
        }
    }
    fn bytes_at(&self, p: usize) -> u8 {
        if p < self.bytes.len() {
            self.bytes[p]
        } else {
            0
        }
    }

    fn push_name(&mut self, name: &[u8], scope: u8) {
        let start = self.group_names.len() as u32;
        self.group_names.extend_from_slice(name);
        self.group_names.push(0);
        self.group_names.push(scope);
        self.names.push(GroupName { start, len: name.len() as u32, scope });
    }

    fn has_named_captures(&self) -> bool {
        self.names.iter().any(|n| n.len != 0)
    }

    /// Total capturing groups in the pattern (like reference
    /// `re_count_captures` / `re_parse_captures`).
    fn total_capture_count(&self) -> u32 {
        let mut p = 0usize;
        let mut capture_index = 1u32;
        while p < self.bytes.len() {
            match self.bytes[p] {
                b'(' => {
                    if self.bytes.get(p + 1) == Some(&b'?') {
                        if self.bytes.get(p + 2) == Some(&b'<')
                            && self.bytes.get(p + 3) != Some(&b'=')
                            && self.bytes.get(p + 3) != Some(&b'!')
                        {
                            capture_index += 1;
                            if capture_index >= 255 {
                                break;
                            }
                        }
                    } else {
                        capture_index += 1;
                        if capture_index >= 255 {
                            break;
                        }
                    }
                }
                b'\\' => p += 1,
                b'[' => {
                    p += 1 + (self.byte_at(&mut (p + 1)) == b']') as usize;
                    while p < self.bytes.len() && self.bytes_at(p) != b']' {
                        if self.bytes_at(p) == b'\\' {
                            p += 1;
                        }
                        p += 1;
                    }
                }
                _ => {}
            }
            p += 1;
        }
        capture_index
    }
}

/// Helper: build the `c_marker` arg placeholder used by emit_class_set
/// (kept to avoid changing the call signature).
fn c_marker(_cr: &ClassRange) -> u32 {
    CLASS_BASE
}

/// `parse_digits`: returns value or u32::MAX on overflow to infinity.
fn parse_digits(bytes: &[u8], p: &mut usize) -> u32 {
    let mut v: u64 = 0;
    let mut overflow = false;
    while *p < bytes.len() && bytes[*p].is_ascii_digit() {
        v = v * 10 + (bytes[*p] - b'0') as u64;
        if v >= i32::MAX as u64 {
            overflow = true;
            v = i32::MAX as u64;
        }
        *p += 1;
    }
    if overflow {
        u32::MAX
    } else {
        v as u32
    }
}

#[inline]
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

fn is_unicode_prop_char(c: u8) -> bool {
    (0x30..=0x39).contains(&c)
        || (0x41..=0x5A).contains(&c)
        || (0x61..=0x7A).contains(&c)
        || c == b'_'
}

fn normalize_prop_name(name: &str) -> String {
    name.to_ascii_lowercase()
        .chars()
        .filter(|c| *c != '_' && *c != '-')
        .collect()
}

fn push_utf8(out: &mut Vec<u8>, c: u32) {
    if let Some(ch) = char::from_u32(c) {
        let mut buf = [0u8; 4];
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }
}

fn decode_utf8(b: &[u8]) -> u32 {
    let s = match std::str::from_utf8(b) {
        Ok(s) => s,
        Err(_) => {
            // partial / invalid tail: decode what we can
            let mut v = 0u32;
            let mut n = 0usize;
            let mut i = 0usize;
            let mut first = true;
            while i < b.len() {
                let byte = b[i];
                if first {
                    if byte < 0x80 {
                        return byte as u32;
                    }
                    let len = if byte >= 0xF0 {
                        4
                    } else if byte >= 0xE0 {
                        3
                    } else {
                        2
                    };
                    n = len;
                    v = if len == 2 {
                        (byte & 0x1F) as u32
                    } else if len == 3 {
                        (byte & 0x0F) as u32
                    } else {
                        (byte & 0x07) as u32
                    };
                    first = false;
                    i += 1;
                    continue;
                }
                if byte >= 0x80 && byte < 0xC0 {
                    v = (v << 6) | (byte & 0x3F) as u32;
                    i += 1;
                    n -= 1;
                    if n == 0 {
                        return v;
                    }
                    continue;
                }
                break;
            }
            return 0xFFFD;
        }
    };
    match s.chars().next() {
        Some(ch) => ch as u32,
        None => 0,
    }
}

/// Structural analysis of an atom's bytecode: does it always advance the
/// char pointer; does it need capture init; does it contain backrefs.
/// Returns `(need_capture_init, need_check_adv)`.
fn analyze_atom(bc: &[u8]) -> PRes<(bool, bool)> {
    let mut need_check_adv = true;
    let mut need_capture_init = false;
    let mut pos = 0usize;
    while pos < bc.len() {
        let opcode = bc[pos];
        let mut len = op_len(opcode)?;
        match opcode {
            op::RANGE | op::RANGE_I => {
                let n = u16::from_le_bytes([bc[pos + 1], bc[pos + 2]]) as usize;
                len += n * 4;
                need_check_adv = false;
            }
            op::RANGE32 | op::RANGE32_I => {
                let n = u16::from_le_bytes([bc[pos + 1], bc[pos + 2]]) as usize;
                len += n * 8;
                need_check_adv = false;
            }
            op::CHAR
            | op::CHAR_I
            | op::CHAR32
            | op::CHAR32_I
            | op::DOT
            | op::ANY
            | op::SPACE
            | op::NOT_SPACE => {
                need_check_adv = false;
            }
            op::PROPERTY | op::PROPERTY_I => {
                need_check_adv = false;
            }
            op::BACK_REFERENCE
            | op::BACK_REFERENCE_I
            | op::BACKWARD_BACK_REFERENCE
            | op::BACKWARD_BACK_REFERENCE_I => {
                let n = bc[pos + 1] as usize;
                len += n;
                need_capture_init = true;
            }
            _ => {
                need_capture_init = true;
                need_check_adv = true;
                // cannot predict: stop the scan conservatively
                break;
            }
        }
        pos += len;
    }
    Ok((need_capture_init, need_check_adv))
}

/// Static length of an instruction (excluding variable parts).
fn op_len(opcode: u8) -> PRes<usize> {
    Ok(match opcode {
        op::INVALID => return fail(CompileError::SyntaxError, 0),
        op::CHAR | op::CHAR_I => 3,
        op::CHAR32 | op::CHAR32_I => 5,
        op::DOT | op::ANY | op::SPACE | op::NOT_SPACE | op::PREV => 1,
        op::PROPERTY | op::PROPERTY_I => 2,
        op::LINE_START | op::LINE_START_M | op::LINE_END | op::LINE_END_M => 1,
        op::GOTO | op::SPLIT_GOTO_FIRST | op::SPLIT_NEXT_FIRST => 5,
        op::LOOKAHEAD | op::NEGATIVE_LOOKAHEAD => 5,
        op::MATCH | op::LOOKAHEAD_MATCH | op::NEGATIVE_LOOKAHEAD_MATCH => 1,
        op::SAVE_START | op::SAVE_END => 2,
        op::SAVE_RESET => 3,
        op::LOOP => 6,
        op::LOOP_SPLIT_GOTO_FIRST
        | op::LOOP_SPLIT_NEXT_FIRST
        | op::LOOP_CHECK_ADV_SPLIT_GOTO_FIRST
        | op::LOOP_CHECK_ADV_SPLIT_NEXT_FIRST => 10,
        op::SET_I32 => 6,
        op::WORD_BOUNDARY | op::WORD_BOUNDARY_I | op::NOT_WORD_BOUNDARY | op::NOT_WORD_BOUNDARY_I => 1,
        op::BACK_REFERENCE | op::BACK_REFERENCE_I | op::BACKWARD_BACK_REFERENCE
        | op::BACKWARD_BACK_REFERENCE_I => 2,
        op::RANGE | op::RANGE_I => 3,
        op::RANGE32 | op::RANGE32_I => 3,
        op::SET_CHAR_POS | op::CHECK_ADVANCE => 2,
        _ => return fail(CompileError::SyntaxError, 0),
    })
}

/// Split-insert helper: `patch_placeholder` marks where the u32 was already
/// inserted; kept as identity because the u32 slots are pre-filled.
fn patch_placeholder(code: &mut Vec<u8>, patch: usize) -> usize {
    let _ = code;
    patch
}

/// Escape parsing shared with group-name parsing. Returns `None` for
/// malformed escapes (the `default_escape`/`-2` cases).
pub(crate) fn parse_escape(bytes: &[u8], p: &mut usize, allow_utf16: u8) -> Option<u32> {
    let mut i = *p;
    let c = *bytes.get(i)?;
    i += 1;
    match c {
        b'b' => {
            *p = i;
            Some(0x08)
        }
        b'f' => {
            *p = i;
            Some(0x0C)
        }
        b'n' => {
            *p = i;
            Some(0x0A)
        }
        b'r' => {
            *p = i;
            Some(0x0D)
        }
        b't' => {
            *p = i;
            Some(0x09)
        }
        b'v' => {
            *p = i;
            Some(0x0B)
        }
        b'x' => {
            let h0 = from_hex(*bytes.get(i)?)?;
            i += 1;
            let h1 = from_hex(*bytes.get(i)?)?;
            i += 1;
            *p = i;
            Some((h0 << 4) | h1)
        }
        b'u' => {
            if bytes.get(i) == Some(&b'{') && allow_utf16 != 0 {
                i += 1;
                let mut c: u32 = 0;
                loop {
                    let h = from_hex(*bytes.get(i)?)?;
                    i += 1;
                    c = (c << 4) | h;
                    if c > 0x10FFFF {
                        return None;
                    }
                    if bytes.get(i) == Some(&b'}') {
                        break;
                    }
                }
                i += 1;
                *p = i;
                Some(c)
            } else {
                let mut c: u32 = 0;
                for _ in 0..4 {
                    let h = from_hex(*bytes.get(i)?)?;
                    i += 1;
                    c = (c << 4) | h;
                }
                if uni::is_hi_surrogate(c)
                    && allow_utf16 == 2
                    && bytes.get(i) == Some(&b'\\')
                    && bytes.get(i + 1) == Some(&b'u')
                {
                    let mut c1: u32 = 0;
                    let mut j = i + 2;
                    let mut ok = true;
                    for _ in 0..4 {
                        match from_hex(bytes.get(j).copied().unwrap_or(0)) {
                            Some(h) => {
                                c1 = (c1 << 4) | h;
                                j += 1;
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && uni::is_lo_surrogate(c1) {
                        i = j;
                        c = uni::from_surrogate(c, c1);
                    }
                }
                *p = i;
                Some(c)
            }
        }
        b'0'..=b'7' => {
            let mut c = (c - b'0') as u32;
            if allow_utf16 == 2 {
                // only \0 not followed by digit
                if c != 0 || is_digit(bytes.get(i).copied().unwrap_or(0)) {
                    return None;
                }
                *p = i;
                Some(c)
            } else {
                // legacy octal
                let take = |p: &mut usize, c: &mut u32, bytes: &[u8]| {
                    let v = bytes.get(*p).copied().unwrap_or(0).wrapping_sub(b'0');
                    if v > 7 {
                        return false;
                    }
                    *c = (*c << 3) | v as u32;
                    *p += 1;
                    true
                };
                if !take(&mut i, &mut c, bytes) {
                    *p = i;
                    return Some(c);
                }
                if c >= 32 {
                    *p = i;
                    return Some(c);
                }
                if !take(&mut i, &mut c, bytes) {
                    *p = i;
                    return Some(c);
                }
                *p = i;
                Some(c)
            }
        }
        _ => None,
    }
}

fn from_hex(c: u8) -> Option<u32> {
    match c {
        b'0'..=b'9' => Some((c - b'0') as u32),
        b'a'..=b'f' => Some((c - b'a' + 10) as u32),
        b'A'..=b'F' => Some((c - b'A' + 10) as u32),
        _ => None,
    }
}

/// Compile entry: pattern bytes -> bytecode. The `lre_compile` pipeline.
pub(crate) fn compile_pattern(pat: &str, flags: LreFlags) -> Result<Bytecode, CompileFail> {
    let mut c = Compiler::new(pat, flags);
    // header space (patched at the end)
    c.code.extend_from_slice(&flags.bits().to_le_bytes());
    c.code.push(0); // capture count
    c.code.push(0); // register count
    c.code.extend_from_slice(&0u32.to_le_bytes()); // bytecode length
    if !flags.sticky {
        // scan loop: split_goto_first(+5) any goto(-5)
        c.emit_op_u32(op::SPLIT_GOTO_FIRST, 1 + 5);
        c.emit(op::ANY);
        // goto to the split: absolute target = code.len() - (5+1+5)
        let split_abs = 8usize;
        c.emit_goto(op::GOTO, split_abs);
    }
    c.emit_u8(op::SAVE_START, 0);
    c.parse_disjunction(false)?;
    c.emit_u8(op::SAVE_END, 0);
    c.emit(op::MATCH);
    if !c.eof() {
        return fail(CompileError::ExtraneousCharacters, c.char_offset());
    }
    let register_count = compute_register_count(&c.code)?;
    let cap = c.capture_count;
    if cap > 255 {
        return fail(CompileError::TooManyCaptures, 0);
    }
    c.code[2] = cap as u8;
    c.code[3] = register_count as u8;
    let bc_len = (c.code.len() - 8) as u32;
    c.code[4..8].copy_from_slice(&bc_len.to_le_bytes());
    // named groups trailer
    let names_len = ((cap - 1) * 2) as usize;
    if c.group_names.len() > names_len {
        c.code.extend_from_slice(&c.group_names);
        let f = u16::from_le_bytes([c.code[0], c.code[1]]) | (1 << 7);
        c.code[0..2].copy_from_slice(&f.to_le_bytes());
    }
    Ok(Bytecode {
        code: c.code,
        capture_count: cap,
        register_count,
    })
}

/// Register allocation & validation (reference `compute_register_count`).
fn compute_register_count(bc: &[u8]) -> Result<u32, CompileFail> {
    let code = &bc[8..];
    let mut stack = 0u32;
    let mut max = 0u32;
    let mut pos = 0usize;
    while pos < code.len() {
        let opcode = code[pos];
        let mut len = match op_len_static(opcode) {
            Some(l) => l,
            None => return fail(CompileError::SyntaxError, pos),
        };
        match opcode {
            op::SET_I32 | op::SET_CHAR_POS => {
                code[pos + 1] = stack as u8;
                stack += 1;
                if stack > max {
                    max = stack;
                    if max > 255 {
                        return fail(CompileError::TooManyRegisters, pos);
                    }
                }
            }
            op::CHECK_ADVANCE | op::LOOP | op::LOOP_SPLIT_GOTO_FIRST | op::LOOP_SPLIT_NEXT_FIRST => {
                if stack == 0 {
                    return fail(CompileError::SyntaxError, pos);
                }
                stack -= 1;
                code[pos + 1] = stack as u8;
            }
            op::LOOP_CHECK_ADV_SPLIT_GOTO_FIRST | op::LOOP_CHECK_ADV_SPLIT_NEXT_FIRST => {
                if stack < 2 {
                    return fail(CompileError::SyntaxError, pos);
                }
                stack -= 2;
                code[pos + 1] = stack as u8;
            }
            op::RANGE | op::RANGE_I => {
                let n = u16::from_le_bytes([code[pos + 1], code[pos + 2]]) as usize;
                len += n * 4;
            }
            op::RANGE32 | op::RANGE32_I => {
                let n = u16::from_le_bytes([code[pos + 1], code[pos + 2]]) as usize;
                len += n * 8;
            }
            op::BACK_REFERENCE | op::BACK_REFERENCE_I | op::BACKWARD_BACK_REFERENCE
            | op::BACKWARD_BACK_REFERENCE_I => {
                let n = code[pos + 1] as usize;
                len += n;
            }
            _ => {}
        }
        pos += len;
    }
    Ok(max)
}

/// Non-parsing instruction length (no validation of immediates).
pub(crate) fn op_len_static(opcode: u8) -> Option<usize> {
    Some(match opcode {
        op::CHAR | op::CHAR_I => 3,
        op::CHAR32 | op::CHAR32_I => 5,
        op::DOT | op::ANY | op::SPACE | op::NOT_SPACE | op::PREV | op::MATCH
        | op::LOOKAHEAD_MATCH | op::NEGATIVE_LOOKAHEAD_MATCH | op::LINE_START
        | op::LINE_START_M | op::LINE_END | op::LINE_END_M => 1,
        op::GOTO | op::SPLIT_GOTO_FIRST | op::SPLIT_NEXT_FIRST | op::LOOKAHEAD
        | op::NEGATIVE_LOOKAHEAD => 5,
        op::SAVE_START | op::SAVE_END => 2,
        op::SAVE_RESET => 3,
        op::LOOP => 6,
        op::LOOP_SPLIT_GOTO_FIRST | op::LOOP_SPLIT_NEXT_FIRST
        | op::LOOP_CHECK_ADV_SPLIT_GOTO_FIRST | op::LOOP_CHECK_ADV_SPLIT_NEXT_FIRST => 10,
        op::SET_I32 => 6,
        op::WORD_BOUNDARY | op::WORD_BOUNDARY_I | op::NOT_WORD_BOUNDARY
        | op::NOT_WORD_BOUNDARY_I => 1,
        op::BACK_REFERENCE | op::BACK_REFERENCE_I | op::BACKWARD_BACK_REFERENCE
        | op::BACKWARD_BACK_REFERENCE_I => 2,
        op::RANGE | op::RANGE_I => 3,
        op::RANGE32 | op::RANGE32_I => 3,
        op::SET_CHAR_POS | op::CHECK_ADVANCE => 2,
        op::PROPERTY | op::PROPERTY_I => 2,
        _ => return None,
    })
}
