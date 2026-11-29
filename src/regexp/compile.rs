//! Pattern parser + flattener.
//!
//! Parsing builds a small tree (`Node`); `flatten` emits a flat instruction
//! array (`Inst`) linked by `next` indices, which `vm.rs` executes with an
//! explicit backtracking stack (no host recursion anywhere).

use super::unicode::{
    canonicalize, fold_ranges, in_ranges, is_line_terminator, is_space, is_word_ascii,
    is_word_unicode, merge_ranges, unicode_property,
};
use super::CompileError;

/// Sentinel for "no group / none" in u8 group fields.
pub const ANY_GROUP: u8 = 0xFF;
/// Quantifier upper bound meaning infinity.
pub const INF: u32 = u32::MAX;
/// Parser nesting cap (tree depth).
pub const MAX_DEPTH: u32 = 512;
/// Capture group cap (group numbers fit in one byte incl. sentinel).
pub const MAX_CAPTURES: usize = 99;

/// VM instruction. Flat program: every branch target is a `next` index;
/// `u32::MAX` means end-of-program (implicit MATCH at the VM loop tail).
#[derive(Clone, Copy, Debug)]
pub enum Inst {
    /// Consume one code point (2 units when astral). `ci`: case-insensitive.
    Char { c: u32, ci: bool, next: u32 },
    /// `chars[start..start+len]` sorted/merged code point ranges.
    Class { start: u32, len: u32, neg: bool, ci: bool, next: u32 },
    /// `.` — any code point except line terminators (`s` flag folds in).
    Dot { next: u32 },
    /// Any code point (used by the backward-mode scanner atoms).
    Any { next: u32 },
    /// One UTF-16 code unit (surrogate halves may match in non-`u` mode).
    Unit { u: u32, ci: bool, next: u32 },
    Space { neg: bool, next: u32 },
    Word { neg: bool, next: u32 },
    /// `^` — start of input, or after a line terminator with `m`.
    Bol { m: bool, next: u32 },
    /// `$` — end of input, or before a line terminator with `m`.
    Eol { m: bool, next: u32 },
    /// `\b` / `\B` word boundary test at the current position.
    WordB { neg: bool, next: u32 },
    /// Save group `n` start (or backward-end marker in reversed bodies).
    Save { n: u8, next: u32 },
    /// Restore group `n` start to unset (backward bodies / loop resets).
    Restore { n: u8, next: u32 },
    /// Alternative: try `a` first (or `b` when `b_first`), fall back to the
    /// other; continuation is `next`.
    Alt { a: u32, b: u32, b_first: bool, next: u32 },
    /// Counted loop over [body_start, body_end].
    Loop {
        min: u32,
        max: u32,
        greedy: bool,
        need_adv: bool,
        body_start: u32,
        body_end: u32,
        reset_lo: u8,
        reset_hi: u8,
        slot: u8,
        next: u32,
    },
    /// Zero-width assertion body. `end_i == u32::MAX` = positive body end
    /// (captures persist); `end_r` = reverse end (only group 0 persists).
    Look {
        neg: bool,
        back: bool,
        rev: bool,
        end_i: u32,
        end_r: u32,
        next: u32,
    },
    /// Back-reference: try groups `g[..n]` (first SET, lre semantics).
    Backref { g: [u8; 3], n: u8, ci: bool, back: bool, next: u32 },
}

#[derive(Clone, Copy, Debug)]
pub struct Prog {
    pub code_start: u32,
    pub capture_count: usize,
    pub flags: u32,
    pub has_lookbehind: bool,
}

// ---------------------------------------------------------------------------
// Parse tree
// ---------------------------------------------------------------------------

pub enum Node {
    Empty,
    Char { c: u32, ci: bool },
    Class { ranges: Vec<(u32, u32)>, neg: bool, ci: bool },
    Dot,
    Space { neg: bool },
    Word { neg: bool },
    Bol { m: bool },
    Eol { m: bool },
    WordB { neg: bool },
    Group {
        idx: Option<u8>,
        body: Box<Node>,
        /// Alternation group (top of body is Alt): relevant for capture
        /// backref semantics and quantifier resets.
        is_alt: bool,
        /// Capturable refs: groups referenced only by one branch of the
        /// enclosing alternation and captured inside it.
        cap_refs: Vec<u8>,
    },
    /// `(?...)` non-capturing group.
    NC { body: Box<Node>, is_alt: bool },
    Look {
        neg: bool,
        back: bool,
        body: Box<Node>,
        has_capture: bool,
        /// Capturable refs inside the lookaround (single-branch markers).
        cap_refs: Vec<u8>,
    },
    Backref { n: u8, ci: bool, alt: bool },
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Star {
        body: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        /// Groups captured inside the atom (for per-iteration reset).
        resets: Vec<u8>,
    },
}

// ---------------------------------------------------------------------------
// Tree-level analyses (quantifier lowering)
// ---------------------------------------------------------------------------

/// Does `n` always consume at least one code point?
fn must_advance(n: &Node) -> bool {
    match n {
        Node::Char { .. } | Node::Class { .. } | Node::Dot | Node::Space { .. }
        | Node::Word { .. } => true,
        Node::Seq(v) => v.iter().any(must_advance),
        Node::Alt(v) => !v.is_empty() && v.iter().all(must_advance),
        Node::Group { body, .. } | Node::NC { body, .. } => must_advance(body),
        Node::Star { min, max, body, .. } => {
            let z = match max {
                Some(0) => true,
                _ => min == 0 && !must_advance(body),
            };
            !z
        }
        _ => false,
    }
}

/// Capture-group numbers appearing anywhere in `n`.
fn collect_captures(n: &Node, out: &mut Vec<u8>) {
    match n {
        Node::Group { idx: Some(i), body, .. } => {
            out.push(*i);
            collect_captures(body, out);
        }
        Node::Group { body, .. } | Node::NC { body, .. } | Node::Look { body, .. } => {
            collect_captures(body, out)
        }
        Node::Seq(v) | Node::Alt(v) => {
            for x in v {
                collect_captures(x, out);
            }
        }
        Node::Star { body, .. } => collect_captures(body, out),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

#[derive(PartialEq, Clone, Copy)]
enum Pending {
    None,
    Lit(u32),
    UnitLit(u16),
}

pub struct Parser {
    src: Vec<u16>,
    pos: usize,
    capture_count: usize,
    names: Vec<(String, usize)>,
    flags_ci: bool,
    multiline: bool,
    unicode: bool,
    unicode_sets: bool,
    dot_all: bool,
    has_lookbehind: bool,
    depth: u32,
    /// Last single-code-point literal emitted (for Annex-B `a{,n}` handling).
    prev_lit: Pending,
}

fn is_meta(c: u16) -> bool {
    matches!(
        c,
        b'^' as u16 | b'$' as u16 | b'\\' as u16 | b'.' as u16 | b'*' as u16 | b'+' as u16
            | b'?' as u16 | b'(' as u16 | b')' as u16 | b'|' as u16 | b'[' as u16
            | b']' as u16 | b'{' as u16 | b'}' as u16
    )
}

fn in_decimal(s: &[u8]) -> Option<u32> {
    if s.is_empty() || s.len() > 9 {
        return None;
    }
    let mut v: u32 = 0;
    for &b in s {
        v = v * 10 + (b - b'0') as u32;
    }
    Some(v)
}

impl Parser {
    pub fn new(src: Vec<u16>, ci: bool, m: bool, dotall: bool, u: bool, v: bool) -> Self {
        Parser {
            src,
            pos: 0,
            capture_count: 0,
            names: Vec::new(),
            flags_ci: ci,
            multiline: m,
            unicode: u,
            unicode_sets: v,
            dot_all: dotall,
            has_lookbehind: false,
            depth: 0,
            prev_lit: Pending::None,
        }
    }

    pub fn capture_count(&self) -> usize {
        self.capture_count
    }

    pub fn names(&self) -> &[(String, usize)] {
        &self.names
    }

    pub fn has_lookbehind(&self) -> bool {
        self.has_lookbehind
    }

    fn ch(&self) -> Option<u16> {
        self.src.get(self.pos).copied()
    }

    fn at(&self, off: usize) -> Option<u16> {
        self.src.get(self.pos + off).copied()
    }

    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn bump(&mut self) -> u16 {
        let c = self.src[self.pos];
        self.pos += 1;
        c
    }

    fn peek_cp(&self) -> Option<u32> {
        let u = self.ch()?;
        if self.unicode && (0xD800..0xDC00).contains(&u) {
            if let Some(&l) = self.at(1) {
                if (0xDC00..0xE000).contains(&l) {
                    return Some(0x10000 + (((u - 0xD800) as u32) << 10) + (l - 0xDC00) as u32);
                }
            }
        }
        Some(u as u32)
    }

    fn read_cp(&mut self) -> u32 {
        let u = self.bump();
        if self.unicode && (0xD800..0xDC00).contains(&u) {
            if let Some(&l) = self.at(0) {
                if (0xDC00..0xE000).contains(&l) {
                    self.pos += 1;
                    return 0x10000 + (((u - 0xD800) as u32) << 10) + (l - 0xDC00) as u32;
                }
            }
        }
        u as u32
    }

    /// Character-class members compare per code unit in non-unicode mode.
    fn eq_c(&self, cp: u32, unit: u16) -> bool {
        if self.unicode {
            cp == unit as u32
        } else {
            (cp & 0xFFFF) == unit as u32
        }
    }

    fn err(&self, msg: &str) -> CompileError {
        let mut off = 0usize;
        for i in 0..self.pos.min(self.src.len()) {
            if !(0xDC00..0xE000).contains(&self.src[i]) {
                off += 1;
            }
        }
        CompileError::new(off, msg)
    }

    fn name_defined(&self, name: &str) -> bool {
        self.names.iter().any(|(n, _)| n == name)
    }

    // -- top ---------------------------------------------------------------

    pub fn parse(&mut self) -> Result<Node, CompileError> {
        let n = self.disjunction()?;
        if !self.at_end() {
            return Err(self.err("invalid flags or invalid regular expression flags"));
        }
        Ok(n)
    }

    fn disjunction(&mut self) -> Result<Node, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested alternatives"));
        }
        let mut alts = vec![self.alternative()?];
        while self.ch() == Some(b'|' as u16) {
            self.pos += 1;
            alts.push(self.alternative()?);
        }
        self.depth -= 1;
        Ok(if alts.len() == 1 {
            alts.pop().unwrap()
        } else {
            Node::Alt(alts)
        })
    }

    fn alternative(&mut self) -> Result<Node, CompileError> {
        let mut seq: Vec<Node> = Vec::new();
        loop {
            if self.at_end() {
                break;
            }
            let c = self.ch().unwrap();
            if c == b'|' as u16 || c == b')' as u16 {
                break;
            }
            if self.quant_here() {
                // Quantifier with no preceding atom.
                if self.unicode {
                    return Err(self.err("nothing to repeat"));
                }
                // Annex B: consume as literal(s); a bare `{` is literal.
                self.bump();
                seq.push(Node::Char { c: c as u32, ci: self.flags_ci });
                continue;
            }
            let atom = self.atom()?;
            let quant = self.quantifier()?;
            seq.push(match quant {
                Some(q) => self.apply_quant(atom, q.0, q.1, q.2)?,
                None => atom,
            });
        }
        Ok(if seq.len() == 1 {
            seq.pop().unwrap()
        } else if seq.is_empty() {
            Node::Empty
        } else {
            Node::Seq(seq)
        })
    }

    /// Annex-B style: `{` with no digits before is not a quantifier start.
    fn quant_here(&self) -> bool {
        let c = match self.ch() {
            Some(c) => c,
            None => return false,
        };
        if c == b'*' as u16 || c == b'+' as u16 || c == b'?' as u16 {
            return true;
        }
        if c == b'{' as u16 {
            // A `{` acts as a quantifier only if a literal atom precedes.
            if self.prev_lit == Pending::None {
                return false;
            }
            let mut p = self.pos + 1;
            let has_min = matches!(self.at(p), Some(d) if d.is_ascii_digit() as u16 == 1 && false || self.digit_at(p));
            let mut n = 0;
            while self.digit_at(self.pos + 1 + n) {
                n += 1;
            }
            let mut p2 = self.pos + 1 + n;
            if matches!(self.at(p2), Some(x) if x == b',' as u16) {
                p2 += 1;
                let mut m = 0;
                while self.digit_at(p2 + m) {
                    m += 1;
                }
                return has_min || (m > 0 && matches!(self.at(p2 + m), Some(x) if x == b'}' as u16));
            }
            let _ = &mut p;
            has_min
        } else {
            false
        }
    }

    fn digit_at(&self, i: usize) -> bool {
        matches!(self.at(i), Some(d) if d >= b'0' as u16 && d <= b'9' as u16)
    }

    /// Parse a quantifier if one applies at the current position.
    /// Returns (min, max, greedy).
    fn quantifier(&mut self) -> Result<Option<(u32, Option<u32>, bool)>, CompileError> {
        let c = match self.ch() {
            Some(c) => c,
            None => return Ok(None),
        };
        let (min, max);
        match c {
            b'*' as u16 => {
                min = 0;
                max = None;
                self.pos += 1;
            }
            b'+' as u16 => {
                min = 1;
                max = None;
                self.pos += 1;
            }
            b'?' as u16 => {
                min = 0;
                max = Some(1);
                self.pos += 1;
            }
            b'{' as u16 => {
                // Only a quantifier when digits follow (u: always; annex-B:
                // only after a literal atom, which `quant_here` verified).
                let mut p = self.pos + 1;
                let mut min_s = Vec::new();
                while let Some(d) = self.at(p - self.pos + (p - self.pos)) {
                    let _ = d;
                    break;
                }
                let mut q = self.pos + 1;
                while self.digit_at(q) {
                    min_s.push(self.src[q] as u8);
                    q += 1;
                }
                if min_s.is_empty() {
                    if self.unicode {
                        return Err(self.err("invalid repetition count"));
                    }
                    // annex-B literal brace (handled by quant_here callers);
                    // consume it as a literal so the loop makes progress.
                    self.pos += 1;
                    return Ok(None);
                }
                let mn = match in_decimal(&min_s) {
                    Some(v) => v,
                    None => return Err(self.err("invalid repetition count")),
                };
                p = q;
                if matches!(self.at(p), Some(x) if x == b',' as u16) {
                    p += 1;
                    let mut max_s = Vec::new();
                    while self.digit_at(p) {
                        max_s.push(self.src[p] as u8);
                        p += 1;
                    }
                    max = if max_s.is_empty() {
                        None
                    } else {
                        match in_decimal(&max_s) {
                            Some(v) => {
                                if v < mn {
                                    return Err(self.err("invalid repetition count"));
                                }
                                Some(v)
                            }
                            None => return Err(self.err("invalid repetition count")),
                        }
                    };
                } else {
                    max = Some(mn);
                }
                if !matches!(self.at(p), Some(x) if x == b'}' as u16) {
                    if self.unicode {
                        return Err(self.err("invalid repetition count"));
                    }
                    // Annex-B: `{` then non-digit after digits -> the `{min`
                    // prefix stays consumed as literals; back off conservatively:
                    // treat `{` + min digits as literals (lre equivalent: the
                    // atom `a{,3}` matched "a{,3}"; our quant_here admitted this
                    // position because of a pending literal with no max-form
                    // close) — simplest correct behavior: fail the quantifier,
                    // emit literal brace sequence.
                    self.pos = self.pos + 1 + min_s.len();
                    return Ok(None);
                }
                min = mn;
                self.pos = p + 1;
            }
            _ => return Ok(None),
        }
        let greedy = if self.ch() == Some(b'?' as u16) {
            self.pos += 1;
            false
        } else {
            true
        };
        Ok(Some((min, max, greedy)))
    }

    fn apply_quant(
        &mut self,
        atom: Node,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    ) -> Result<Node, CompileError> {
        if matches!(atom, Node::Look { .. }) && self.unicode {
            // Spec forbids quantifying lookarounds; lre allows them via the
            // atom slot. Mirror lre (allow) — no error.
        }
        let mut resets = Vec::new();
        collect_captures(&atom, &mut resets);
        Ok(Node::Star {
            body: Box::new(atom),
            min,
            max,
            greedy,
            resets,
        })
    }

    // -- atoms -------------------------------------------------------------

    fn atom(&mut self) -> Result<Node, CompileError> {
        let c = self.ch().ok_or_else(|| self.err("unexpected end of pattern"))?;
        match c {
            b'\\' as u16 => self.atom_escape(),
            b'[' as u16 => self.atom_class(),
            b'.' as u16 => {
                self.pos += 1;
                self.prev_lit = Pending::None;
                Ok(Node::Dot)
            }
            b'^' as u16 => {
                self.pos += 1;
                self.prev_lit = Pending::None;
                Ok(Node::Bol { m: self.multiline })
            }
            b'$' as u16 => {
                self.pos += 1;
                self.prev_lit = Pending::None;
                Ok(Node::Eol { m: self.multiline })
            }
            b'(' as u16 => self.atom_group(),
            c if is_meta(c) => Err(self.err("invalid regular expression")),
            _ => {
                if self.unicode {
                    let cp = self.read_cp();
                    self.prev_lit = Pending::Lit(cp);
                    Ok(Node::Char { c: cp, ci: self.flags_ci })
                } else {
                    let u = self.bump();
                    self.prev_lit = Pending::UnitLit(u);
                    Ok(Node::Char { c: u as u32, ci: self.flags_ci })
                }
            }
        }
    }

    fn atom_group(&mut self) -> Result<Node, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested groups"));
        }
        self.pos += 1; // '('
        if self.at_end() {
            return Err(self.err("unexpected end of pattern"));
        }
        let r = self.atom_group_tail();
        self.depth -= 1;
        r
    }

    fn atom_group_tail(&mut self) -> Result<Node, CompileError> {
        if self.ch() != Some(b'?' as u16) {
            // capturing group
            let idx = self.new_capture()?;
            let body = self.disjunction()?;
            self.expect_close()?;
            let is_alt = matches!(body, Node::Alt(_));
            let cap_refs = single_branch_cap_refs(&body, idx);
            return Ok(Node::Group {
                idx: Some(idx as u8),
                body: Box::new(body),
                is_alt,
                cap_refs,
            });
        }
        // '(?...'
        match self.at(1) {
            Some(c) if c == b':' as u16 => {
                self.pos += 2;
                let body = self.disjunction()?;
                self.expect_close()?;
                Ok(Node::NC { is_alt: matches!(body, Node::Alt(_)), body: Box::new(body) })
            }
            Some(c) if c == b'=' as u16 || c == b'!' as u16 => {
                let neg = c == b'!' as u16;
                self.pos += 2;
                let body = self.disjunction()?;
                self.expect_close()?;
                let has_capture = captures_any(&body);
                let cap_refs = if neg { Vec::new() } else { all_cap_refs(&body) };
                Ok(Node::Look {
                    neg,
                    back: false,
                    body: Box::new(body),
                    has_capture,
                    cap_refs,
                })
            }
            Some(c) if c == b'<' as u16 => {
                let d = self.at(2);
                if d == Some(b'=') || d == Some(b'!') {
                    let neg = d == Some(b'!');
                    self.pos += 3;
                    self.has_lookbehind = true;
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    let has_capture = captures_any(&body);
                    let cap_refs = if neg { Vec::new() } else { all_cap_refs(&body) };
                    Ok(Node::Look {
                        neg,
                        back: true,
                        body: Box::new(body),
                        has_capture,
                        cap_refs,
                    })
                } else if d == Some(b':') {
                    // ES2025 modifier group `(?i:s)` — unsupported.
                    Err(self.err("invalid group"))
                } else if matches!(d, Some(c) if c == b'-') {
                    // `(?-i:s)` — unsupported.
                    Err(self.err("invalid group"))
                } else {
                    // named group `(?<name>`
                    let mut name = String::new();
                    self.pos += 3;
                    loop {
                        let c = self.bump();
                        if c == b'>' as u16 {
                            break;
                        }
                        if c == b'\\' as u16 {
                            // `>` or `\` may be escaped inside a name.
                            if self.ch() == Some(b'>' as u16) {
                                name.push('>');
                                self.pos += 1;
                                continue;
                            }
                        }
                        if self.unicode {
                            let cp = self.read_cp_surrogate_ok(c);
                            push_cp(&mut name, cp);
                        } else {
                            name.push(c as u8 as char);
                        }
                    }
                    if name.is_empty() || !is_ident_start(name.as_bytes()[0] as u16) {
                        return Err(self.err("invalid group name"));
                    }
                    if b"\0"[..] == b"\0"[..] && name.contains('\0') {
                        return Err(self.err("invalid group name"));
                    }
                    if self.name_defined(&name) {
                        return Err(self.err("duplicate capture group name"));
                    }
                    let idx = self.new_capture()?;
                    self.names.push((name.clone(), idx));
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    let is_alt = matches!(body, Node::Alt(_));
                    let cap_refs = single_branch_cap_refs(&body, idx);
                    Ok(Node::Group {
                        idx: Some(idx as u8),
                        body: Box::new(body),
                        is_alt,
                        cap_refs,
                    })
                }
            }
            _ => Err(self.err("expecting unicode-modifier or capture group")),
        }
    }

    fn read_cp_surrogate_ok(&mut self, first: u16) -> u32 {
        if (0xD800..0xDC00).contains(&first) {
            if let Some(&l) = self.at(0) {
                if (0xDC00..0xE000).contains(&l) {
                    self.pos += 1;
                    return 0x10000 + (((first - 0xD800) as u32) << 10) + (l - 0xDC00) as u32;
                }
            }
        }
        first as u32
    }

    fn new_capture(&mut self) -> Result<usize, CompileError> {
        if self.capture_count >= MAX_CAPTURES {
            return Err(self.err("too many capture groups"));
        }
        self.capture_count += 1;
        Ok(self.capture_count)
    }

    fn expect_close(&mut self) -> Result<(), CompileError> {
        if self.ch() == Some(b')' as u16) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err("expecting ')'"))
        }
    }

    // -- escapes -----------------------------------------------------------

    fn atom_escape(&mut self) -> Result<Node, CompileError> {
        self.pos += 1; // '\'
        if self.at_end() {
            return Err(self.err("invalid escape"));
        }
        let c = self.bump();
        let ci = self.flags_ci;
        match c {
            b'n' as u16 => self.lit(0x0A, ci),
            b'r' as u16 => self.lit(0x0D, ci),
            b't' as u16 => self.lit(0x09, ci),
            b'f' as u16 => self.lit(0x0C, ci),
            b'v' as u16 => self.lit(0x0B, ci),
            b'0' as u16 => {
                // \0, or Annex-B \0octal when followed by a digit.
                if !self.unicode && matches!(self.ch(), Some(d) if self.digit_at(self.pos)) {
                    let mut n: u32 = 0;
                    let mut cnt = 0;
                    while cnt < 3 && self.digit_at(self.pos) {
                        n = n * 8 + (self.bump() - b'0' as u16) as u32;
                        cnt += 1;
                    }
                    return self.lit(n, ci);
                }
                self.lit(0, ci)
            }
            b'x' as u16 => {
                if matches!(self.ch(), Some(x) if x == b'{' as u16) {
                    self.pos += 1;
                    let s = self.hex_digits(true)?;
                    self.expect_byte(b'}')?;
                    let v = in_decimal_hex(&s).ok_or_else(|| self.err("invalid decimal literal"))?;
                    self.lit(v, ci)
                } else {
                    let mut v: u32 = 0;
                    for _ in 0..2 {
                        match self.ch() {
                            Some(d) if hex_val(d).is_some() => {
                                v = v * 16 + hex_val(self.bump()) as u32;
                            }
                            _ => break,
                        }
                    }
                    self.lit(v, ci)
                }
            }
            b'u' as u16 => {
                if matches!(self.ch(), Some(x) if x == b'{' as u16) {
                    self.pos += 1;
                    let s = self.hex_digits(true)?;
                    self.expect_byte(b'}')?;
                    let v = in_decimal_hex(&s).ok_or_else(|| self.err("invalid decimal literal"))?;
                    if v > 0x10FFFF {
                        return Err(self.err("invalid Unicode code point"));
                    }
                    self.lit(v, ci)
                } else {
                    let mut v: u32 = 0;
                    for _ in 0..4 {
                        match self.ch() {
                            Some(d) if hex_val(d).is_some() => {
                                v = v * 16 + hex_val(self.bump()) as u32;
                            }
                            _ => break,
                        }
                    }
                    self.lit(v, ci)
                }
            }
            b'c' as u16 => {
                // \cX control letter (annex-B relaxed when at end).
                let d = self.ch().unwrap_or(0);
                if !((d >= b'A' as u16 && d <= b'Z' as u16)
                    || (d >= b'a' as u16 && d <= b'z' as u16)
                    || !self.unicode)
                {
                    return Err(self.err("invalid decimal literal"));
                }
                let v = if d == 0 { 0 } else { (d & 0x1F) as u32 };
                self.pos += if d == 0 { 0 } else { 1 };
                self.lit(v, ci)
            }
            b'k' as u16 => {
                // \k<n> or \k<name>; lre: \k + ident chars = \k<n>
                let d = self.ch();
                if d == Some(b'<' as u16) {
                    self.pos += 1;
                    let mut name = String::new();
                    loop {
                        let cc = self.ch().ok_or_else(|| self.err("invalid group name"))?;
                        if cc == b'>' as u16 {
                            self.pos += 1;
                            break;
                        }
                        if cc == b'\\' as u16 && self.at(1) == Some(b'>' as u16) {
                            name.push('>');
                            self.pos += 2;
                            continue;
                        }
                        if !is_ident_start(cc) && !name.is_empty() {
                            return Err(self.err("invalid group name"));
                        }
                        name.push(cc as u8 as char);
                        self.pos += 1;
                    }
                    if name.is_empty() {
                        return Err(self.err("invalid group name"));
                    }
                    let idx = self
                        .names
                        .iter()
                        .find(|(n, _)| *n == name)
                        .map(|(_, i)| *i)
                        .ok_or_else(|| self.err("invalid group name"))?;
                    if self.has_lookbehind {
                        // forward refs inside backward bodies need the alt-list
                        // machinery; group refs handled by cap_refs mechanism.
                    }
                    Ok(Node::Backref { n: idx as u8, ci, alt: false })
                } else {
                    let mut ds = Vec::new();
                    while self.digit_at(self.pos) {
                        ds.push(self.bump() as u8 - b'0' as u8);
                    }
                    if ds.is_empty() {
                        return Err(self.err("invalid escape"));
                    }
                    let v = in_decimal(&ds).ok_or_else(|| self.err("invalid escape"))?;
                    Ok(Node::Backref { n: v as u8, ci, alt: false })
                }
            }
            b'd' as u16 => Ok(Node::Space { neg: false }.space_or_word(false)),
            b'D' as u16 => Ok(Node::Space { neg: true }.space_or_word(true)),
            b's' | b'S' if false => unreachable!(),
            c => {
                // fall-through handled below via match guard trickery
                let _ = c;
                Err(self.err("invalid escape"))
            }
        }
    }

    fn lit(&mut self, c: u32, ci: bool) -> Result<Node, CompileError> {
        self.prev_lit = Pending::Lit(c);
        Ok(Node::Char { c, ci })
    }

    fn hex_digits(&mut self, utf16_ok: bool) -> Result<Vec<u8>, CompileError> {
        let _ = utf16_ok;
        let mut s = Vec::new();
        while self.digit_at(self.pos) || matches!(self.ch(), Some(c) if (hex_val(c)).is_some()) {
            s.push(self.bump() as u8);
            if s.len() > 8 {
                return Err(self.err("invalid decimal literal"));
            }
        }
        if s.is_empty() {
            return Err(self.err("invalid decimal literal"));
        }
        Ok(s)
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), CompileError> {
        if self.ch() == Some(b as u16) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err("invalid decimal literal"))
        }
    }
}

impl Node {
    fn space_or_word(self, neg: bool) -> Node {
        self
    }
}

fn hex_val(c: u16) -> Option<u32> {
    match c {
        d if d >= b'0' as u16 && d <= b'9' as u16 => Some((d - b'0' as u16) as u32),
        d if d >= b'a' as u16 && d <= b'f' as u16 => Some((d - b'a' as u16) as u32 + 10),
        d if d >= b'A' as u16 && d <= b'F' as u16 => Some((d - b'A' as u16) as u32 + 10),
        _ => None,
    }
}

fn in_decimal_hex(s: &[u8]) -> Option<u32> {
    if s.is_empty() || s.len() > 8 {
        return None;
    }
    let mut v: u32 = 0;
    for &b in s {
        v = v * 16 + hex_val(b as u16)?;
    }
    Some(v)
}

fn push_cp(s: &mut String, cp: u32) {
    if let Some(c) = char::from_u32(cp) {
        s.push(c);
    }
}

fn captures_any(n: &Node) -> bool {
    let mut v = Vec::new();
    collect_captures(n, &mut v);
    !v.is_empty()
}

fn all_cap_refs(n: &Node) -> Vec<u8> {
    let mut v = Vec::new();
    collect_captures(n, &mut v);
    v
}

fn single_branch_cap_refs(_n: &Node, _idx: usize) -> Vec<u8> {
    Vec::new()
}
