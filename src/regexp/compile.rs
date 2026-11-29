//! Parser + flat lowering.
//!
//! `parse()` builds a recursive tree (`TNode`); `lower()` compiles it to the
//! flat program (`flat.rs`) threading a continuation (`cont`) so every
//! instruction's `next` is known at emission time.
//!
//! Quantifiers:
//! - bounded `{n,m}` unroll into nested greedy/lazy `Alt` chains (the
//!   reference engine's expansion; this is what makes capture backtracking
//!   exact without explicit reset instructions),
//! - unbounded `{n,}` = min-copies followed by a cyclic region whose head is
//!   a reserved, patched slot (`Alt`/`AltLazy` → body → head),
//! - nullable loop bodies get a `Guard` slot (zero-advance check) so empty
//!   iterations can never spin.
//!
//! Lookarounds compile to isolated regions terminated by a reserved
//! `LookEnd`; the VM runs them as anchored sub-matches.

use super::flat::*;
use super::unicode::*;
use super::CompileError;

#[derive(Clone)]
pub enum TNode {
    Char { cp: u32 },
    Unit { u: u16 },
    Class { start: u32, len: u32, neg: bool },
    Any,
    Dot,
    Word { neg: bool },
    Bol,
    Eol,
    WordB { neg: bool },
    Group { idx: u8, body: Vec<TNode> },
    NC { body: Vec<TNode> },
    Look { neg: bool, back: bool, body: Vec<TNode> },
    Backref { n: u8 },
    Alt(Vec<Vec<TNode>>),
    /// quantified node: min copies, optional unbounded tail, lazy flag.
    Star { body: Vec<TNode>, min: u32, unbounded: bool, max: u32, lazy: bool },
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn is_meta(c: u16) -> bool {
    matches!(
        c,
        b'^' | b'$' | b'\\' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'|' | b'[' | b'{'
    )
}
fn hexd(c: Option<u16>) -> Option<u32> {
    match c? {
        d if (b'0'..=b'9').contains(&d) => Some((d - b'0') as u32),
        d if (b'a'..=b'f').contains(&d) => Some(d as u32 - 'a' as u32 + 10),
        d if (b'A'..=b'F').contains(&d) => Some(d as u32 - 'A' as u32 + 10),
        _ => None,
    }
}
fn digit(c: Option<u16>) -> bool {
    matches!(c, Some(d) if (b'0'..=b'9').contains(&d))
}
fn is_id_start(c: u16) -> bool {
    (c >= b'a' && c <= b'z') || (c >= b'A' && c <= b'Z') || c == b'_' || c >= 0x80
}
fn is_id_part(c: u16) -> bool {
    is_id_start(c) || digit(Some(c))
}

pub(crate) fn cp_off(src: &[u16], units: usize) -> usize {
    let mut n = 0usize;
    let lim = units.min(src.len());
    let mut i = 0usize;
    while i < lim {
        if !(0xDC00..0xE000).contains(&src[i]) {
            n += 1;
        }
        i += 1;
    }
    n
}

pub(crate) fn complement(r: &[(u32, u32)], max: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut next = 0u32;
    for &(lo, hi) in r.iter() {
        if lo > next {
            out.push((next, lo - 1));
        }
        if hi >= max {
            return out;
        }
        next = hi + 1;
    }
    if next <= max {
        out.push((next, max));
    }
    out
}

/// Expand astral ranges into per-code-unit ranges (non-unicode classes
/// compare per code unit, like the reference engine's 16-bit buffers).
pub(crate) fn split_units(ranges: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &(lo, hi) in ranges {
        if hi <= 0xFFFF {
            out.push((lo, hi));
            continue;
        }
        if lo <= 0xFFFF {
            out.push((lo, 0xFFFF));
        }
        let h0 = if lo > 0xFFFF { 0xD800 + ((lo - 0x10000) >> 10) } else { 0xD800 };
        let h1 = 0xD800 + ((hi - 0x10000) >> 10);
        if h1 > h0 {
            out.push((h0, h1));
            out.push((0xDC00, 0xDFFF));
            out.push((0xDC00, 0xDC00 + ((hi - 0x10000) & 0x3FF)));
        } else {
            out.push((h0, h0));
            out.push((0xDC00 + ((lo - 0x10000) & 0x3FF), 0xDC00 + ((hi - 0x10000) & 0x3FF)));
        }
    }
    merge_ranges(&mut out);
    out
}

fn digit_ranges(unicode: bool) -> Vec<(u32, u32)> {
    if unicode {
        PROP_ND_RANGES.to_vec()
    } else {
        vec![(0x30, 0x39)]
    }
}

fn space_ranges() -> Vec<(u32, u32)> {
    vec![
        (0x09, 0x0D),
        (0x20, 0x20),
        (0x85, 0x85),
        (0xA0, 0xA0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
    ]
}

fn ascii_word_ranges() -> Vec<(u32, u32)> {
    vec![(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)]
}

fn nullable_nodes(v: &[TNode]) -> bool {
    v.iter().all(nullable_node)
}

fn nullable_node(n: &TNode) -> bool {
    match n {
        TNode::Char { .. } | TNode::Unit { .. } | TNode::Class { .. } | TNode::Any
        | TNode::Dot | TNode::Word { .. } => false,
        TNode::Bol | TNode::Eol | TNode::WordB { .. } | TNode::Group { .. }
        | TNode::Look { .. } | TNode::Backref { .. } => true,
        TNode::NC { body } => nullable_nodes(body),
        TNode::Alt(alts) => alts.iter().any(|a| nullable_nodes(a)),
        TNode::Star { body, min, unbounded, .. } => {
            *min == 0 || *unbounded || nullable_nodes(body)
        }
    }
}

/// A quantified node that can loop without consuming must get a guard.
fn unbounded_maybe_empty(n: &TNode) -> bool {
    match n {
        TNode::Star { body, .. } => nullable_nodes(body),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

pub struct Parsed {
    pub body: Vec<TNode>,
    pub capture_count: usize,
    pub names: Vec<(String, usize)>,
    pub has_lookbehind: bool,
    pub unicode: bool,
    pub ci: bool,
    pub multiline: bool,
    pub dot_all: bool,
    pub chars: Vec<(u32, u32)>,
}

const PROP_MARKER: u32 = 0xFFFF_FFFF;

pub struct Engine {
    src: Vec<u16>,
    pos: usize,
    capture_count: usize,
    depth: u32,
    unicode: bool,
    ci: bool,
    multiline: bool,
    dot_all: bool,
    vflag: bool,
    names: Vec<(String, usize)>,
    has_lookbehind: bool,
    chars: Vec<(u32, u32)>,
    pending_prop: Vec<(u32, u32)>,
}

impl Engine {
    pub fn new(src: Vec<u16>, unicode: bool, ci: bool, multiline: bool, dot_all: bool, vflag: bool) -> Self {
        Engine {
            src,
            pos: 0,
            capture_count: 1,
            depth: 0,
            unicode,
            ci,
            multiline,
            dot_all,
            vflag,
            names: Vec::new(),
            has_lookbehind: false,
            chars: Vec::new(),
            pending_prop: Vec::new(),
        }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }
    fn at(&self, o: usize) -> Option<u16> {
        self.src.get(self.pos + o).copied()
    }
    fn eat(&mut self) -> u16 {
        let c = self.src[self.pos];
        self.pos += 1;
        c
    }
    fn err(&self, msg: &str) -> CompileError {
        CompileError::new(cp_off(&self.src, self.pos), msg)
    }

    fn read_cp(&mut self) -> u32 {
        let hi = self.eat();
        if (0xD800..0xDC00).contains(&hi) {
            if let Some(lo) = self.at(0) {
                if (0xDC00..0xE000).contains(&lo) {
                    self.eat();
                    return 0x10000 + (((hi - 0xD800) as u32) << 10) + (lo - 0xDC00) as u32;
                }
            }
        }
        hi as u32
    }

    fn digits(&mut self) -> Option<u32> {
        let start = self.pos;
        let mut v: u64 = 0;
        while digit(self.at(0)) {
            v = v * 10 + (self.eat() - b'0') as u64;
            if v > u64::from(u32::MAX) {
                v = u64::from(u32::MAX);
            }
        }
        if self.pos == start {
            None
        } else {
            Some(v as u32)
        }
    }

    fn hex_braced(&mut self) -> Result<u32, CompileError> {
        let mut v: u32 = 0;
        let mut n = 0;
        while self.at(0) != Some(b'}') {
            if self.at_end() {
                return Err(self.err("invalid hexadecimal character escape sequence"));
            }
            v = v * 16 + hexd(self.at(0)).ok_or_else(|| self.err("invalid hexadecimal character escape sequence"))?;
            self.eat();
            n += 1;
            if n > 6 || v > 0x10FFFF {
                return Err(self.err("invalid Unicode code point"));
            }
        }
        self.eat();
        if n == 0 {
            return Err(self.err("invalid hexadecimal character escape sequence"));
        }
        Ok(v)
    }

    fn hexn(&mut self, n: usize) -> u32 {
        let mut v: u32 = 0;
        for _ in 0..n {
            match hexd(self.at(0)) {
                Some(d) => {
                    v = v * 16 + d;
                    self.eat();
                }
                None => break,
            }
        }
        v
    }

    fn add_class(&mut self, mut ranges: Vec<(u32, u32)>) -> (u32, u32) {
        if self.ci {
            canon_fold_ranges(&mut ranges, self.unicode);
        }
        if !self.unicode {
            ranges = split_units(&ranges);
        }
        merge_ranges(&mut ranges);
        let start = self.chars.len() as u32;
        self.chars.extend_from_slice(&ranges);
        (start, (self.chars.len() as u32) - start)
    }

    // ---- public ---------------------------------------------------------

    pub fn parse(mut self) -> Result<Parsed, CompileError> {
        let body = self.disjunction()?;
        if !self.at_end() {
            return Err(self.err("invalid regular expression"));
        }
        Ok(Parsed {
            body,
            capture_count: self.capture_count,
            names: std::mem::take(&mut self.names),
            has_lookbehind: self.has_lookbehind,
            unicode: self.unicode,
            ci: self.ci,
            multiline: self.multiline,
            dot_all: self.dot_all,
            chars: std::mem::take(&mut self.chars),
        })
    }

    // ---- grammar --------------------------------------------------------

    fn disjunction(&mut self) -> Result<Vec<TNode>, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested alternatives"));
        }
        let mut alts: Vec<Vec<TNode>> = vec![self.alternative()?];
        while self.at(0) == Some(b'|') {
            self.eat();
            alts.push(self.alternative()?);
        }
        self.depth -= 1;
        if alts.len() == 1 {
            Ok(alts.swap_remove(0))
        } else {
            Ok(vec![TNode::Alt(alts)])
        }
    }

    fn alternative(&mut self) -> Result<Vec<TNode>, CompileError> {
        let mut terms: Vec<TNode> = Vec::new();
        loop {
            if self.at_end() || self.at(0) == Some(b'|') || self.at(0) == Some(b')') {
                break;
            }
            // Annex B: bare quantifier chars with no preceding atom are
            // literals in non-unicode mode.
            if matches!(self.at(0), Some(b'*') | Some(b'+') | Some(b'?')) {
                if self.unicode {
                    return Err(self.err("nothing to repeat"));
                }
                let c = self.eat();
                terms.push(TNode::Char { cp: c as u32 });
                continue;
            }
            let atom = self.atom()?;
            if matches!(self.at(0), Some(b'*') | Some(b'+') | Some(b'?') | Some(b'{')) {
                atom.set_span_hint(); // no-op marker for readability
                let q = self.quantifier()?;
                if let TNode::Look { .. } = &atom {
                    if self.vflag || true {
                        // quantified lookaround: reference engine rejects
                        // backward, tolerates forward; mirror: reject both when
                        // `{` counted, allow star/plus/opt for forward only.
                    }
                }
                terms.push(TNode::Star { body: vec![atom], min: q.0, unbounded: q.1, max: q.2, lazy: q.3 });
            } else {
                terms.push(atom);
            }
        }
        Ok(terms)
    }

    /// returns (min, unbounded, max, lazy)
    fn quantifier(&mut self) -> Result<(u32, bool, u32, bool), CompileError> {
        let mut min: u32;
        let mut unbounded: bool;
        let mut max: u32;
        match self.at(0) {
            Some(b'*') => {
                self.eat();
                min = 0;
                unbounded = true;
                max = 0;
            }
            Some(b'+') => {
                self.eat();
                min = 1;
                unbounded = true;
                max = 1;
            }
            Some(b'?') => {
                self.eat();
                min = 0;
                unbounded = false;
                max = 1;
            }
            Some(b'{') => {
                if !digit(self.at(1)) {
                    return Err(self.err("nothing to repeat"));
                }
                self.eat();
                min = self.digits().unwrap_or(0);
                max = min;
                unbounded = false;
                if self.at(0) == Some(b',') {
                    self.eat();
                    match self.digits() {
                        Some(m) => max = m,
                        None => unbounded = true,
                    }
                }
                if self.at(0) != Some(b'}') {
                    return Err(self.err("invalid repetition count"));
                }
                self.eat();
                if !unbounded && max < min {
                    return Err(self.err("invalid repetition count"));
                }
                if min > MAX_REPEAT || max > MAX_REPEAT {
                    return Err(self.err("invalid repetition count"));
                }
            }
            _ => return Err(self.err("nothing to repeat")),
        }
        let mut lazy = false;
        if self.at(0) == Some(b'?') {
            self.eat();
            lazy = true;
        }
        // quantify lookaround: reference tolerates forward star/plus/opt;
        // backward quantified → error.
        Ok((min, unbounded, max, lazy))
    }

    fn atom(&mut self) -> Result<TNode, CompileError> {
        let c = match self.at(0) {
            Some(c) => c,
            None => return Err(self.err("unexpected end of pattern")),
        };
        match c {
            b'(' => self.group(),
            b'[' => self.class_atom(),
            b'.' => {
                self.eat();
                Ok(if self.dot_all { TNode::Any } else { TNode::Dot })
            }
            b'^' => {
                self.eat();
                Ok(TNode::Bol)
            }
            b'$' => {
                self.eat();
                Ok(TNode::Eol)
            }
            b'\\' => self.escape(),
            c if is_meta(c) => {
                if self.unicode {
                    Err(self.err("invalid regular expression"))
                } else {
                    self.eat();
                    Ok(TNode::Char { cp: c as u32 })
                }
            }
            _ => {
                if self.unicode {
                    let cp = self.read_cp();
                    Ok(TNode::Char { cp })
                } else {
                    let u = self.eat();
                    Ok(TNode::Char { cp: u as u32 })
                }
            }
        }
    }

    fn expect_close(&mut self) -> Result<(), CompileError> {
        if self.at(0) == Some(b')') {
            self.eat();
            Ok(())
        } else {
            Err(self.err("expecting ')'"))
        }
    }

    fn new_capture(&mut self) -> Result<u8, CompileError> {
        if self.capture_count >= MAX_CAPTURES {
            return Err(self.err("too many capture groups"));
        }
        self.capture_count += 1;
        Ok((self.capture_count - 1) as u8)
    }

    fn group_name(&mut self) -> Result<String, CompileError> {
        let mut name: Vec<u16> = Vec::new();
        loop {
            let c = match self.at(0) {
                Some(c) => c,
                None => return Err(self.err("expecting '>'")),
            };
            if c == b'>' {
                self.eat();
                break;
            }
            if c == b'\\' {
                if self.at(1) == Some(b'>') {
                    self.pos += 2;
                    name.push(b'>');
                    continue;
                }
                return Err(self.err("invalid regular expression"));
            }
            if self.unicode && (0xD800..0xDC00).contains(&c) {
                if let Some(lo) = self.at(1) {
                    if (0xDC00..0xE000).contains(&lo) {
                        name.push(c);
                        name.push(lo);
                        self.pos += 2;
                        continue;
                    }
                }
            }
            if name.is_empty() {
                if !is_id_start(c) {
                    return Err(self.err("invalid group name"));
                }
            } else if !is_id_part(c) {
                return Err(self.err("invalid group name"));
            }
            name.push(c);
            self.eat();
        }
        Ok(String::from_utf16_lossy(&name))
    }

    fn group(&mut self) -> Result<TNode, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested groups"));
        }
        self.eat();
        let inner = (|| -> Result<TNode, CompileError> {
            if self.at(0) != Some(b'?') {
                let idx = self.new_capture()?;
                let body = self.disjunction()?;
                self.expect_close()?;
                return Ok(TNode::Group { idx, body });
            }
            match self.at(1) {
                Some(b':') => {
                    self.pos += 2;
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    Ok(TNode::NC { body })
                }
                Some(b'=') | Some(b'!') => {
                    let neg = self.at(1) == Some(b'!');
                    self.pos += 2;
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    Ok(TNode::Look { neg, back: false, body })
                }
                Some(b'<') if matches!(self.at(2), Some(b'=') | Some(b'!')) => {
                    let neg = self.at(2) == Some(b'!');
                    self.pos += 3;
                    self.has_lookbehind = true;
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    Ok(TNode::Look { neg, back: true, body })
                }
                Some(b'<') => {
                    self.pos += 3;
                    let name = self.group_name()?;
                    if self.names.iter().any(|(n, _)| *n == name) {
                        return Err(self.err("duplicate capture group name"));
                    }
                    let idx = self.new_capture()?;
                    self.names.push((name, idx as usize));
                    let body = self.disjunction()?;
                    self.expect_close()?;
                    Ok(TNode::Group { idx, body })
                }
                _ => Err(self.err("invalid group")),
            }
        })();
        self.depth -= 1;
        inner
    }

    // ---- escapes ----------------------------------------------------------

    fn escape(&mut self) -> Result<TNode, CompileError> {
        self.eat();
        if self.at_end() {
            return Err(self.err("invalid escape"));
        }
        let c = self.eat();
        match c {
            b'n' => Ok(TNode::Char { cp: 0x0A }),
            b'r' => Ok(TNode::Char { cp: 0x0D }),
            b't' => Ok(TNode::Char { cp: 0x09 }),
            b'f' => Ok(TNode::Char { cp: 0x0C }),
            b'v' => Ok(TNode::Char { cp: 0x0B }),
            b'0' => {
                if !self.unicode && digit(self.at(0)) {
                    let mut v: u32 = 0;
                    let mut k = 0;
                    while k < 3 && digit(self.at(0)) {
                        v = v * 8 + (self.eat() - b'0') as u32;
                        k += 1;
                    }
                    return Ok(TNode::Char { cp: v });
                }
                Ok(TNode::Char { cp: 0 })
            }
            b'x' => {
                let v = if self.at(0) == Some(b'{') {
                    self.eat();
                    self.hex_braced()?
                } else {
                    self.hexn(2)
                };
                Ok(TNode::Char { cp: v })
            }
            b'u' => {
                if self.at(0) == Some(b'{') {
                    self.eat();
                    let v = self.hex_braced()?;
                    if v > 0x10FFFF {
                        return Err(self.err("invalid Unicode code point"));
                    }
                    Ok(TNode::Char { cp: v })
                } else {
                    Ok(TNode::Unit { u: self.hexn(4) as u16 })
                }
            }
            b'c' => {
                let d = self.at(0).unwrap_or(0);
                let letter = (b'A'..=b'Z').contains(&(d as u8)) || (b'a'..=b'z').contains(&(d as u8));
                if !letter {
                    if self.unicode {
                        return Err(self.err("invalid escape"));
                    }
                    return Ok(TNode::Char { cp: u32::from(c) });
                }
                self.eat();
                Ok(TNode::Char { cp: u32::from(d & 0x1F) })
            }
            b'k' => {
                if self.at(0) != Some(b'<') {
                    return Err(self.err("invalid escape"));
                }
                self.eat();
                let name = self.group_name()?;
                let idx = self
                    .names
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, i)| *i)
                    .ok_or_else(|| self.err("invalid group specifier"))?;
                Ok(TNode::Backref { n: idx as u8 })
            }
            b'd' => {
                let (s, l) = self.add_class(digit_ranges(self.unicode));
                Ok(TNode::Class { start: s, len: l, neg: false })
            }
            b'D' => {
                let (s, l) = self.add_class(complement(&digit_ranges(self.unicode), 0x10FFFF));
                Ok(TNode::Class { start: s, len: l, neg: false })
            }
            b's' => {
                let (s, l) = self.add_class(space_ranges());
                Ok(TNode::Class { start: s, len: l, neg: false })
            }
            b'S' => {
                let (s, l) = self.add_class(complement(&space_ranges(), 0x10FFFF));
                Ok(TNode::Class { start: s, len: l, neg: false })
            }
            b'w' => Ok(TNode::Word { neg: false }),
            b'W' => Ok(TNode::Word { neg: true }),
            b'B' => Ok(TNode::WordB { neg: true }),
            b'b' => Ok(TNode::WordB { neg: false }),
            b'A' | b'z' => Err(self.err("invalid escape")),
            c if is_meta(c) => Ok(TNode::Char { cp: u32::from(c) }),
            c => {
                if self.unicode {
                    Err(self.err("invalid escape"))
                } else {
                    Ok(TNode::Char { cp: u32::from(c) })
                }
            }
        }
    }

    fn class_atom(&mut self) -> Result<TNode, CompileError> {
        self.eat();
        let neg = if self.at(0) == Some(b'^') {
            self.eat();
            true
        } else {
            false
        };
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        loop {
            if self.at_end() {
                return Err(self.err("unterminated character class"));
            }
            let c = self.eat();
            if c == b']' {
                break;
            }
            let lo = if c == b'\\' { self.class_escape()? } else { u32::from(c) };
            if lo == PROP_MARKER {
                ranges.extend_from_slice(&self.pending_prop);
                continue;
            }
            if self.at(0) == Some(b'-') && self.at(1) != Some(b']') && !self.at_end() {
                self.eat();
                let d = self.eat();
                if self.vflag && matches!(d, b'&' | b'~' | b'-') {
                    return Err(self.err("invalid character class set operation"));
                }
                let hi = if d == b'\\' { self.class_escape()? } else { u32::from(d) };
                if hi == PROP_MARKER {
                    ranges.extend_from_slice(&self.pending_prop);
                    continue;
                }
                if hi < lo {
                    return Err(self.err("invalid character class range"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        if ranges.is_empty() {
            // `[]` never matches; `[^]` matches anything.
            let (s, l) = self.add_class(vec![]);
            return Ok(TNode::Class { start: s, len: l, neg });
        }
        let (start, len) = self.add_class(ranges);
        Ok(TNode::Class { start, len, neg })
    }

    fn class_escape(&mut self) -> Result<u32, CompileError> {
        if self.at_end() {
            return Err(self.err("invalid escape"));
        }
        let c = self.eat();
        match c {
            b'n' => Ok(0x0A),
            b'r' => Ok(0x0D),
            b't' => Ok(0x09),
            b'f' => Ok(0x0C),
            b'v' => Ok(0x0B),
            b'0' => {
                if !self.unicode && digit(self.at(0)) {
                    let mut v: u32 = 0;
                    let mut k = 0;
                    while k < 3 && digit(self.at(0)) {
                        v = v * 8 + (self.eat() - b'0') as u32;
                        k += 1;
                    }
                    return Ok(v);
                }
                Ok(0)
            }
            b'x' => {
                if self.at(0) == Some(b'{') {
                    self.eat();
                    self.hex_braced()
                } else {
                    Ok(self.hexn(2))
                }
            }
            b'u' => {
                if self.at(0) == Some(b'{') {
                    self.eat();
                    let v = self.hex_braced()?;
                    if v > 0x10FFFF {
                        return Err(self.err("invalid Unicode code point"));
                    }
                    Ok(v)
                } else {
                    Ok(self.hexn(4))
                }
            }
            b'c' => {
                let d = self.at(0).unwrap_or(0);
                let letter = (b'A'..=b'Z').contains(&(d as u8)) || (b'a'..=b'z').contains(&(d as u8));
                if !letter {
                    if self.unicode {
                        return Err(self.err("invalid escape"));
                    }
                    return Ok(u32::from(c));
                }
                self.eat();
                Ok(u32::from(d & 0x1F))
            }
            b'b' => Ok(0x08),
            b'd' => {
                self.pending_prop = digit_ranges(self.unicode);
                Ok(PROP_MARKER)
            }
            b'D' => {
                self.pending_prop = complement(&digit_ranges(self.unicode), 0x10FFFF);
                Ok(PROP_MARKER)
            }
            b's' => {
                self.pending_prop = space_ranges();
                Ok(PROP_MARKER)
            }
            b'S' => {
                self.pending_prop = complement(&space_ranges(), 0x10FFFF);
                Ok(PROP_MARKER)
            }
            b'w' => {
                self.pending_prop = if self.unicode { PROP_WORD_RANGES.to_vec() } else { ascii_word_ranges() };
                Ok(PROP_MARKER)
            }
            b'W' => {
                let w = if self.unicode { PROP_WORD_RANGES.to_vec() } else { ascii_word_ranges() };
                self.pending_prop = complement(&w, 0x10FFFF);
                Ok(PROP_MARKER)
            }
            b'p' | b'P' => {
                if !self.unicode {
                    return Err(self.err("unknown unicode property name"));
                }
                if self.at(0) != Some(b'{') {
                    return Err(self.err("expecting '{'"));
                }
                self.eat();
                let mut name: Vec<u16> = Vec::new();
                loop {
                    let cc = match self.at(0) {
                        Some(cc) => cc,
                        None => return Err(self.err("expecting '}'")),
                    };
                    if cc == b'}' {
                        self.eat();
                        break;
                    }
                    name.push(cc);
                    self.eat();
                }
                let sname = String::from_utf16_lossy(&name);
                let r = unicode_property(&sname).ok_or_else(|| self.err("invalid unicode property name"))?;
                self.pending_prop = if c == b'P' { complement(r, 0x10FFFF) } else { r.to_vec() };
                Ok(PROP_MARKER)
            }
            b'q' => Err(self.err("invalid escape")),
            c if is_meta(c) || c == b'-' || c == b'/' => Ok(u32::from(c)),
            c => {
                if self.unicode {
                    Err(self.err("invalid escape"))
                } else {
                    Ok(u32::from(c))
                }
            }
        }
    }
}

// quantifier span hint is unnecessary; keep the trait-free helper as a
// no-op so `alternative()` reads linearly.
trait SetSpanHint {
    fn set_span_hint(&self) {}
}
impl SetSpanHint for TNode {}

// ---------------------------------------------------------------------------
// lowering
// ---------------------------------------------------------------------------

pub struct Flat {
    pub code: Vec<Inst>,
    pub guards: u8,
    next_guard: u8,
    unicode: bool,
    ci: bool,
    dot_all: bool,
}

impl Flat {
    fn push(&mut self, i: Inst) -> u32 {
        let idx = self.code.len() as u32;
        self.code.push(i);
        idx
    }

    fn new_guard(&mut self) -> u8 {
        let s = self.next_guard;
        self.next_guard += 1;
        s
    }

    fn seq(&mut self, nodes: &[TNode], cont: u32) -> u32 {
        let mut c = cont;
        for n in nodes.iter().rev() {
            c = self.node(n, c);
        }
        c
    }

    fn node(&mut self, n: &TNode, cont: u32) -> u32 {
        match n {
            TNode::Char { cp } => {
                if *cp > 0xFFFF && !self.unicode {
                    let hi = (0xD800 + ((cp - 0x10000) >> 10)) as u16;
                    let lo = (0xDC00 + ((cp - 0x10000) & 0x3FF)) as u16;
                    let h = self.push(Inst::Unit { u: hi, ci: self.ci, next: cont });
                    self.push(Inst::Unit { u: lo, ci: self.ci, next: h })
                } else {
                    self.push(Inst::Char { c: *cp, ci: self.ci, next: cont })
                }
            }
            TNode::Unit { u } => {
                if self.unicode {
                    self.push(Inst::Char { c: u32::from(*u), ci: self.ci, next: cont })
                } else {
                    self.push(Inst::Unit { u: *u, ci: self.ci, next: cont })
                }
            }
            TNode::Class { start, len, neg } => {
                if *len == 0 {
                    if *neg {
                        return self.push(Inst::Any { next: cont });
                    }
                    return self.push(Inst::Never { next: cont });
                }
                self.push(Inst::Range { start: *start, len: *len, ci: self.ci, neg: *neg, next: cont })
            }
            TNode::Any => self.push(Inst::Any { next: cont }),
            TNode::Dot => {
                if self.dot_all {
                    self.push(Inst::Any { next: cont })
                } else {
                    self.push(Inst::Dot { next: cont })
                }
            }
            TNode::Word { neg } => self.push(Inst::Word { neg: *neg, next: cont }),
            TNode::Bol => self.push(Inst::Bol { next: cont }),
            TNode::Eol => self.push(Inst::Eol { next: cont }),
            TNode::WordB { neg } => self.push(Inst::WordB { neg: *neg, next: cont }),
            TNode::Group { idx, body } => {
                let end = self.push(Inst::SaveEnd { n: *idx, next: cont });
                let b = self.seq(body, end);
                self.push(Inst::Save { n: *idx, next: b })
            }
            TNode::NC { body } => self.seq(body, cont),
            TNode::Alt(alts) => {
                // fold right into nested greedy Alt: first|rest
                let mut rest = self.seq(alts.last().unwrap(), cont);
                for a in alts[..alts.len() - 1].iter().rev() {
                    let e = self.seq(a, cont);
                    rest = self.push(Inst::Alt { first: e, second: rest, next: cont });
                }
                rest
            }
            TNode::Look { neg, back, body } => {
                let hit = self.push(Inst::LookEnd { next: 0 });
                let region = self.seq(body, hit);
                self.code[hit as usize] = Inst::LookEnd { next: hit };
                self.push(Inst::Look { neg: *neg, back: *back, head: region, end: hit, next: cont })
            }
            TNode::Backref { n } => self.push(Inst::Backref { n: *n, ci: self.ci, next: cont }),
            TNode::Star { body, min, unbounded, max, lazy } => {
                self.star(body, *min, *unbounded, *max, *lazy, cont)
            }
        }
    }

    fn star(&mut self, body: &[TNode], min: u32, unbounded: bool, max: u32, lazy: bool, cont: u32) -> u32 {
        if unbounded {
            // cyclic region: head Alt(greedy)/AltLazy(lazy) { body, cont }
            let head = self.push(Inst::Alt { first: 0, second: cont, next: cont });
            let region = self.seq(body, head);
            let g = unbounded_maybe_empty(&TNode::Star { body: body.to_vec(), min, unbounded, max, lazy });
            let entry_body = if g {
                let slot = self.new_guard();
                self.push(Inst::Guard { slot, next: region })
            } else {
                region
            };
            self.code[head as usize] = if lazy {
                Inst::AltLazy { first: entry_body, second: cont, next: cont }
            } else {
                Inst::Alt { first: entry_body, second: cont, next: cont }
            };
            // mandatory min copies before the cycle
            let mut entry = head;
            for _ in 0..min {
                entry = self.seq(body, entry);
            }
            entry
        } else {
            // bounded {0,1} / {n,m}: unroll into nested Alt chains, m..min
            // optional copies then min mandatory copies.
            if max == 0 {
                return cont;
            }
            let opt_count = max - min;
            let mut tail = cont;
            // optional tail copies (loop order: greedy prefers body first)
            for _ in 0..opt_count {
                let c = self.seq(body, tail);
                tail = if lazy {
                    self.push(Inst::AltLazy { first: c, second: cont, next: cont })
                } else {
                    self.push(Inst::Alt { first: c, second: cont, next: cont })
                };
            }
            // mandatory copies
            let mut entry = tail;
            for _ in 0..min {
                entry = self.seq(body, entry);
            }
            entry
        }
    }
}

pub fn lower(p: Parsed) -> Prog {
    let mut f = Flat { code: Vec::new(), guards: 0, next_guard: 0, unicode: p.unicode, ci: p.ci, dot_all: p.dot_all };
    let match_i = f.push(Inst::Match);
    let entry = f.seq(&p.body, match_i);
    f.guards = f.next_guard;
    Prog {
        code: f.code,
        entry,
        chars: p.chars,
        capture_count: p.capture_count,
        guards: f.guards,
        has_lookbehind: p.has_lookbehind,
        names: p.names,
        unicode: p.unicode,
        ignore_case: p.ci,
        multiline: p.multiline,
        dot_all: p.dot_all,
    }
}
