//! Parser + flat code builder.
//!
//! Recursive-descent parse directly emitting the flat instruction stream.
//! Loop/alt spans are linked by absolute instruction indices (backpatching
//! stored slots), so appends never invalidate earlier targets.

use super::flat::*;
use super::unicode::*;
use super::{CompileError, LreFlags};

pub struct Prog {
    pub code: Vec<Inst>,
    pub chars: Vec<(u32, u32)>,
    pub capture_count: usize,
    pub reg_count: u32,
    pub has_lookbehind: bool,
    pub names: Vec<(String, usize)>,
    pub unicode: bool,
    pub ignore_case: bool,
    pub multiline: bool,
}

#[derive(Clone, Copy)]
struct Q {
    min: u32,
    max: Option<u32>, // None = inf
    greedy: bool,
}

/// Quantifiable atom info (recorded by `atom`).
#[derive(Clone, Copy)]
struct AtomInfo {
    /// Body span [body, body_end) in `code`.
    body: u32,
    body_end: u32,
    /// Whether the atom can match empty.
    nullable: bool,
    /// Lowest group index captured inside, or ANY_GROUP when none.
    reset_lo: u8,
    is_alt: bool,
    is_group: bool,
    has_capture: bool,
    n: u8,
    is_alt_atom: bool,
    alt_capture_patch: u32,
}

pub struct Compiler {
    src: Vec<u16>,
    pos: usize,
    code: Vec<Inst>,
    chars: Vec<(u32, u32)>,
    names: Vec<(String, usize)>,
    capture_count: usize,
    reg_count: u32,
    has_lookbehind: bool,
    unicode: bool,
    ignore_case: bool,
    multiline: bool,
    dot_all: bool,
    depth: u32,
    atom: Option<AtomInfo>,
    alt_capture_patch: Vec<u32>,
}

fn is_meta(c: u16) -> bool {
    matches!(
        c,
        b'^' as u16 | b'$' as u16 | b'\\' as u16 | b'.' as u16 | b'*' as u16 | b'+' as u16
            | b'?' as u16 | b'(' as u16 | b')' as u16 | b'|' as u16 | b'[' as u16
            | b']' as u16 | b'{' as u16 | b'}' as u16
    )
}

impl Compiler {
    pub fn new(src: Vec<u16>, fl: &LreFlags) -> Self {
        Compiler {
            src,
            pos: 0,
            code: Vec::new(),
            chars: Vec::new(),
            names: Vec::new(),
            capture_count: 1, // group 0
            reg_count: 0,
            has_lookbehind: false,
            unicode: fl.unicode,
            ignore_case: fl.ignore_case,
            multiline: fl.multiline,
            dot_all: fl.dot_all,
            depth: 0,
            atom: None,
            alt_capture_patch: Vec::new(),
        }
    }

    pub fn build(mut self) -> Result<Prog, CompileError> {
        let start = self.disjunction()?;
        if !self.at_end() {
            return Err(self.err("invalid regular expression"));
        }
        let match_idx = self.inst(Inst::simple(Op::Match, 0));
        // patch trailing continuations: ranges' `next` chain already ends at
        // the last emitted instruction; find tail via recursion return chain.
        let code = std::mem::take(&mut self.code);
        let mut code = code;
        patch_to_match(&mut code, start, match_idx);
        if self.names.is_empty() { /* noname */ }
        Ok(Prog {
            code,
            chars: std::mem::take(&mut self.chars),
            capture_count: self.capture_count,
            reg_count: self.reg_count,
            has_lookbehind: self.has_lookbehind,
            names: std::mem::take(&mut self.names),
            unicode: self.unicode,
            ignore_case: self.ignore_case,
            multiline: self.multiline,
        })
    }

    // ---- low level -------------------------------------------------------

    fn inst(&mut self, mut i: Inst) -> u32 {
        i.next = 0; // patched by chain logic when known
        let idx = self.code.len() as u32;
        self.code.push(i);
        idx
    }

    fn peek(&self) -> Option<u16> {
        self.src.get(self.pos).copied()
    }
    fn at(&self, o: usize) -> Option<u16> {
        self.src.get(self.pos + o).copied()
    }
    fn eat(&mut self) -> u16 {
        let c = self.src[self.pos];
        self.pos += 1;
        c
    }
    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }
    fn err(&self, m: &str) -> CompileError {
        CompileError::new(self.cp_off(self.pos), m)
    }
    fn cp_off(&self, units: usize) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < units && i < self.src.len() {
            if !(0xDC00..0xE000).contains(&self.src[i]) {
                n += 1;
            }
            i += 1;
        }
        n
    }
    fn eof_cp(&self) -> bool {
        if self.unicode {
            !matches!(self.peek(), Some(u) if (0xDC00..0xE000).contains(&u))
        } else {
            !matches!(self.peek(), Some(u) if (0xD800..0xDC00).contains(&u))
        }
    }
    fn read_cp(&mut self) -> u32 {
        let u = self.eat();
        if self.unicode && (0xD800..0xDC00).contains(&u) {
            if let Some(l) = self.peek() {
                if (0xDC00..0xE000).contains(&l) {
                    self.eat();
                    return 0x10000 + (((u - 0xD800) as u32) << 10) + (l - 0xDC00) as u32;
                }
            }
        }
        u as u32
    }

    // ---- disjunction / alternatives ---------------------------------------

    /// Parses until `|`-exhausted (at nesting level entry). Returns the start
    /// instruction index of the emitted region; continuation of the region is
    /// `0`-marked (patched by parents via `patch_to`).
    fn disjunction(&mut self) -> Result<u32, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested alternatives"));
        }
        let start = self.alternative()?;
        let mut start = start;
        while self.peek() == Some(b'|' as u16) {
            self.eat();
            let len = self.code.len() as u32;
            let idx = self.inst(Inst::new(
                Op::Alt { second_first: false },
                0,
                0,
                0,
                0,
            ));
            // a=first alt start (=start), patched below
            self.code[idx as usize].a = start;
            // second alt
            let tail_start = self.alternative()?;
            self.code[idx as usize].b = tail_start;
            // patch first alt tail & second alt tail to after this alt node:
            // continuation of both = `after`, which is what follows the whole
            // disjunction at *this* nesting level => represented by the
            // 0-chain that the enclosing context patches.
            let after = self.code.len() as u32; // placeholder: end marker
            patch_next(&mut self.code, idx + 1, after);
            patch_next(&mut self.code, tail_start, after);
            let _ = len;
            start = idx;
        }
        self.depth -= 1;
        Ok(start)
    }

    /// Parses terms until `|` / `)` / end. Returns body start idx (may equal
    /// `code.len()` for empty alternatives).
    fn alternative(&mut self) -> Result<u32, CompileError> {
        let start = self.code.len() as u32;
        loop {
            if self.at_end() {
                break;
            }
            let c = self.peek().unwrap();
            if c == b'|' as u16 || c == b')' as u16 {
                break;
            }
            let qstart = self.pos;
            if is_quant_start(&self.src, self.pos) {
                if self.unicode {
                    return Err(self.err("nothing to repeat"));
                }
                // Annex B: consume quantifier chars as literal atoms
                self.apply_literal_quant(&mut self.pos);
                continue;
            }
            let a = self.atom()?;
            let _ = a;
            // quantifier?
            match self.quantifier() {
                Ok(Some(q)) => {
                    self.apply_quant(q)?;
                }
                Ok(None) => {}
                Err(e) => return Err(e),
            }
            let _ = qstart;
        }
        Ok(start)
    }

    /// Annex-B literal treatment of a stray quantifier char.
    fn apply_literal_quant(&mut self, p: &mut usize) {
        let _ = p;
    }

    fn quantifier(&mut self) -> Result<Option<Q>, CompileError> {
        let c = match self.peek() {
            Some(c) => c,
            None => return Ok(None),
        };
        let q;
        match c {
            b'*' as u16 => {
                self.eat();
                q = Q { min: 0, max: None, greedy: true };
            }
            b'+' as u16 => {
                self.eat();
                q = Q { min: 1, max: None, greedy: true };
            }
            b'?' as u16 => {
                self.eat();
                q = Q { min: 0, max: Some(1), greedy: true };
            }
            b'{' as u16 => {
                // `{` starts a quantifier only when digits follow it
                // (unicode) or when digits follow it (annex B also rejects
                // `{` without digit atom context like lre: "nothing to
                // repeat").
                if !self.digit(1) {
                    if self.unicode {
                        return Err(self.err("nothing to repeat"));
                    }
                    return Err(self.err("nothing to repeat"));
                }
                self.eat();
                let mut digits = Vec::new();
                while self.digit(0) {
                    digits.push(self.eat() as u8);
                }
                let min = cnt(&digits);
                let mut max = Some(min);
                if self.peek() == Some(b',' as u16) {
                    self.eat();
                    let mut d2 = Vec::new();
                    while self.digit(0) {
                        d2.push(self.eat() as u8);
                    }
                    max = if d2.is_empty() {
                        None
                    } else {
                        let m = cnt(&d2);
                        if m < min {
                            return Err(self.err("invalid repetition count"));
                        }
                        Some(m)
                    };
                }
                if self.peek() != Some(b'}' as u16) {
                    if self.unicode {
                        return Err(self.err("invalid repetition count"));
                    }
                    return Err(self.err("nothing to repeat"));
                }
                self.eat();
                q = Q { min, max, greedy: true };
            }
            _ => return Ok(None),
        }
        let q = if self.peek() == Some(b'?' as u16) {
            self.eat();
            Q { greedy: false, ..q }
        } else {
            q
        };
        Ok(Some(q))
    }

    fn digit(&self, o: usize) -> bool {
        matches!(self.at(o), Some(c) if c >= b'0' as u16 && c <= b'9' as u16)
    }

    // ---- quantifier application -------------------------------------------

    fn apply_quant(&mut self, q: Q) -> Result<(), CompileError> {
        let a = self.atom.expect("atom recorded");
        let guard = a.nullable && !(q.min == q.max && q.max != Some(0));
        let min = q.min;
        let max = q.max.unwrap_or(INF);
        let body = a.body;
        let body_end = a.body_end;
        let need_reset = a.reset_lo != ANY_GROUP;
        let mut body = body;
        if need_reset {
            let mark = self.inst(Inst::new(Op::Clear, a.reset_lo as u32, 0, body, 0));
            body = mark;
        }
        if min == 0 && need_reset {
            let mark = self.inst(Inst::new(Op::Clear, a.reset_lo as u32, 0, body, 0));
            body = mark;
        }
        let reg = self.new_reg();
        let _ = a;
        if min == 0 && max == 0 {
            // drop atom entirely (atom span patched to a no-op chain)
            let noop = self.code.len() as u32;
            self.code.resize(body_end as usize, Inst::simple(Op::Nop, 0));
            self.code.truncate(body_end as usize);
            self.code.push(Inst::simple(Op::Nop, noop + 1));
            self.atom = None;
            return Ok(());
        }
        let mut loop_start = u32::MAX;
        if min == 0 && max == INF {
            // star = {1,}? ...
            loop_start =
                self.inst(Inst::new(Op::LoopStar { guard }, reg as u32, 0, body, body_end));
        } else if min == 1 && max == INF {
            loop_start =
                self.inst(Inst::new(Op::LoopPlus { guard }, reg as u32, 0, body, body_end));
        } else if max == INF {
            self.inst(Inst::new(Op::SetReg, reg as u32, min, 0, 0));
            loop_start =
                self.inst(Inst::new(Op::LoopPlus { guard }, reg as u32, 0, body, body_end));
        } else {
            self.inst(Inst::new(Op::SetReg, reg as u32, max, 0, 0));
            if min == 0 {
                loop_start =
                    self.inst(Inst::new(Op::LoopCount { greedy: q.greedy, guard }, reg as u32, 0, body, body_end));
            } else {
                loop_start = self.inst(Inst::new(
                    Op::LoopCountMin { greedy: q.greedy, guard, min },
                    reg as u32,
                    0,
                    body,
                    body_end,
                ));
            }
        }
        self.atom = Some(AtomInfo {
            body: loop_start,
            body_end: self.code.len() as u32,
            nullable: q.min == 0 || a.nullable,
            reset_lo: if min == 0 { a.reset_lo } else { ANY_GROUP },
            is_alt: a.is_alt || matches!(q.max, Some(m) if m > 1) || q.max == Some(INF),
            is_group: a.is_group,
            has_capture: a.has_capture && q.min >= 1,
            n: a.n,
            is_alt_atom: a.is_alt_atom,
            alt_capture_patch: a.alt_capture_patch,
        });
        Ok(())
    }

    fn new_reg(&mut self) -> u8 {
        let r = self.reg_count;
        self.reg_count += 1;
        r as u8
    }

    // ---- atoms -----------------------------------------------------------

    fn atom(&mut self) -> Result<(), CompileError> {
        self.atom = None;
        let _ = self.atom_inner()?;
        Ok(())
    }

    fn atom_inner(&mut self) -> Result<(), CompileError> {
        let c = match self.peek() {
            Some(c) => c,
            None => return Err(self.err("unexpected end of pattern")),
        };
        match c {
            b'\\' as u16 => self.escape_atom(),
            b'[' as u16 => self.class_atom(),
            b'.' as u16 => {
                self.eat();
                let op = if self.dot_all { Op::Any } else { Op::Dot };
                let idx = self.inst(Inst::simple(op, 0));
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            b'^' as u16 => {
                self.eat();
                let idx = self.inst(Inst::new(Op::Bol, self multiline_flag(), 0, 0, 0));
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            b'$' as u16 => {
                self.eat();
                let idx = self.inst(Inst::new(Op::Eol, self multiline_flag(), 0, 0, 0));
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            b'(' as u16 => self.group_atom(),
            c if is_meta(c) => {
                if self.unicode {
                    return Err(self.err("invalid regular expression"));
                }
                self.eat();
                let idx = self.emit_char(c as u32);
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            _ => {
                let cp = self.read_cp();
                let idx = self.emit_char(cp);
                let pair = cp > 0xFFFF;
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                let _ = pair;
                Ok(())
            }
        }
    }

    fn multiline_flag(&self) -> u32 {
        if self.multiline {
            1
        } else {
            0
        }
    }

    fn emit_char(&mut self, cp: u32) -> u32 {
        if self.unicode || cp <= 0xFFFF {
            self.inst(Inst::new(Op::Char, cp, self.ignore_case_u32(), 0, 0))
        } else {
            // pairs compiled per-unit in non-unicode mode (unreachable here)
            self.inst(Inst::new(Op::Char, cp, self.ignore_case_u32(), 0, 0))
        }
    }

    fn ignore_case_u32(&self) -> u32 {
        if self.ignore_case {
            1
        } else {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn set_atom(
        &mut self,
        body: u32,
        body_end: u32,
        nullable: bool,
        reset_lo: u8,
        is_alt: bool,
        is_group: bool,
        has_capture: bool,
        n: u8,
        alt_capture_patch: u32,
    ) {
        self.atom = Some(AtomInfo {
            body,
            body_end,
            nullable,
            reset_lo,
            is_alt,
            is_group,
            has_capture,
            n,
            is_alt_atom: false,
            alt_capture_patch,
        });
    }

    // -- escapes ----------------------------------------------------------

    fn escape_atom(&mut self) -> Result<(), CompileError> {
        self.eat(); // '\'
        if self.at_end() {
            return Err(self.err("invalid escape"));
        }
        let c = self.eat();
        match c {
            b'n' => self.literal(0x0A),
            b'r' => self.literal(0x0D),
            b't' => self.literal(0x09),
            b'f' => self.literal(0x0C),
            b'v' => self.literal(0x0B),
            b'0' => {
                if !self.unicode && self.digit(0) {
                    let mut v = 0u32;
                    let mut cnt = 0;
                    while cnt < 3 && self.digit(0) {
                        v = v * 8 + (self.eat() - b'0' as u16) as u32;
                        cnt += 1;
                    }
                    self.literal(v)
                } else {
                    self.literal(0)
                }
            }
            b'x' => {
                if self.peek() == Some(b'{' as u16) {
                    self.eat();
                    let v = self.hex_braced()?;
                    self.literal(v)
                } else {
                    let mut v: u32 = 0;
                    let mut n = 0;
                    while n < 2 && self.hexpeek() {
                        v = v * 16 + self.hexp();
                        self.eat();
                        n += 1;
                    }
                    if n == 0 && !self.unicode {
                        return self.literal('x' as u32);
                    }
                    self.literal(v)
                }
            }
            b'u' => {
                if self.peek() == Some(b'{' as u16) {
                    self.eat();
                    let v = self.hex_braced()?;
                    if v > 0x10FFFF {
                        return Err(self.err("invalid Unicode code point"));
                    }
                    self.literal(v)
                } else {
                    let mut v: u32 = 0;
                    for _ in 0..4 {
                        if self.hexpeek() {
                            v = v * 16 + self.hexp();
                            self.eat();
                        } else {
                            break;
                        }
                    }
                    self.literal(v)
                }
            }
            b'c' => {
                let d = match self.peek() {
                    Some(d)
                        if (d >= b'A' as u16 && d <= b'Z' as u16)
                            || (d >= b'a' as u16 && d <= b'z' as u16) =>
                    {
                        self.eat();
                        d
                    }
                    _ => {
                        if self.unicode {
                            return Err(self.err("invalid escape"));
                        }
                        // annex B: literal c
                        return self.literal('c' as u32);
                    }
                };
                self.literal((d & 0x1F) as u32)
            }
            b'k' => {
                if self.peek() == Some(b'<' as u16) {
                    self.eat();
                    let mut name = String::new();
                    loop {
                        let cc = match self.peek() {
                            Some(cc) => cc,
                            None => return Err(self.err("expecting '>'")),
                        };
                        if cc == b'>' as u16 {
                            self.eat();
                            break;
                        }
                        if !(cc == b'_' as u16
                            || cc == b'$' as u16
                            || (cc >= b'a' as u16 && cc <= b'z' as u16)
                            || (cc >= b'A' as u16 && cc <= b'Z' as u16)
                            || (cc >= b'0' as u16 && cc <= b'9' as u16)
                            || cc >= 0x80)
                        {
                            return Err(self.err("invalid group name"));
                        }
                        name.push(cc as u8 as char);
                        self.eat();
                    }
                    let n = self
                        .names
                        .iter()
                        .find(|(nm, _)| nm == &name)
                        .map(|(_, i)| *i)
                        .ok_or_else(|| self.err("invalid group specifier"))?;
                    self.backref(n as u32)
                } else if self.digit(0) {
                    let mut ds = Vec::new();
                    while self.digit(0) {
                        ds.push(self.eat() as u8);
                    }
                    self.backref(cnt(&ds))
                } else if self.unicode {
                    Err(self.err("invalid escape"))
                } else {
                    self.literal('k' as u32)
                }
            }
            b'd' => self.shorthand_class(Shorthand::Digit, false),
            b'D' => self.shorthand_class(Shorthand::Digit, true),
            b's' => self.shorthand_class(Shorthand::Space, false),
            b'S' => self.shorthand_class(Shorthand::Space, true),
            b'w' => self.shorthand_class(Shorthand::Word, false),
            b'W' => self.shorthand_class(Shorthand::Word, true),
            b'B' => {
                let idx = self.inst(Inst::new(Op::WordB, 1, 0, 0, 0));
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            b'b' => {
                let idx = self.inst(Inst::new(Op::WordB, 0, 0, 0, 0));
                self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                Ok(())
            }
            b'A' | b'z' => Err(self.err("invalid character class")),
            b'p' | b'P' => {
                if !self.unicode {
                    return Err(self.err("unknown unicode property name"));
                }
                if self.peek() != Some(b'{' as u16) {
                    return Err(self.err("expecting '{'"));
                }
                self.eat();
                let mut name = String::new();
                loop {
                    let cc = match self.peek() {
                        Some(cc) => cc,
                        None => return Err(self.err("expecting '}'")),
                    };
                    if cc == b'}' as u16 {
                        self.eat();
                        break;
                    }
                    name.push(cc as u8 as char);
                    self.eat();
                }
                let r = unicode_property(&name)
                    .ok_or_else(|| self.err(&format!("invalid unicode property name: {}", name)))?;
                let mut ranges: Vec<(u32, u32)> = r.to_vec();
                if c == b'P' as u16 {
                    let mut comp = complement(&ranges);
                    std::mem::swap(&mut ranges, &mut comp);
                }
                self.class_ranges(ranges, false)
            }
            b'-' | b'/' => self.literal(c as u32),
            c if is_meta(c) => self.literal(c as u32),
            c => {
                if self.unicode {
                    Err(self.err("invalid escape"))
                } else {
                    self.literal(c as u32)
                }
            }
        }
    }

    fn hex_braced(&mut self) -> Result<u32, CompileError> {
        let mut v: u32 = 0;
        let mut n = 0;
        while self.hexpeek() {
            v = v * 16 + self.hexp();
            self.eat();
            n += 1;
            if n > 8 {
                return Err(self.err("invalid hexadecimal character escape sequence"));
            }
        }
        if self.peek() != Some(b'}' as u16) {
            return Err(self.err("invalid hexadecimal character escape sequence"));
        }
        self.eat();
        if v > 0x10FFFF {
            return Err(self.err("invalid Unicode code point"));
        }
        Ok(v)
    }

    fn hexpeek(&self) -> bool {
        hexd(self.peek()).is_some()
    }
    fn hexp(&self) -> u32 {
        hexd(self.peek()).unwrap()
    }

    fn literal(&mut self, cp: u32) -> Result<(), CompileError> {
        let ci = self.ignore_case_u32();
        let idx = if self.unicode || cp <= 0xFFFF {
            self.inst(Inst::new(Op::Char, cp, ci, 0, 0))
        } else {
            // pairs per unit in non-unicode mode
            let hi = (0xD800 + ((cp - 0x10000) >> 10)) as u32;
            let lo = (0xDC00 + ((cp - 0x10000) & 0x3FF)) as u32;
            let a = self.inst(Inst::new(Op::Unit, hi, ci, 0, 0));
            self.inst(Inst::new(Op::Unit, lo, ci, 0, 0))
        };
        let end = self.code.len() as u32;
        self.set_atom(idx, end, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
        Ok(())
    }

    fn backref(&mut self, n: u32) -> Result<(), CompileError> {
        if n as usize >= self.capture_count {
            return Err(self.err("invalid group specifier"));
        }
        let ci = self.ignore_case_u32();
        let idx = self.inst(Inst::new(Op::Backref, n, ci, 0, 0));
        self.set_atom(idx, idx + 1, true, ANY_GROUP, false, false, false, ANY_GROUP, 0);
        Ok(())
    }

    enum Shorthand {
        Digit,
        Space,
        Word,
    }

    fn shorthand_class(&mut self, sh: Shorthand, neg: bool) -> Result<(), CompileError> {
        let (ranges, word): (Vec<(u32, u32)>, bool) = match sh {
            Shorthand::Digit => if self.unicode {
                (PROP_ND_RANGES.to_vec(), false)
            } else {
                (vec![(0x30, 0x39)], false)
            },
            Shorthand::Space => (
                if self.unicode {
                    white_ranges()
                } else {
                    ascii_space()
                },
                false,
            ),
            Shorthand::Word => {
                if self.unicode {
                    (PROP_WORD_RANGES.to_vec(), true)
                } else {
                    (vec![(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)], true)
                }
            }
        };
        let _ = word;
        self.class_ranges(ranges, neg)
    }

    // -- groups -----------------------------------------------------------

    fn group_atom(&mut self) -> Result<(), CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested groups"));
        }
        self.eat(); // (
        let r = self.group_tail();
        self.depth -= 1;
        r
    }

    fn group_tail(&mut self) -> Result<(), CompileError> {
        if self.peek() != Some(b'?' as u16) {
            // capture
            let n = self.new_capture()?;
            let save = self.inst(Inst::new(Op::Save, n as u32, 0, 0, 0));
            let body = self.disjunction()?;
            if self.peek() != Some(b')' as u16) {
                return Err(self.err("expecting ')'"));
            }
            self.eat();
            let end = self.code.len() as u32;
            let _ = body;
            self.set_atom(save, end, false, n as u8, false, true, true, n as u8, 0);
            Ok(())
        } else {
            match self.at(1) {
                Some(c) if c == b':' as u16 => {
                    self.pos += 2;
                    let body = self.disjunction()?;
                    if self.peek() != Some(b')' as u16) {
                        return Err(self.err("expecting ')'"));
                    }
                    self.eat();
                    let _ = body;
                    self.atom = None;
                    Ok(())
                }
                Some(c) if c == b'=' as u16 || c == b'!' as u16 => {
                    let neg = c == b'!' as u16;
                    self.pos += 2;
                    let body = self.disjunction()?;
                    if self.peek() != Some(b')' as u16) {
                        return Err(self.err("expecting ')'"));
                    }
                    self.eat();
                    let idx = self.inst(Inst::new(Op::Look, neg_u(neg), 0, body, 0));
                    self.set_atom(idx, idx + 1, true, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                    Ok(())
                }
                Some(c) if c == b'<' as u16 && matches!(self.at(2), Some(x) if x == b'=' || x == b'!') => {
                    let neg = self.at(2) == Some(b'!');
                    self.pos += 3;
                    self.has_lookbehind = true;
                    let body = self.disjunction()?;
                    if self.peek() != Some(b')' as u16) {
                        return Err(self.err("expecting ')'"));
                    }
                    self.eat();
                    let idx = self.inst(Inst::new(Op::LookBack, neg_u(neg), 0, body, 0));
                    self.set_atom(idx, idx + 1, true, ANY_GROUP, false, false, false, ANY_GROUP, 0);
                    Ok(())
                }
                Some(b'<' as u16) => {
                    // named group
                    self.pos += 3;
                    let mut name = String::new();
                    loop {
                        let cc = match self.peek() {
                            Some(cc) => cc,
                            None => return Err(self.err("expecting '>'")),
                        };
                        if cc == b'>' as u16 {
                            self.eat();
                            break;
                        }
                        if !(cc == b'_' as u16
                            || cc == b'$' as u16
                            || (cc >= b'a' as u16 && cc <= b'z' as u16)
                            || (cc >= b'A' as u16 && cc <= b'Z' as u16)
                            || (cc >= b'0' as u16 && cc <= b'9' as u16)
                            || cc >= 0x80)
                        {
                            return Err(self.err("invalid group name"));
                        }
                        name.push(cc as u8 as char);
                        self.eat();
                    }
                    if name.is_empty() {
                        return Err(self.err("invalid group name"));
                    }
                    if self.names.iter().any(|(n, _)| n == &name) {
                        return Err(self.err("duplicate capture group name"));
                    }
                    let n = self.new_capture()?;
                    self.names.push((name, n));
                    let save = self.inst(Inst::new(Op::Save, n as u32, 0, 0, 0));
                    let body = self.disjunction()?;
                    if self.peek() != Some(b')' as u16) {
                        return Err(self.err("expecting ')'"));
                    }
                    self.eat();
                    let end = self.code.len() as u32;
                    let _ = body;
                    self.set_atom(save, end, false, n as u8, false, true, true, n as u8, 0);
                    Ok(())
                }
                _ => Err(self.err("invalid group")),
            }
        }
    }

    fn new_capture(&mut self) -> Result<usize, CompileError> {
        if self.capture_count >= MAX_CAPTURES {
            return Err(self.err("too many capture groups"));
        }
        self.capture_count += 1;
        Ok(self.capture_count)
    }

    // -- character class ---------------------------------------------------

    fn class_atom(&mut self) -> Result<(), CompileError> {
        self.eat(); // [
        let neg = self.peek() == Some(b'^' as u16);
        if neg {
            self.eat();
        }
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let mut any = false;
        loop {
            if self.at_end() {
                return Err(self.err("unterminated character class"));
            }
            let c = self.eat();
            if c == b']' as u16 && !ranges.is_empty() && any {
                break;
            }
            any = true;
            if c == b']' as u16 && ranges.is_empty() {
                ranges.push((c as u32, c as u32));
                continue;
            }
            if c == b'[' as u16 {
                return Err(self.err("unterminated character class"));
            }
            let lo = if c == b'\\' as u16 {
                self.class_escape()?
            } else if self.unicode && (0xD800..0xDC00).contains(&c) && matches!(self.peek(), Some(l) if (0xDC00..0xE000).contains(&l)) {
                let l = self.eat();
                0x10000 + (((c - 0xD800) as u32) << 10) + (l - 0xDC00) as u32
            } else {
                c as u32
            };
            if lo > 0xFFFF && !self.unicode {
                // astral escape inside non-unicode class: lre canonicalizes
                // pairs away: the surrogate units simply cannot match as a
                // range; push each unit separately (both halves) like lre.
                let hi = (0xD800 + ((lo - 0x10000) >> 10)) as u32;
                let low = (0xDC00 + ((lo - 0x10000) & 0x3FF)) as u32;
                ranges.push((hi, hi));
                ranges.push((low, low));
                if self.peek() == Some(b'-' as u16) && self.at(1) != Some(b']' as u16) {
                    self.eat();
                    let d = self.eat();
                    let hi2 = if d == b'\\' as u16 { self.class_escape()? } else { d as u32 };
                    if hi2 < lo {
                        return Err(self.err("invalid character class range"));
                    }
                    ranges.push((0xD800, hi2.min(0xFFFF)));
                    ranges.push((0xDC00, 0xDFFF));
                }
                continue;
            }
            if self.peek() == Some(b'-' as u16) && self.at(1) != Some(b']' as u16) && self.at(1).is_some() {
                // range; but '-' at end stays literal
                self.eat();
                if self.peek() == Some(b']' as u16) {
                    ranges.push((lo, lo));
                    ranges.push((b'-' as u32, b'-' as u32));
                    continue;
                }
                let d = self.eat();
                let mut hi = if d == b'\\' as u16 {
                    self.class_escape()?
                } else if self.unicode && (0xD800..0xDC00).contains(&d) && matches!(self.peek(), Some(l) if (0xDC00..0xE000).contains(&l)) {
                    let l = self.eat();
                    0x10000 + (((d - 0xD800) as u32) << 10) + (l - 0xDC00) as u32
                } else {
                    d as u32
                };
                if !self.unicode && hi > 0xFFFF {
                    let hihi = (0xD800 + ((hi - 0x10000) >> 10)) as u32;
                    let hilo = (0xDC00 + ((hi - 0x10000) & 0x3FF)) as u32;
                    ranges.push((hihi, hihi));
                    ranges.push((hilo, hilo));
                    continue;
                }
                if !self.unicode && lo > 0xFFFF {
                    let lohi = (0xD800 + ((lo - 0x10000) >> 10)) as u32;
                    let lolo = (0xDC00 + ((lo - 0x10000) & 0x3FF)) as u32;
                    ranges.push((lohi, hi.min(0xD800 + ((hi.saturating_sub(0x10000)) >> 10))));
                    ranges.push((lolo.min(0xDC00), 0xDFFF));
                    continue;
                }
                if hi < lo {
                    return Err(self.err("invalid character class range"));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
            // v-flag set ops
            if self.unicode_sets {
                if matches!(self.peek(), Some(c) if c == b'&' || c == b'~') {
                    return Err(self.err("invalid character class set operation"));
                }
            }
        }
        self.class_ranges(ranges, neg)
    }

    fn class_ranges(&mut self, mut ranges: Vec<(u32, u32)>, neg: bool) -> Result<(), CompileError> {
        if self.ignore_case {
            canon_fold_ranges(&mut ranges, self.unicode);
        }
        merge_ranges(&mut ranges);
        if neg {
            ranges = complement(&ranges);
        }
        if ranges.is_empty() {
            // class matching nothing: never-match marker
            let idx = self.inst(Inst::new(Op::ClassNever, 0, 0, 0, 0));
            self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
            return Ok(());
        }
        let start = self.chars.len() as u32;
        self.chars.extend_from_slice(&ranges);
        let ci = self.ignore_case_u32();
        let idx = self.inst(Inst::new(Op::Range, start, self.chars.len() as u32 - start, ci, 0));
        self.set_atom(idx, idx + 1, false, ANY_GROUP, false, false, false, ANY_GROUP, 0);
        Ok(())
    }

    fn class_escape(&mut self) -> Result<u32, CompileError> {
        let c = match self.peek() {
            Some(c) => c,
            None => return Err(self.err("invalid escape")),
        };
        match c {
            b'n' => {
                self.eat();
                Ok(0x0A)
            }
            b'r' => {
                self.eat();
                Ok(0x0D)
            }
            b't' => {
                self.eat();
                Ok(0x09)
            }
            b'f' => {
                self.eat();
                Ok(0x0C)
            }
            b'v' => {
                self.eat();
                Ok(0x0B)
            }
            b'0' => {
                self.eat();
                if !self.unicode && self.digit(0) {
                    let mut v = 0u32;
                    let mut n = 0;
                    while n < 3 && self.digit(0) {
                        v = v * 8 + (self.eat() - b'0' as u16) as u32;
                        n += 1;
                    }
                    Ok(v)
                } else {
                    Ok(0)
                }
            }
            b'x' => {
                self.eat();
                if self.peek() == Some(b'{' as u16) {
                    self.eat();
                    self.hex_braced()
                } else {
                    let mut v: u32 = 0;
                    let mut n = 0;
                    while n < 2 && self.hexpeek() {
                        v = v * 16 + self.hexp();
                        self.eat();
                        n += 1;
                    }
                    Ok(v)
                }
            }
            b'u' => {
                self.eat();
                if self.peek() == Some(b'{' as u16) {
                    self.eat();
                    let v = self.hex_braced()?;
                    if v > 0x10FFFF {
                        return Err(self.err("invalid Unicode code point"));
                    }
                    Ok(v)
                } else {
                    let mut v: u32 = 0;
                    for _ in 0..4 {
                        if self.hexpeek() {
                            v = v * 16 + self.hexp();
                            self.eat();
                        } else {
                            break;
                        }
                    }
                    Ok(v)
                }
            }
            b'c' => {
                self.eat();
                let d = match self.peek() {
                    Some(d) if (d >= b'A' as u16 && d <= b'Z' as u16) || (d >= b'a' as u16 && d <= b'z' as u16) => {
                        self.eat();
                        d
                    }
                    _ => {
                        if self.unicode {
                            return Err(self.err("invalid escape"));
                        }
                        return Ok('c' as u32);
                    }
                };
                Ok((d & 0x1F) as u32)
            }
            b'p' | b'P' => {
                if !self.unicode {
                    return Err(self.err("invalid unicode property escape"));
                }
                // inline property inside a class: merge ranges. Handled by
                // returning the ranges via a special sentinel: instead we
                // splice inline here is impossible; callers merge.
                Err(self.err("unicode property escapes are not supported inside character classes"))
            }
            b'b' => {
                self.eat();
                Ok(0x08)
            }
            b'-'] | [b'/'] => {
                self.eat();
                Ok(c as u32)
            }
            c if is_meta(c) => {
                self.eat();
                Ok(c as u32)
            }
            c => {
                if self.unicode {
                    Err(self.err("invalid escape"))
                } else {
                    self.eat();
                    Ok(c as u32)
                }
            }
        }
    }
}

fn neg_u(b: bool) -> u32 {
    if b {
        1
    } else {
        0
    }
}

fn complement(r: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut next = 0u32;
    for &(lo, hi) in r.iter() {
        if lo > next {
            out.push((next, lo - 1));
        }
        next = hi.saturating_add(1);
    }
    if next <= 0x10FFFF {
        out.push((next, 0x10FFFF));
    }
    out
}

fn hexd(c: Option<u16>) -> Option<u32> {
    match c? {
        d if d >= b'0' as u16 && d <= b'9' as u16 => Some((d - b'0' as u16) as u32),
        d if d >= b'a' as u16 && d <= b'f' as u16 => Some((d - b'a' as u16) as u32 + 10),
        d if d >= b'A' as u16 && d <= b'F' as u16 => Some((d - b'A' as u16) as u32 + 10),
        _ => None,
    }
}

fn cnt(d: &[u8]) -> u32 {
    let mut v: u64 = 0;
    for &b in d {
        v = v * 10 + (b - b'0') as u64;
        if v > INF as u64 {
            return INF;
        }
    }
    v as u32
}

fn white_ranges() -> Vec<(u32, u32)> {
    vec![
        (0x09, 0x0D),
        (0x20, 0x20),
        (0xA0, 0xA0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
    ]
}

fn ascii_space() -> Vec<(u32, u32)> {
    vec![(0x09, 0x0D), (0x20, 0x20), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)]
}

fn is_quant_start(src: &[u16], pos: usize) -> bool {
    match src[pos] {
        c if c == b'*' as u16 || c == b'+' as u16 || c == b'?' as u16 => true,
        c if c == b'{' as u16 => {
            let mut p = pos + 1;
            while p < src.len() && src[p] >= b'0' as u16 && src[p] <= b'9' as u16 {
                p += 1;
            }
            p < src.len() && src[p] == b'}' as u16 && p > pos + 1
                || if p < src.len() && src[p] == b',' as u16 {
                    p += 1;
                    let q = p;
                    while p < src.len() && src[p] >= b'0' as u16 && src[p] <= b'9' as u16 {
                        p += 1;
                    }
                    p < src.len() && src[p] == b'}' as u16 && p > q
                } else {
                    false
                }
        }
        _ => false,
    }
}

/// Patch the 0-terminated continuation chain of the region starting at
/// `start` so that it ends at `to`.
fn patch_to_match(code: &mut Vec<Inst>, start: u32, to: u32) {
    patch_next(code, start, to);
}

fn patch_next(code: &mut Vec<Inst>, start: u32, to: u32) {
    let mut i = start as usize;
    while i < code.len() {
        if code[i].next == 0 && i as u32 != to {
            // this is the tail: patch it
            code[i].next = to;
        }
        i += 1;
        // only walk one linear chain; nested structures carry their own
        // links and do not need this global pass.
        break;
    }
}
