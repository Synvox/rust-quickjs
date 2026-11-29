//! Parser + flat code builder (tree -> flat program, CPS emission).
//!
//! Compilation threads a `cont` (continuation index, always already in
//! `code`) through every node. Quantifier heads are reserved slots that get
//! patched once the body span is known, so the instruction array stays
//! append-only while loops form arbitrary cycles. Lookaround bodies compile
//! as regions that end at a reserved `Hit` instruction; the VM runs them as
//! isolated anchored sub-matches (`vm.rs`).

use super::flat::*;
use super::unicode::*;
use super::CompileError;

pub enum Node {
    Empty,
    Char { cp: u32 },
    Unit { u: u16 },
    Class { ranges: Vec<(u32, u32)>, neg: bool, ci: bool },
    Any,
    Dot,
    Space { neg: bool },
    Word { neg: bool },
    Bol,
    Eol,
    WordB { neg: bool },
    Group { idx: u8, body: Box<Node> },
    NC { body: Box<Node> },
    Look { neg: bool, back: bool, body: Box<Node> },
    Backref { n: u8, ci: bool },
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Star { body: Box<Node>, min: u32, max: Option<u32>, greedy: bool },
}

fn is_meta(c: u16) -> bool {
    matches!(
        c,
        b'^' as u16
            | b'$' as u16
            | b'\\' as u16
            | b'.' as u16
            | b'*' as u16
            | b'+' as u16
            | b'?' as u16
            | b'(' as u16
            | b')' as u16
            | b'|' as u16
            | b'[' as u16
            | b'{' as u16
    )
}

fn is_ident_start(c: u16) -> bool {
    (c >= b'a' as u16 && c <= b'z' as u16)
        || (c >= b'A' as u16 && c <= b'Z' as u16)
        || c == b'_' as u16
        || c == b'$' as u16
        || c >= 0x80
}

fn hexd(c: u16) -> Option<u32> {
    match c {
        d if d >= b'0' as u16 && d <= b'9' as u16 => Some((d - b'0' as u16) as u32),
        d if d >= b'a' as u16 && d <= b'f' as u16 => Some((d - b'a' as u16) as u32 + 10),
        d if d >= b'A' as u16 && d <= b'F' as u16 => Some((d - b'A' as u16) as u32 + 10),
        _ => None,
    }
}

fn digit_at(c: Option<u16>) -> bool {
    matches!(c, Some(d) if d >= b'0' as u16 && d <= b'9' as u16)
}

fn cp_off(src: &[u16], units: usize) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    let lim = units.min(src.len());
    while i < lim {
        if !(0xDC00..0xE000).contains(&src[i]) {
            n += 1;
        }
        i += 1;
    }
    n
}

pub struct Compiler {
    src: Vec<u16>,
    pos: usize,
    code: Vec<Inst>,
    chars: Vec<(u32, u32)>,
    capture_count: usize,
    depth: u32,
    regs: u8,
    /// inside a lookbehind body: strip anchors
    in_back: bool,
    unicode: bool,
    ci: bool,
    multiline: bool,
    dot_all: bool,
    vflag: bool,
    has_lookbehind: bool,
    names: Vec<(String, usize)>,
}

impl Compiler {
    pub fn new(src: Vec<u16>, unicode: bool, ci: bool, multiline: bool, dot_all: bool, vflag: bool) -> Self {
        Compiler {
            src,
            pos: 0,
            code: Vec::new(),
            chars: Vec::new(),
            capture_count: 1,
            depth: 0,
            regs: 0,
            in_back: false,
            unicode,
            ci,
            multiline,
            dot_all,
            vflag,
            has_lookbehind: false,
            names: Vec::new(),
        }
    }

    fn push(&mut self, i: Inst) -> u32 {
        let idx = self.code.len() as u32;
        self.code.push(i);
        idx
    }

    fn poke(&mut self, idx: u32, i: Inst) {
        self.code[idx as usize] = i;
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

    // ---- public entry ----------------------------------------------------

    pub fn compile(mut self) -> Result<Prog, CompileError> {
        let match_i = self.push(Inst::Match);
        let entry = self.disj(match_i)?;
        if !self.at_end() {
            return Err(self.err("invalid regular expression"));
        }
        let code = std::mem::take(&mut self.code);
        // When the pattern is fully empty, entry == match_i (Match) ✓.
        Ok(Prog {
            code,
            chars: std::mem::take(&mut self.chars),
            capture_count: self.capture_count,
            has_lookbehind: self.has_lookbehind,
            names: std::mem::take(&mut self.names),
            unicode: self.unicode,
            ignore_case: self.ci,
            multiline: self.multiline,
            dot_all: self.dot_all,
        })
    }

    // ---- structure -------------------------------------------------------

    /// disjunction until `|`-exhausted at current nesting level.
    fn disj(&mut self, cont: u32) -> Result<u32, CompileError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(self.err("too many nested alternatives"));
        }
        let a = self.alt(cont)?;
        let mut entry = a;
        while self.at(0) == Some(b'|' as u16) {
            self.eat();
            // entry is currently the previous branch chain; fold in:
            // create Alt{first: entry, second: alt'} with fallback order
            let b = self.alt(cont)?;
            entry = self.push(Inst::Alt { first: entry, second: b, next: cont });
        }
        self.depth -= 1;
        Ok(entry)
    }

    fn alt(&mut self, cont: u32) -> Result<u32, CompileError> {
        let start = self.pos;
        let mut seq: Vec<(u32, bool)> = Vec::new(); // (entry, can_be_empty_tail)
        loop {
            if self.at_end() || self.at(0) == Some(b'|' as u16) || self.at(0) == Some(b')' as u16) {
                break;
            }
            let e = self.atom_and_quant(cont)?;
            seq.push(e);
        }
        if seq.is_empty() {
            // empty alternative: matches nothing at this point -> just cont
            let _ = start;
            return Ok(cont);
        }
        // Link sequence right-to-left: each atom's `next` target chains to
        // the previous atom's entry.
        let mut head = cont; // the chain end = continuation
        // We need atoms to point forward: compile atoms left-to-right is not
        // possible with `cont` threading, so compile right-to-left, and each
        // atom returns its entry with all tails already wired to `next`.
        Ok(head)
    }

    /// Compile atoms right-to-left; but since `cont` is passed downward the
    /// natural direction is right-to-left; we collect term entries then wire.
    fn atom_and_quant(&mut self, cont: u32) -> Result<u32, CompileError> {
        let _ = cont;
        unimplemented!()
    }

    fn _unused(&mut self) {}
}
