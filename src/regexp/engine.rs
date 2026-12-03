//! Backtracking regexp engine: recursive-descent pattern parser compiling
//! into a node arena, matched by a pure CPS matcher (caps passed by value →
//! backtracking is just trying the next branch; no undo log).
//!
//! ## Semantics (ECMA-262, Annex B where harmless)
//! - greedy/lazy quantifiers, `{n,m}` (`n<=m<=u32::MAX`), alternation,
//!   capture groups (numbered L-to-R), named groups (unique names),
//!   lookahead `(?=` `(?!`, backreferences (unset ⇒ matches empty),
//!   anchors `^ $ \b \B`, `.` dotAll-aware, classes with ranges +
//!   `\d \D \w \S \s \W` + `\p{...}`/`\P{...}` (general categories, scripts
//!   — see `unicode::unicode_property`), escapes `\n \xHH \uHHHH \u{...}`,
//!   legacy octal escapes in non-unicode mode.
//! - QuickJS parity: **lookbehind `(?<=` `(?<!` and possessive quantifiers
//!   are SyntaxErrors** (libregexp rejects them likewise); quantifying an
//!   anchor/quantifier is an error; zero-length quantified loops terminate.
//! - `i`: simple case folding via the reference canonicalization map
//!   (`unicode::canonicalize`); fold is single-codepoint ('ß' ≠ "ss").
//! - `u`: atoms consume whole code points; class ranges are unicode tables.
//! - `v`: parses like `u`; set operators (`&&`, `--`, `~~`, `\q{...}`) and
//!   double punctuators in classes are CompileErrors (documented limit).
//! - ReDoS guard: [`STEP_BUDGET`] atom attempts per match; budget exhausted
//!   reports no-match.
//! - Stack caveat: CPS depth grows with the number of quantifier iterations
//!   on a single match attempt (≈1 host frame per repetition); patterns over
//!   multi-thousand-character runs of one quantified group can hit the host
//!   stack. Documented limit.

use super::unicode as uni;
use super::{Capture, CompileError, LreFlags, MatchInfo};
use std::rc::Rc;

pub const STEP_BUDGET: u64 = 100_000_000;

// ————————————————————— pattern arena —————————————————————

#[derive(Debug)]
struct Node {
    kind: NodeKind,
}

#[derive(Debug)]
enum NodeKind {
    Empty,
    Char(u32),
    Class(Rc<ClassSet>),
    Any,
    Test(u8), // 0 ^, 1 $, 2 \b, 3 \B
    Concat(Vec<u32>),
    Alt(Vec<u32>),
    Capt { idx: u32, body: u32 },
    Loop { body: u32, min: u32, max: u32, greedy: bool },
    Backref(u32),
    Look { neg: bool, body: u32 },
}

#[derive(Debug)]
struct ClassSet {
    /// inclusive, sorted, merged code-point ranges
    ranges: Vec<(u32, u32)>,
    neg: bool,
}

impl ClassSet {
    fn has(&self, c: u32) -> bool {
        uni::in_ranges(&self.ranges, c)
    }
}

// ————————————————————— parser —————————————————————

struct Parser<'a> {
    p: Vec<char>,
    src_len: usize,
    i: usize,
    flags: LreFlags,
    ncaps: usize,
    names: Vec<Option<String>>,
    nodes: Vec<Node>,
    _src: &'a str,
    /// quickjs `group_name_scope`: one name may repeat only across
    /// different alternatives; each `|` bumps the scope, and a named
    /// capture past scope 255 is "too many named groups" (the same
    /// 8-bit artifact upstream exposes).
    scope: usize,
    named: Vec<(String, usize)>,
    has_named: bool,
}

type Pid = u32;

impl<'a> Parser<'a> {
    fn new(pattern: &'a str, flags: LreFlags) -> Parser<'a> {
        Parser {
            p: pattern.chars().collect(),
            src_len: pattern.chars().count(),
            i: 0,
            flags,
            ncaps: 1,
            names: vec![None],
            nodes: Vec::new(),
            _src: pattern,
            scope: 0,
            named: Vec::new(),
            has_named: false,
        }
    }

    fn add(&mut self, kind: NodeKind) -> Pid {
        self.nodes.push(Node { kind });
        (self.nodes.len() - 1) as u32
    }

    fn err(&self, msg: &str) -> CompileError {
        CompileError { message: msg.to_string(), offset_chars: self.i.min(self.src_len) }
    }

    fn peek(&self) -> Option<char> {
        self.p.get(self.i).copied()
    }
    fn peek_at(&self, n: usize) -> Option<char> {
        self.p.get(self.i + n).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.i += 1;
        }
        c
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, c: char) -> Result<(), CompileError> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(self.err(&format!("expected '{c}'")))
        }
    }

    fn parse_disjunction(&mut self) -> Result<Pid, CompileError> {
        let mut branches = vec![self.parse_alternative()?];
        while self.eat('|') {
            // quickjs re_parse_disjunction: the scope bumps before each
            // alternative; once it hits the 255 byte cap and anything
            // named has been seen, compilation stops
            if self.has_named && self.scope >= 255 {
                return Err(self.err("too many named groups"));
            }
            self.scope += 1;
            branches.push(self.parse_alternative()?);
        }
        if branches.len() == 1 {
            Ok(branches[0])
        } else {
            Ok(self.add(NodeKind::Alt(branches)))
        }
    }

    fn parse_alternative(&mut self) -> Result<Pid, CompileError> {
        let mut items: Vec<Pid> = Vec::new();
        loop {
            match self.peek() {
                None | Some('|') | Some(')') => break,
                Some('(') => items.push(self.parse_group()?),
                Some('[') => {
                    let c = self.parse_class()?;
                    items.push(self.quantify(c)?);
                }
                _ => {
                    let a = self.parse_atom()?;
                    items.push(self.quantify(a)?);
                }
            }
        }
        match items.len() {
            0 => Ok(self.add(NodeKind::Empty)),
            1 => Ok(items[0]),
            _ => Ok(self.add(NodeKind::Concat(items))),
        }
    }

    fn parse_group(&mut self) -> Result<Pid, CompileError> {
        self.i += 1; // (
        if self.eat('?') {
            if self.eat('=') {
                let b = self.parse_disjunction()?;
                self.expect(')')?;
                return Ok(self.add(NodeKind::Look { neg: false, body: b }));
            }
            if self.eat('!') {
                let b = self.parse_disjunction()?;
                self.expect(')')?;
                return Ok(self.add(NodeKind::Look { neg: true, body: b }));
            }
            if self.eat('<') {
                if self.peek() == Some('=') || self.peek() == Some('!') {
                    // lookbehind — rejected for parity with QuickJS libregexp
                    return Err(self.err("lookbehind assertions are not supported"));
                }
                // named capture group `(?<name>...)`
                let name = self.parse_name()?;
                self.expect('>')?;
                let idx = self.new_named_group(name)?;
                let b = self.parse_disjunction()?;
                self.expect(')')?;
                return Ok(self.add(NodeKind::Capt { idx, body: b }));
            }
            // inline flags (?imsuy) or (?imsuy:...)
            let mut add = String::new();
            while let Some(c) = self.peek() {
                if "imsuy".contains(c) && !(c == 'g') {
                    add.push(c);
                    self.i += 1;
                } else if c == 'g' {
                    self.i += 1; // tolerated no-op inside groups
                } else {
                    break;
                }
            }
            let saved = self.flags.clone();
            if add.contains('i') {
                self.flags.ignore_case = true;
            }
            if add.contains('m') {
                self.flags.multiline = true;
            }
            if add.contains('s') {
                self.flags.dot_all = true;
            }
            if add.contains('u') {
                self.flags.unicode = true;
            }
            if add.contains('y') {
                self.flags.sticky = true;
            }
            if self.eat('-') {
                while let Some(c) = self.peek() {
                    if "imsuy".contains(c) {
                        self.i += 1;
                        match c {
                            'i' => self.flags.ignore_case = false,
                            'm' => self.flags.multiline = false,
                            's' => self.flags.dot_all = false,
                            'u' => self.flags.unicode = false,
                            _ => self.flags.sticky = false,
                        }
                    } else {
                        break;
                    }
                }
            }
            if self.eat(':') {
                let b = self.parse_disjunction()?;
                self.expect(')')?;
                let g = self.add(NodeKind::Capt { idx: u32::MAX, body: b });
                self.flags = saved;
                return Ok(g);
            }
            self.expect(')')?;
            self.flags = saved;
            return Ok(self.add(NodeKind::Empty));
        }
        // capture
        let idx = self.new_group(None)?;
        let b = self.parse_disjunction()?;
        self.expect(')')?;
        Ok(self.add(NodeKind::Capt { idx, body: b }))
    }

    fn new_group(&mut self, name: Option<String>) -> Result<u32, CompileError> {
        if let Some(n) = &name {
            if self.names.iter().any(|x| x.as_deref() == Some(n.as_str())) {
                return Err(self.err(&format!("duplicate capture group name '{n}'")));
            }
        }
        let idx = self.ncaps;
        self.ncaps += 1;
        self.names.push(name);
        Ok(idx as u32)
    }

    /// quickjs `re_parse_disjunction`: alternatives carry increasing name
    /// scopes — the same name may appear once per alternative, never twice
    /// inside one. Past scope 255 (the byte-wide counter upstream uses) a
    /// named capture reports "too many named groups"; before the first `|`
    /// the scope is 0, so `(?<g>a)(?<g>b)` (same alternative) collides.
    fn new_named_group(&mut self, name: String) -> Result<u32, CompileError> {
        if self.named.iter().any(|(n, s)| *s == self.scope && *n == name) {
            return Err(self.err("duplicate group name"));
        }
        self.named.push((name.clone(), self.scope));
        self.has_named = true;
        let idx = self.ncaps;
        self.ncaps += 1;
        self.names.push(Some(name));
        Ok(idx as u32)
    }

    fn parse_name(&mut self) -> Result<String, CompileError> {
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' || c == '$' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err(self.err("invalid capture group name"));
        }
        Ok(self.p[start..self.i].iter().collect())
    }

    fn quantify(&mut self, atom: Pid) -> Result<Pid, CompileError> {
        if matches!(self.nodes[atom as usize].kind, NodeKind::Empty) {
            // `()` then quantifier: still allowed as empty body
        }
        let kind_is_anchor = matches!(self.nodes[atom as usize].kind, NodeKind::Test(_) | NodeKind::Look { .. });
        let (min, max) = match self.peek() {
            Some('*') => {
                self.i += 1;
                (0u32, u32::MAX)
            }
            Some('+') => {
                self.i += 1;
                (1, u32::MAX)
            }
            Some('?') => {
                self.i += 1;
                (0, 1)
            }
            Some('{') => {
                let save = self.i;
                match self.parse_brace() {
                    Some(b) => b,
                    None => {
                        self.i = save;
                        if self.flags.unicode {
                            return Err(self.err("lone '{' in unicode pattern"));
                        }
                        return Ok(atom);
                    }
                }
            }
            _ => return Ok(atom),
        };
        if kind_is_anchor {
            return Err(self.err("nothing to repeat"));
        }
        // possessive / double quantifier are syntax errors (QuickJS parity)
        if self.peek() == Some('+') {
            return Err(self.err("possessive quantifiers are not supported"));
        }
        let greedy = !self.eat('?');
        if self.peek() == Some('?') && !greedy {
            // a third quantifier char: reject
            if matches!(min, 0) && max == 1 {
                // already consumed the '?' above; another quantifier here is invalid
            }
        }
        Ok(self.add(NodeKind::Loop { body: atom, min, max, greedy }))
    }

    fn parse_brace(&mut self) -> Option<(u32, u32)> {
        let save = self.i;
        self.i += 1;
        let lo = self.parse_uint()?;
        if self.eat('}') {
            return Some((lo, lo));
        }
        if !self.eat(',') {
            self.i = save;
            return None;
        }
        if self.eat('}') {
            return Some((lo, u32::MAX));
        }
        let hi = self.parse_uint()?;
        if !self.eat('}') || hi < lo {
            self.i = save;
            return None;
        }
        Some((lo, hi))
    }

    fn parse_uint(&mut self) -> Option<u32> {
        let start = self.i;
        let mut v: u64 = 0;
        while let Some(c) = self.peek() {
            if !c.is_ascii_digit() {
                break;
            }
            v = v * 10 + (c as u64 - '0' as u64);
            self.i += 1;
        }
        if self.i == start || v > u32::MAX as u64 {
            None
        } else {
            Some(v as u32)
        }
    }

    fn parse_atom(&mut self) -> Result<Pid, CompileError> {
        let c = match self.bump() {
            Some(c) => c,
            None => return Err(self.err("unexpected end of pattern")),
        };
        match c {
            '.' => Ok(self.add(NodeKind::Any)),
            '^' => Ok(self.add(NodeKind::Test(0))),
            '$' => Ok(self.add(NodeKind::Test(1))),
            '\\' => self.parse_escape(),
            '(' | ')' | '[' | ']' | '{' | '}' | '*' | '+' | '?' | '|' => {
                if self.flags.unicode {
                    Err(self.err(&format!("invalid unescaped '{c}' in unicode pattern")))
                } else if c == ')' {
                    Err(self.err("unmatched ')'"))
                } else if matches!(c, '*' | '+' | '?') {
                    Err(self.err("nothing to repeat"))
                } else {
                    Ok(self.add(NodeKind::Char(c as u32)))
                }
            }
            _ => Ok(self.add(NodeKind::Char(c as u32))),
        }
    }

    fn parse_escape(&mut self) -> Result<Pid, CompileError> {
        let c = self.bump().ok_or_else(|| self.err("\\ at end of pattern"))?;
        match c {
            'd' | 'D' | 'w' | 'W' | 's' | 'S' => {
                let mut cs = ClassBuilder::new(false);
                cs.push_escape_simple(c, &self.flags);
                let set = cs.finish(&self.flags);
                Ok(self.add(NodeKind::Class(Rc::new(set))))
            }
            'b' => Ok(self.add(NodeKind::Test(2))),
            'B' => Ok(self.add(NodeKind::Test(3))),
            'n' => Ok(self.add(NodeKind::Char('\n' as u32))),
            'r' => Ok(self.add(NodeKind::Char('\r' as u32))),
            't' => Ok(self.add(NodeKind::Char('\t' as u32))),
            'v' => Ok(self.add(NodeKind::Char(0x0B))),
            'f' => Ok(self.add(NodeKind::Char(0x0C))),
            'x' => {
                let v = self.parse_hex(2)?;
                Ok(self.add(NodeKind::Char(v)))
            }
            'u' => {
                let v = self.parse_u()?;
                Ok(self.add(NodeKind::Char(v)))
            }
            'p' | 'P' => {
                let neg = c == 'P';
                self.expect('{')?;
                let name = self.parse_prop_name()?;
                self.expect('}')?;
                let table = uni::unicode_property(&name).ok_or_else(|| self.err(&format!("unknown unicode property '{name}'")))?;
                let mut cs = ClassBuilder::new(neg);
                cs.push_ranges(table);
                let set = cs.finish(&self.flags);
                Ok(self.add(NodeKind::Class(Rc::new(set))))
            }
            'k' => {
                self.expect('<')?;
                let name = self.parse_name()?;
                self.expect('>')?;
                match self.names.iter().position(|x| x.as_deref() == Some(name.as_str())) {
                    Some(idx) if idx >= 1 => Ok(self.add(NodeKind::Backref(idx as u32))),
                    _ => Err(self.err(&format!("unknown capture group name '{name}'"))),
                }
            }
            'c' => {
                let cc = self.bump().ok_or_else(|| self.err("\\c at end of pattern"))?;
                Ok(self.add(NodeKind::Char((cc.to_ascii_uppercase() as u32) & 0x1F)))
            }
            '0'..='9' => self.parse_backref_or_octal(c),
            _ => {
                // quickjs `re_eat_esc`: the reserved punctuators are invalid
                // escapes outside a class in `u`/`v` mode (`\&` `\%` …),
                // `\-` likewise, and alphanumerics too (Annex B allows them
                // only in sloppy patterns); everything else is a plain
                // identity escape.
                let uni = self.flags.unicode || self.flags.unicode_sets;
                if uni && "-&!#%,:;<=>@`~".contains(c) {
                    Err(self.err(&format!("invalid escape '\\{c}' in unicode pattern")))
                } else if uni && c.is_alphanumeric() {
                    Err(self.err(&format!("invalid escape '\\{c}' in unicode pattern")))
                } else {
                    Ok(self.add(NodeKind::Char(c as u32)))
                }
            }
        }
    }

    fn parse_backref_or_octal(&mut self, first: char) -> Result<Pid, CompileError> {
        let d = first as u32 - '0' as u32;
        if d >= 1 && (d as usize) < self.ncaps {
            let mut num = d;
            while let Some(c2) = self.peek() {
                if !c2.is_ascii_digit() {
                    break;
                }
                let cand = num * 10 + (c2 as u32 - '0' as u32);
                if (cand as usize) >= self.ncaps {
                    break;
                }
                num = cand;
                self.i += 1;
            }
            return Ok(self.add(NodeKind::Backref(num as u32)));
        }
        if d == 0 && self.flags.unicode {
            return Ok(self.add(NodeKind::Char(0)));
        }
        // legacy octal (Annex B)
        let mut v = d;
        for _ in 0..2 {
            if let Some(c2) = self.peek() {
                if ('0'..='7').contains(&c2) {
                    v = v * 8 + (c2 as u32 - '0' as u32);
                    self.i += 1;
                } else {
                    break;
                }
            }
        }
        if d >= 1 {
            v &= 0xFF;
        }
        Ok(self.add(NodeKind::Char(v)))
    }

    fn parse_hex(&mut self, n: usize) -> Result<u32, CompileError> {
        let mut v: u32 = 0;
        for _ in 0..n {
            let c = self.bump().ok_or_else(|| self.err("truncated hex escape"))?;
            let d = c.to_digit(16).ok_or_else(|| self.err("invalid hex digit"))?;
            v = v * 16 + d;
        }
        Ok(v)
    }

    fn parse_u(&mut self) -> Result<u32, CompileError> {
        if self.eat('{') {
            let start = self.i;
            let mut v: u64 = 0;
            while let Some(c) = self.peek() {
                if c == '}' {
                    break;
                }
                let d = c.to_digit(16).ok_or_else(|| self.err("invalid hex digit"))?;
                v = v * 16 + d as u64;
                if v > 0x10FFFF {
                    return Err(self.err("invalid code point in \\u{} escape"));
                }
                self.i += 1;
            }
            self.expect('}')?;
            if self.i == start {
                return Err(self.err("empty \\u{} escape"));
            }
            Ok(v as u32)
        } else {
            self.parse_hex(4)
        }
    }

    fn parse_prop_name(&mut self) -> Result<String, CompileError> {
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err(self.err("empty unicode property name"));
        }
        Ok(self.p[start..self.i].iter().collect())
    }

    fn parse_class(&mut self) -> Result<Pid, CompileError> {
        self.i += 1; // [
        let neg = self.eat('^');
        let mut cs = ClassBuilder::new(neg);
        let mut first = true;
        loop {
            let c = match self.peek() {
                Some(']') if !first => {
                    self.i += 1;
                    break;
                }
                Some(c) => c,
                None => return Err(self.err("unterminated character class")),
            };
            first = false;
            self.i += 1;
            if self.flags.unicode_sets {
                // `\q{a|bc}` — the string set; single-codepoint strings are
                // unioned into the class, multi-codepoint ones are a
                // documented engine limit (the VM matches single chars).
                if c == '\\' && self.peek() == Some('q') && self.peek_at(1) == Some('{') {
                    self.i += 2; // 'q' '{'
                    let mut entry: Vec<u32> = Vec::new();
                    let mut entries: Vec<Vec<u32>> = Vec::new();
                    loop {
                        match self.bump() {
                            None => return Err(self.err("unterminated \\q set")),
                            Some('}') => {
                                entries.push(std::mem::take(&mut entry));
                                break;
                            }
                            Some('|') => {
                                entries.push(std::mem::take(&mut entry));
                            }
                            Some('\\') => {
                                let e = self.bump().ok_or_else(|| self.err("\\ at end of \\q set"))?;
                                if e.is_alphanumeric() {
                                    return Err(self.err(&format!("invalid escape '\\{e}' in \\q set")));
                                }
                                entry.push(e as u32);
                            }
                            Some(ch) => entry.push(ch as u32),
                        }
                    }
                    if entries.iter().all(|e| e.is_empty()) {
                        return Err(self.err("empty \\q set"));
                    }
                    for e in entries {
                        if e.len() == 1 {
                            cs.push_range(e[0], e[0]);
                        } else {
                            return Err(self.err("string sets in classes are not supported"));
                        }
                    }
                    continue;
                }
                // ClassSetSyntaxCharacter: must be escaped in v-mode
                if matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '/') {
                    return Err(self.err(&format!("unescaped '{c}' in v-mode class")));
                }
                // reserved double punctuators (`&&`, `--`, `~~`, `!!`, …)
                // are set operators or reserved pairs — not supported
                if uni::is_double_punctuator(c) && self.peek() == Some(c) {
                    return Err(self.err("double punctuators are not supported in v-mode"));
                }
                if c == '[' && self.peek() == Some(':') {
                    return Err(self.err("nested classes are not supported"));
                }
            }
            let lo: u32;
            if c == '\\' {
                let esc = self.bump().ok_or_else(|| self.err("\\ at end of class"))?;
                match esc {
                    'd' | 'D' | 'w' | 'W' | 's' | 'S' => {
                        cs.push_escape_simple(esc, &self.flags);
                        continue;
                    }
                    'p' | 'P' => {
                        let pneg = esc == 'P';
                        self.expect('{')?;
                        let name = self.parse_prop_name()?;
                        self.expect('}')?;
                        cs.push_property(&name, pneg, &self.flags)?;
                        continue;
                    }
                    'b' => lo = 0x08,
                    'n' => lo = '\n' as u32,
                    'r' => lo = '\r' as u32,
                    't' => lo = '\t' as u32,
                    'v' => lo = 0x0B,
                    'f' => lo = 0x0C,
                    'x' => lo = self.parse_hex(2)?,
                    'u' => lo = self.parse_u()?,
                    'c' => {
                        let cc = self.bump().ok_or_else(|| self.err("\\c at end of class"))?;
                        lo = (cc.to_ascii_uppercase() as u32) & 0x1F;
                    }
                    '0'..='9' => {
                        let d = esc as u32 - '0' as u32;
                        if d == 0 {
                            lo = 0;
                        } else {
                            let mut v = d;
                            for _ in 0..2 {
                                if let Some(c2) = self.peek() {
                                    if ('0'..='7').contains(&c2) {
                                        v = v * 8 + (c2 as u32 - '0' as u32);
                                        self.i += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                            lo = v & 0xFF;
                        }
                    }
                    '\\' => lo = esc as u32,
                    _ => {
                        // quickjs: inside a class the reserved punctuators may
                        // be escaped ONLY in v-mode; in `u` they are invalid
                        // (`[\&]`/u), and alphanumerics are invalid in both.
                        if esc.is_alphanumeric() && (self.flags.unicode || self.flags.unicode_sets) {
                            return Err(self.err(&format!("invalid escape '\\{esc}' in class")));
                        }
                        if self.flags.unicode && !self.flags.unicode_sets && "-&!#%,:;<=>@`~".contains(esc) {
                            return Err(self.err(&format!("invalid escape '\\{esc}' in class")));
                        }
                        lo = esc as u32;
                    }
                }
            } else {
                lo = c as u32;
            }
            // range?
            if self.peek() == Some('-') && !matches!(self.peek_at(1), None | Some(']')) {
                self.i += 1; // -
                let c2 = self.bump().unwrap();
                let hi: u32 = if c2 == '\\' {
                    let esc2 = self.bump().ok_or_else(|| self.err("\\ at end of class"))?;
                    match esc2 {
                        'x' => self.parse_hex(2)?,
                        'u' => self.parse_u()?,
                        'n' => '\n' as u32,
                        'r' => '\r' as u32,
                        't' => '\t' as u32,
                        'v' => 0x0B,
                        'f' => 0x0C,
                        'b' => 0x08,
                        '\\' => 0x5C,
                        'c' => {
                            let cc = self.bump().ok_or_else(|| self.err("\\c at end of class"))?;
                            (cc.to_ascii_uppercase() as u32) & 0x1F
                        }
                        _ => {
                            if esc2.is_alphanumeric() && self.flags.unicode {
                                return Err(self.err(&format!("invalid escape '\\{esc2}' in class range")));
                            }
                            esc2 as u32
                        }
                    }
                } else {
                    c2 as u32
                };
                if hi < lo {
                    return Err(self.err("invalid character class range"));
                }
                cs.push_range(lo, hi);
            } else {
                cs.push_range(lo, lo);
            }
        }
        let set = cs.finish(&self.flags);
        Ok(self.add(NodeKind::Class(Rc::new(set))))
    }
}

/// Accumulates class code-point ranges; materializes `\d \w \s \p{...}` to
/// ranges and applies simple case folding when `i`.
struct ClassBuilder {
    ranges: Vec<(u32, u32)>,
    neg: bool,
}

impl ClassBuilder {
    fn new(neg: bool) -> ClassBuilder {
        ClassBuilder { ranges: Vec::new(), neg }
    }
    fn push_range(&mut self, lo: u32, hi: u32) {
        self.ranges.push((lo, hi));
    }
    fn push_ranges(&mut self, r: &[(u32, u32)]) {
        self.ranges.extend_from_slice(r);
    }
    fn push_escape_simple(&mut self, esc: char, flags: &LreFlags) {
        match esc {
            'd' => {
                if flags.unicode {
                    self.push_ranges(uni::unicode_property("Nd").unwrap_or(&[]));
                } else {
                    self.push_range('0' as u32, '9' as u32);
                }
            }
            'D' => {
                if flags.unicode {
                    self.push_ranges(uni::unicode_property("Nd").unwrap_or(&[]));
                } else {
                    self.push_range('0' as u32, '9' as u32);
                }
                self.neg ^= true;
            }
            'w' => {
                if flags.unicode {
                    self.push_ranges(uni::unicode_property("Word").unwrap_or(&[]));
                } else {
                    self.push_range('0' as u32, '9' as u32);
                    self.push_range('A' as u32, 'Z' as u32);
                    self.push_range('_' as u32, '_' as u32);
                    self.push_range('a' as u32, 'z' as u32);
                }
            }
            'W' => {
                self.push_escape_simple('w', flags);
                self.neg ^= true;
            }
            's' => {
                if flags.unicode {
                    self.push_ranges(uni::unicode_property("White_Space").unwrap_or(&[]));
                } else {
                    self.push_range(0x09, 0x0D);
                    self.push_range(0x20, 0x20);
                    self.push_range(0xA0, 0xA0);
                    self.push_range(0x1680, 0x1680);
                    self.push_range(0x2000, 0x200A);
                    self.push_range(0x2028, 0x2029);
                    self.push_range(0x202F, 0x202F);
                    self.push_range(0x205F, 0x205F);
                    self.push_range(0x3000, 0x3000);
                    self.push_range(0xFEFF, 0xFEFF);
                }
            }
            _ => {
                self.push_escape_simple('s', flags);
                self.neg ^= true;
            }
        }
    }
    fn push_property(&mut self, name: &str, neg: bool, _flags: &LreFlags) -> Result<(), CompileError> {
        let table = uni::unicode_property(name).ok_or(CompileError {
            message: format!("unknown unicode property '{name}'"),
            offset_chars: 0,
        })?;
        self.push_ranges(table);
        if neg {
            self.neg ^= true;
        }
        Ok(())
    }
    fn finish(mut self, flags: &LreFlags) -> ClassSet {
        uni::merge_ranges(&mut self.ranges);
        if flags.ignore_case {
            uni::canon_fold_ranges(&mut self.ranges, flags.unicode);
            uni::merge_ranges(&mut self.ranges);
        }
        let ranges = if self.neg {
            uni::complement(&self.ranges, 0x10FFFF)
        } else {
            self.ranges
        };
        ClassSet { ranges, neg: false }
    }
}

// ————————————————————— compiled data —————————————————————

pub struct RegExpData {
    root: u32,
    nodes: Vec<Node>,
    flags: LreFlags,
    ncaps: usize,
    names: Vec<Option<String>>,
    /// the entire pattern is a fixed UTF-16 sequence (chars only, no
    /// groups/loops/classes/anchors, no `i` flag): matching degrades to a
    /// substring search and never touches the CPS matcher (profile: the
    /// backtracker allocated one `Rc` frame per node per start position —
    /// ~500 allocs for a 19-char literal on a 44-char input)
    literal: Option<Rc<[u16]>>,
}

impl std::fmt::Debug for RegExpData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RegExpData(groups={})", self.ncaps - 1)
    }
}

impl RegExpData {
    pub fn capture_count(&self) -> usize {
        self.ncaps
    }

    pub fn compile(pattern: &str, flags: LreFlags) -> Result<RegExpData, CompileError> {
        let mut p = Parser::new(pattern, flags.clone());
        let root = p.parse_disjunction()?;
        if p.i != p.p.len() {
            return Err(p.err("trailing characters in pattern"));
        }
        // Fast path restricted to literals without LONE surrogate units:
        // `AdvanceStringIndex` advances by CODE POINT under `u`, so a
        // pattern half like /\udf06/u must not match mid-pair
        // (`/\udf06/u.exec("\ud834\udf06") === null`) — the flat scan
        // cannot reproduce that alignment. Valid surrogate PAIRS match only
        // at pair starts anyway (a high surrogate is always a code-point
        // start), so astral literals stay fast in both modes.
        let literal = if flags.ignore_case {
            None
        } else {
            let mut buf: Vec<u16> = Vec::new();
            if collect_literal(&p.nodes, root, &mut buf) && paired_surrogates(&buf) {
                Some(Rc::from(buf.into_boxed_slice()))
            } else {
                None
            }
        };
        Ok(RegExpData { root, nodes: p.nodes, flags, ncaps: p.ncaps, names: p.names, literal })
    }

    pub fn group_name(&self, idx: usize) -> Option<&str> {
        self.names.get(idx)?.as_deref()
    }

    pub fn group_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|x| x.as_deref() == Some(name))
    }

    /// Find a match at or after `start`. Sticky mode only tries `start`.
    /// `MatchInfo.caps`: one entry per group, index 0 = whole match.
    pub fn execute(&self, input: &[u16], start: usize) -> Option<MatchInfo> {
        // fixed-literal fast path: plain UTF-16 substring search
        if let Some(pat) = &self.literal {
            let start = start.min(input.len());
            if pat.is_empty() {
                // sticky/empty matches at start (zero-length); non-sticky
                // empty always matches at the earliest position
                return Some(MatchInfo { caps: vec![Some(Capture { start, end: start })] });
            }
            if pat.len() > input.len() - start {
                return None;
            }
            if self.flags.sticky {
                // sticky: the match must begin exactly at `start`
                return if &input[start..start + pat.len()] == &pat[..] {
                    Some(MatchInfo { caps: vec![Some(Capture { start, end: start + pat.len() })] })
                } else {
                    None
                };
            }
            let mut pos = start;
            while pos + pat.len() <= input.len() {
                if input[pos] == pat[0] && &input[pos + 1..pos + pat.len()] == &pat[1..] {
                    return Some(MatchInfo { caps: vec![Some(Capture { start: pos, end: pos + pat.len() })] });
                }
                pos += 1;
            }
            return None;
        }
        let mut m = Matcher { steps: 0, flags: &self.flags, input, nodes: &self.nodes };
        if self.flags.sticky {
            let caps = vec![None; self.ncaps];
            m.run(Rest::More(Rc::new((RestItem::Node(self.root), Rest::End))), start, caps).map(|(end, mut caps)| { caps[0] = Some((start.min(input.len()), end)); MatchInfo { caps: caps.into_iter().map(|c| c.map(|(s,e)| Capture { start: s, end: e })).collect() } })
        } else {
            let mut pos = start.min(input.len());
            loop {
                let caps = vec![None; self.ncaps];
                if let Some((end, mut caps)) = m.run(Rest::More(Rc::new((RestItem::Node(self.root), Rest::End))), pos, caps) {
                    caps[0] = Some((pos, end));
                    return Some(MatchInfo { caps: caps.into_iter().map(|c| c.map(|(s,e)| Capture { start: s, end: e })).collect() });
                }
                if m.steps_exceeded() || pos >= input.len() {
                    return None;
                }
                pos += 1;
                if self.flags.unicode && pos < input.len() {
                    let prev = input[pos - 1];
                    if (0xD800..=0xDBFF).contains(&prev) && (0xDC00..=0xDFFF).contains(&input[pos]) {
                        pos += 1;
                    }
                }
            }
        }
    }
}

/// True when every surrogate unit in `buf` is part of a valid pair; a lone
/// half disqualifies the literal fast path (`u`-mode code-point alignment).
fn paired_surrogates(buf: &[u16]) -> bool {
    let mut i = 0;
    while i < buf.len() {
        let u = buf[i];
        if (0xD800..=0xDBFF).contains(&u) {
            match buf.get(i + 1) {
                Some(&l) if (0xDC00..=0xDFFF).contains(&l) => i += 2,
                _ => return false,
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            return false;
        } else {
            i += 1;
        }
    }
    true
}

/// Fill `buf` with the pattern's fixed UTF-16 units; `false` if the
/// subtree contains anything but literal chars (then nothing is fast and
/// the CPS matcher takes over). `Empty` nodes are transparent.
fn collect_literal(nodes: &[Node], id: u32, buf: &mut Vec<u16>) -> bool {
    match &nodes[id as usize].kind {
        NodeKind::Empty => true,
        NodeKind::Char(c) => {
            let ch = char::from_u32(*c);
            match ch {
                Some(ch) => {
                    let mut tmp = [0u16; 2];
                    buf.extend_from_slice(ch.encode_utf16(&mut tmp));
                    true
                }
                // lone surrogate code point: exact unit
                None if (0xD800..=0xDFFF).contains(c) => {
                    buf.push(*c as u16);
                    true
                }
                None => false,
            }
        }
        NodeKind::Concat(children) => {
            let mut tmp: Vec<u16> = Vec::with_capacity(children.len());
            for &c in children {
                if !collect_literal(nodes, c, &mut tmp) {
                    return false;
                }
            }
            buf.extend_from_slice(&tmp);
            true
        }
        _ => false,
    }
}

// ————————————————————— CPS matcher —————————————————————

type Caps = Vec<Option<(usize, usize)>>;

#[derive(Clone)]
enum Rest {
    End,
    More(Rc<(RestItem, Rest)>),
}

#[derive(Clone)]
enum RestItem {
    Node(u32),
    MarkCap { slot: u32, start: usize },
    LoopGo { id: u32, count: u32, prev_pos: usize },
}

struct Matcher<'a> {
    steps: u64,
    flags: &'a LreFlags,
    input: &'a [u16],
    nodes: &'a [Node],
}

impl<'a> Matcher<'a> {
    fn steps_exceeded(&self) -> bool {
        self.steps >= STEP_BUDGET
    }

    fn tick(&mut self) -> bool {
        self.steps += 1;
        self.steps < STEP_BUDGET
    }

    fn cp_at(&self, pos: usize) -> Option<(u32, usize)> {
        let u = *self.input.get(pos)?;
        if self.flags.unicode && (0xD800..=0xDBFF).contains(&u) {
            if let Some(&l) = self.input.get(pos + 1) {
                if (0xDC00..=0xDFFF).contains(&l) {
                    let cp = 0x10000 + ((u as u32 - 0xD800) << 10) + (l as u32 - 0xDC00);
                    return Some((cp, 2));
                }
            }
        }
        Some((u as u32, 1))
    }

    /// Run a continuation until done: `Some((end, caps))` on success.
    fn run(&mut self, rest: Rest, pos: usize, mut caps: Caps) -> Option<(usize, Caps)> {
        let mut rest = rest;
        let mut pos = pos;
        loop {
            if self.steps_exceeded() {
                return None;
            }
            match rest {
                Rest::End => return Some((pos, caps)),
                Rest::More(rc) => {
                    let (item, next) = (&rc.0, rc.1.clone());
                    match item {
                        RestItem::Node(n) => {
                            let n = *n;
                            return self.m(n, next.clone(), pos, caps);
                        }
                        RestItem::MarkCap { slot, start } => {
                            caps[*slot as usize] = Some((*start, pos));
                            rest = next.clone();
                        }
                        RestItem::LoopGo { id, count, prev_pos } => {
                            let (id, count, prev_pos) = (*id, *count, *prev_pos);
                            return self.loop_go(id, count, prev_pos, pos, next.clone(), caps);
                        }
                    }
                }
            }
        }
    }

    fn m(&mut self, id: u32, rest: Rest, pos: usize, mut caps: Caps) -> Option<(usize, Caps)> {
        if !self.tick() {
            return None;
        }
        match &self.nodes[id as usize].kind {
            NodeKind::Empty => self.run(rest, pos, caps),
            NodeKind::Char(c) => {
                let (cp, w) = self.cp_at(pos)?;
                if self.ch_eq(cp, *c) {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Class(cs) => {
                let (cp, w) = self.cp_at(pos)?;
                let hit = cs.has(cp) || (self.flags.ignore_case && cs.has(uni::canonicalize(cp, self.flags.unicode)));
                if hit {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Any => {
                let (cp, w) = self.cp_at(pos)?;
                if self.flags.dot_all || !uni::is_line_terminator(cp) {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Test(t) => {
                if self.anchor(*t, pos) {
                    self.run(rest, pos, caps)
                } else {
                    None
                }
            }
            NodeKind::Concat(items) => self.m_concat(items, 0, rest, pos, caps),
            NodeKind::Alt(alts) => {
                for &a in alts.clone().iter() {
                    if let Some(r) = self.m(a, rest.clone(), pos, caps.clone()) {
                        return Some(r);
                    }
                    if self.steps_exceeded() {
                        return None;
                    }
                }
                None
            }
            NodeKind::Capt { idx, body } => {
                let idx = *idx;
                let body = *body;
                if idx == u32::MAX {
                    return self.m(body, rest, pos, caps);
                }
                let r = Rc::new((RestItem::MarkCap { slot: idx, start: pos }, rest));
                self.m(body, Rest::More(r), pos, caps)
            }
            NodeKind::Loop { body, min, max, greedy } => {
                let (body, min, max, greedy) = (*body, *min, *max, *greedy);
                let mk = |cnt: u32, prev: usize, exit: &Rest| {
                    Rest::More(Rc::new((RestItem::LoopGo { id, count: cnt, prev_pos: prev }, exit.clone())))
                };
                if greedy {
                    if max >= 1 {
                        if let Some(r) = self.m(body, mk(1, pos, &rest), pos, caps.clone()) {
                            return Some(r);
                        }
                    }
                    if min == 0 {
                        return self.run(rest, pos, caps);
                    }
                    None
                } else {
                    if min == 0 {
                        if let Some(r) = self.run(rest.clone(), pos, caps.clone()) {
                            return Some(r);
                        }
                    }
                    self.m(body, mk(1, pos, &rest), pos, caps)
                }
            }
            NodeKind::Backref(n) => {
                let n = *n as usize;
                let (s, e) = match caps.get(n).copied().flatten() {
                    Some(se) => se,
                    None => return self.run(rest, pos, caps), // unset ⇒ empty
                };
                let w = e - s;
                if self.slice_eq(s, pos, w) {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Look { neg, body } => {
                let (neg, body) = (*neg, *body);
                let inner = self.m(body, Rest::End, pos, caps.clone());
                match inner {
                    Some((_, ic)) => {
                        if neg {
                            None
                        } else {
                            match self.run(rest, pos, caps) {
                                Some((p, mut oc)) => {
                                    for j in 0..ic.len().min(oc.len()) {
                                        if ic[j].is_some() {
                                            oc[j] = ic[j];
                                        }
                                    }
                                    Some((p, oc))
                                }
                                None => None,
                            }
                        }
                    }
                    None => {
                        if neg {
                            self.run(rest, pos, caps)
                        } else {
                            None
                        }
                    }
                }
            }
        }
    }

    fn m_concat(&mut self, items: &[u32], i: usize, rest: Rest, pos: usize, caps: Caps) -> Option<(usize, Caps)> {
        if i == items.len() {
            return self.run(rest, pos, caps);
        }
        // chain the remaining items into the continuation head
        let mut r = rest;
        for &n in items[i + 1..].iter().rev() {
            r = Rest::More(Rc::new((RestItem::Node(n), r)));
        }
        self.m(items[i], r, pos, caps)
    }

    fn loop_go(
        &mut self,
        loop_id: u32,
        count: u32,
        prev_pos: usize,
        pos: usize,
        rest: Rest,
        caps: Caps,
    ) -> Option<(usize, Caps)> {
        if !self.tick() {
            return None;
        }
        let (body, min, max, greedy) = match &self.nodes[loop_id as usize].kind {
            NodeKind::Loop { body, min, max, greedy } => (*body, *min, *max, *greedy),
            _ => unreachable!(),
        };
        let zero_width = pos == prev_pos;
        let can_more = count < max && !zero_width;
        if greedy {
            if can_more {
                let r = Rc::new((RestItem::LoopGo { id: loop_id, count: count + 1, prev_pos: pos }, rest.clone()));
                if let Some(res) = self.m(body, Rest::More(r), pos, caps.clone()) {
                    return Some(res);
                }
            }
            if count >= min {
                return self.run(rest, pos, caps);
            }
            None
        } else {
            if count >= min {
                if let Some(res) = self.run(rest.clone(), pos, caps.clone()) {
                    return Some(res);
                }
            }
            if can_more {
                let r = Rc::new((RestItem::LoopGo { id: loop_id, count: count + 1, prev_pos: pos }, rest));
                return self.m(body, Rest::More(r), pos, caps);
            }
            None
        }
    }

    fn ch_eq(&self, a: u32, b: u32) -> bool {
        a == b || (self.flags.ignore_case && uni::canonicalize(a, self.flags.unicode) == uni::canonicalize(b, self.flags.unicode))
    }

    fn slice_eq(&self, s: usize, at: usize, w: usize) -> bool {
        if at + w > self.input.len() || s + w > self.input.len() {
            return false;
        }
        for j in 0..w {
            let a = self.input[s + j] as u32;
            let b = self.input[at + j] as u32;
            if a != b && !(self.flags.ignore_case && uni::canonicalize(a, self.flags.unicode) == uni::canonicalize(b, self.flags.unicode)) {
                return false;
            }
        }
        true
    }

    fn anchor(&self, t: u8, pos: usize) -> bool {
        match t {
            0 => pos == 0 || (self.flags.multiline && pos < self.input.len() && uni::is_line_terminator(self.input[pos - 1] as u32)),
            1 => {
                pos == self.input.len()
                    || (self.flags.multiline && pos < self.input.len() && uni::is_line_terminator(self.input[pos] as u32))
            }
            2 => self.is_word_at(pos) != self.is_word_at(pos.saturating_sub(1)) || (pos == 0 && self.is_word_at(0)),
            _ => self.is_word_at(pos.saturating_sub(1)) == self.is_word_at(pos),
        }
    }

    fn is_word_at(&self, pos: usize) -> bool {
        pos < self.input.len() && {
            let cp = self.input[pos] as u32;
            if self.flags.unicode {
                uni::is_word_unicode(cp)
            } else {
                uni::is_word_ascii(cp)
            }
        }
    }
}
