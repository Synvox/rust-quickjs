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

use super::sequence_tables;
use super::unicode as uni;
use super::{Capture, CompileError, LreFlags, MatchInfo};
use std::rc::Rc;

pub const STEP_BUDGET: u64 = 100_000_000;

// ————————————————————— pattern arena —————————————————————

#[derive(Debug)]
struct Node {
    kind: NodeKind,
}

/// `Char`/`Test`/`Backref` carry the PARSE-time modifier state baked into
/// their payload bits (`CI_FLAG` on chars/backrefs, `ML_FLAG` on `^`/`$`):
/// a modifier-only group `(?i:…)` scopes exactly the nodes parsed inside it
/// (ng/model parity — `(?i:a)a` matches "aA", `(?i:(a))\1` does not fold).
#[derive(Debug)]
enum NodeKind {
    Empty,
    Char(u32),
    /// folded at parse: `ClassBuilder::finish` saw the live flags; v-mode
    /// string sets ride along in `ClassSet::strings` (ng parity: strings
    /// matched longest-first before the char ranges)
    Class(Rc<ClassSet>),
    /// `.` with the dotAll bit baked at parse
    Any(bool),
    /// 0 `^`, 1 `$` (+`ML_FLAG` when multiline), 2 `\b`, 3 `\B`
    Test(u8),
    Concat(Vec<u32>),
    Alt(Vec<u32>),
    Capt { idx: u32, body: u32 },
    Loop { body: u32, min: u32, max: u32, greedy: bool, resets: bool },
    Backref(u32),
    Look { neg: bool, body: u32 },
}

/// case-insensitive bit baked into Char/Backref payloads (code points and
/// group indices live below 2^21, the bit is free)
const CI_FLAG: u32 = 1 << 24;
/// multiline bit baked into `^`/`$` Test payloads
const ML_FLAG: u8 = 4;

/// a parsed v-mode escape atom: a single code point or a set expansion
enum CP {
    Pt(u32),
    Set(ClassBuilder),
}

#[derive(Debug)]
struct ClassSet {
    /// inclusive, sorted, merged code-point ranges
    ranges: Vec<(u32, u32)>,
    neg: bool,
    /// case folding was ACTIVE at the parse position: the exec side also
    /// canonicalizes the INPUT code point (full-fold pairs like `\u017F`
    /// fold to `s` and must hit `[a-z]/i`; range folding alone cannot add
    /// them because they are singletons of a DIFFERENT letter). Scoped by
    /// the parse-time bit so `(?-i:[a-z])/i` stays strict.
    ci: bool,
    /// multi-code-point strings of a v-mode `\q{}` set surviving the set
    /// algebra (ng `REStringList`; single-code-point entries live in
    /// `ranges`); the empty string is a legal member (`[\q{}]`)
    strings: Vec<Box<[u32]>>,
}

impl ClassSet {
    fn has(&self, c: u32) -> bool {
        uni::in_ranges(&self.ranges, c)
    }
    /// ng `re_match_string_set`: strings first, LONGEST first (a `|`-less
    /// choice order); `ci` folds both sides
    fn has_str(&self, at: usize, input: &[u16], ic: bool) -> Option<usize> {
        let mut best: Option<usize> = None;
        for s in self.strings.iter() {
            if s.is_empty() {
                best = Some(0);
                continue;
            }
            let w = match_str_at(input, at, s, ic, self.ci);
            if w > 0 && best.map_or(true, |b| w > b) {
                best = Some(w);
            }
        }
        best
    }
}

/// width (in UTF-16 units) of the code-point sequence `s` matched at `at`,
/// or 0. `input` stores BMP chars as 1 unit and astral code points as their
/// surrogate pair; `ci` folds each code point on both sides.
fn match_str_at(input: &[u16], at: usize, s: &[u32], ic0: bool, ic1: bool) -> usize {
    let ic = ic0 || ic1;
    let mut i = at;
    for &cp in s.iter() {
        let need = if cp > 0xFFFF { 2usize } else { 1usize };
        if i + need > input.len() {
            return 0;
        }
        let cur = if need == 2 {
            if !(0xD800..0xDC00).contains(&input[i]) || !(0xDC00..=0xDFFF).contains(&input[i + 1]) {
                return 0;
            }
            (((input[i] as u32) - 0xD800) << 10) + ((input[i + 1] as u32) - 0xDC00) + 0x10000
        } else {
            input[i] as u32
        };
        let ok = cur == cp || (ic && uni::canonicalize(cur, true) == uni::canonicalize(cp, true));
        if !ok {
            return 0;
        }
        i += need;
    }
    i - at
}

// ————————————————————— parser —————————————————————

struct Parser<'a> {
    p: Vec<char>,
    src_len: usize,
    i: usize,
    flags: LreFlags,
    ncaps: usize,
    /// total capture groups in the pattern (pre-counted, ng style): a
    /// DecimalEscape in u/v may forward-reference, so range checks use this
    /// rather than the groups seen so far
    total_caps: usize,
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
    /// `\k<name>` references whose group is declared LATER in the pattern
    /// (forward references are legal): the node is emitted with a sentinel
    /// index and patched once the whole pattern is parsed
    pending_named: Vec<(Pid, String)>,
}

type Pid = u32;

/// Outcome of scanning `{` at a quantifier position (see `parse_brace`).
enum BraceScan {
    Quant(u32, u32),
    /// valid `{n,m}` shape with reversed bounds — a SyntaxError
    Reversed,
    /// not a quantifier: `{` is a literal outside unicode mode
    NotQuantifier,
}

/// `ID_Start` (spec `IdentifierStart` minus the unicode-escape forms):
/// Rust's `is_alphabetic` is the engine's Unicode-alphabetic approximation,
/// with the two syntactic starts added. Leading digits — including astral
/// digit characters, which are not `ID_Start` — fail the test.
fn is_id_start_char(c: char) -> bool {
    c.is_alphabetic()
}

fn is_id_continue_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '\u{200C}' || c == '\u{200D}'
}

impl<'a> Parser<'a> {
    fn new(pattern: &'a str, flags: LreFlags) -> Parser<'a> {
        let p: Vec<char> = pattern.chars().collect();
        let total_caps = 1 + Self::count_capture_groups(&p);
        Parser {
            total_caps,
            p,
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
            pending_named: Vec::new(),
        }
    }

    fn add(&mut self, kind: NodeKind) -> Pid {
        self.nodes.push(Node { kind });
        (self.nodes.len() - 1) as u32
    }

    /// `i` bit of the live modifier state, baked into Char/Backref payloads.
    fn ci(&self) -> u32 {
        u32::from(self.flags.ignore_case) * CI_FLAG
    }
    /// `s` bit baked into `.`
    fn da(&self) -> bool {
        self.flags.dot_all
    }
    /// `m` bit baked into `^`/`$`
    fn ml(&self) -> u8 {
        u8::from(self.flags.multiline) * ML_FLAG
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
                Some('(') => {
                    // a group is quantifiable: `(a)+` / `(?:ab)*` — the
                    // quantifier binds to the GROUP, not the next atom
                    let g = self.parse_group()?;
                    items.push(self.quantify(g)?);
                }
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
            if self.eat(':') {
                // plain non-capturing group
                let b = self.parse_disjunction()?;
                self.expect(')')?;
                return Ok(self.add(NodeKind::Capt { idx: u32::MAX, body: b }));
            }
            // ModifierOnlyGroup `(?ims-ims:...)` (spec 22.2.1). Only `i`,
            // `m`, `s` are modifier-able (`(?u:` / `(?g:` / `(?y:` are
            // `Invalid group`), no flag may repeat — in either list or
            // across the two — at least one flag must be present, and the
            // `:` + disjunction is mandatory (`(?i)` is `Invalid group`).
            let mut add_mask = 0u8;
            let mut rem_mask = 0u8;
            let mut saw_dash = false;
            loop {
                if self.peek() == Some('-') && !saw_dash {
                    // start of the remove list (`(?-i:…)` / `(?i-m:…)`)
                    saw_dash = true;
                    self.i += 1;
                    continue;
                }
                let c = match self.peek() {
                    Some(c) if "ims".contains(c) => c,
                    // the lists end at `:` (group body) or `)` (no-colon —
                    // `Invalid group` below); `g`, `y`, `u`, `v`, `d` and any
                    // other letter are not modifier-able
                    Some(':') | Some(')') => break,
                    Some(_) if !saw_dash => return Err(self.err("invalid group")),
                    Some(_) => return Err(self.err("invalid modifiers")),
                    None => break,
                };
                let bit = match c {
                    'i' => 1,
                    'm' => 2,
                    _ => 4,
                };
                if !saw_dash {
                    if add_mask & bit != 0 {
                        return Err(self.err(&format!("duplicate modifier: '{c}'")));
                    }
                    add_mask |= bit;
                } else {
                    if rem_mask & bit != 0 {
                        return Err(self.err(&format!("duplicate modifier: '{c}'")));
                    }
                    if add_mask & bit != 0 {
                        return Err(self.err("invalid modifiers"));
                    }
                    rem_mask |= bit;
                }
                self.i += 1;
            }
            if add_mask == 0 && rem_mask == 0 {
                return Err(self.err("invalid modifiers"));
            }
            if !self.eat(':') {
                return Err(self.err(if saw_dash { "expecting ':'" } else { "invalid group" }));
            }
            let saved = self.flags.clone();
            if add_mask & 1 != 0 {
                self.flags.ignore_case = true;
            }
            if add_mask & 2 != 0 {
                self.flags.multiline = true;
            }
            if add_mask & 4 != 0 {
                self.flags.dot_all = true;
            }
            if rem_mask & 1 != 0 {
                self.flags.ignore_case = false;
            }
            if rem_mask & 2 != 0 {
                self.flags.multiline = false;
            }
            if rem_mask & 4 != 0 {
                self.flags.dot_all = false;
            }
            let b = self.parse_disjunction()?;
            self.expect(')')?;
            let g = self.add(NodeKind::Capt { idx: u32::MAX, body: b });
            self.flags = saved;
            return Ok(g);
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
        let uni = self.flags.full_unicode();
        // RegExpIdentifierStart: ID_Start, `$`, `_`, or (in u/v) a
        // UnicodeEscapeSequence. A leading digit — astral digits included,
        // they are not ID_Start — is an early SyntaxError (`(?<42a>…)`).
        let mut name: Vec<char> = Vec::new();
        // one identifier codepoint: `\u{…}` / `\uXXXX` in u/v, else a raw char
        let mut one = |slf: &mut Self, start_ok: bool| -> Result<char, CompileError> {
            if uni && slf.peek() == Some('\\') && slf.peek_at(1) == Some('u') {
                slf.i += 2; // '\' 'u'
                let v = slf.parse_u()?;
                let c = char::from_u32(v).ok_or_else(|| slf.err("invalid capture group name"))?;
                if start_ok && !is_id_start_char(c) || !start_ok && !is_id_continue_char(c) {
                    return Err(slf.err("invalid capture group name"));
                }
                return Ok(c);
            }
            let c = slf.bump().ok_or_else(|| slf.err("invalid capture group name"))?;
            if (start_ok && (c == '_' || c == '$' || is_id_start_char(c)))
                || (!start_ok && (c == '_' || c == '$' || is_id_continue_char(c)))
            {
                Ok(c)
            } else {
                Err(slf.err("invalid capture group name"))
            }
        };
        name.push(one(self, true)?);
        while let Some(c) = self.peek() {
            if c == '}' || c == ')' {
                break;
            }
            if uni && c == '\\' && self.peek_at(1) == Some('u') {
                name.push(one(self, false)?);
            } else if c == '$' || c == '_' || is_id_continue_char(c) {
                self.i += 1;
                name.push(c);
            } else {
                break;
            }
        }
        let _ = start;
        Ok(name.into_iter().collect())
    }

    fn quantify(&mut self, atom: Pid) -> Result<Pid, CompileError> {
        self.quantify_with(atom, false)
    }

    /// `atom_start`: the atom is the empty prefix of the term (nothing for
    /// a quantifier to quantify). A valid `{n}`/`{n,}`/`{n,m}` there is
    /// `Nothing to repeat`, not a literal `{` (spec: the |{ QuantifierInputs
    /// production only rewrites a VALID quantifier when nothing precedes).
    fn quantify_with(&mut self, atom: Pid, atom_start: bool) -> Result<Pid, CompileError> {
        // an empty-body atom (`()` / `(?:)`) is quantifiable: the loop
        // matcher guards against zero-width iterations at run time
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
                    BraceScan::Quant(lo, hi) => {
                        if atom_start {
                            return Err(self.err("nothing to repeat"));
                        }
                        (lo, hi)
                    }
                    BraceScan::Reversed => {
                        return Err(self.err("invalid repetition count"))
                    }
                    BraceScan::NotQuantifier => {
                        self.i = save;
                        if self.flags.full_unicode() {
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
        // the capture-clear machinery costs clones per iteration: enable it
        // only when the quantified body actually contains capture groups
        let resets = self.body_captures(atom);
        Ok(self.add(NodeKind::Loop { body: atom, min, max, greedy, resets }))
    }

    /// Outcome of scanning `{`: a quantifier, a syntax error (`{2,1}` —
    /// valid shape, reversed bounds), or "not a quantifier" (the `{` is a
    /// literal in non-unicode mode).
    fn parse_brace(&mut self) -> BraceScan {
        let save = self.i;
        self.i += 1;
        let Some(lo) = self.parse_uint() else {
            self.i = save;
            return BraceScan::NotQuantifier;
        };
        if self.eat('}') {
            return BraceScan::Quant(lo, lo);
        }
        if !self.eat(',') {
            self.i = save;
            return BraceScan::NotQuantifier;
        }
        if self.eat('}') {
            return BraceScan::Quant(lo, u32::MAX);
        }
        let Some(hi) = self.parse_uint() else {
            self.i = save;
            return BraceScan::NotQuantifier;
        };
        if !self.eat('}') {
            self.i = save;
            return BraceScan::NotQuantifier;
        }
        if hi < lo {
            self.i = save;
            return BraceScan::Reversed;
        }
        BraceScan::Quant(lo, hi)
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

    /// does the subtree contain a (numbered) capture group?
    fn body_captures(&self, id: u32) -> bool {
        match &self.nodes[id as usize].kind {
            NodeKind::Capt { idx, body } => *idx != u32::MAX || self.body_captures(*body),
            NodeKind::Concat(v) | NodeKind::Alt(v) => v.iter().any(|&n| self.body_captures(n)),
            NodeKind::Loop { body, .. } => self.body_captures(*body),
            NodeKind::Look { body, .. } => self.body_captures(*body),
            _ => false,
        }
    }

    fn parse_atom(&mut self) -> Result<Pid, CompileError> {
        // A `{` at the start of a term: a syntactically valid quantifier has
        // nothing to repeat (`{2}` — ng "nothing to repeat"); anything else
        // is a literal `{` outside unicode mode
        if self.peek() == Some('{') {
            match self.parse_brace() {
                BraceScan::Quant(..) | BraceScan::Reversed => {
                    return Err(self.err("nothing to repeat"))
                }
                BraceScan::NotQuantifier => {
                    if self.flags.full_unicode() {
                        return Err(self.err("lone '{' in unicode pattern"));
                    }
                }
            }
        }
        let c = match self.bump() {
            Some(c) => c,
            None => return Err(self.err("unexpected end of pattern")),
        };
        match c {
            '.' => Ok(self.add(NodeKind::Any(self.da()))),
            '^' => Ok(self.add(NodeKind::Test(0 | self.ml()))),
            '$' => Ok(self.add(NodeKind::Test(1 | self.ml()))),
            '\\' => self.parse_escape(),
            '(' | ')' | '[' | ']' | '{' | '}' | '*' | '+' | '?' | '|' => {
                // v-mode (v only — `unicode` is false there): every bare
                // SyntaxCharacter is invalid at atom level (ng
                // get_class_atom reserved punctuators); `[` dispatches to
                // `parse_class` before reaching here
                if self.flags.unicode_sets && c == ']' {
                    return Err(self.err("invalid character in class in regular expression"));
                }
                if self.flags.full_unicode() {
                    Err(self.err(&format!("invalid unescaped '{c}' in unicode pattern")))
                } else if c == ')' {
                    Err(self.err("unmatched ')'"))
                } else if matches!(c, '*' | '+' | '?') {
                    Err(self.err("nothing to repeat"))
                } else {
                    Ok(self.add(NodeKind::Char(c as u32 | self.ci())))
                }
            }
            _ => Ok(self.add(NodeKind::Char(c as u32 | self.ci()))),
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
            'n' => Ok(self.add(NodeKind::Char('\n' as u32 | self.ci()))),
            'r' => Ok(self.add(NodeKind::Char('\r' as u32 | self.ci()))),
            't' => Ok(self.add(NodeKind::Char('\t' as u32 | self.ci()))),
            'v' => Ok(self.add(NodeKind::Char(0x0B | self.ci()))),
            'f' => Ok(self.add(NodeKind::Char(0x0C | self.ci()))),
            'x' => {
                let v = self.parse_hex(2)?;
                Ok(self.add(NodeKind::Char(v | self.ci())))
            }
            'u' => {
                let v = self.parse_u_joined()?;
                Ok(self.add(NodeKind::Char(v | self.ci())))
            }
            'p' | 'P' => {
                let neg = c == 'P';
                self.expect('{')?;
                let name = self.parse_prop_name()?;
                self.expect('}')?;
                // atom-level properties-of-strings (v only, positive only —
                // ng): a Class node matches the strings longest-first and
                // the single chars, exactly like ng's alternation emission
                if !neg && self.flags.unicode_sets && sequence_tables::is_sequence_property(&name) {
                    let mut cs = ClassBuilder::new(false);
                    if let Some(seqs) = sequence_tables::sequences(&name) {
                        for s in seqs {
                            cs.push_string(s);
                        }
                    }
                    let set = cs.finish(&self.flags);
                    return Ok(self.add(NodeKind::Class(Rc::new(set))));
                }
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
                    Some(idx) if idx >= 1 => Ok(self.add(NodeKind::Backref(idx as u32 | self.ci()))),
                    // forward reference (`\k<a>(?<a>x)`): resolve after the
                    // whole pattern is parsed; still unresolved then the name
                    // genuinely does not exist (ng "group name not defined")
                    _ => {
                        let pid = self.add(NodeKind::Backref(u32::MAX | self.ci()));
                        self.pending_named.push((pid, name));
                        Ok(pid)
                    }
                }
            }
            'c' => {
                let cc = self.bump().ok_or_else(|| self.err("\\c at end of pattern"))?;
                // ControlEscape is `\c` + ASCII letter only; `\c0`, `\c_` are
                // SyntaxError in u/v (ng parity)
                if !cc.is_ascii_alphabetic() && (self.flags.full_unicode()) {
                    return Err(self.err("invalid escape sequence in regular expression"));
                }
                Ok(self.add(NodeKind::Char((cc.to_ascii_uppercase() as u32) & 0x1F | self.ci())))
            }
            '0'..='9' => self.parse_backref_or_octal(c),
            _ => {
                // quickjs `re_eat_esc`: the reserved punctuators are invalid
                // escapes outside a class in `u`/`v` mode (`\&` `\%` …),
                // `\-` likewise, and alphanumerics too (Annex B allows them
                // only in sloppy patterns); everything else is a plain
                // identity escape.
                let uni = self.flags.full_unicode();
                if uni && "-&!#%,:;<=>@`~".contains(c) {
                    Err(self.err(&format!("invalid escape '\\{c}' in unicode pattern")))
                } else if uni && c.is_alphanumeric() {
                    Err(self.err(&format!("invalid escape '\\{c}' in unicode pattern")))
                } else {
                    Ok(self.add(NodeKind::Char(c as u32 | self.ci())))
                }
            }
        }
    }

    /// Count capture-group openings (`(` not `(?…`, plus `(?<name>`), ng
    /// style: known before parsing so DecimalEscape range checks can
    /// forward-reference groups that appear later in the pattern.
    fn count_capture_groups(p: &[char]) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < p.len() {
            match p[i] {
                '\\' => i += 2,
                '[' => {
                    i += 1;
                    while i < p.len() && p[i] != ']' {
                        i += if p[i] == '\\' { 2 } else { 1 };
                    }
                    i += 1;
                }
                '(' => {
                    let capture = p.get(i + 1) != Some(&'?')
                        || (p.get(i + 2) == Some(&'<')
                            && !matches!(p.get(i + 3), Some('=') | Some('!')));
                    if capture {
                        n += 1;
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
        n
    }

    fn parse_backref_or_octal(&mut self, first: char) -> Result<Pid, CompileError> {
        let d = first as u32 - '0' as u32;
        if self.flags.full_unicode() {
            // UnicodeMode DecimalEscape: `\0` alone is NUL but `\00`/`\08`
            // are SyntaxError (Annex B octal is sloppy-mode only); a
            // non-zero digit run is greedy (`\11` never truncates to `\1`).
            // Out-of-range references stay unresolved and match the empty
            // string — this engine's documented backref contract (see the
            // module header) — so the parse only rejects what ng rejects,
            // the 3-digit overflow (`\100`+).
            if d == 0 {
                if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    return Err(self.err("invalid decimal escape in unicode pattern"));
                }
                return Ok(self.add(NodeKind::Char(0 | self.ci())));
            }
            let mut num = d;
            while let Some(c2) = self.peek() {
                if !c2.is_ascii_digit() {
                    break;
                }
                num = num.saturating_mul(10).saturating_add(c2 as u32 - '0' as u32);
                self.i += 1;
            }
            // forward references are legal (`(?:\1)(a)`), so the bound is
            // the pattern's TOTAL group count — groups that exist but have
            // not captured yet match the empty string at runtime (live
            // backref, ng parity)
            if (num as usize) >= self.total_caps {
                return Err(self.err("back reference out of range in regular expression"));
            }
            return Ok(self.add(NodeKind::Backref(num | self.ci())));
        }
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
            return Ok(self.add(NodeKind::Backref(num as u32 | self.ci())));
        }
        if d == 0 && self.flags.full_unicode() {
            return Ok(self.add(NodeKind::Char(0 | self.ci())));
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
        Ok(self.add(NodeKind::Char(v | self.ci())))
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

    /// `\uXXXX` escape with Annex B surrogate PAIR joining (`\uD834\uDC00`
    /// in u/v compiles to the single code point U+10000 — ng/node parity).
    /// The braced `\u{…}` form never joins; outside u/v the surrogates stay
    /// separate code-unit members.
    fn parse_u_joined(&mut self) -> Result<u32, CompileError> {
        let braced = self.peek() == Some('{');
        let v = self.parse_u()?;
        if !(self.flags.full_unicode()) || braced {
            return Ok(v);
        }
        if !(0xD800..=0xDBFF).contains(&v) {
            return Ok(v);
        }
        // tentatively read an adjacent `\uXXXX` trail surrogate
        if self.peek() != Some('\\') || self.peek_at(1) != Some('u') || self.peek_at(2) == Some('{') {
            return Ok(v);
        }
        let save = self.i;
        self.i += 2; // '\' 'u'
        let trail = match self.parse_hex(4) {
            Ok(t) => t,
            Err(_) => {
                self.i = save;
                return Ok(v);
            }
        };
        if !(0xDC00..=0xDFFF).contains(&trail) {
            self.i = save;
            return Ok(v);
        }
        Ok(0x10000 + ((v - 0xD800) << 10) + (trail - 0xDC00))
    }

    fn parse_prop_name(&mut self) -> Result<String, CompileError> {
        let start = self.i;
        while let Some(c) = self.peek() {
            // `=` is the structural name/value separator (spec
            // PropertyNamespacedName); loose-matching strips the rest
            if c.is_alphanumeric() || c == '_' || c == '-' || c == '=' {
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
        if self.flags.unicode_sets {
            return self.parse_class_v();
        }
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
            let lo: u32;
            if c == '\\' {
                let esc = self.bump().ok_or_else(|| self.err("\\ at end of class"))?;
                match esc {
                    'd' | 'D' | 'w' | 'W' | 's' | 'S' => {
                        // a ClassEscape may not be the start of a ClassRange
                        // in u/v (`[\d-a]`, `[\s-\d]` — ng "invalid class range")
                        if (self.flags.full_unicode())
                            && self.peek() == Some('-')
                            && !matches!(self.peek_at(1), None | Some(']'))
                        {
                            return Err(self.err("invalid class range"));
                        }
                        cs.push_escape_simple(esc, &self.flags);
                        continue;
                    }
                    'p' | 'P' => {
                        let pneg = esc == 'P';
                        self.expect('{')?;
                        let name = self.parse_prop_name()?;
                        self.expect('}')?;
                        if (self.flags.full_unicode())
                            && self.peek() == Some('-')
                            && !matches!(self.peek_at(1), None | Some(']'))
                        {
                            return Err(self.err("invalid class range"));
                        }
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
                    'u' => lo = self.parse_u_joined()?,
                    'c' => {
                        let cc = self.bump().ok_or_else(|| self.err("\\c at end of class"))?;
                        if !cc.is_ascii_alphabetic() && (self.flags.full_unicode()) {
                            return Err(self.err("invalid escape sequence in regular expression"));
                        }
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
                        if esc.is_alphanumeric() && (self.flags.full_unicode()) {
                            return Err(self.err(&format!("invalid escape '\\{esc}' in class")));
                        }
                        if self.flags.full_unicode() && !self.flags.unicode_sets && "-&!#%,:;<=>@`~".contains(esc) {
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
                        'u' => self.parse_u_joined()?,
                        'n' => '\n' as u32,
                        'r' => '\r' as u32,
                        't' => '\t' as u32,
                        'v' => 0x0B,
                        'f' => 0x0C,
                        'b' => {
                            // `\b` is an acceptable range start only
                            // (`[\b-x]` ok, `[\x-\b]` invalid — ng parity)
                            if self.flags.full_unicode() {
                                return Err(self.err("invalid class range"));
                            }
                            0x08
                        }
                        '\\' => 0x5C,
                        'c' => {
                            let cc = self.bump().ok_or_else(|| self.err("\\c at end of class"))?;
                            if !cc.is_ascii_alphabetic() && (self.flags.full_unicode()) {
                                return Err(self.err("invalid escape sequence in regular expression"));
                            }
                            (cc.to_ascii_uppercase() as u32) & 0x1F
                        }
                        _ => {
                            if esc2.is_alphanumeric() && self.flags.full_unicode() {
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

    /// v-mode escape atom (`\\` already consumed). `Set` for the set-forming
    /// escapes (`\\d`, `\\p{…}`, `\\q{…}` — `\\q` legal at any class element
    /// position, ng `inclass`), `Pt` for a single code point.
    fn parse_v_escape(&mut self) -> Result<CP, CompileError> {
        let esc = self
            .bump()
            .ok_or_else(|| self.err("invalid escape sequence in regular expression"))?;
        match esc {
            'd' | 'D' | 'w' | 'W' | 's' | 'S' => {
                let mut cs = ClassBuilder::new(false);
                cs.push_escape_simple(esc, &self.flags);
                Ok(CP::Set(cs))
            }
            'p' | 'P' => {
                let pneg = esc == 'P';
                self.expect('{')?;
                let name = self.parse_prop_name()?;
                self.expect('}')?;
                // properties-of-strings (`\p{RGI_Emoji}` …) exist only under
                // v, only positive (`\P` is unknown — ng parity); they add
                // multi-code-point strings to the class
                if !pneg && self.flags.unicode_sets && sequence_tables::is_sequence_property(&name) {
                    let mut cs = ClassBuilder::new(false);
                    if let Some(seqs) = sequence_tables::sequences(&name) {
                        for s in seqs {
                            cs.push_string(s);
                        }
                    }
                    return Ok(CP::Set(cs));
                }
                let table = uni::unicode_property(&name)
                    .ok_or_else(|| self.err(&format!("unknown unicode property '{name}'")))?;
                let mut cs = ClassBuilder::new(pneg);
                cs.push_ranges(table);
                Ok(CP::Set(cs))
            }
            'q' => {
                self.expect('{')?;
                let mut cs = ClassBuilder::new(false);
                let mut entry: Vec<u32> = Vec::new();
                loop {
                    match self.bump() {
                        None => {
                            return Err(self.err("invalid escape sequence in regular expression"))
                        }
                        Some('}') => {
                            cs.push_string(std::mem::take(&mut entry));
                            break;
                        }
                        Some('|') => cs.push_string(std::mem::take(&mut entry)),
                        Some('\\') => {
                            let inner = self
                                .bump()
                                .ok_or_else(|| {
                                    self.err("invalid escape sequence in regular expression")
                                })?;
                            let cp: u32 = match inner {
                                'u' => self.parse_u_joined()?,
                                'x' => self.parse_hex(2)?,
                                'c' => {
                                    let cc = self.bump().ok_or_else(|| {
                                        self.err(
                                            "invalid escape sequence in regular expression",
                                        )
                                    })?;
                                    if !cc.is_ascii_alphanumeric() {
                                        return Err(self.err(
                                            "invalid escape sequence in regular expression",
                                        ));
                                    }
                                    (cc.to_ascii_lowercase() as u32) & 0x1F
                                }
                                'n' => '\n' as u32,
                                'r' => '\r' as u32,
                                't' => '\t' as u32,
                                'v' => 0x0B,
                                'f' => 0x0C,
                                'b' => 0x08,
                                // any non-alphanumeric escape is a literal
                                // inside `\q{}` (ng get_class_atom default
                                // escape: `\-`, `\&`, `\[`, `\~` …)
                                c if !c.is_alphanumeric() => c as u32,
                                _ => {
                                    return Err(self.err(
                                        "invalid escape sequence in regular expression",
                                    ))
                                }
                            };
                            entry.push(cp);
                        }
                        Some(c) => {
                            // `|` separates entries; `-`, `]`, and the syntax
                            // characters are reserved inside `\q{…}`
                            if matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '/' | '-') {
                                return Err(self.err(
                                    "invalid character in class in regular expression",
                                ));
                            }
                            entry.push(c as u32);
                        }
                    }
                }
                Ok(CP::Set(cs))
            }
            'b' => Ok(CP::Pt(0x08)),
            'n' => Ok(CP::Pt('\n' as u32)),
            'r' => Ok(CP::Pt('\r' as u32)),
            't' => Ok(CP::Pt('\t' as u32)),
            'v' => Ok(CP::Pt(0x0B)),
            'f' => Ok(CP::Pt(0x0C)),
            'x' => Ok(CP::Pt(self.parse_hex(2)?)),
            'u' => Ok(CP::Pt(self.parse_u_joined()?)),
            'c' => {
                let cc = self
                    .bump()
                    .ok_or_else(|| self.err("invalid escape sequence in regular expression"))?;
                if !cc.is_ascii_alphanumeric() {
                    return Err(self.err("invalid escape sequence in regular expression"));
                }
                Ok(CP::Pt((cc.to_ascii_lowercase() as u32) & 0x1F))
            }
            '0' => Ok(CP::Pt(0)),
            c if !c.is_alphanumeric() => Ok(CP::Pt(c as u32)),
            _ => Err(self.err("invalid escape sequence in regular expression")),
        }
    }

    /// one v-mode operand of `&&`/`--` (ng `re_parse_class_set_operand`):
    /// nested class, set escape, or single atom — never `\q`, never a range
    fn parse_v_operand(&mut self) -> Result<ClassBuilder, CompileError> {
        let c = self
            .bump()
            .ok_or_else(|| self.err("invalid character in class in regular expression"))?;
        if c == '[' {
            return self.parse_v_class_body();
        }
        let mut cs = ClassBuilder::new(false);
        if c == '\\' {
            match self.parse_v_escape()? {
                CP::Set(set) => return Ok(set),
                CP::Pt(p) => cs.push_range(p, p),
            }
        } else {
            if matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '/' | '-' | '|') {
                return Err(self.err("invalid character in class in regular expression"));
            }
            if uni::is_double_punctuator(c) && self.peek() == Some(c) {
                return Err(self.err("invalid class set operation in regular expression"));
            }
            cs.push_range(c as u32, c as u32);
        }
        Ok(cs)
    }

    /// the guts of a v-mode class (`[` consumed): ng `re_parse_nested_class`
    /// — union accumulator, first-element-only operator chains, ranges
    /// disabled while an op token is pending, negation materialized at the
    /// end of each (nested) class body
    fn parse_v_class_body(&mut self) -> Result<ClassBuilder, CompileError> {
        let neg = self.eat('^');
        let mut cs = ClassBuilder::new(false);
        let mut first = true;
        loop {
            match self.peek() {
                Some(']') => {
                    self.i += 1;
                    break;
                }
                None => return Err(self.err("unexpected end")),
                Some(_) => {}
            }
            let c = self.bump().unwrap();
            // ng: `*p == '-' && p[1] != ']'` opens a range, EXCEPT the
            // first element followed by `--` (the difference operator)
            let range_dash = self.peek() == Some('-') && self.peek_at(1) != Some(']');
            let ddash_op =
                self.peek() == Some('-') && self.peek_at(1) == Some('-') && first;
            let range_ok = range_dash && !ddash_op;
            if c == '[' {
                let mut sub = self.parse_v_class_body()?;
                cs.union_with(&mut sub);
            } else if c == '\\' {
                match self.parse_v_escape()? {
                    CP::Set(mut set) => {
                        // a lone dash after a set atom cannot form a range
                        // (ng); a first-element `--` stays the op token
                        if range_dash && !(first && self.peek_at(1) == Some('-')) {
                            return Err(self.err("invalid character class range"));
                        }
                        cs.union_with(&mut set);
                    }
                    CP::Pt(lo) => {
                        if range_ok
                            && self.peek() == Some('-')
                            && !matches!(self.peek_at(1), None | Some(']'))
                        {
                            self.i += 1;
                            let hi = self.parse_v_range_end(lo)?;
                            cs.push_range(lo, hi);
                            first = false;
                            continue;
                        }
                        cs.push_range(lo, lo);
                    }
                }
            } else {
                // ClassSetSyntaxCharacter must be escaped (`|` too — ng
                // get_class_atom)
                if matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '/' | '-' | '|') {
                    return Err(self.err("invalid character in class in regular expression"));
                }
                if uni::is_double_punctuator(c) && self.peek() == Some(c) {
                    return Err(self.err("invalid class set operation in regular expression"));
                }
                if range_ok
                    && self.peek() == Some('-')
                    && !matches!(self.peek_at(1), None | Some(']'))
                {
                    self.i += 1;
                    let hi = self.parse_v_range_end(c as u32)?;
                    cs.push_range(c as u32, hi);
                    first = false;
                    continue;
                }
                cs.push_range(c as u32, c as u32);
            }
            // operator chains bind ONLY to a first element that is not a
            // range; `&&&` does not open a chain (next element reads `&&`
            // as a reserved double punctuator -> error)
            if first
                && self.peek() == Some('&')
                && self.peek_at(1) == Some('&')
                && self.peek_at(2) != Some('&')
            {
                loop {
                    if self.peek() == Some(']') {
                        break;
                    } else if self.peek() == Some('&')
                        && self.peek_at(1) == Some('&')
                        && self.peek_at(2) != Some('&')
                    {
                        self.i += 2;
                    } else {
                        return Err(self.err("invalid operation in regular expression"));
                    }
                    let mut op = self.parse_v_operand()?;
                    cs.inter(&mut op);
                }
            } else if first
                && self.peek() == Some('-')
                && self.peek_at(1) == Some('-')
            {
                loop {
                    if self.peek() == Some(']') {
                        break;
                    } else if self.peek() == Some('-') && self.peek_at(1) == Some('-') {
                        self.i += 2;
                    } else {
                        return Err(self.err("invalid operation in regular expression"));
                    }
                    let mut op = self.parse_v_operand()?;
                    cs.sub(&mut op);
                }
            }
            first = false;
        }
        if neg {
            if !cs.strings.is_empty() {
                return Err(self.err(
                    "negated character class with strings in regular expression debugger eval code",
                ));
            }
            // materialize the complement (ng inverts the nested cr before
            // handing the operand to the outer op)
            cs.ranges = uni::complement(&cs.ranges, 0x10FFFF);
        }
        Ok(cs)
    }

    /// the end of a v-mode ClassSetRange (`-` consumed, `lo` parsed): a
    /// single atom or escaped char, never a set (ng parity)
    fn parse_v_range_end(&mut self, lo: u32) -> Result<u32, CompileError> {
        let c2 = self
            .bump()
            .ok_or_else(|| self.err("invalid character class range"))?;
        let hi = if c2 == '\\' {
            match self.parse_v_escape()? {
                CP::Pt(v) => v,
                CP::Set(_) => return Err(self.err("invalid character class range")),
            }
        } else {
            if matches!(c2, '(' | ')' | '[' | ']' | '{' | '}' | '/' | '-' | '|') {
                return Err(self.err("invalid character in class in regular expression"));
            }
            if uni::is_double_punctuator(c2) && self.peek() == Some(c2) {
                return Err(self.err("invalid class set operation in regular expression"));
            }
            c2 as u32
        };
        if hi < lo {
            return Err(self.err("invalid character class range"));
        }
        Ok(hi)
    }

    fn parse_class_v(&mut self) -> Result<Pid, CompileError> {
        self.i += 1; // [
        let mut cs = self.parse_v_class_body()?;
        let set = cs.finish(&self.flags);
        Ok(self.add(NodeKind::Class(Rc::new(set))))
    }
}


/// Accumulates class code-point ranges; materializes `\d \w \s \p{...}` to
/// ranges and applies simple case folding when `i`.
struct ClassBuilder {
    ranges: Vec<(u32, u32)>,
    neg: bool,
    /// multi-code-point strings of a v-mode `\q{}` set (single-code-point
    /// entries live in `ranges`, ng `re_string_add` parity); the empty
    /// string is a legal member (`[\q{}]` matches empty input)
    strings: Vec<Vec<u32>>,
}

/// intersect two merged sorted inclusive range lists
fn intersect_ranges(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// `a \ b` on merged sorted inclusive range lists
fn subtract_ranges(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for &(lo, hi) in a.iter() {
        let mut cur = lo;
        for &(blo, bhi) in b.iter() {
            if bhi < cur {
                continue;
            }
            if blo > hi {
                break;
            }
            if blo > cur {
                out.push((cur, blo - 1));
            }
            cur = bhi.saturating_add(1);
            if cur > hi {
                break;
            }
        }
        if cur <= hi {
            out.push((cur, hi));
        }
    }
    out
}

impl ClassBuilder {
    fn new(neg: bool) -> ClassBuilder {
        ClassBuilder { ranges: Vec::new(), neg, strings: Vec::new() }
    }
    /// ng `re_string_add`: single-code-point strings fold into ranges
    fn push_string(&mut self, entry: Vec<u32>) {
        if entry.len() == 1 {
            self.ranges.push((entry[0], entry[0]));
        } else {
            self.strings.push(entry);
        }
    }
    fn union_with(&mut self, o: &mut ClassBuilder) {
        self.push_ranges(&o.ranges);
        self.strings.append(&mut o.strings);
        uni::merge_ranges(&mut self.ranges);
    }
    fn inter(&mut self, o: &mut ClassBuilder) {
        uni::merge_ranges(&mut self.ranges);
        uni::merge_ranges(&mut o.ranges);
        self.ranges = intersect_ranges(&self.ranges, &o.ranges);
        self.strings.retain(|s| o.strings.iter().any(|t| t == s));
    }
    fn sub(&mut self, o: &mut ClassBuilder) {
        uni::merge_ranges(&mut self.ranges);
        uni::merge_ranges(&mut o.ranges);
        self.ranges = subtract_ranges(&self.ranges, &o.ranges);
        self.strings.retain(|s| !o.strings.iter().any(|t| t == s));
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
                if flags.full_unicode() {
                    self.push_ranges(uni::unicode_property("Nd").unwrap_or(&[]));
                } else {
                    self.push_range('0' as u32, '9' as u32);
                }
            }
            'D' => {
                if flags.full_unicode() {
                    self.push_ranges(uni::unicode_property("Nd").unwrap_or(&[]));
                } else {
                    self.push_range('0' as u32, '9' as u32);
                }
                self.neg ^= true;
            }
            'w' => {
                if flags.full_unicode() {
                    self.push_ranges(uni::word_ranges());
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
                if flags.full_unicode() {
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
            uni::canon_fold_ranges(&mut self.ranges, flags.full_unicode());
            uni::merge_ranges(&mut self.ranges);
        }
        let ranges = if self.neg {
            uni::complement(&self.ranges, 0x10FFFF)
        } else {
            self.ranges
        };
        let mut strings: Vec<Box<[u32]>> =
            self.strings.into_iter().map(|v| v.into_boxed_slice()).collect();
        if flags.ignore_case {
            for s in strings.iter_mut() {
                for cp in s.iter_mut() {
                    *cp = uni::canonicalize(*cp, flags.full_unicode());
                }
            }
        }
        // ng `re_match_string_set`: LONGEST string first
        strings.sort_by(|a, b| b.len().cmp(&a.len()));
        ClassSet { ranges, neg: false, ci: flags.ignore_case, strings }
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
        // forward `\k<name>` references resolve now that every group is
        // declared (`\k<a>(?<a>x)` is legal; an unresolved name throws)
        for (pid, name) in std::mem::take(&mut p.pending_named) {
            match p.names.iter().position(|x| x.as_deref() == Some(name.as_str())) {
                Some(idx) if idx >= 1 => {
                    let ci = match p.nodes[pid as usize].kind {
                        NodeKind::Backref(n) => n & CI_FLAG,
                        _ => 0,
                    };
                    p.nodes[pid as usize].kind = NodeKind::Backref(idx as u32 | ci);
                }
                _ => return Err(p.err(&format!("group name not defined: '{name}'"))),
            }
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
                if self.flags.full_unicode() && pos < input.len() {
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
        // a locally case-insensitive literal disqualifies the flat scan
        NodeKind::Char(c) if c & CI_FLAG != 0 => false,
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
    LoopGo { id: u32, count: u32, prev_pos: usize, snap: Rc<Caps> },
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
        if self.flags.full_unicode() && (0xD800..=0xDBFF).contains(&u) {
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
                        RestItem::LoopGo { id, count, prev_pos, snap } => {
                            let (id, count, prev_pos) = (*id, *count, *prev_pos);
                            let snap = snap.clone();
                            return self.loop_go(id, count, prev_pos, pos, next.clone(), caps, snap);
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
                let ic = c & CI_FLAG != 0;
                if self.ch_eq(cp, c & !CI_FLAG, ic) {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Class(cs) => {
                // v-mode string sets: matched before the char ranges,
                // LONGEST first (ng `re_match_string_set`)
                if !cs.strings.is_empty() {
                    if let Some(w) = cs.has_str(pos, self.input, self.flags.ignore_case) {
                        return self.run(rest, pos + w, caps);
                    }
                }
                // the set was folded by `ClassBuilder::finish` at PARSE time
                // with the live modifier state — reading the global `i` flag
                // here would leak case folding into `(?-i:…)` groups
                let (cp, w) = self.cp_at(pos)?;
                // parse-time `ci`: also canonicalize the INPUT so full case
                // folds hit (`\u017F` -> `s` in `[a-z]/i`, ng parity); the
                // baked bit keeps `(?-i:[a-z])/i` strict
                let hit = cs.has(cp)
                    || (cs.ci && cs.has(uni::canonicalize(cp, self.flags.full_unicode())));
                if hit {
                    self.run(rest, pos + w, caps)
                } else {
                    None
                }
            }
            NodeKind::Any(dot_all) => {
                let (cp, w) = self.cp_at(pos)?;
                if *dot_all || !uni::is_line_terminator(cp) {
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
            NodeKind::Loop { body, min, max, greedy, resets } => {
                let (body, min, max, greedy, resets) = (*body, *min, *max, *greedy, *resets);
                // captures whose Capt nodes live inside the quantified body
                // belong to the loop (ng-pinned): cleared at entry — a loop
                // that runs zero times leaves them unset — reset again at
                // every further iteration entry, and an iteration that ends
                // taking nothing rolls them back to the pre-iteration state
                // ("ab".match(/(a)(b?)*/)[1] === "b", ng / V8)
                let mut caps0 = caps;
                if resets {
                    self.reset_loop_caps(body, &mut caps0);
                }
                let snap0 = Rc::new(caps0.clone());
                if greedy {
                    if max >= 1 {
                        let mk1 = Rest::More(Rc::new((RestItem::LoopGo { id, count: 1, prev_pos: pos, snap: snap0.clone() }, rest.clone())));
                        if let Some(r) = self.m(body, mk1, pos, caps0.clone()) {
                            return Some(r);
                        }
                    }
                    if min == 0 {
                        return self.run(rest, pos, caps0);
                    }
                    None
                } else {
                    if min == 0 {
                        if let Some(r) = self.run(rest.clone(), pos, caps0.clone()) {
                            return Some(r);
                        }
                    }
                    let mk1 = Rest::More(Rc::new((RestItem::LoopGo { id, count: 1, prev_pos: pos, snap: snap0 }, rest)));
                    self.m(body, mk1, pos, caps0.clone())
                }
            }
            NodeKind::Backref(raw) => {
                let n = (raw & !CI_FLAG) as usize;
                let ic = raw & CI_FLAG != 0;
                let (s, e) = match caps.get(n).copied().flatten() {
                    Some(se) => se,
                    None => return self.run(rest, pos, caps), // unset ⇒ empty
                };
                let w = e - s;
                if self.slice_eq(s, pos, w, ic) {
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

    /// Unset every capture group whose `Capt` node lives inside `root`
    /// (the quantified body of a loop). Does not descend into a nested
    /// loop's body boundaries — V8 resets per-loop, and a nested loop's
    /// entry clears its own captures anyway.
    fn reset_loop_caps(&self, root: u32, caps: &mut Caps) {
        match &self.nodes[root as usize].kind {
            NodeKind::Capt { idx, body } => {
                if *idx != u32::MAX && (*idx as usize) < caps.len() {
                    caps[*idx as usize] = None;
                }
                self.reset_loop_caps(*body, caps);
            }
            NodeKind::Concat(v) | NodeKind::Alt(v) => {
                for &n in v {
                    self.reset_loop_caps(n, caps);
                }
            }
            NodeKind::Look { body, .. } => self.reset_loop_caps(*body, caps),
            // a nested loop owns its own entry reset; the groups around it
            // (Capt(idx, Capt(inner))) still belong to the OUTER loop
            NodeKind::Loop { body, .. } => self.reset_loop_caps(*body, caps),
            _ => {}
        }
    }

    fn loop_go(
        &mut self,
        loop_id: u32,
        count: u32,
        prev_pos: usize,
        pos: usize,
        rest: Rest,
        caps: Caps,
        snap: Rc<Caps>,
    ) -> Option<(usize, Caps)> {
        if !self.tick() {
            return None;
        }
        let (body, min, max, greedy, resets) = match &self.nodes[loop_id as usize].kind {
            NodeKind::Loop { body, min, max, greedy, resets } => (*body, *min, *max, *greedy, *resets),
            _ => unreachable!(),
        };
        let zero_width = pos == prev_pos;
        let can_more = count < max && !zero_width;
        // an iteration that consumed nothing commits nothing: on exit its
        // capture writes roll back to the pre-iteration snapshot
        let exit_caps = if zero_width && resets { (*snap).clone() } else { caps.clone() };
        if greedy {
            if can_more {
                let mut next_caps = caps.clone();
                if resets {
                    self.reset_loop_caps(body, &mut next_caps);
                }
                let snap = Rc::new(caps);
                let r = Rc::new((RestItem::LoopGo { id: loop_id, count: count + 1, prev_pos: pos, snap }, rest.clone()));
                if let Some(res) = self.m(body, Rest::More(r), pos, next_caps) {
                    return Some(res);
                }
            }
            if count >= min {
                return self.run(rest, pos, exit_caps);
            }
            None
        } else {
            if count >= min {
                if let Some(res) = self.run(rest.clone(), pos, exit_caps.clone()) {
                    return Some(res);
                }
            }
            if can_more {
                let mut next_caps = caps.clone();
                if resets {
                    self.reset_loop_caps(body, &mut next_caps);
                }
                let snap = Rc::new(caps);
                let r = Rc::new((RestItem::LoopGo { id: loop_id, count: count + 1, prev_pos: pos, snap }, rest));
                return self.m(body, Rest::More(r), pos, next_caps);
            }
            None
        }
    }

    fn ch_eq(&self, a: u32, b: u32, ic: bool) -> bool {
        a == b || (ic && uni::canonicalize(a, self.flags.full_unicode()) == uni::canonicalize(b, self.flags.full_unicode()))
    }

    fn slice_eq(&self, s: usize, at: usize, w: usize, ic: bool) -> bool {
        if at + w > self.input.len() || s + w > self.input.len() {
            return false;
        }
        for j in 0..w {
            let a = self.input[s + j] as u32;
            let b = self.input[at + j] as u32;
            if a != b && !(ic && uni::canonicalize(a, self.flags.full_unicode()) == uni::canonicalize(b, self.flags.full_unicode())) {
                return false;
            }
        }
        true
    }

    fn anchor(&self, t: u8, pos: usize) -> bool {
        let multiline = t & ML_FLAG != 0;
        match t & 3 {
            0 => pos == 0 || (multiline && pos < self.input.len() && uni::is_line_terminator(self.input[pos - 1] as u32)),
            1 => {
                pos == self.input.len()
                    || (multiline && pos < self.input.len() && uni::is_line_terminator(self.input[pos] as u32))
            }
            2 => self.is_word_at(pos) != self.is_word_at(pos.saturating_sub(1)) || (pos == 0 && self.is_word_at(0)),
            _ => self.is_word_at(pos.saturating_sub(1)) == self.is_word_at(pos),
        }
    }

    fn is_word_at(&self, pos: usize) -> bool {
        pos < self.input.len() && {
            let cp = self.input[pos] as u32;
            if self.flags.full_unicode() {
                uni::is_word_unicode(cp)
            } else {
                uni::is_word_ascii(cp)
            }
        }
    }
}
