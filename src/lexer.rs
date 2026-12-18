//! Lexer: source -> token stream (eager tokenize-ahead).
//!
//! ASI: every token carries `lf` (line terminator seen immediately before it).
//! Regex vs divide: `/` lexes as a regexp only when the previous token makes a
//! regex legal (punctuation, or keyword other than this/super/null/true/false);
//! never after ident / number / string / template-tail / `)` / `]` / `++` / `--`.
//! BigInt: the AST has no BigIntLiteral; `12n` lexes to `Str("12n")` and the
//! parser emits `Expr::Str("12n")` (Number fallback recoverable by stripping
//! the trailing `n` and calling `crate::number::parse`; documented in parser).

use crate::ast::Loc;
use crate::error::{JsError, JsResult};
use crate::token::{BinOpTok, Keyword, Token, TokenKind};
use std::rc::Rc;

/// Tokenize a full source into tokens (contract used by the parser).
pub fn tokenize(src: &str) -> JsResult<Vec<Token>> {
    Lexer { s: src.as_bytes(), i: 0, line: 1, col: 1, lf: false, toks: Vec::new(), start_line: 1, start_col: 1, start_i: 0, start_escaped: false,
            str_strict_bad: false, tmpl_head: true, interp: 0, brace_depth: 0, brace_stack: Vec::new() }.run()
}

/// Blank out a leading shebang (`#!…`, spec A.1): the whole rest of the
/// first line becomes spaces — length-preserving, so spans, line numbers
/// and the active-source text stay byte-exact. Only position 0 qualifies;
/// `; #!` later stays a private-name syntax error, and `Function("#!\n…")`
/// bodies (wrapped off position 0 upstream) keep throwing.
pub fn blank_hashbang(src: &str) -> Option<String> {
    if !src.starts_with("#!") {
        return None;
    }
    let end = src.find(['\n', '\r', '\u{2028}', '\u{2029}']).unwrap_or(src.len());
    let mut b = String::with_capacity(src.len());
    b.push_str(&" ".repeat(end));
    b.push_str(&src[end..]);
    Some(b)
}

pub fn keyword_of(s: &str) -> Option<Keyword> {
    Keyword::from_ident(s)
}

/// True when a `/` seen after token kind `k` starts a regex literal.
fn regex_allowed(k: &TokenKind) -> bool {
    match k {
        TokenKind::Ident(_)
        | TokenKind::Number(_)
        | TokenKind::Str(_)
        | TokenKind::RegExp(_, _)
        | TokenKind::Template { tail: true, .. }
        | TokenKind::PrivateName(_)
        | TokenKind::RParen
        | TokenKind::RBracket
        | TokenKind::Inc
        | TokenKind::Dec => false,
        TokenKind::Keyword(kw) => !matches!(
            kw,
            Keyword::This | Keyword::Super | Keyword::Null | Keyword::True | Keyword::False
        ),
        _ => true,
    }
}

struct Lexer<'a> {
    s: &'a [u8],
    i: usize,
    line: u32,
    col: u32,
    lf: bool,
    toks: Vec<Token>,
    start_line: u32,
    start_col: u32,
    start_i: usize,
    /// identifier text for the token about to be emitted carried a `\u` escape
    start_escaped: bool,
    /// the string literal being scanned contains a Annex B legacy octal
    /// escape (`\1`..`\7`, `\0`+digit) or a NonEscapeCharacter `\8`/`\9`:
    /// legal sloppy, SyntaxError under strict (the PARSER enforces — strict
    /// is only known at directive-prologue time)
    str_strict_bad: bool,
    /// next template chunk starts a literal (head:true)
    tmpl_head: bool,
    /// number of open `${ ... }` interpolations (nesting-aware)
    interp: u32,
    /// `{` depth of ordinary blocks inside the current interpolation
    /// saved outer brace depths at each open `${` (restored when it closes)
    brace_stack: Vec<usize>,
    brace_depth: usize,
}

#[inline]
fn is_id_start(c: u8) -> bool {
    c == b'_' || c == b'$' || c.is_ascii_alphabetic()
}
#[inline]
fn is_id_part(c: u8) -> bool {
    is_id_start(c) || c.is_ascii_digit()
}
#[inline]
fn is_line_terminator(b: u8) -> bool {
    b == b'\n'
}
/// U+2028 LINE SEPARATOR / U+2029 PARAGRAPH SEPARATOR (spec
/// LineTerminator, ES2019+): terminate tokens and drive ASI; raw they are
/// legal inside string and template literals but not inside comments or
/// regex literals.
#[inline]
fn is_line_sep_at(s: &[u8], i: usize) -> bool {
    s.len() >= i + 3 && s[i] == 0xE2 && s[i + 1] == 0x80 && (s[i + 2] == 0xA8 || s[i + 2] == 0xA9)
}
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | 0x0b | 0x0c | 0x0d | 0xa0)
}
/// Non-ASCII Unicode whitespace the byte classifier cannot see: NBSP, the
/// Zs block (U+2000..U+200A, U+202F, U+205F, U+3000), Ogham space and
/// ZWNBSP (U+FEFF). (spec WhiteSpace, ES 12.2)
#[inline]
fn cp_nonascii_ws(cp: u32) -> bool {
    matches!(cp, 0xA0 | 0x1680 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000 | 0xFEFF)
        || cp == 0x2028
        || cp == 0x2029
}

impl<'a> Lexer<'a> {
    #[inline]
    fn ch(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    #[inline]
    fn at(&self, off: usize) -> Option<u8> {
        self.s.get(self.i + off).copied()
    }
    #[inline]
    fn bump(&mut self) -> u8 {
        let b = self.s[self.i];
        self.i += 1;
        if b == b'\n' || b == b'\r' {
            self.line += 1;
            self.col = 1;
            self.lf = true;
        } else {
            self.col += 1;
        }
        b
    }
    /// U+2028/U+2029 occupy 3 bytes and ARE line terminators (spec
    /// §11.3): they set the ASI flag and count as a new line
    #[inline]
    fn at_line_sep(&self) -> bool {
        self.i + 2 < self.s.len()
            && self.s[self.i] == 0xE2
            && self.s[self.i + 1] == 0x80
            && (self.s[self.i + 2] == 0xA8 || self.s[self.i + 2] == 0xA9)
    }
    #[inline]
    fn bump_line_sep(&mut self) {
        self.i += 3;
        self.line += 1;
        self.col = 1;
        self.lf = true;
    }
    #[inline]
    fn mk(&mut self, kind: TokenKind) {
        let escaped = self.start_escaped;
        self.start_escaped = false;
        let sbad = std::mem::replace(&mut self.str_strict_bad, false);
        self.toks.push(Token {
            kind,
            loc: Loc { line: self.start_line, col: self.start_col },
            lf: self.lf,
            escaped,
            octal: false,
            str_strict_bad: sbad,
            start: self.start_i as u32,
            end: self.i as u32,
        });
        self.lf = false;
    }
    fn err(&self, m: &str) -> JsError {
        JsError::syntax(m, Loc { line: self.start_line, col: self.start_col })
    }

    fn run(mut self) -> JsResult<Vec<Token>> {
        loop {
            self.skip_trivia()?;
            self.start_line = self.line;
            self.start_col = self.col;
            self.start_i = self.i;
            let b = match self.ch() {
                None => break,
                Some(b) => b,
            };
            if self.at_line_sep() {
                // unreachable: skip_trivia consumes them; belt for the match
                self.bump_line_sep();
                continue;
            }
            if is_id_start(b) || b >= 0x80 || b == b'\\' {
                self.identifier()?;
            } else if b.is_ascii_digit() || (b == b'.' && matches!(self.at(1), Some(d) if d.is_ascii_digit())) {
                self.number()?;
            } else if b == b'"' || b == b'\'' {
                self.quoted(b)?;
            } else if b == b'`' {
                self.tmpl_head = true;
                self.bump();
                self.template_chunk()?;
            } else if b == b'/' {
                if self.toks.last().map_or(true, |t| regex_allowed(&t.kind)) {
                    self.regex()?;
                } else if self.at(1) == Some(b'=') {
                    self.bump();
                    self.bump();
                    self.mk(TokenKind::OpAssign(crate::ast::AssignOp::Div));
                } else {
                    self.bump();
                    self.mk(TokenKind::Bin(BinOpTok::Div));
                }
            } else {
                self.punct()?;
            }
        }
        self.start_line = self.line;
        self.start_col = self.col;
        self.start_i = self.i;
        self.mk(TokenKind::EOF);
        Ok(self.toks)
    }

    fn skip_trivia(&mut self) -> JsResult<()> {
        loop {
            if self.at_line_sep() {
                // U+2028/2029: trivia + ASI flag (spec LineTerminator)
                self.bump_line_sep();
                continue;
            }
            match self.ch() {
                Some(b) if is_space(b) || is_line_terminator(b) => {
                    self.bump();
                }
                Some(b) if b >= 0x80 => {
                    // multi-byte WhiteSpace: NBSP (C2 A0), Zs block, ZWNBSP
                    let (cp, l) = self.utf8_char()?;
                    if cp_nonascii_ws(cp) {
                        for _ in 0..l {
                            self.bump();
                        }
                        continue;
                    }
                    return Ok(());
                }
                Some(b'/') if self.at(1) == Some(b'/') => {
                    while let Some(c) = self.ch() {
                        if is_line_terminator(c) || self.at_line_sep() {
                            break;
                        }
                        self.bump();
                    }
                }
                Some(b'/') if self.at(1) == Some(b'*') => {
                    let sl = self.line;
                    let sc = self.col;
                    self.bump();
                    self.bump();
                    loop {
                        match self.ch() {
                            None => return Err(JsError::syntax("unterminated comment", Loc { line: sl, col: sc })),
                            Some(b'*') if self.at(1) == Some(b'/') => {
                                self.bump();
                                self.bump();
                                break;
                            }
                            Some(_) => {
                                self.bump();
                            }
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn identifier(&mut self) -> JsResult<()> {
        // IdentifierName with UnicodeEscapeSequences (spec 12.6.2): `\u{6F}`
        // is a legal start/part char; an escaped keyword is an identifier,
        // not a keyword (`\u0069f` ≠ `if`).
        let mut out: Vec<u16> = Vec::new();
        let mut escaped = false;
        match self.ch() {
            Some(b'\\') => {
                self.bump();
                escaped = true;
                let cp = self.ident_escape()?;
                push_cp(&mut out, cp);
            }
            Some(b) if b >= 0x80 => {
                let (cp, l) = self.utf8_char()?;
                for _ in 0..l {
                    self.bump();
                }
                push_cp(&mut out, cp);
            }
            Some(b) if is_id_start(b) => {
                out.push(self.bump() as u16);
            }
            _ => return Err(self.err("invalid identifier start")),
        }
        while let Some(b) = self.ch() {
            if b == b'\\' {
                self.bump();
                escaped = true;
                let cp = self.ident_escape()?;
                push_cp(&mut out, cp);
            } else if is_id_part(b) {
                out.push(self.bump() as u16);
            } else if b >= 0x80 {
                let (cp, l) = self.utf8_char()?;
                // non-ASCII WhiteSpace ends the identifier (it is trivia,
                // not an IdentifierPart): `abc<NBSP>def` is two identifiers
                if cp_nonascii_ws(cp) {
                    break;
                }
                for _ in 0..l {
                    self.bump();
                }
                push_cp(&mut out, cp);
            } else {
                break;
            }
        }
        let text = String::from_utf16_lossy(&out);
        self.finish_ident(&text, escaped);
        Ok(())
    }

    /// An escaped spelling resolves to the SAME token class as the plain
    /// word (spec 12.2.2.1): `\u0069f` is `if`, `g\u0065t` is `get`. The
    /// `escaped` flag then drives position-sensitive rules in the parser —
    /// a marker (`static m()`, `get x(){}`… ) requires an UNescaped keyword
    /// (node-verified: `class C { g\u0065t x(){} }` is a field named `get`,
    /// the ASI tests' `g\u0065t\n a(){}` two-field shape proves it), while
    /// binding/shorthand positions reject keywords by reservedness+strictness
    /// regardless of escaping.
    fn finish_ident(&mut self, text: &str, escaped: bool) {
        self.start_escaped = escaped;
        match Keyword::from_ident(text) {
            Some(kw) => self.mk(TokenKind::Keyword(kw)),
            None => {
                let atom = crate::value::Atom(Rc::from(text));
                self.mk(TokenKind::Ident(atom));
            }
        }
    }

    /// One `\uXXXX` / `\u{...}` identifier escape (spec 12.6.2.1): only
    /// these two forms are legal in identifiers; pos is past the backslash.
    fn ident_escape(&mut self) -> JsResult<u32> {
        if self.ch() != Some(b'u') {
            return Err(self.err("invalid identifier escape"));
        }
        let cp = self.ident_escape_inner()?;
        // `#` (U+0023) is in neither IdentifierStart nor IdentifierPart, so
        // the escaped-pound spellings `\#x` / `\u0023x` / `#\u0023x` are
        // SyntaxError — the pound of a PrivateName may never be escaped
        // (`#\u0078` stays legal: escaping the NAME is fine).
        if cp == 0x23 {
            return Err(self.err("invalid identifier escape"));
        }
        Ok(cp)
    }

    fn ident_escape_inner(&mut self) -> JsResult<u32> {
        self.bump();
        if self.ch() == Some(b'{') {
            self.bump();
            let mut v: u32 = 0;
            let mut n = 0u32;
            while self.ch() != Some(b'}') {
                let c = match self.ch() {
                    None => return Err(self.err("invalid identifier escape")),
                    Some(c) => self.bump(),
                };
                v = v * 16 + (c as char).to_digit(16).ok_or_else(|| self.err("invalid hex in \\u{}"))?;
                n += 1;
                if n > 6 || v > 0x10FFFF {
                    return Err(self.err("invalid code point in \\u{}"));
                }
            }
            if n == 0 {
                return Err(self.err("invalid \\u{} escape"));
            }
            self.bump(); // }
            Ok(v)
        } else {
            self.hex_digits(4)
        }
    }

    fn number(&mut self) -> JsResult<()> {
        let start = self.i;
        // spec 12.9.4 NumericLiteral (+ Annex B LegacyOctalIntegerLiteral):
        // `0`-prefixed non-radix forms carry an `octal` flag — legal sloppy
        // (`010` → 8), SyntaxError under strict (parser enforces); leading
        // zeros forbid separators, dots, exponents and `n` suffixes.
        let mut octal = false;
        let mut radix: Option<u32> = None;
        if self.ch() == Some(b'0') {
            match self.at(1).map(|c| c | 0x20) {
                Some(b'x') => {
                    self.bump();
                    self.bump();
                    radix = Some(16);
                    self.scan_digits(16)?;
                    // radix literals end here: `e` is a *digit* inside them
                }
                Some(b'o') => {
                    self.bump();
                    self.bump();
                    radix = Some(8);
                    self.scan_digits(8)?;
                }
                Some(b'b') => {
                    self.bump();
                    self.bump();
                    radix = Some(2);
                    self.scan_digits(2)?;
                }
                _ => octal = self.leading_zero()?,
            }
        } else if self.ch() == Some(b'.') {
            self.frac_exp_tail();
        } else {
            // nonzero-led integer digits, then optional fraction/exponent
            while let Some(b) = self.ch() {
                if b.is_ascii_digit() || b == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
            self.frac_exp_tail();
        }
        let bigint = self.ch() == Some(b'n') && self.at(1) != Some(b'_')
            && !matches!(self.at(1), Some(c) if is_id_start(c));
        if bigint {
            self.bump();
        } else {
            // quickjs: an identifier glued to a number literal (`123bcd`) is
            // an "invalid number literal" SyntaxError at the token's start.
            // U+2028/2029 are line terminators, not glue.
            if !self.at_line_sep() && matches!(self.ch(), Some(c) if is_id_part(c) || (c >= 0x80 && !matches!(self.utf8_char(), Ok((cp, _)) if cp_nonascii_ws(cp)))) {
                return Err(self.err("invalid number literal"));
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("invalid utf-8 in number"))?;
        if bigint {
            // BigInt: no BigIntLiteral in ast -> Str with trailing 'n'.
            // a leading zero may not prefix a decimal BigInt literal
            // (`010n`, `08n` ERR; `0n`, `0xFFn`, `0b1_0n` legal)
            let body = &text[..text.len() - 1];
            if body.starts_with('0') && body.as_bytes().get(1).map_or(false, |c| c.is_ascii_digit()) {
                return Err(self.err("invalid number literal"));
            }
            self.validate_separators(text, radix)?;
            self.mk(TokenKind::Str(Rc::from(text)));
        } else {
            self.validate_separators(text, radix)?;
            self.mk(TokenKind::Number(parse_radix_literal(text)));
            if octal {
                if let Some(t) = self.toks.last_mut() {
                    t.octal = true;
                }
            }
        }
        Ok(())
    }

    /// NumericLiteralSeparator `_` is legal only between two digits (spec
    /// 12.9.4): never leading, trailing, doubled, next to `.`, `e`, a sign,
    /// or a radix prefix. In radix literals the digit alphabet widens
    /// (`0xe_e` — `e` is a hex digit).
    fn validate_separators(&self, text: &str, radix: Option<u32>) -> JsResult<()> {
        let b = text.as_bytes();
        let is_dig = |c: u8| -> bool {
            match radix {
                Some(r) => digit_value(c).map_or(false, |d| d < r),
                None => c.is_ascii_digit(),
            }
        };
        for (idx, c) in b.iter().enumerate() {
            if *c == b'_' {
                let prev_ok = idx > 0 && is_dig(b[idx - 1]);
                let next_ok = idx + 1 < b.len() && is_dig(b[idx + 1]);
                if !prev_ok || !next_ok {
                    return Err(self.err("invalid number literal"));
                }
            }
        }
        Ok(())
    }

    /// `0`-led integer scan (Annex B): consumes the leading `0` and its
    /// digit run (separators forbidden inside), then any fraction/exponent.
    /// Returns the strict-mode `octal` flag: any digit after the leading
    /// `0` (`010`, `08`, `012345678`) makes the literal zero-led.
    fn leading_zero(&mut self) -> JsResult<bool> {
        self.bump(); // '0'
        let mut digits = String::new();
        let mut all_octal = true;
        while let Some(b) = self.ch() {
            if b.is_ascii_digit() {
                if b > b'7' {
                    all_octal = false;
                }
                digits.push(b as char);
                self.bump();
            } else {
                // `_` must never sit in a zero-led integer (`0_1`, `01_0`);
                // glued identifier check rejects it as `invalid number`
                break;
            }
        }
        if digits.is_empty() {
            self.frac_exp_tail();
            return Ok(false);
        }
        if all_octal {
            // LegacyOctalIntegerLiteral stands alone: no fraction, no
            // exponent, no `n` (`01.5`/`01e5`/`010n` are ERR even sloppy)
            if matches!(self.ch(), Some(b'.') | Some(b'e') | Some(b'E')) {
                return Err(self.err("invalid number literal"));
            }
        }
        self.frac_exp_tail();
        Ok(true)
    }

    /// `.digits` fraction + optional exponent, shared by all decimal scans.
    fn frac_exp_tail(&mut self) {
        if self.ch() == Some(b'.') {
            self.bump();
            while let Some(b) = self.ch() {
                if b.is_ascii_digit() || b == b'_' {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if matches!(self.ch(), Some(b'e') | Some(b'E')) {
            // only an exponent if a digit follows (sign allowed)
            let mut j = self.i + 1;
            if matches!(self.at(1), Some(b'+') | Some(b'-')) {
                j += 1;
            }
            if matches!(self.s.get(j), Some(d) if d.is_ascii_digit()) {
                self.bump();
                if matches!(self.ch(), Some(b'+') | Some(b'-')) {
                    self.bump();
                }
                while let Some(b) = self.ch() {
                    if b.is_ascii_digit() || b == b'_' {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn scan_digits(&mut self, radix: u32) -> JsResult<()> {
        // digit_value: 0-9/a-f/A-F only; a digit belongs to radix r iff its
        // value is < r. (The old range check b'0'..=b'0'+radix-1 leaked the
        // ASCII punctuation `:;<=>?` into radix-16 scans.)
        let mut any = false;
        while let Some(b) = self.ch() {
            if b == b'_' {
                self.bump();
            } else if digit_value(b).map_or(false, |d| d < radix) {
                any = true;
                self.bump();
            } else {
                break;
            }
        }
        if !any {
            return Err(self.err("invalid number literal"));
        }
        Ok(())
    }

    fn quoted(&mut self, quote: u8) -> JsResult<()> {
        self.bump();
        let mut out: Vec<u16> = Vec::new();
        loop {
            let b = match self.ch() {
                None => return Err(self.err("unterminated string literal")),
                Some(b) => b,
            };
            if b == quote {
                self.bump();
                break;
            }
            if b == b'\n' {
                return Err(self.err("unterminated string literal"));
            }
            if b == b'\\' {
                self.bump();
                self.escape_into(&mut out, false)?;
            } else if b < 0x80 {
                out.push(b as u16);
                self.bump();
            } else {
                let (cp, len) = self.utf8_char()?;
                for _ in 0..len {
                    self.bump();
                }
                push_cp(&mut out, cp);
            }
        }
        self.mk(TokenKind::Str(Rc::from(String::from_utf16_lossy(&out).as_str())));
        Ok(())
    }

    /// Consume one escape (backslash already eaten). `template` mode applies
    /// the stricter TemplateCharacter rules: no legacy octal (`\0`+digit or
    /// `\0NN`), and `\8`/`\9` have no cooked value — an error marks the
    /// chunk's cooked as missing (untagged ⇒ SyntaxError, tagged ⇒ runtime
    /// TypeError, spec 12.8.6 / AnnexB exclusions, node-pinned).
    fn escape_into(&mut self, out: &mut Vec<u16>, template: bool) -> JsResult<()> {
        let b = match self.ch() {
            None => return Err(self.err("unterminated escape sequence")),
            Some(b) => b,
        };
        self.bump();
        match b {
            b'n' => out.push(b'\n' as u16),
            b'r' => out.push(b'\r' as u16),
            b't' => out.push(b'\t' as u16),
            b'b' => out.push(0x08),
            b'f' => out.push(0x0c),
            b'v' => out.push(0x0b),
            b'x' => {
                let v = self.hex_digits(2)?;
                out.push(v as u16);
            }
            b'u' => {
                if self.ch() == Some(b'{') {
                    self.bump();
                    let mut v: u32 = 0;
                    let mut n = 0u32;
                    while self.ch() != Some(b'}') {
                        let c = self.bump();
                        if c >= 0x80 {
                            return Err(self.err("invalid code point escape"));
                        }
                        v = v * 16 + (c as char).to_digit(16).ok_or_else(|| self.err("invalid hex in \\u{}"))?;
                        n += 1;
                        if n > 6 || v > 0x10FFFF {
                            return Err(self.err("invalid code point in \\u{}"));
                        }
                    }
                    if n == 0 {
                        return Err(self.err("invalid \\u{} escape"));
                    }
                    self.bump(); // }
                    push_cp(out, v);
                } else {
                    let v = self.hex_digits(4)?;
                    push_cp(out, v);
                }
            }
            b'\r' => {
                if self.ch() == Some(b'\n') {
                    self.bump();
                }
                // line continuation: nothing emitted
            }
            b'\n' => {}
            b'0'..=b'7' => {
                if template {
                    // templates have no legacy octal: `\0` alone is the NULL
                    // character, `\0`+digit and `\1..7` are invalid escapes
                    // (consume the trailing digit so the scan resumes after it)
                    if b != b'0' {
                        return Err(self.err("invalid escape sequence in template"));
                    }
                    if matches!(self.ch(), Some(b'0'..=b'9')) {
                        self.bump();
                        return Err(self.err("invalid escape sequence in template"));
                    }
                    out.push(0);
                    return Ok(());
                }
                // legacy octal escape
                // spec StrictLegacyOctalEscapeSequence: `\0` ALONE is the
                // NULL character and stays legal in strict mode; `\1`..`\7`
                // or `\0`+digit is flagged strict-illegal
                if b != b'0' || matches!(self.ch(), Some(b'0'..=b'9')) {
                    self.str_strict_bad = true;
                }
                let mut v: u32 = (b - b'0') as u32;
                while v < 0o400 {
                    match self.ch() {
                        Some(d @ b'0'..=b'7') => {
                            if v > 0o37 {
                                break;
                            }
                            self.bump();
                            v = v * 8 + (d - b'0') as u32;
                        }
                        _ => break,
                    }
                }
                out.push((v & 0xFF) as u16);
            }
            b'8' | b'9' => {
                if template {
                    // no cooked value for `\8` / `\9` in a template literal
                    return Err(self.err("invalid escape sequence in template"));
                }
                // StrictNonEscapeCharacter: `\8`/`\9` are NonEscapeCharacters
                // (identity escape) in sloppy strings, SyntaxError in strict
                self.str_strict_bad = true;
                out.push(b as u16);
            }
            c if c >= 0x80 => {
                // multi-byte line continuation or identity
                if c == 0xE2 && self.at(1) == Some(0x80) && matches!(self.at(2), Some(0xa8) | Some(0xa9)) {
                    self.bump();
                    self.bump();
                } else {
                    let (cp, len) = self.utf8_char_at(c)?;
                    for _ in 0..len {
                        self.bump();
                    }
                    push_cp(out, cp);
                }
            }
            c => out.push(c as u16),
        }
        Ok(())
    }

    fn hex_digits(&mut self, n: usize) -> JsResult<u32> {
        let mut v: u32 = 0;
        for _ in 0..n {
            let c = self.bump();
            if c >= 0x80 {
                return Err(self.err("invalid hex escape"));
            }
            v = v * 16 + (c as char).to_digit(16).ok_or_else(|| self.err("invalid hex escape"))?;
        }
        Ok(v)
    }

    fn utf8_char(&self) -> JsResult<(u32, usize)> {
        self.utf8_char_at(self.ch().unwrap_or(0))
    }
    fn utf8_char_at(&self, b0: u8) -> JsResult<(u32, usize)> {
        let len = utf8_len(b0);
        if self.i + len > self.s.len() {
            return Err(self.err("invalid utf-8"));
        }
        let cp = match len {
            1 => b0 as u32,
            2 => ((b0 & 0x1f) as u32) << 6 | (self.at(1).unwrap() & 0x3f) as u32,
            3 => ((b0 & 0x0f) as u32) << 12 | ((self.at(1).unwrap() & 0x3f) as u32) << 6 | (self.at(2).unwrap() & 0x3f) as u32,
            _ => ((b0 & 0x07) as u32) << 18 | ((self.at(1).unwrap() & 0x3f) as u32) << 12 | ((self.at(2).unwrap() & 0x3f) as u32) << 6 | (self.at(3).unwrap() & 0x3f) as u32,
        };
        Ok((cp, len))
    }

    /// Reads one template chunk; backtick (open) already consumed. Emits a
    /// Template token; on `${` switches into interpolation mode.
    fn template_chunk(&mut self) -> JsResult<()> {
        let mut raw: Vec<u8> = Vec::new();
        let mut cooked: Vec<u16> = Vec::new();
        let mut cooked_ok = true;
        let mut interp = false;
        loop {
            let b = match self.ch() {
                None => return Err(self.err("unterminated template literal")),
                Some(b) => b,
            };
            if b == b'`' {
                self.bump();
                break;
            }
            if b == b'$' && self.at(1) == Some(b'{') {
                self.bump();
                self.bump();
                interp = true;
                break;
            }
            if b == b'\\' {
                raw.push(self.bump());
                let esc_start = self.i;
                // escape_into consumes through its error point, so no extra
                // skip is needed here — the scan simply resumes and the chunk
                // loses its cooked value
                if self.escape_into(&mut cooked, true).is_err() {
                    cooked_ok = false;
                }
                raw.extend_from_slice(&self.s[esc_start..self.i]);
            } else if b < 0x80 {
                raw.push(b);
                cooked.push(b as u16);
                self.bump();
            } else {
                let (cp, len) = self.utf8_char()?;
                for _ in 0..len {
                    raw.push(self.bump());
                }
                push_cp(&mut cooked, cp);
            }
        }
        let head = self.tmpl_head;
        let raw_rc: Rc<str> = Rc::from(String::from_utf8_lossy(&raw).as_ref());
        let cooked_rc: Option<Rc<str>> = if cooked_ok { Some(Rc::from(String::from_utf16_lossy(&cooked).as_str())) } else { None };
        self.mk(TokenKind::Template { raw: raw_rc, cooked: cooked_rc, head, tail: !interp });
        if interp {
            self.tmpl_head = false;
            // interpolation braces count from a fresh depth; the enclosing
            // block depth (e.g. `try {`) is restored when the `${}` closes
            self.brace_stack.push(self.brace_depth);
            self.brace_depth = 0;
            self.interp += 1;
        }
        Ok(())
    }

    fn regex(&mut self) -> JsResult<()> {
        self.bump(); // '/'
        let mut pat: Vec<u8> = Vec::new();
        let mut in_class = false;
        loop {
            // LS/PS are line terminators: they end the regex illegally
            if self.at_line_sep() {
                return Err(self.err("unterminated regexp literal"));
            }
            let b = match self.ch() {
                // line terminators (LF, CR, LS, PS) are NonTerminators only
                // outside the literal body (spec 12.6.2.1, ng parity)
                None | Some(b'\n') | Some(b'\r') => return Err(self.err("unterminated regexp literal")),
                Some(b) => b,
            };
            if b == b'\\' {
                pat.push(self.bump());
                // RegularExpressionBackslashSequence escapes a
                // NonTerminator: CR, LF, LS or PS after `\` end the literal
                // illegally (`/\<CR>/` — spec 12.6.2.1, ng parity)
                if self.at_line_sep() {
                    return Err(self.err("unterminated regexp literal"));
                }
                match self.ch() {
                    None | Some(b'\n') | Some(b'\r') => {
                        return Err(self.err("unterminated regexp literal"))
                    }
                    Some(_) => pat.push(self.bump()),
                }
                continue;
            }
            if b == b'[' {
                in_class = true;
            } else if b == b']' {
                in_class = false;
            } else if b == b'/' && !in_class {
                self.bump();
                break;
            }
            pat.push(self.bump());
        }
        let mut flags: Vec<u8> = Vec::new();
        while let Some(b) = self.ch() {
            if b.is_ascii_alphabetic() {
                flags.push(self.bump());
            } else {
                break;
            }
        }
        self.mk(TokenKind::RegExp(Rc::from(String::from_utf8_lossy(&pat).as_ref()), Rc::from(String::from_utf8_lossy(&flags).as_ref())));
        Ok(())
    }

    fn punct(&mut self) -> JsResult<()> {
        let b0 = self.bump();
        let k: Option<TokenKind> = match b0 {
            b'(' => Some(TokenKind::LParen),
            b')' => Some(TokenKind::RParen),
            b'{' => {
                self.brace_depth += 1;
                Some(TokenKind::LBrace)
            }
            b'}' => {
                if self.interp > 0 && self.brace_depth == 0 {
                    // closes a `${` interpolation: resume the template
                    self.interp -= 1;
                    self.brace_depth = self.brace_stack.pop().unwrap_or(0);
                    self.template_chunk()?;
                    return Ok(());
                }
                if self.brace_depth > 0 {
                    self.brace_depth -= 1;
                }
                Some(TokenKind::RBrace)
            }
            b'[' => Some(TokenKind::LBracket),
            b']' => Some(TokenKind::RBracket),
            b';' => Some(TokenKind::Semi),
            b',' => Some(TokenKind::Comma),
            b':' => Some(TokenKind::Colon),
            b'#' => {
                // PrivateName: # IdentifierName — escapes and non-ASCII are
                // legal (spec 12.2.7); reuse the identifier escape scanner
                let mut name: Vec<u16> = Vec::new();
                if self.ch() == Some(b'\\') {
                    self.bump();
                    push_cp(&mut name, self.ident_escape()?);
                }
                while let Some(b) = self.ch() {
                    if b == b'\\' {
                        self.bump();
                        push_cp(&mut name, self.ident_escape()?);
                    } else if is_id_part(b) {
                        name.push(self.bump() as u16);
                    } else if b >= 0x80 {
                        let (cp, l) = self.utf8_char()?;
                        if cp_nonascii_ws(cp) {
                            break;
                        }
                        for _ in 0..l {
                            self.bump();
                        }
                        push_cp(&mut name, cp);
                    } else {
                        break;
                    }
                }
                if name.is_empty() {
                    return Err(self.err("invalid private name"));
                }
                Some(TokenKind::PrivateName(crate::value::Atom(Rc::from(String::from_utf16_lossy(&name).as_str()))))
            }
            b'?' => {
                if self.ch() == Some(b'.') && !matches!(self.at(1), Some(c) if c.is_ascii_digit()) {
                    self.bump();
                    Some(TokenKind::OptionalChain)
                } else if self.ch() == Some(b'?') {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::OpAssign(crate::ast::AssignOp::Coalesce))
                    } else {
                        Some(TokenKind::Coalesce)
                    }
                } else {
                    Some(TokenKind::QuestionMark)
                }
            }
            b'.' => {
                if self.ch() == Some(b'.') && self.at(1) == Some(b'.') {
                    self.bump();
                    self.bump();
                    Some(TokenKind::Ellipsis)
                } else {
                    Some(TokenKind::Dot)
                }
            }
            b'=' => match self.ch() {
                Some(b'=') => {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::Bin(BinOpTok::Seq))
                    } else {
                        Some(TokenKind::Bin(BinOpTok::Eq))
                    }
                }
                Some(b'>') => {
                    self.bump();
                    Some(TokenKind::Arrow)
                }
                _ => Some(TokenKind::Assign),
            },
            b'!' => {
                if self.ch() == Some(b'=') {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::Bin(BinOpTok::SNe))
                    } else {
                        Some(TokenKind::Bin(BinOpTok::Ne))
                    }
                } else {
                    Some(TokenKind::Not)
                }
            }
            b'<' => match self.ch() {
                Some(b'<') => {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::OpAssign(crate::ast::AssignOp::Shl))
                    } else {
                        Some(TokenKind::Bin(BinOpTok::Shl))
                    }
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::Bin(BinOpTok::Le))
                }
                _ => Some(TokenKind::Bin(BinOpTok::Lt)),
            },
            b'>' => match self.ch() {
                Some(b'>') => {
                    self.bump();
                    match self.ch() {
                        Some(b'>') => {
                            self.bump();
                            if self.ch() == Some(b'=') {
                                self.bump();
                                Some(TokenKind::OpAssign(crate::ast::AssignOp::Ushr))
                            } else {
                                Some(TokenKind::Bin(BinOpTok::Ushr))
                            }
                        }
                        Some(b'=') => {
                            self.bump();
                            Some(TokenKind::OpAssign(crate::ast::AssignOp::Shr))
                        }
                        _ => Some(TokenKind::Bin(BinOpTok::Shr)),
                    }
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::Bin(BinOpTok::Ge))
                }
                _ => Some(TokenKind::Bin(BinOpTok::Gt)),
            },
            b'+' => match self.ch() {
                Some(b'+') => {
                    self.bump();
                    Some(TokenKind::Inc)
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::Add))
                }
                _ => Some(TokenKind::Bin(BinOpTok::Add)),
            },
            b'-' => match self.ch() {
                Some(b'-') => {
                    self.bump();
                    Some(TokenKind::Dec)
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::Sub))
                }
                _ => Some(TokenKind::Bin(BinOpTok::Sub)),
            },
            b'*' => match self.ch() {
                Some(b'*') => {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::OpAssign(crate::ast::AssignOp::Pow))
                    } else {
                        Some(TokenKind::Bin(BinOpTok::Pow))
                    }
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::Mul))
                }
                _ => Some(TokenKind::Bin(BinOpTok::Mul)),
            },
            b'%' => {
                if self.ch() == Some(b'=') {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::Mod))
                } else {
                    Some(TokenKind::Bin(BinOpTok::Mod))
                }
            }
            b'&' => match self.ch() {
                Some(b'&') => {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::OpAssign(crate::ast::AssignOp::And))
                    } else {
                        Some(TokenKind::And)
                    }
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::BitAnd))
                }
                _ => Some(TokenKind::Bin(BinOpTok::BitAnd)),
            },
            b'|' => match self.ch() {
                Some(b'|') => {
                    self.bump();
                    if self.ch() == Some(b'=') {
                        self.bump();
                        Some(TokenKind::OpAssign(crate::ast::AssignOp::Or))
                    } else {
                        Some(TokenKind::Or)
                    }
                }
                Some(b'=') => {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::BitOr))
                }
                _ => Some(TokenKind::Bin(BinOpTok::BitOr)),
            },
            b'^' => {
                if self.ch() == Some(b'=') {
                    self.bump();
                    Some(TokenKind::OpAssign(crate::ast::AssignOp::BitXor))
                } else {
                    Some(TokenKind::Bin(BinOpTok::BitXor))
                }
            }
            b'~' => Some(TokenKind::Tilde),
            _ => return Err(self.err("unexpected character")),
        };
        if let Some(k) = k {
            self.mk(k);
        }
        Ok(())
    }
}

// helpers ---------------------------------------------------------------------

fn utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b >> 5 == 0b110 {
        2
    } else if b >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

fn push_cp(out: &mut Vec<u16>, cp: u32) {
    if cp <= 0xFFFF {
        out.push(cp as u16);
    } else {
        let c = cp - 0x10000;
        out.push((0xD800 + (c >> 10)) as u16);
        out.push((0xDC00 + (c & 0x3FF)) as u16);
    }
}

/// Numeric literal text (as lexed: may contain `_`; no `n`) -> f64.
pub(crate) fn parse_radix_literal(text: &str) -> f64 {
    let clean: String = text.chars().filter(|c| *c != '_').collect();
    let lower = clean.to_ascii_lowercase();
    if let Some(hex) = lower.strip_prefix("0x") {
        return fold_radix(hex, 16);
    }
    if let Some(oct) = lower.strip_prefix("0o") {
        return fold_radix(oct, 8);
    }
    if let Some(bin) = lower.strip_prefix("0b") {
        return fold_radix(bin, 2);
    }
    // legacy octal (Annex B): 0NNN.., digits <= 7
    let bytes = lower.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' && bytes[1] != b'.' && bytes[1..].iter().all(|b| b.is_ascii_digit() && *b <= b'7') {
        return fold_radix(&lower[1..], 8);
    }
    // trailing-dot forms (`10.`, `10.e1`) parse in JS but not in Rust
    let norm = match lower.strip_suffix('.') {
        Some(tail) => tail.to_string(),
        None => lower.replace(".e", ".0e"),
    };
    norm.parse::<f64>().unwrap_or(f64::NAN)
}

/// The numeric value of a digit character in any radix (0-9 then a-f/A-F);
/// `None` for everything else — punctuation like `:;<=>?` (ASCII just above
/// `'9'`) is deliberately not a digit.
fn digit_value(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn fold_radix(s: &str, radix: u32) -> f64 {
    let mut v: f64 = 0.0;
    for c in s.chars() {
        match c.to_digit(radix) {
            Some(d) => v = v * radix as f64 + d as f64,
            None => return f64::NAN,
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<TokenKind> {
        tokenize(src).unwrap().into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn keywords_idents() {
        let k = kinds("if (x) y");
        assert_eq!(k[0], TokenKind::Keyword(Keyword::If));
        assert!(matches!(k[2], TokenKind::Ident(_)));
    }

    #[test]
    fn numbers() {
        match &kinds("0x10 0b101 0o17 1_000 1.5e3 0777 .5")[..] {
            [TokenKind::Number(a), TokenKind::Number(b), TokenKind::Number(c), TokenKind::Number(d), TokenKind::Number(e), TokenKind::Number(f), TokenKind::Number(g), ..] => {
                assert_eq!(*a, 16.0);
                assert_eq!(*b, 5.0);
                assert_eq!(*c, 15.0);
                assert_eq!(*d, 1000.0);
                assert_eq!(*e, 1500.0);
                assert_eq!(*f, 511.0);
                assert_eq!(*g, 0.5);
            }
            other => panic!("{:?}", other),
        }
    }

    #[test]
    fn bigint_is_str_token() {
        match &kinds("42n 0xFFn")[..] {
            [TokenKind::Str(a), TokenKind::Str(b), ..] => {
                assert_eq!(&**a, "42n");
                assert_eq!(&**b, "0xFFn");
            }
            other => panic!("{:?}", other),
        }
    }

    #[test]
    fn string_escapes() {
        match &kinds(r#""\x41B\u{1F600}\n""#)[..] {
            [TokenKind::Str(s), ..] => assert_eq!(&**s, "AB\u{1F600}\n"),
            other => panic!("{:?}", other),
        }
    }

    #[test]
    fn regex_vs_divide() {
        let k = kinds("a / b");
        assert_eq!(k[1], TokenKind::Bin(BinOpTok::Div));
        let k2 = kinds("x = /re/g");
        assert!(matches!(k2[2], TokenKind::RegExp(_, _)));
        let k3 = kinds("return /a\\/b/");
        assert!(matches!(&k3[1], TokenKind::RegExp(p, _) if &**p == "a\\/b"));
    }

    #[test]
    fn nested_templates() {
        let k = kinds("`a${`b${c}d`}e`");
        assert!(matches!(&k[0], TokenKind::Template { raw, head: true, tail: false, .. } if &**raw == "a"));
        assert!(matches!(&k[1], TokenKind::Template { raw, head: true, tail: false, .. } if &**raw == "b"));
        let tail = &k[k.len() - 2];
        assert!(matches!(tail, TokenKind::Template { raw, head: false, tail: true, .. } if &**raw == "e"), "{:?}", tail);
    }

    #[test]
    fn asi_lf_flag() {
        let ts = tokenize("a\nb").unwrap();
        assert!(!ts[0].lf);
        assert!(ts[1].lf);
    }

    #[test]
    fn punct_longest_match() {
        let k = kinds(">>> === !== ??= ?. ... =>");
        assert_eq!(k[0], TokenKind::Bin(BinOpTok::Ushr));
        assert_eq!(k[1], TokenKind::Bin(BinOpTok::Seq));
        assert_eq!(k[2], TokenKind::Bin(BinOpTok::SNe));
        assert_eq!(k[3], TokenKind::OpAssign(crate::ast::AssignOp::Coalesce));
        assert_eq!(k[4], TokenKind::OptionalChain);
        assert_eq!(k[5], TokenKind::Ellipsis);
        assert_eq!(k[6], TokenKind::Arrow);
    }
}
