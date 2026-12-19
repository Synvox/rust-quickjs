//! Parser: source -> AST (recursive descent, ES2022 surface).
//!
//! `parse_script` fills `Program { stmts, scope, strict, imports, exports }`.
//! ASI is driven by the `lf` flag the lexer stamps on each token.
//!
//! BigInt note: `ast::Expr` has no BigIntLiteral variant. The lexer delivers
//! `12n` as `TokenKind::Str("12n")`; the parser emits `Expr::Str("12n")`.
//! A Number fallback is recoverable with
//! `crate::number::parse(&text[..text.len() - 1])`.

use crate::ast::*;
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::lexer::tokenize;
use crate::token::{BinOpTok, Keyword, Token, TokenKind};
use crate::value::Atom;
use std::rc::Rc;

const MAX_DEPTH: u32 = 250;

/// `RegExpFlags :: [no flags] | flags` — each flag exactly once, only from
/// the grammar's set (spec 22.2.4.1 `new RegExp(_, "gg")` is a SyntaxError;
/// the lexer accepts any letters after `/…/`, so the literal is validated
/// here at parse time).
fn regexp_flags_ok(f: &str) -> bool {
    let mut seen = 0u32;
    for c in f.chars() {
        let bit = match c {
            'd' => 1 << 0,
            'g' => 1 << 1,
            'i' => 1 << 2,
            'm' => 1 << 3,
            's' => 1 << 4,
            'u' => 1 << 5,
            'v' => 1 << 6,
            'y' => 1 << 7,
            _ => return false,
        };
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
    }
    // `u` and `v` are mutually exclusive (ng rejects the combination)
    if seen & (1 << 5) != 0 && seen & (1 << 6) != 0 {
        return false;
    }
    true
}

/// Directive prologue scan: does the token stream at `p` begin with
/// ("use strict";)* ?
/// jump-target frame kinds (see Parser::jctx)
enum JC {
    Func,
    Loop(Option<Atom>),
    Switch(Option<Atom>),
    Block(Option<Atom>),
}

/// where a single-statement-position declaration sits: decides which
/// web-compat exception applies (see `check_single_stmt`)
#[derive(Clone, Copy, PartialEq, Eq)]
enum StmtPos {
    IfBody,
    Loop,
    Label,
}

fn prologue_strict_here(t: &[Token], p: usize) -> bool {
    let mut q = p;
    loop {
        match &t[q].kind {
            TokenKind::Str(s) if &**s == "use strict" => return true,
            TokenKind::Str(_) => {
                q += 1;
                if matches!(t[q].kind, TokenKind::Semi) {
                    q += 1;
                } else if !t[q].lf {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Leaves the ModuleItem position: `import`/`export` declarations are only
/// ModuleItems (spec 16.2) — every nested statement list, function body and
/// block pushes this so a declaration at depth stops being legal syntax.
struct NotModuleItem(bool);

/// Decrement for [`Parser::enter`]; one per entered parse scope.
struct DepthGuard(Rc<std::cell::Cell<u32>>);

impl Drop for DepthGuard {
    fn drop(&mut self) {
        let d = self.0.get();
        self.0.set(d.saturating_sub(1));
    }
}

/// Parse a whole script (sloppy unless a `"use strict"` prologue appears).
pub fn parse_script(cx: &mut Context, src: &str) -> JsResult<Program> {
    parse_script_seeded(cx, src, false, false, false, false, &[], false)
}

/// Direct-eval parse: the code runs inside the CALLER's function frame, so
/// `super.x` / `super()` resolve against the caller's [[HomeObject]] and
/// derived-constructor context at runtime (spec 18.2.1.1; node-pinned
/// `class C extends B { m(){ return eval("super.x"); } }`). The early-error
/// stacks are pre-seeded with the caller's actual permission: `home` = the
/// caller has a [[HomeObject]] (method / field initializer / static block),
/// `ctor` = the caller is a derived constructor body.
pub fn parse_script_eval(cx: &mut Context, src: &str, home: bool, ctor: bool, nt: bool, inherit_strict: bool, priv_seed: &[Atom], field_track: bool) -> JsResult<Program> {
    parse_script_seeded(cx, src, home, ctor, nt, inherit_strict, priv_seed, field_track)
}

fn parse_script_seeded(cx: &mut Context, src: &str, home: bool, ctor: bool, nt: bool, inherit_strict: bool, priv_seed: &[Atom], field_track: bool) -> JsResult<Program> {
    let toks = tokenize(src)?;
    let cx_strict = cx.strict;
    let mut p = Parser::new(cx, toks);
    p.strict = cx_strict || inherit_strict || p.prologue_strict_here();
    p.home.push(home);
    p.ctor.push(ctor);
    p.nt_ok = nt;
    // eval text inside a field initializer / static block: ng's field fd
    // closes `arguments` (and arrows inherit it) — arm the early-error
    // analysis for the whole eval text; plain functions below disarm
    p.field_track = field_track;
    // eval/script goal: a top-level `return` is an early SyntaxError (ng:
    // "return not in a function"); function-like bodies clear the flag
    p.no_return = true;
    if !priv_seed.is_empty() {
        // private names lexically visible from the enclosing call frame:
        // pre-bound so the eval text may reference them (spec B.9 eval;
        // ng-pinned). An unseeded `#x` still reports `invalid private name`
        p.priv_scopes.push(PrivFrame { bounds: priv_seed.to_vec(), refs: Vec::new() });
    }
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut imports: Vec<ImportDecl> = Vec::new();
    let mut exports: Vec<ExportDecl> = Vec::new();
    while !p.at_eof() {
        let st = p.parse_statement()?;
        match &st {
            Stmt::Import { decl, .. } => imports.push(decl.clone()),
            Stmt::Export { decl, .. } => exports.push(decl.clone()),
            _ => {}
        }
        stmts.push(st);
    }
    if !priv_seed.is_empty() {
        // refs that bubbled out of every class frame in the eval text were
        // matched against the seed frame at use_private time; anything left
        // here never bound (defensive: use_private already errors)
        p.priv_scopes.pop();
    }
    let (strict, has_with) = (p.strict, p.has_with);
    let prog = Program { scope: scope_of(&[], &stmts, strict, has_with), stmts, strict, imports, exports };
    check_decl_conflicts(&prog, false)?;
    Ok(prog)
}

/// Parse under the MODULE goal (spec 16): always strict, `import`/`export`
/// declarations legal at top level, top-level `return` an early
/// SyntaxError. The test262 runner routes `flags: [module]` files here so
/// module early errors surface at PARSE time, exactly as the spec's
/// "Parse a source text as Module" step demands.
pub fn parse_script_as_module(cx: &mut Context, src: &str) -> JsResult<Program> {
    let toks = tokenize(src)?;
    let mut p = Parser::new(cx, toks);
    // module code is always strict (spec 16.0); the prologue is irrelevant
    p.strict = true;
    p.is_module = true;
    p.mod_item = true;
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut imports: Vec<ImportDecl> = Vec::new();
    let mut exports: Vec<ExportDecl> = Vec::new();
    while !p.at_eof() {
        // every statement position at the top of ModuleBody is a ModuleItem
        p.mod_item = true;
        let st = p.parse_statement()?;
        match &st {
            Stmt::Import { decl, .. } => imports.push(decl.clone()),
            Stmt::Export { decl, .. } => exports.push(decl.clone()),
            _ => {}
        }
        stmts.push(st);
    }
    let prog = Program { scope: scope_of(&[], &stmts, true, p.has_with), stmts, strict: true, imports, exports };
    check_decl_conflicts(&prog, true)?;
    module_early_errors(&prog)?;
    Ok(prog)
}

/// Module early errors on the finished Program (spec 16.2.1.3 + 16.2.2.1):
/// exported names must be UNIQUE across all export forms (`export {a};
/// export {b as a}` and `export * as a` collide, two `export default`
/// collide), and `export { x }` (no source) must name a top-level DECLARED
/// binding — globals and undeclared names are SyntaxErrors (ng-pinned).
fn module_early_errors(prog: &Program) -> JsResult<()> {
    let u = Loc::UNKNOWN;
    // exported names, in source order
    let mut exported: Vec<(Atom, Loc)> = Vec::new();
    // module-top local binding names visible to export { x }
    let mut declared: Vec<Atom> = Vec::new();
    for imp in &prog.imports {
        declared.extend(imp.default_local.clone());
        declared.extend(imp.namespace_local.clone());
        declared.extend(imp.named.iter().map(|(_, l)| l.clone()));
    }
    for st in &prog.stmts {
        match st {
            Stmt::Var { decls, .. } | Stmt::Export { decl: ExportDecl::Var { decls, .. }, .. } => {
                for d in decls {
                    declared.extend(crate::runtime::bind_names(&d.target));
                }
            }
            Stmt::FunctionDef(f) => declared.extend(f.name.clone()),
            Stmt::ClassDef(c) => declared.extend(c.name.clone()),
            Stmt::Export { decl, .. } => match decl {
                ExportDecl::Func(f) => declared.extend(f.name.clone()),
                ExportDecl::Class(c) => declared.extend(c.name.clone()),
                _ => {}
            },
            _ => {}
        }
    }
    for ex in &prog.exports {
        match ex {
            ExportDecl::Named { names, source } => {
                for (local, exported_name) in names {
                    exported.push((exported_name.clone(), u));
                    if source.is_none() && !declared.iter().any(|d| d == local) {
                        return Err(JsError::syntax(&format!("exported variable '{}' does not exist", local.as_str()), u));
                    }
                }
            }
            ExportDecl::All { alias, .. } => {
                if let Some(a) = alias {
                    exported.push((a.clone(), u));
                }
            }
            // `export var/let x`, `export function f`, `export class C`
            // export their own bound names (spec ExportedNames 16.2.4)
            ExportDecl::Var { decls, .. } => {
                for d in decls {
                    exported.extend(crate::runtime::bind_names(&d.target).into_iter().map(|n| (n, u)));
                }
            }
            ExportDecl::Func(f) => exported.extend(f.name.clone().map(|n| (n, u))),
            ExportDecl::Class(c) => exported.extend(c.name.clone().map(|n| (n, u))),
            ExportDecl::DefaultFunc(_) | ExportDecl::DefaultClass(_) | ExportDecl::DefaultExpr(_) => {
                exported.push((Atom::from("default"), u));
            }
            _ => {}
        }
    }
    for i in 0..exported.len() {
        if exported[..i].iter().any(|(n, _)| *n == exported[i].0) {
            return Err(JsError::syntax(&format!("duplicate exported name '{}'", exported[i].0.as_str()), exported[i].1));
        }
    }
    Ok(())
}

/// Parse a single block (used by eval()); `{ ... }` or a bare statement list.
pub fn parse_block(cx: &mut Context, src: &str) -> JsResult<Block> {
    let toks = tokenize(src)?;
    let mut p = Parser::new(cx, toks);
    let loc = p.loc();
    if p.at(TokenKind::LBrace) {
        p.block_body()
    } else {
        let mut stmts = Vec::new();
        while !p.at_eof() {
            stmts.push(p.parse_statement()?);
        }
        Ok(Block { stmts, loc })
    }
}

// ————————————————————————————————————————————— parser —————————————————————————————————————————————

struct Parser<'a> {
    cx: &'a mut Context,
    t: Vec<Token>,
    p: usize,
    strict: bool,
    depth: Rc<std::cell::Cell<u32>>,
    /// `in` is not a relational operator inside a for-head initializer
    no_in: bool,
    /// Cover grammar ledger (spec 13.2.5 CoverParenthesizedExpression…):
    /// shorthand-with-initializer (`{ a = init }`) parses ANYWHERE but is
    /// legal ONLY when the object is immediately consumed as a destructuring
    /// target — for-in/of head, assignment LHS, params (which bind through
    /// `bind_target`/`to_assign_target` and flush this ledger). A cover
    /// still recorded when its statement ends is the spec's re-analysis
    /// SyntaxError, reported at the `=` (ng-pinned: `({a=1})`, `f({a=1})`,
    /// `var x={a=1}` reject; `({a=1}=o)` binds).
    covers: Vec<(Atom, Loc)>,
    has_with: bool,
    /// Private-name lexical chain (spec 15.7.1 PrivateEnvironment): one frame
    /// per enclosing class. `bounds` are the class's PrivateBoundIdentifiers
    /// (complete only once every element is parsed — declaration order is
    /// irrelevant, `[this.#f](){} #f;` is legal). Each `#x` *reference* seen
    /// while the frame is innermost is recorded in `refs` and resolved at
    /// class close; unresolved refs bubble to the enclosing class, unresolved
    /// at the outermost frame is an early SyntaxError. The frame is pushed
    /// AFTER `extends` so the class's own privates are invisible in its
    /// heritage (`extends class { x = this.#foo; } { #foo; }` ⇒ SyntaxError)
    /// while an enclosing class's privates stay visible (`extends (this.#o)`).
    priv_scopes: Vec<PrivFrame>,
    /// `super` legality (spec 12.3.7 + 15.7.1). `home`: enclosing function
    /// scope provides a [[HomeObject]] → `super.x` legal. Methods, static
    /// blocks, object literal methods and field initializers set it true;
    /// plain functions and computed property keys set it false; arrows
    /// inherit. `ctor`: innermost function scope is the body of a DERIVED
    /// `constructor` → `super()` legal. Arrows inherit; everything else false.
    home: Vec<bool>,
    ctor: Vec<bool>,
    /// current class body has `extends`; read by `class_element` to decide
    /// whether a constructor body may contain `super()`
    cur_derived: bool,
    /// currently inside a generator function/method body: `yield` is then an
    /// operator, not an identifier
    in_gen: bool,
    /// module parse goal (spec 16): `import`/`export` declarations are legal
    /// syntax ONLY under this goal; module code is ALWAYS strict, and
    /// top-level `return` is an early SyntaxError (script goal allows it,
    /// AnnexB-style, and `yield`/`await` stay contextual)
    is_module: bool,
    /// script-goal `return` ban: function-like bodies (function/method/
    /// arrow/static block/field initializer) push a body frame; a `return`
    /// at depth 0 (script/module top level, incl. eval bodies) is illegal
    /// (ng: "return not in a function")
    no_return: bool,
    /// a static block is being parsed (innermost): `return` is banned at its
    /// own statement level (spec ClassStaticBlock: body is StatementList
    /// [~Return]); arrows inherit the ban (ng), functions clear it
    st_ret: bool,
    /// class field initializer / static block analysis is active: a bare
    /// `arguments` reference (spec 15.7.7 + ng messages) is a
    /// SyntaxError while armed; arrows inherit the arm, a non-arrow function
    /// body disarms, and a nested field initializer or static block RE-arms
    /// (ng: `static { (function(){ class D { m(a=arguments){} } }); }` is
    /// legal, `… { x=arguments; }` and `static { arguments; }` are not)
    field_track: bool,
    /// inside ANY function body (incl. arrows/methods): module-goal
    /// top-level `return` is an early SyntaxError only OUTSIDE functions
    in_fnc: bool,
    /// `new.target` legality (spec 19.2.1.1 IN_FUNC/IN_GLOBAL goals):
    /// plain functions, methods, field initializers and static blocks open
    /// it; arrows and blocks INHERIT it; module/script top level and
    /// indirect eval close it (ng-pinned: `() => new.target` at top level
    /// is a SyntaxError, `function f(){ eval("new.target") }` is legal)
    nt_ok: bool,
    /// jump-target stack for break/continue early errors (spec 14.13 +
    /// 16.2): Loop/Switch/Block frames carry their label (a `L: loop` binds
    /// the label to the LOOP frame); Func closes the context (a function
    /// body never breaks/continues into its parent). try/catch/finally are
    /// TRANSPARENT (flows pass through). `pending_label` carries a label
    /// from `labeled_or_expr_stmt` down to the loop/switch that consumes it
    jctx: Vec<JC>,
    pending_label: Option<Atom>,
    /// parse position is a ModuleItem (module goal, top of ModuleBody):
    /// `import`/`export` ONLY appear there (spec 16.2 ModuleItem) — the
    /// moment the parser descends into any block/statement/function body
    /// the position stops being a ModuleItem and a declaration there is a
    /// SyntaxError (parse-err-decl-pos-* cluster)
    mod_item: bool,
}

struct PrivFrame {
    bounds: Vec<Atom>,
    refs: Vec<(Atom, Loc)>,
}

impl<'a> Parser<'a> {
    fn new(cx: &'a mut Context, mut t: Vec<Token>) -> Parser<'a> {
        if t.is_empty() {
            t.push(Token { kind: TokenKind::EOF, loc: Loc::UNKNOWN, lf: false, escaped: false, octal: false, str_strict_bad: false, start: 0, end: 0 });
        }
        Parser { cx, t, p: 0, strict: false, depth: Rc::new(std::cell::Cell::new(0)), no_in: false, covers: Vec::new(), has_with: false, priv_scopes: Vec::new(), home: Vec::new(), ctor: Vec::new(), cur_derived: false, in_gen: false, is_module: false, in_fnc: false, mod_item: false, nt_ok: false, jctx: Vec::new(), pending_label: None, no_return: true, st_ret: false, field_track: false }
    }

    // ——— token primitives ———

    #[inline]
    fn cur(&self) -> &Token {
        &self.t[self.p.min(self.t.len() - 1)]
    }
    #[inline]
    fn ahead(&self, n: usize) -> &Token {
        &self.t[(self.p + n).min(self.t.len() - 1)]
    }
    #[inline]
    fn at(&self, k: TokenKind) -> bool {
        self.cur().kind == k
    }
    #[inline]
    fn at_kw(&self, kw: Keyword) -> bool {
        matches!(self.cur().kind, TokenKind::Keyword(k) if k == kw)
    }
    /// contextual keyword acting as a MARKER (get/set/async/static prefix):
    /// an escaped spelling is the plain IdentifierName, never the marker
    /// (spec 12.2.2.1 + 10.1/15.7: `g\u0065t x(){}` is a field/method named
    /// "get" or a value property, node-verified against the ASI suites)
    fn at_kw_lit(&self, kw: Keyword) -> bool {
        matches!(self.cur(), Token { kind: TokenKind::Keyword(k), escaped: false, .. } if *k == kw)
    }
    /// the `of` enumerate marker: ONLY an unescaped spelling (spec
    /// ForOfStatement: `of` is a RESERVED WORD in the head position, so an
    /// escaped `o\u0066` is a plain IdentifierName — ng-pinned)
    fn at_of(&self) -> bool {
        match self.cur() {
            Token { kind: TokenKind::Keyword(Keyword::Of), escaped: false, .. } => true,
            Token { kind: TokenKind::Ident(a), escaped: false, .. } => a.as_str() == "of",
            _ => false,
        }
    }

    /// contextual keyword token with this exact spelling (ident or contextual kw)
    fn at_word(&self, w: &str) -> bool {
        match &self.cur().kind {
            TokenKind::Ident(a) => a.as_str() == w,
            TokenKind::Keyword(kw) => contextual(*kw) == Some(w),
            _ => false,
        }
    }
    #[inline]
    fn at_eof(&self) -> bool {
        matches!(self.cur().kind, TokenKind::EOF)
    }
    #[inline]
    fn bump(&mut self) -> Token {
        let tk = self.t[self.p.min(self.t.len() - 1)].clone();
        if self.p < self.t.len() - 1 {
            self.p += 1;
        }
        tk
    }
    #[inline]
    fn eat(&mut self, k: TokenKind) -> bool {
        if self.at(k) {
            self.p += 1;
            true
        } else {
            false
        }
    }
    #[inline]
    fn eat_kw_lit(&mut self, kw: Keyword) -> bool {
        if self.at_kw_lit(kw) {
            self.p += 1;
            true
        } else {
            false
        }
    }

    fn eat_kw(&mut self, kw: Keyword) -> bool {
        if self.at_kw(kw) {
            self.p += 1;
            true
        } else {
            false
        }
    }
    #[inline]
    /// `as`/`from` are keyword MARKERS in module specs: ONLY the unescaped
    /// spelling matches (an escaped `a\u0073` is an IdentifierName — ng-pinned)
    fn at_word_lit(&self, w: &str) -> bool {
        if self.cur().escaped {
            return false;
        }
        self.at_word(w)
    }
    fn eat_word_lit(&mut self, w: &str) -> bool {
        if self.at_word_lit(w) {
            self.p += 1;
            true
        } else {
            false
        }
    }
    /// Ident-only word check (never matches a Keyword token)
    fn at_plain_word(&self, w: &str) -> bool {
        matches!(&self.cur().kind, TokenKind::Ident(a) if a.as_str() == w)
    }
    fn expect(&mut self, k: TokenKind) -> JsResult<Loc> {
        if self.at(k.clone()) {
            Ok(self.bump().loc)
        } else {
            Err(self.syn(&format!("expected `{}`", tok_name(&k))))
        }
    }
    fn expect_kw(&mut self, kw: Keyword) -> JsResult<Loc> {
        if self.at_kw(kw) {
            Ok(self.bump().loc)
        } else {
            Err(self.syn(&format!("expected `{}`", kw.as_str())))
        }
    }
    fn loc(&self) -> Loc {
        self.cur().loc
    }
    /// byte offset just past the last consumed token (`self.p - 1`'s `end`):
    /// the `end` half of a span for a construct that just finished parsing.
    fn end_of_prev(&self) -> u32 {
        if self.p == 0 {
            self.t.first().map(|t| t.start).unwrap_or(0)
        } else {
            self.t[self.p.min(self.t.len() - 1) - 1].end
        }
    }
    /// start offset of the token at index `q` (clamped).
    fn start_at(&self, q: usize) -> u32 {
        self.t[q.min(self.t.len() - 1)].start
    }
    fn syn(&self, m: &str) -> JsError {
        JsError::syntax(m, self.loc())
    }
    /// Cover re-analysis checkpoint: every CoverInitializedName recorded
    /// after `mark` must have been consumed by a destructuring target
    /// (which truncates the ledger); leftovers are SyntaxErrors at the
    /// first one's `=`.
    fn covers_done(&mut self, mark: usize) -> JsResult<()> {
        if self.covers.len() > mark {
            let (_, l) = self.covers[mark];
            self.covers.truncate(mark);
            return Err(self.syn_at("invalid destructuring assignment target", l));
        }
        Ok(())
    }
    fn syn_at(&self, m: &str, loc: Loc) -> JsError {
        JsError::syntax(m, loc)
    }
    /// ASI-accepting semicolon terminator.
    fn semi(&mut self) -> JsResult<()> {
        if self.eat(TokenKind::Semi) {
            return Ok(());
        }
        let t = self.cur();
        if t.lf || matches!(t.kind, TokenKind::EOF | TokenKind::RBrace) {
            return Ok(());
        }
        Err(self.syn("missing semicolon"))
    }
    /// Increment the recursion depth; the returned guard decrements on drop
    /// (including early `?` exits), so the counter tracks live recursion only.
    fn enter(&mut self) -> JsResult<DepthGuard> {
        let d = self.depth.get() + 1;
        if d > MAX_DEPTH {
            return Err(JsError::StackOverflow);
        }
        self.depth.set(d);
        Ok(DepthGuard(Rc::clone(&self.depth)))
    }
    fn intern(&mut self, s: &str) -> Atom {
        self.cx.intern(s)
    }

    /// Identifier-ish token -> (Atom, Loc); `None` for reserved words.
    fn ident(&mut self) -> Option<(Atom, Loc)> {
        let tk = self.cur().clone();
        match &tk.kind {
            TokenKind::Ident(a) => {
                let txt = a.as_str().to_string();
                Some((self.cx.intern(&txt), tk.loc))
            }
            TokenKind::Keyword(kw) => match contextual(*kw) {
                Some(s) if !(self.strict && kw.is_strict_reserved()) => Some((self.cx.intern(s), tk.loc)),
                _ => None,
            },
            _ => None,
        }
    }
    /// mandatory identifier-ish token
    fn ident_req(&mut self) -> JsResult<(Atom, Loc)> {
        match self.ident() {
            Some(a) => {
                self.p += 1;
                Ok(a)
            }
            None => Err(self.syn("expected an identifier")),
        }
    }
    /// property name: any keyword or identifier is legal.
    fn prop_name(&mut self) -> JsResult<(Atom, Loc)> {
        let tk = self.cur().clone();
        match &tk.kind {
            TokenKind::Ident(a) => {
                let txt = a.as_str().to_string();
                self.p += 1;
                Ok((self.cx.intern(&txt), tk.loc))
            }
            TokenKind::Keyword(kw) => {
                self.p += 1;
                Ok((self.cx.intern(kw.as_str()), tk.loc))
            }
            TokenKind::Number(n) => {
                self.reject_octal(&tk)?;
                self.p += 1;
                Ok((self.cx.intern(&crate::number::to_js_string(*n)), tk.loc))
            }
            TokenKind::Str(s) => {
                self.p += 1;
                Ok((self.cx.intern(s), tk.loc))
            }
            _ => Err(self.syn("expected a property name")),
        }
    }

    // ————————————————————— statements —————————————————————

    fn parse_statement(&mut self) -> JsResult<Stmt> {
        // statement-level cover checkpoint FIRST (leftovers from a previous
        // statement in the same parser would be stale by now)
        let st = self.parse_statement_inner()?;
        // spec re-analysis: a CoverInitializedName recorded by this
        // statement that no destructuring target consumed is a SyntaxError
        // at its `=` (ng-pinned; covers consumed by patterns truncate)
        self.covers_done(0)?;
        Ok(st)
    }

    fn parse_statement_inner(&mut self) -> JsResult<Stmt> {
        let _d = self.enter()?;
        let tk = self.cur().clone();
        let loc = tk.loc;
        // ModuleItem position is CONSUMED at entry: only the statement
        // parsed directly at module top level may be an import/export;
        // every nested position (blocks, loop/function bodies, labeled
        // bodies) sees `false` because each descent re-enters here
        let mi = std::mem::replace(&mut self.mod_item, false);
        match tk.kind {
            TokenKind::Semi => {
                self.p += 1;
                Ok(Stmt::Empty(loc))
            }
            TokenKind::LBrace => Ok(Stmt::Block(self.block_body()?)),
            TokenKind::Inc | TokenKind::Dec => self.expr_stmt(),
            TokenKind::Keyword(kw) => match kw {
                Keyword::Var => self.var_stmt(VarKind::Var),
                Keyword::Const => self.var_stmt(VarKind::Const),
                Keyword::Let => {
                    if self.let_is_decl() {
                        self.p += 1;
                        self.var_decls(VarKind::Let, loc)
                    } else {
                        self.expr_stmt()
                    }
                }
                Keyword::If => self.if_stmt(),
                Keyword::While => self.while_stmt(),
                Keyword::Do => self.do_while_stmt(),
                Keyword::For => self.for_stmt(),
                Keyword::Switch => self.switch_stmt(),
                Keyword::Try => self.try_stmt(),
                Keyword::Return => self.return_stmt(),
                Keyword::Throw => self.throw_stmt(),
                Keyword::Break => self.jump_stmt(false),
                Keyword::Continue => self.jump_stmt(true),
                Keyword::Function => {
                    let mut f = self.function(Some(false), false, self.start_at(self.p))?;
                    if f.name.is_none() {
                        return Err(self.syn_at("function declaration requires a name", loc));
                    }
                    Ok(Stmt::FunctionDef(Rc::new(f)))
                }
                Keyword::Async if !self.cur().escaped && self.ahead(1).kind == TokenKind::Keyword(Keyword::Function) && !self.ahead(1).lf => {
                    let start_off = self.start_at(self.p);
                    self.p += 1;
                    let mut f = self.function(Some(true), false, start_off)?;
                    if f.name.is_none() {
                        return Err(self.syn_at("function declaration requires a name", loc));
                    }
                    Ok(Stmt::FunctionDef(Rc::new(f)))
                }
                Keyword::Class => {
                    let c = self.class()?;
                    if c.name.is_none() {
                        return Err(self.syn_at("class declaration requires a name", loc));
                    }
                    Ok(Stmt::ClassDef(Rc::new(c)))
                }
                Keyword::Debugger => {
                    self.p += 1;
                    self.semi()?;
                    Ok(Stmt::Debugger(loc))
                }
                Keyword::With => {
                    if self.strict {
                        return Err(self.syn_at("`with` is forbidden in strict mode", loc));
                    }
                    self.has_with = true;
                    self.p += 1;
                    self.expect(TokenKind::LParen)?;
                    let obj = self.expression()?;
                    self.expect(TokenKind::RParen)?;
                    let body = self.parse_statement()?;
                    // spec 13.13.1 (+Annex B): the `with` body's statement
                    // position is not a StatementList — let/const/class and
                    // (non-Annex-B here) function declarations are rejected,
                    // transparently through labels; `var` and blocks are fine
                    Self::check_with_body(&body, loc)?;
                    Ok(Stmt::With { obj: Box::new(obj), body: Box::new(body), loc })
                }
                Keyword::Import if self.is_module && mi => self.import_stmt(loc),
                Keyword::Export if self.is_module && mi => self.export_stmt(loc),
                Keyword::Import | Keyword::Export if self.is_module => {
                    // module goal, nested position: ModuleItem is top-level
                    Err(self.syn_at("import or export declarations are only permitted at the top level of a module", loc))
                }
                // script goal: `import`/`export` are not statement syntax —
                // dynamic `import(...)` still parses as an expression
                Keyword::Import if self.ahead(1).kind == TokenKind::LParen => self.expr_stmt(),
                Keyword::Import | Keyword::Export => {
                    Err(self.syn_at("cannot use an import or export declaration in a script", loc))
                }
                _ => self.expr_stmt(),
            },
            _ => self.labeled_or_expr_stmt(loc),
        }
    }

    fn labeled_or_expr_stmt(&mut self, loc: Loc) -> JsResult<Stmt> {
        if self.ident().is_some() && self.ahead(1).kind == TokenKind::Colon {
            let (label, _) = self.ident_req()?;
            self.expect(TokenKind::Colon)?;
            // `lbl: function` parses ONLY in sloppy code; `lbl: class` and
            // `lbl: let|const` never parse (spec 14.13 LabelItem, ng-pinned)
            if self.at_kw(Keyword::Function) && self.strict {
                return Err(self.syn("function declarations can't appear in single-statement context"));
            }
            if self.at_kw(Keyword::Class) {
                return Err(self.syn("class declarations can't appear in single-statement context"));
            }
            if (self.at_kw(Keyword::Let) && self.let_is_decl()) || self.at_kw(Keyword::Const) {
                return Err(self.syn("lexical declaration cannot appear in a single-statement context"));
            }
            // duplicate label (spec 14.13): a label may not shadow a label
            // still in scope (same Func region) nor collide with the pending
            // label of the same labelled-statement chain
            if self.pending_label.as_ref() == Some(&label)
                || self.jctx.iter().rev().take_while(|j| !matches!(j, JC::Func)).any(|j| match j {
                    JC::Block(l) | JC::Loop(l) | JC::Switch(l) => l.as_ref() == Some(&label),
                    JC::Func => false,
                })
            {
                return Err(self.syn_at("duplicate label", loc));
            }
            // the label binds to a loop/switch body (Loop(Some)/Switch(Some)
            // frame, consumed by that parser); any other statement gets a
            // Block(Some) frame — breakable by label, never continuable
            let pushed_block = match self.cur().kind {
                TokenKind::Keyword(kw) if matches!(kw, Keyword::While | Keyword::Do | Keyword::For | Keyword::Switch) => {
                    self.pending_label = Some(label.clone());
                    false
                }
                _ => {
                    self.jctx.push(JC::Block(Some(label.clone())));
                    true
                }
            };
            let body = self.parse_statement()?;
            if pushed_block {
                self.jctx.pop();
            }
            return Ok(Stmt::Labeled { label, body: Box::new(body), loc });
        }
        self.expr_stmt()
    }

    fn expr_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.loc();
        let e = self.expression()?;
        self.semi()?;
        // spec re-analysis: CoverParenthesized… must have dissolved into a
        // destructuring target; a leftover CoverInitializedName is a
        // SyntaxError at its `=` (ng-pinned col via the ledger loc)
        self.covers_done(0)?;
        Ok(Stmt::Expr { expr: e, loc })
    }

    /// True when the token stream at `self.p` opens with directive prologue
    /// containing "use strict" (checked at script start; affects only the
    /// script's own scope).
    fn prologue_strict_here(&self) -> bool {
        prologue_strict_here(&self.t, self.p)
    }

    fn block_body(&mut self) -> JsResult<Block> {
        let loc = self.expect(TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.at_eof() && !self.at(TokenKind::RBrace) {
            stmts.push(self.parse_statement()?);
        }
        self.expect(TokenKind::RBrace)?;
        Ok(Block { stmts, loc })
    }

    /// `let` opens a declaration when a declarator follows (not `let = x`,
    /// not `let.foo`, not `let(...)` as calls/assignments on the binding).
    fn let_is_decl(&self) -> bool {
        // an escaped `l\u0065t` is an IdentifierName, never the keyword
        if self.cur().escaped {
            return false;
        }
        let n = self.ahead(1);
        match &n.kind {
            // `let [` opens a declaration across ANY newline: the
            // ExpressionStatement lookahead restriction (ng-pinned:
            // `if (0) let\n[a] = 0` is a SyntaxError, while `let\nx` and
            // `let\n{}` ASI into an expression statement)
            TokenKind::LBracket => true,
            TokenKind::Ident(_) | TokenKind::LBrace => !n.lf,
            TokenKind::Keyword(kw) => contextual(*kw).is_some() && !n.lf,
            _ => false,
        }
    }

    fn var_stmt(&mut self, kind: VarKind) -> JsResult<Stmt> {
        let loc = self.bump().loc;
        self.var_decls(kind, loc)
    }

    fn var_decls(&mut self, kind: VarKind, loc: Loc) -> JsResult<Stmt> {
        let decls = self.declarators(kind)?;
        self.semi()?;
        Ok(Stmt::Var { decls, kind, loc })
    }

    fn declarators(&mut self, kind: VarKind) -> JsResult<Vec<VarDeclarator>> {
        let mut decls = Vec::new();
        loop {
            let tloc = self.loc();
            let target = self.bind_target()?;
            let init = if self.eat(TokenKind::Assign) { Some(self.assign()?) } else { None };
            if kind == VarKind::Const && init.is_none() {
                return Err(self.syn_at("missing initializer in const declaration", tloc));
            }
            decls.push(VarDeclarator { target, init });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    /// like declarators() but the const-initializer check is deferred so
    /// `for (const x of it)` parses.
    fn for_declarators(&mut self) -> JsResult<Vec<VarDeclarator>> {
        let mut decls = Vec::new();
        loop {
            let target = self.bind_target()?;
            let init = if self.eat(TokenKind::Assign) { Some(self.assign()?) } else { None };
            decls.push(VarDeclarator { target, init });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    fn require_initializers(&mut self, decls: &[VarDeclarator], kind: VarKind) -> JsResult<()> {
        if kind == VarKind::Const {
            for d in decls {
                if d.init.is_none() {
                    return Err(self.syn("missing initializer in const declaration"));
                }
            }
        }
        Ok(())
    }

    fn bind_target(&mut self) -> JsResult<AssignTarget> {
        let _d = self.enter()?;
        let loc = self.loc();
        match self.cur().kind {
            TokenKind::LBracket => Ok(AssignTarget::Pattern(self.array_pattern()?, loc)),
            TokenKind::LBrace => Ok(AssignTarget::Pattern(self.object_pattern()?, loc)),
            _ => {
                let (a, l) = self.ident_req()?;
                if self.strict && is_strict_reserved(a.as_str()) {
                    return Err(self.syn_at("invalid identifier in strict mode", l));
                }
                Ok(AssignTarget::Ident(a, l))
            }
        }
    }

    fn array_pattern(&mut self) -> JsResult<Pattern> {
        self.expect(TokenKind::LBracket)?;
        let mut items: Vec<PatternItem> = Vec::new();
        let mut rest: Option<Box<Pattern>> = None;
        loop {
            if self.at(TokenKind::RBracket) {
                break;
            }
            if self.at(TokenKind::Comma) {
                items.push(PatternItem::Hole);
                self.p += 1;
                continue;
            }
            if self.eat(TokenKind::Ellipsis) {
                let t = self.bind_target()?;
                rest = Some(Box::new(target_pattern(t)));
                break;
            }
            let t = self.bind_target()?;
            let p = target_pattern(t);
            if self.eat(TokenKind::Assign) {
                items.push(PatternItem::Default { target: p, default: self.assign()? });
            } else {
                items.push(PatternItem::Pat(p));
            }
            if self.at(TokenKind::Comma) {
                self.p += 1; // trailing comma of this slot; a following comma is a hole
                continue;
            }
            break;
        }
        self.expect(TokenKind::RBracket)?;
        Ok(Pattern::Array { items, rest })
    }

    fn object_pattern(&mut self) -> JsResult<Pattern> {
        self.expect(TokenKind::LBrace)?;
        let mut props: Vec<ObjectPatProp> = Vec::new();
        let mut rest: Option<Box<Pattern>> = None;
        loop {
            if self.at(TokenKind::RBrace) {
                break;
            }
            if self.eat(TokenKind::Comma) {
                continue;
            }
            if self.eat(TokenKind::Ellipsis) {
                let t = self.bind_target()?;
                rest = Some(Box::new(target_pattern(t)));
                break;
            }
            let kloc = self.loc();
            let kkind = self.cur().kind.clone();
            let key = self.prop_key()?;
            // destructuring patterns take PropertyNames only — a private
            // name (`const { #x: x } = o`) is a SyntaxError
            if let PropKey::Private(a) = &key {
                return Err(self.syn_at(&format!("private identifiers are not allowed in destructuring patterns: #{}", a.as_str()), kloc));
            }
            let mut value = None;
            let mut default = None;
            if self.eat(TokenKind::Colon) {
                let t = self.bind_target()?;
                value = Some(target_expr(&t));
                if self.eat(TokenKind::Assign) {
                    default = Some(self.assign()?);
                }
            } else if self.eat(TokenKind::Assign) {
                default = Some(self.assign()?);
            } else if !matches!(key, PropKey::Ident(_)) {
                return Err(self.syn_at("shorthand property requires an identifier", kloc));
            } else if matches!(kkind, TokenKind::Keyword(kw) if reserved_kw(kw, self.strict)) {
                // shorthand is an IdentifierReference: a word reserved in the
                // current mode may not appear (`{ if }` always, `{ static }`
                // only in strict); escaping never changes this
                return Err(self.syn_at("invalid shorthand binding pattern", kloc));
            }
            props.push(ObjectPatProp { key, value, default });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBrace)?;
        Ok(Pattern::Object { props, rest })
    }

    fn if_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::If)?;
        self.expect(TokenKind::LParen)?;
        let cond = self.expression()?;
        self.expect(TokenKind::RParen)?;
        let then = self.parse_statement()?;
        Self::check_single_stmt(&then, loc, StmtPos::IfBody, self.strict)?;
        let els = if self.eat_kw(Keyword::Else) { Some(Box::new(self.parse_statement()?)) } else { None };
        if let Some(e) = &els {
            Self::check_single_stmt(e, loc, StmtPos::IfBody, self.strict)?;
        }
        Ok(Stmt::If { cond: Box::new(cond), then: Box::new(then), els, loc })
    }

    fn while_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::While)?;
        let lbl = self.pending_label.take();
        self.jctx.push(JC::Loop(lbl));
        self.expect(TokenKind::LParen)?;
        let cond = self.expression()?;
        self.expect(TokenKind::RParen)?;
        let body = self.parse_statement()?;
        self.jctx.pop();
        Self::check_single_stmt(&body, loc, StmtPos::Loop, self.strict)?;
        Ok(Stmt::While { cond: Box::new(cond), body: Box::new(body), loc })
    }

    fn do_while_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::Do)?;
        let lbl = self.pending_label.take();
        self.jctx.push(JC::Loop(lbl));
        let body = self.parse_statement()?;
        self.jctx.pop();
        Self::check_single_stmt(&body, loc, StmtPos::Loop, self.strict)?;
        self.expect_kw(Keyword::While)?;
        self.expect(TokenKind::LParen)?;
        let cond = self.expression()?;
        self.expect(TokenKind::RParen)?;
        self.semi()?;
        Ok(Stmt::DoWhile { body: Box::new(body), cond: Box::new(cond), loc })
    }

    fn for_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::For)?;
        let lbl = self.pending_label.take();
        self.jctx.push(JC::Loop(lbl));
        let is_await = self.eat_kw(Keyword::Await);
        self.expect(TokenKind::LParen)?;
        let saved_no_in = self.no_in;
        self.no_in = true;

        let mut init: Option<ForInit> = None;
        let mut enumerate: Option<(AssignTarget, Expr)> = None;
        let mut is_of = false;
        let mut enum_kind: Option<VarKind> = None;

        if self.at(TokenKind::Semi) {
            // empty head
        } else if self.at_kw(Keyword::Var) || self.at_kw(Keyword::Const) || (self.at_kw(Keyword::Let) && self.let_is_decl()) {
            let kind = decl_kind(&self.cur().kind);
            self.p += 1;
            // every declaration head carries its kind: `var` needs the var
            // binding ensured BEFORE the first per-iteration Set (else the
            // assignment walks to Object.prototype accessors); lexical kinds
            // get the per-iteration loop scope
            enum_kind = Some(kind);
            let decls = self.for_declarators()?;
            let of_head = self.at_of();
            let in_head = self.at_kw(Keyword::In);
            if of_head || in_head {
                // spec 14.7.5/14.7.6 ForInOfHead: a LexicalDeclaration in
                // the head NEVER carries an initializer; `var` loses its
                // Annex-B init too under `of` (sloppy `for (k = 0 in it)`
                // with a single var-decl remains the wrapped exception)
                let has_init = decls.iter().any(|d| d.init.is_some());
                if has_init {
                    if of_head {
                        return Err(self.syn_at("a declaration in the head of a for-of loop can't have an initializer", loc));
                    }
                    if kind != VarKind::Var || self.strict {
                        return Err(self.syn_at("a declaration in the head of a for-in loop can't have an initializer", loc));
                    }
                }
                // the head is a RestrictedProduction: ONE binding, no commas
                if decls.len() > 1 {
                    return Err(self.syn_at("invalid for-in/of head", loc));
                }
                // lexical head: `let` is not a valid binding identifier, and
                // its bound names must be unique (no redefinition in one head)
                if kind != VarKind::Var {
                    self.check_lex_head_names(&decls, loc)?;
                }
            }
            if self.eat_kw(Keyword::In) {
                // sloppy `for (var k = init in it)`: bind init first, iterate k
                if decls.len() == 1 && decls[0].init.is_some() {
                    let target = AssignTarget::Ident(atom_of_target(&decls[0].target)?, loc);
                    let iter = self.expression()?;
                    self.no_in = saved_no_in;
                    self.expect(TokenKind::RParen)?;
                    let body = self.parse_statement()?;
                    self.jctx.pop();
                    return self.wrap_var_init_decl(decls, kind, target, iter, body, false, is_await, loc);
                }
                enumerate = Some((head_target(&decls)?, self.expression()?));
            } else if of_head {
                self.p += 1;
                is_of = true;
                if decls.len() == 1 && decls[0].init.is_some() {
                    let target = AssignTarget::Ident(atom_of_target(&decls[0].target)?, loc);
                    let iter = self.assign()?;
                    self.no_in = saved_no_in;
                    self.expect(TokenKind::RParen)?;
                    let body = self.parse_statement()?;
                    self.jctx.pop();
                    return self.wrap_var_init_decl(decls, kind, target, iter, body, true, is_await, loc);
                }
                enumerate = Some((head_target(&decls)?, self.assign()?));
            } else {
                self.require_initializers(&decls, kind)?;
                init = Some(ForInit::Var { decls, kind });
            }
        } else {
            // plain (unescaped) `async` at the head: RESERVED before `of`;
            // the head is `async` followed by `of` directly
            let head_of = matches!(self.ahead(1).kind, TokenKind::Keyword(Keyword::Of));
            let head_async = matches!(self.cur(), Token { kind: TokenKind::Keyword(Keyword::Async), escaped: false, .. }) && head_of;
            let head_mark = self.covers.len();
            let e = self.assign()?;
            if self.at(TokenKind::Comma) {
                // spec 14.6.5.2: the expression init is a full Expression —
                // `for (i = 0, n = 2; ...)` is a comma sequence; `in`/`of`
                // are ONLY detected after a single leading expression
                let mut parts = vec![e];
                while self.eat(TokenKind::Comma) {
                    parts.push(self.assign()?);
                }
                self.covers_done(head_mark)?;
                init = Some(ForInit::Expr(Expr::Seq(parts, loc)));
            } else if self.at_kw(Keyword::In) || self.at_of() {
                // for-in/of loop targets are binding patterns: strict rejects
                // eval/arguments (spec 14.7.5 + 13.2.4)
                is_of = self.at_of();
                if is_of && head_async && matches!(&e, Expr::Ident(a, _) if a.as_str() == "async") {
                    // `async of`: `async` is RESERVED in the ForOf head (ng-pinned)
                    return Err(self.syn_at("'for of' expression cannot start with 'async'", loc));
                }
                // BOTH heads take a CoverLeftHandSideExpression: the same
                // assignment-pattern re-check applies to for-IN (`for
                // ([...x, y] in …)` rejects, ng-pinned)
                self.check_cover_target(&e, loc)?;
                self.p += 1;
                let at = to_assign_target(e)?;
                self.check_restricted_assign(&at, loc)?;
                // spec 14.7.4/14.7.5: the for-IN iterable is a full
                // Expression (commas legal, `for (x in a, b)`), the for-OF
                // iterable is an AssignmentExpression (`for (x of a, b)`
                // rejects)
                let iter_mark = self.covers.len();
                let iter = if is_of { self.assign()? } else { self.expression()? };
                // the head pattern consumed ITS covers; the iterable is a
                // plain expression — covers inside it are illegal
                self.covers.truncate(head_mark);
                self.covers_done(iter_mark)?;
                enumerate = Some((at, iter));
            } else {
                self.covers_done(head_mark)?;
                init = Some(ForInit::Expr(e));
            }
        }
        self.no_in = saved_no_in;

        let (test, update);
        if enumerate.is_some() {
            self.expect(TokenKind::RParen)?;
            test = None;
            update = None;
        } else {
            self.expect(TokenKind::Semi)?;
            test = if self.at(TokenKind::Semi) { None } else { Some(self.expression()?) };
            self.expect(TokenKind::Semi)?;
            update = if self.at(TokenKind::RParen) { None } else { Some(self.expression()?) };
            self.expect(TokenKind::RParen)?;
        }
        let body = self.parse_statement()?;
        self.jctx.pop();
        Self::check_single_stmt(&body, loc, StmtPos::Loop, self.strict)?;
        Ok(Stmt::For(Box::new(ForStmt { init, test, update, body: Box::new(body), enumerate, is_of, is_await, enum_kind, loc })))
    }

    /// `for (var k = init in it)` (sloppy): evaluate `init`, then iterate.
    fn wrap_var_init_decl(
        &mut self,
        decls: Vec<VarDeclarator>,
        kind: VarKind,
        target: AssignTarget,
        iter: Expr,
        body: Stmt,
        is_of: bool,
        is_await: bool,
        loc: Loc,
    ) -> JsResult<Stmt> {
        if decls.len() == 1 && decls[0].init.is_some() {
            let d = &decls[0];
            let init_expr = d.init.clone().unwrap();
            let bind = Stmt::Var {
                decls: vec![VarDeclarator { target: d.target.clone(), init: Some(init_expr) }],
                kind,
                loc,
            };
            let inner = Stmt::For(Box::new(ForStmt {
                init: None,
                test: None,
                update: None,
                body: Box::new(body),
                enumerate: Some((target, iter)),
                is_of,
                is_await,
                // the head binding was split out into `bind` above
                enum_kind: None,
                loc,
            }));
            Ok(Stmt::Block(Block { stmts: vec![bind, inner], loc }))
        } else {
            Err(JsError::syntax("invalid for-in/of head", loc))
        }
    }

    fn switch_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::Switch)?;
        let lbl = self.pending_label.take();
        self.jctx.push(JC::Switch(lbl));
        self.expect(TokenKind::LParen)?;
        let disc = self.expression()?;
        self.expect(TokenKind::RParen)?;
        self.expect(TokenKind::LBrace)?;
        let mut cases: Vec<SwitchCase> = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at_eof() {
            let test = if self.eat_kw(Keyword::Case) {
                Some(self.expression()?)
            } else {
                self.expect_kw(Keyword::Default)?;
                None
            };
            self.expect(TokenKind::Colon)?;
            let mut body = Vec::new();
            while !self.at(TokenKind::RBrace) && !self.at_kw(Keyword::Case) && !self.at_kw(Keyword::Default) && !self.at_eof() {
                body.push(self.parse_statement()?);
            }
            cases.push(SwitchCase { test, body });
        }
        self.expect(TokenKind::RBrace)?;
        self.jctx.pop();
        Ok(Stmt::Switch { disc: Box::new(disc), cases, loc })
    }

    fn try_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::Try)?;
        let body = self.block_body()?;
        let catch = if self.eat_kw(Keyword::Catch) {
            let target = if self.eat(TokenKind::LParen) {
                let t = self.bind_target()?;
               // strict: a catch binding may not be eval/arguments
               if let AssignTarget::Pattern(ref p, _) = t {
                   self.check_restricted_pattern(p, loc)?;
               }
                self.expect(TokenKind::RParen)?;
                Some(t)
            } else {
                None
            };
            Some(CatchClause { target, body: self.block_body()? })
        } else {
            None
        };
        let finally = if self.eat_kw(Keyword::Finally) { Some(self.block_body()?) } else { None };
        if catch.is_none() && finally.is_none() {
            return Err(self.syn_at("missing catch or finally after try", loc));
        }
        Ok(Stmt::Try { body, catch, finally, loc })
    }

    fn return_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::Return)?;
        // spec 16.0 (StatementList[~Return]): a static block bans `return`
        // at its own statement level (arrows inherit the ban, functions
        // clear it); script/eval top level bans it outright (ng-pinned)
        if self.st_ret {
            return Err(self.syn_at("return in a static initializer block", loc));
        }
        if self.no_return {
            return Err(self.syn_at("return not in a function", loc));
        }
        let arg = if self.at(TokenKind::Semi) || self.at_eof() || self.at(TokenKind::RBrace) || self.cur().lf {
            None
        } else {
            Some(self.expression()?)
        };
        self.semi()?;
        Ok(Stmt::Return { arg, loc })
    }

    fn throw_stmt(&mut self) -> JsResult<Stmt> {
        let loc = self.expect_kw(Keyword::Throw)?;
        if self.cur().lf {
            return Err(self.syn_at("illegal newline after throw", loc));
        }
        let arg = self.expression()?;
        self.semi()?;
        Ok(Stmt::Throw { arg: Box::new(arg), loc })
    }

    /// break/continue target resolution (ng-pinned): scanning outward from
    /// the innermost frame to the nearest `Func` boundary — a labeled break
    /// binds a Loop/Switch/Block frame with that label, a bare break binds
    /// any Loop/Switch, `continue` only Loops
    fn check_jump(&self, label: Option<&Atom>, cont: bool, loc: Loc) -> JsResult<()> {
        for jc in self.jctx.iter().rev() {
            match jc {
                JC::Func => break,
                JC::Loop(l) => match label {
                    None => return Ok(()),
                    Some(w) if l.as_ref() == Some(w) => return Ok(()),
                    _ => {}
                },
                JC::Switch(l) => {
                    if !cont {
                        match label {
                            None => return Ok(()),
                            Some(w) if l.as_ref() == Some(w) => return Ok(()),
                            _ => {}
                        }
                    }
                }
                JC::Block(l) => {
                    if !cont && label.is_some() && l.as_ref() == label {
                        return Ok(());
                    }
                }
            }
        }
        Err(self.syn_at(
            if label.is_some() {
                "break/continue label not found"
            } else if cont {
                "continue must be inside loop"
            } else {
                "break must be inside loop or switch"
            },
            loc,
        ))
    }

    fn jump_stmt(&mut self, cont: bool) -> JsResult<Stmt> {
        let tk = self.bump();
        let loc = tk.loc;
        let label = if self.at(TokenKind::Semi) || self.at_eof() || self.at(TokenKind::RBrace) || self.cur().lf {
            None
        } else {
            match self.ident() {
                Some((a, _)) => {
                    self.p += 1;
                    Some(a)
                }
                None => None,
            }
        };
        self.check_jump(label.as_ref(), cont, loc)?;
        self.semi()?;
        Ok(if cont { Stmt::Continue { label, loc } } else { Stmt::Break { label, loc } })
    }

    // ————————————————————— modules —————————————————————

    fn import_stmt(&mut self, loc: Loc) -> JsResult<Stmt> {
        // dynamic `import(...)` is an expression statement
        if self.ahead(1).kind == TokenKind::LParen {
            return self.expr_stmt();
        }
        self.expect_kw(Keyword::Import)?;
        let mut decl = ImportDecl { default_local: None, namespace_local: None, named: Vec::new(), source: Rc::from("") };
        if matches!(self.cur().kind, TokenKind::Str(_)) {
            // bare: import "mod";
        } else {
            if let Some((a, _)) = self.ident() {
                // default import (also covers contextual idents); reject reserved
                let nxt = self.ahead(1).kind.clone();
                let is_from = matches!(&nxt, TokenKind::Ident(t) if t.as_str() == "from");
                if nxt == TokenKind::Comma || is_from {
                    decl.default_local = Some(a);
                    self.p += 1;
                    self.eat(TokenKind::Comma);
                }
            }
            if self.at(TokenKind::Bin(BinOpTok::Mul)) {
                // import * as ns from
                self.p += 1;
                if !self.eat_word_lit("as") {
                    return Err(self.syn("expected `as` after `*` in import"));
                }
                let (a, _) = self.ident_req()?;
                decl.namespace_local = Some(a);
            } else if self.at(TokenKind::LBrace) {
                self.p += 1;
                while !self.at(TokenKind::RBrace) && !self.at_eof() {
                    let imported = self.module_export_name()?;
                    let local = if self.eat_word_lit("as") {
                        let (a, _) = self.ident_req()?;
                        a
                    } else {
                        imported.clone()
                    };
                    decl.named.push((imported, local));
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(TokenKind::RBrace)?;
            }
            if !self.eat_word_lit("from") {
                return Err(self.syn("expected `from` in import declaration"));
            }
        }
        // ImportBinding Identifiers may never be eval/arguments (spec
        // 16.2.4; module code is always strict)
        {
            let mut names: Vec<Atom> = Vec::new();
            names.extend(decl.default_local.clone());
            names.extend(decl.namespace_local.clone());
            names.extend(decl.named.iter().map(|(_, l)| l.clone()));
            for a in names {
                if matches!(a.as_str(), "eval" | "arguments") {
                    return Err(self.syn_at("invalid import binding", loc));
                }
            }
        }
        decl.source = match &self.cur().kind {
            TokenKind::Str(s) => {
                let s = s.clone();
                self.p += 1;
                s
            }
            _ => return Err(self.syn_at("import source must be a string literal", loc)),
        };
        self.semi()?;
        Ok(Stmt::Import { decl, loc })
    }

    /// `"x"` or identifier-ish export/import name.
    fn module_export_name(&mut self) -> JsResult<Atom> {
        match &self.cur().kind {
            TokenKind::Str(s) => {
                let txt: String = (**s).into();
                self.p += 1;
                Ok(self.cx.intern(&txt))
            }
            _ => {
                let (a, _) = self.ident_req()?;
                Ok(a)
            }
        }
    }

    fn export_stmt(&mut self, loc: Loc) -> JsResult<Stmt> {
        self.expect_kw(Keyword::Export)?;
        let decl;
        // `default` is a MARKER: only the unescaped spelling opens a default
        // export (ng-pinned: `export d\u0065fault 0` is a SyntaxError)
        if self.eat_kw_lit(Keyword::Default) {
            decl = if self.at_kw(Keyword::Function) {
                ExportDecl::DefaultFunc(Rc::new(self.function(Some(false), false, self.start_at(self.p))?))
            } else if self.at_kw_lit(Keyword::Async) && self.ahead(1).kind == TokenKind::Keyword(Keyword::Function) && !self.ahead(1).lf {
                let start_off = self.start_at(self.p);
                self.p += 1;
                ExportDecl::DefaultFunc(Rc::new(self.function(Some(true), false, start_off)?))
            } else if self.at_kw(Keyword::Class) {
                ExportDecl::DefaultClass(Rc::new(self.class()?))
            } else {
                ExportDecl::DefaultExpr(self.assign()?)
            };
            self.semi()?;
        } else if self.at(TokenKind::Bin(BinOpTok::Mul)) {
            self.p += 1;
            let alias = if self.eat_word_lit("as") { Some(self.module_export_name()?) } else { None };
            if !self.eat_word_lit("from") {
                return Err(self.syn("expected `from` in export"));
            }
            let source = self.str_specifier()?;
            self.semi()?;
            decl = ExportDecl::All { source, alias };
        } else if self.at(TokenKind::LBrace) {
            self.p += 1;
            let mut names: Vec<(Atom, Atom)> = Vec::new();
            while !self.at(TokenKind::RBrace) && !self.at_eof() {
                let local = self.module_export_name()?;
                let exported = if self.eat_word_lit("as") { self.module_export_name()? } else { local.clone() };
                names.push((local, exported));
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
            self.expect(TokenKind::RBrace)?;
            // `export {a} from "./m"` — names resolve against the source ns
            let source = if self.eat_word_lit("from") { Some(self.str_specifier()?) } else { None };
            self.semi()?;
            decl = ExportDecl::Named { names, source };
        } else if matches!(self.cur().kind, TokenKind::Keyword(Keyword::Var) | TokenKind::Keyword(Keyword::Const)) || (self.at_kw(Keyword::Let) && self.let_is_decl()) {
            let kind = decl_kind(&self.cur().kind);
            self.p += 1;
            let decls = self.declarators(kind)?;
            self.semi()?;
            decl = ExportDecl::Var { decls, kind };
        } else if self.at_kw(Keyword::Function) {
            decl = ExportDecl::Func(Rc::new(self.function(Some(false), false, self.start_at(self.p))?));
        } else if self.at_kw_lit(Keyword::Async) && self.ahead(1).kind == TokenKind::Keyword(Keyword::Function) && !self.ahead(1).lf {
            let start_off = self.start_at(self.p);
            self.p += 1;
            decl = ExportDecl::Func(Rc::new(self.function(Some(true), false, start_off)?));
        } else if self.at_kw(Keyword::Class) {
            decl = ExportDecl::Class(Rc::new(self.class()?));
        } else {
            return Err(self.syn_at("invalid export declaration", loc));
        }
        Ok(Stmt::Export { decl, loc })
    }

    fn str_specifier(&mut self) -> JsResult<Rc<str>> {
        match &self.cur().kind {
            TokenKind::Str(s) => {
                let s = s.clone();
                self.p += 1;
                Ok(s)
            }
            _ => Err(self.syn("expected a string module specifier")),
        }
    }

    // ————————————————————— expressions —————————————————————

    fn expression(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let first = self.assign()?;
        if !self.at(TokenKind::Comma) {
            return Ok(first);
        }
        let loc = first_loc(&first);
        let mut parts = vec![first];
        while self.eat(TokenKind::Comma) {
            parts.push(self.assign()?);
        }
        Ok(Expr::Seq(parts, loc))
    }

    fn assign(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        // arrow functions (incl. async arrows) first
        if let Some(arrow) = self.try_arrow()? {
            return Ok(arrow);
        }
        let saved_no_in = self.no_in;
        let lhs_start_paren = self.at(TokenKind::LParen);
        let lhs_mark = self.covers.len();
        let lhs = self.conditional()?;
        if let Some(op) = assign_op_of(&self.cur().kind) {
            // a parenthesized LHS disables NamedEvaluation (spec 13.15.1 RS,
            // node-verified: `(fn) = function(){}` leaves fn.name === "")
            let lhs_paren = lhs_start_paren;
            let loc = self.bump().loc;
            // ParenthesizedExpression is not an AssignmentTarget (spec 13.15.1):
            // `({}) = x`, `([a]) = y` are SyntaxErrors — destructuring must
            // wrap the WHOLE assignment (`({a} = obj)`), never just the
            // pattern. A nested assign already consumed its own `=`, so the
            // valid wrapped form lands here as Expr::Assign and passes.
            if lhs_start_paren && matches!(lhs, Expr::Object { .. } | Expr::Array { .. }) {
                return Err(self.syn_at("invalid destructuring target position: wrap the whole assignment, not the pattern", loc));
            }
            let target = to_assign_target(lhs)?;
            // strict: eval/arguments may not be assigned (spec 13.15.1)
            self.check_restricted_assign(&target, loc)?;
            // the LHS pattern consumed every Cover of its span
            self.covers.truncate(lhs_mark);
            let value = self.assign()?;
            self.no_in = saved_no_in;
            return Ok(Expr::Assign { target: Box::new(target), op, value: Box::new(value), loc, lhs_paren });
        }
        Ok(lhs)
    }

    /// Backtracking arrow-function probe at the current position.
    fn try_arrow(&mut self) -> JsResult<Option<Expr>> {
        let loc = self.loc();
        let mut is_async = false;
        let mut j = self.p;
        // `async` is an arrow marker ONLY unescaped: `\u0061sync x => x`
        // makes `async` a plain IdentifierName (two idents ⇒ SyntaxError)
        if self.at_kw_lit(Keyword::Async) {
            let n = self.ahead(1);
            if n.lf {
                return Ok(None);
            }
            if n.kind != TokenKind::LParen && !is_ident_kind(&n.kind) {
                return Ok(None);
            }
            is_async = true;
            j += 1;
        }
        let at = &self.t[j.min(self.t.len() - 1)];
        // single ident: x => ...
        if is_ident_kind(&at.kind) {
            let nxt = &self.t[(j + 1).min(self.t.len() - 1)];
            if nxt.kind == TokenKind::Arrow && !nxt.lf {
                let name = ident_text(&at.kind).unwrap_or_default();
                let start_off = self.t[if is_async { self.p } else { j }].start;
                self.p = j + 2;
                let a = self.intern(&name);
                let params = vec![FormalParam { pattern: ParamPattern::Ident(a), default: None, rest: false }];
                return self.finish_arrow(params, is_async, loc, start_off).map(Some);
            }
            return Ok(None);
        }
        if at.kind != TokenKind::LParen {
            return Ok(None);
        }
        // scan to matching `)` then require `=>`
        let mut depth = 0usize;
        let mut k = j;
        loop {
            match &self.t[k.min(self.t.len() - 1)].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                TokenKind::EOF => return Ok(None),
                _ => {}
            }
            k += 1;
            if k >= self.t.len() {
                return Ok(None);
            }
        }
        let arrow = &self.t[(k + 1).min(self.t.len() - 1)];
        if arrow.kind != TokenKind::Arrow || arrow.lf {
            return Ok(None);
        }
        // commit
        let start_off = self.t[if is_async { self.p } else { j }].start;
        self.p = j + 1;
        let params = self.arrow_params()?;
        self.expect(TokenKind::RParen)?;
        self.expect(TokenKind::Arrow)?;
        self.finish_arrow(params, is_async, loc, start_off).map(Some)
    }

    fn arrow_params(&mut self) -> JsResult<Vec<FormalParam>> {
        let mut params = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at_eof() {
            if self.eat(TokenKind::Comma) {
                continue;
            }
            if self.eat(TokenKind::Ellipsis) {
                let t = self.bind_target()?;
                params.push(FormalParam { pattern: param_pattern(t), default: None, rest: true });
                break;
            }
            let t = self.bind_target()?;
            let default = if self.eat(TokenKind::Assign) { Some(self.assign()?) } else { None };
            params.push(FormalParam { pattern: param_pattern(t), default, rest: false });
            if !self.at(TokenKind::Comma) {
                break;
            }
        }
        Ok(params)
    }

    fn finish_arrow(&mut self, params: Vec<FormalParam>, is_async: bool, loc: Loc, start_off: u32) -> JsResult<Expr> {
        self.jctx.push(JC::Func);
        let r = self.finish_arrow_inner(params, is_async, loc, start_off);
        self.jctx.pop();
        r
    }

    fn finish_arrow_inner(&mut self, params: Vec<FormalParam>, is_async: bool, loc: Loc, start_off: u32) -> JsResult<Expr> {
        let saved_no_in = std::mem::replace(&mut self.no_in, false);
        let saved_depth = self.depth.replace(1);
        let saved_strict = self.strict;
        // an arrow is never a generator: `yield` closes to an identifier/error
        let saved_in_gen = std::mem::replace(&mut self.in_gen, false);
        let saved_in_fnc = std::mem::replace(&mut self.in_fnc, true);
        let saved_nr = std::mem::replace(&mut self.no_return, false);
        // an arrow owns its `return` (clears the static-block ban, ng);
        // `field_track` is INHERITED — an arrow is not an `arguments` scope
        let saved_sr = std::mem::replace(&mut self.st_ret, false);
        let (body, is_expr_body) = if self.at(TokenKind::LBrace) {
            (self.block_body()?, false)
        } else {
            let e = self.assign()?;
            let eloc = first_loc(&e);
            let b = Block { stmts: vec![Stmt::Return { arg: Some(e), loc: eloc }], loc };
            (b, true)
        };
        let body_strict = prologue_strict(&body);
        let strict = saved_strict || body_strict;
        self.strict = saved_strict;
        self.no_in = saved_no_in;
        self.depth.set(saved_depth);
        self.st_ret = saved_sr;
        self.no_return = saved_nr;
        self.in_gen = saved_in_gen;
        self.in_fnc = saved_in_fnc;
        check_strict_body_params(&params, body_strict, loc)?;
        check_param_dupes(&params, true, false, strict, loc)?;
        check_lex_param_collision(&params, &body, loc)?;
        let scope = scope_of(&params, &body.stmts, strict, false);
        Ok(Expr::Arrow(
            Rc::new(FunctionDef {
                needs_arguments: false,
                name: None,
                params,
                body,
                is_arrow: true,
                is_async,
                is_generator: false,
                is_expr_body,
                is_strict: strict,
                scope,
                loc,
                span: (start_off, self.end_of_prev()),
            }),
            loc,
        ))
    }

    fn conditional(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let cond = self.nullish()?;
        if !self.eat(TokenKind::QuestionMark) {
            return Ok(cond);
        }
        let saved = std::mem::replace(&mut self.no_in, false);
        let cons = self.assign()?;
        self.no_in = saved;
        self.expect(TokenKind::Colon)?;
        let alt = self.assign()?;
        let cloc = first_loc(&cond);
        Ok(Expr::Cond { cond: Box::new(cond), cons: Box::new(cons), alt: Box::new(alt), loc: cloc })
    }

    fn nullish(&mut self) -> JsResult<Expr> {
        // spec 13.15: `??` may not have an un-parenthesized `||` / `&&`
        // operand — `a || b ?? c`, `a ?? b || c` are SyntaxErrors, while
        // `a ?? (b || c)` and `(a || b) ?? c` stay legal
        let lp = self.at(TokenKind::LParen);
        let mut lhs = self.or()?;
        let mut lhs_mixed = !lp && is_or_and_chain(&lhs);
        while self.at(TokenKind::Coalesce) {
            if lhs_mixed {
                return Err(self.syn_at("'??' cannot be mixed with '||' or '&&' without parentheses", self.loc()));
            }
            self.p += 1;
            let rp = self.at(TokenKind::LParen);
            let rhs = self.or()?;
            if !rp && is_or_and_chain(&rhs) {
                return Err(self.syn_at("'??' cannot be mixed with '||' or '&&' without parentheses", self.loc()));
            }
            let lloc = first_loc(&lhs);

            lhs = Expr::Logical { op: LogicalOp::Coalesce, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
            lhs_mixed = false;
        }
        Ok(lhs)
    }

    fn or(&mut self) -> JsResult<Expr> {
        let mut lhs = self.and()?;
        while self.at(TokenKind::Or) {
            self.p += 1;
            let rhs = self.and()?;
            let lloc = first_loc(&lhs);

            let lloc = first_loc(&lhs);
            lhs = Expr::Logical { op: LogicalOp::Or, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
        }
        Ok(lhs)
    }

    fn and(&mut self) -> JsResult<Expr> {
        let mut lhs = self.bit_or()?;
        while self.at(TokenKind::And) {
            self.p += 1;
            let rhs = self.bit_or()?;
            let lloc = first_loc(&lhs);

            let lloc = first_loc(&lhs);
            lhs = Expr::Logical { op: LogicalOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
        }
        Ok(lhs)
    }

    fn bit_or(&mut self) -> JsResult<Expr> {
        let mut lhs = self.bit_xor()?;
        while self.at(TokenKind::Bin(BinOpTok::BitOr)) {
            self.p += 1;
            let rhs = self.bit_xor()?;
            let lloc = first_loc(&lhs);

            let lloc = first_loc(&lhs);
            lhs = Expr::Binary { op: BinaryOp::BitOr, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
        }
        Ok(lhs)
    }

    fn bit_xor(&mut self) -> JsResult<Expr> {
        let mut lhs = self.bit_and()?;
        while self.at(TokenKind::Bin(BinOpTok::BitXor)) {
            self.p += 1;
            let rhs = self.bit_and()?;
            let lloc = first_loc(&lhs);

            let lloc = first_loc(&lhs);
            lhs = Expr::Binary { op: BinaryOp::BitXor, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
        }
        Ok(lhs)
    }

    fn bit_and(&mut self) -> JsResult<Expr> {
        let mut lhs = self.equality()?;
        while self.at(TokenKind::Bin(BinOpTok::BitAnd)) {
            self.p += 1;
            let rhs = self.equality()?;
            let lloc = first_loc(&lhs);

            let lloc = first_loc(&lhs);
            lhs = Expr::Binary { op: BinaryOp::BitAnd, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc };
        }
        Ok(lhs)
    }

    fn equality(&mut self) -> JsResult<Expr> {
        let mut lhs = self.relational()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Bin(BinOpTok::Seq) => BinaryOp::Seq,
                TokenKind::Bin(BinOpTok::Eq) => BinaryOp::Eq,
                TokenKind::Bin(BinOpTok::Ne) => BinaryOp::Ne,
                TokenKind::Bin(BinOpTok::SNe) => BinaryOp::SNe,
                _ => break,
            };
            self.p += 1;
            let rhs = self.relational()?;
            { let lloc = first_loc(&lhs); lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc }; }
        }
        Ok(lhs)
    }

    fn relational(&mut self) -> JsResult<Expr> {
        // `#x in obj`: a private name as the LHS of `in` is a brand check,
        // not an operand (spec BinaryExpression :: PrivateIdentifier `in`).
        // Reaching this point already required an open class frame, so an
        // unbound `#x` reports through the frame resolution at class close.
        if let TokenKind::PrivateName(n) = self.cur().kind.clone() {
            if self.ahead(1).kind == TokenKind::Keyword(Keyword::In) && !self.no_in {
                let loc = self.loc();
                self.p += 1;
                let a = self.intern(&n);
                self.use_private(a.clone(), loc)?;
                self.p += 1; // `in`
                let obj = self.shift()?;
                return Ok(Expr::BrandCheck(a, Box::new(obj), loc));
            }
        }
        let mut lhs = self.shift()?;
        loop {
            let op = match &self.cur().kind {
                TokenKind::Bin(BinOpTok::Lt) => BinaryOp::Lt,
                TokenKind::Bin(BinOpTok::Le) => BinaryOp::Le,
                TokenKind::Bin(BinOpTok::Gt) => BinaryOp::Gt,
                TokenKind::Bin(BinOpTok::Ge) => BinaryOp::Ge,
                TokenKind::Keyword(Keyword::InstanceOf) => BinaryOp::InstanceOf,
                TokenKind::Keyword(Keyword::In) if !self.no_in => BinaryOp::In,
                _ => break,
            };
            self.p += 1;
            let rhs = self.shift()?;
            { let lloc = first_loc(&lhs); lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc }; }
        }
        Ok(lhs)
    }

    fn shift(&mut self) -> JsResult<Expr> {
        let mut lhs = self.additive()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Bin(BinOpTok::Shl) => BinaryOp::Shl,
                TokenKind::Bin(BinOpTok::Shr) => BinaryOp::Shr,
                TokenKind::Bin(BinOpTok::Ushr) => BinaryOp::Ushr,
                _ => break,
            };
            self.p += 1;
            let rhs = self.additive()?;
            { let lloc = first_loc(&lhs); lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc }; }
        }
        Ok(lhs)
    }

    fn additive(&mut self) -> JsResult<Expr> {
        let mut lhs = self.multiplicative()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Bin(BinOpTok::Add) => BinaryOp::Add,
                TokenKind::Bin(BinOpTok::Sub) => BinaryOp::Sub,
                _ => break,
            };
            self.p += 1;
            let rhs = self.multiplicative()?;
            { let lloc = first_loc(&lhs); lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc }; }
        }
        Ok(lhs)
    }

    fn multiplicative(&mut self) -> JsResult<Expr> {
        let mut lhs = self.exponent()?;
        loop {
            let op = match self.cur().kind {
                TokenKind::Bin(BinOpTok::Mul) => BinaryOp::Mul,
                TokenKind::Bin(BinOpTok::Div) => BinaryOp::Div,
                TokenKind::Bin(BinOpTok::Mod) => BinaryOp::Mod,
                _ => break,
            };
            self.p += 1;
            let rhs = self.exponent()?;
            { let lloc = first_loc(&lhs); lhs = Expr::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc }; }
        }
        Ok(lhs)
    }

    /// `**` is right-associative and its left operand is unary-or-tighter.
    fn exponent(&mut self) -> JsResult<Expr> {
        // spec ExponentiationExpression :: UpdateExpression [** ...]: the
        // BASE may not START with a prefix unary operator (`-a ** 2`,
        // `void 1 ** 2`) — ambiguity guard, spec 13.5.1.2, node-pinned.
        // Token-level check (parens are transparent in this AST, so the
        // valid wrapped form `(-a) ** 2` starts with `(` and passes).
        let starts_unary = matches!(
            self.cur().kind,
            TokenKind::Not | TokenKind::Tilde | TokenKind::Bin(BinOpTok::Add | BinOpTok::Sub | BinOpTok::Pow)
        ) || matches!(self.cur().kind, TokenKind::Keyword(kw) if matches!(kw, Keyword::TypeOf | Keyword::Void | Keyword::Delete));
        let lhs = self.unary()?;
        if self.at(TokenKind::Bin(BinOpTok::Pow)) {
            if starts_unary {
                return Err(self.syn_at("unary expression cannot be the base of '**' — parenthesize it", self.loc()));
            }
            self.p += 1;
            let rhs = self.exponent()?;
            let lloc = first_loc(&lhs);

            return Ok(Expr::Binary { op: BinaryOp::Pow, lhs: Box::new(lhs), rhs: Box::new(rhs), loc: lloc });
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let tk = self.cur().clone();
        match tk.kind {
            TokenKind::Not => {
                self.p += 1;
                Ok(Expr::Unary { op: UnaryOp::Not, arg: Box::new(self.unary()?), loc: tk.loc })
            }
            TokenKind::Tilde => {
                self.p += 1;
                Ok(Expr::Unary { op: UnaryOp::BNot, arg: Box::new(self.unary()?), loc: tk.loc })
            }
            TokenKind::Bin(BinOpTok::Sub) => {
                self.p += 1;
                let arg = self.unary()?;
                if let Expr::Number(n, _) = &arg {
                    return Ok(Expr::Number(-*n, tk.loc));
                }
                Ok(Expr::Unary { op: UnaryOp::Neg, arg: Box::new(arg), loc: tk.loc })
            }
            TokenKind::Bin(BinOpTok::Add) => {
                self.p += 1;
                Ok(Expr::Unary { op: UnaryOp::Pos, arg: Box::new(self.unary()?), loc: tk.loc })
            }
            TokenKind::Keyword(Keyword::TypeOf) => {
                self.p += 1;
                Ok(Expr::Unary { op: UnaryOp::TypeOf, arg: Box::new(self.unary()?), loc: tk.loc })
            }
            TokenKind::Keyword(Keyword::Void) => {
                self.p += 1;
                Ok(Expr::Unary { op: UnaryOp::Void, arg: Box::new(self.unary()?), loc: tk.loc })
            }
            TokenKind::Keyword(Keyword::Delete) => {
                self.p += 1;
                let arg: Expr = self.unary()?;
                // Early errors (spec 13.5.1.3):
                // - strict code may not `delete` a bare identifier
                // - `delete` of a PrivateName is always illegal (class bodies
                //   are implicitly strict, spec 15.7.1)
                match &arg {
                    Expr::Ident(a, _) => {
                        if self.strict {
                            return Err(self.syn_at(&format!("must not call delete: '{}'", a.as_str()), tk.loc));
                        }
                    }
                    Expr::Member { prop: MemberProp::Private(_), .. } => {
                        return Err(self.syn_at("Private identifiers are not allowed in delete expressions", tk.loc));
                    }
                    _ => {}
                }
                Ok(Expr::Unary { op: UnaryOp::Delete, arg: Box::new(arg), loc: tk.loc })
            }
            TokenKind::Inc | TokenKind::Dec => {
                self.p += 1;
                let arg = self.unary()?;
                self.check_update_target(&arg, tk.loc)?;
                if let Expr::Ident(a, _) = &arg {
                    if self.ident_restricted(a) {
                        return Err(self.restricted_err(tk.loc));
                    }
                }
                Ok(Expr::Update { prefix: true, inc: tk.kind == TokenKind::Inc, arg: Box::new(arg), loc: tk.loc })
            }
            TokenKind::Keyword(Keyword::Await) => {
                // bare `await` is a contextual identifier when not followed by an operand
                let n = self.ahead(1);
                if n.lf || matches!(n.kind, TokenKind::Semi | TokenKind::Comma | TokenKind::Colon | TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace | TokenKind::Arrow | TokenKind::EOF) {
                    self.p += 1;
                    let a = self.intern("await");
                    return Ok(Expr::Ident(a, tk.loc));
                }
                self.p += 1;
                Ok(Expr::Await(Box::new(self.unary()?), tk.loc))
            }
            TokenKind::Keyword(Keyword::Yield) => {
                // `yield` is a reserved word outside generators (strict code,
                // and any non-generator body — `yield x = 1;` juxtaposes to a
                // SyntaxError exactly as in V8). Inside a generator it is the
                // YieldExpression operator.
                if !self.in_gen {
                    self.p += 1;
                    if self.strict {
                        return Err(self.syn_at("invalid identifier 'yield' in strict mode", tk.loc));
                    }
                    let a = self.intern("yield");
                    return Ok(Expr::Ident(a, tk.loc));
                }
                // lookahead is relative to the (still unconsumed) `yield`
                let n_kind = self.ahead(1).kind.clone();
                let n_lf = self.ahead(1).lf;
                self.p += 1;
                if n_lf || matches!(n_kind, TokenKind::Semi | TokenKind::Comma | TokenKind::Colon | TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace | TokenKind::Arrow | TokenKind::EOF) {
                    let a = self.intern("yield");
                    return Ok(Expr::Ident(a, tk.loc));
                }
                let delegate = self.eat(TokenKind::Bin(BinOpTok::Mul));
                let arg = if self.at(TokenKind::Semi) || self.at_eof() || matches!(self.cur().kind, TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace | TokenKind::Comma | TokenKind::Colon) {
                    None
                } else {
                    Some(Box::new(self.assign()?))
                };
                Ok(Expr::Yield { arg, delegate, loc: tk.loc })
            }
            _ => self.postfix(),
        }
    }

    fn postfix(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let lhs = self.call_member()?;
        let tk = self.cur();
        if (tk.kind == TokenKind::Inc || tk.kind == TokenKind::Dec) && !tk.lf {
            let loc = tk.loc;
            let inc = tk.kind == TokenKind::Inc;
            self.p += 1;
            self.check_update_target(&lhs, loc)?;
            if let Expr::Ident(a, _) = &lhs {
                if self.ident_restricted(a) {
                    return Err(self.restricted_err(loc));
                }
            }
            return Ok(Expr::Update { prefix: false, inc, arg: Box::new(lhs), loc });
        }
        Ok(lhs)
    }

    /// UpdateExpression targets (spec 13.3.1/13.4.1): only an
    /// IdentifierReference or a MemberExpression (non-optional) may be
    /// incremented — `++this`, `++new.target`, `f()++`, `(--x)++`,
    /// `++a?.b` are early SyntaxErrors (node-pinned, parens don't help).
    fn check_update_target(&self, e: &Expr, loc: Loc) -> JsResult<()> {
        match e {
            Expr::Ident(..) => Ok(()),
            Expr::Member { optional, .. } if !optional => Ok(()),
            _ => Err(self.syn_at("invalid increment/decrement target", loc)),
        }
    }

    fn call_member(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let mut e = if self.at_kw(Keyword::New) {
            self.new_expr()?
        } else {
            self.primary()?
        };
        let mut chained = false;
        loop {
            let _d = self.enter()?;
            let tk = self.cur().clone();
            match tk.kind {
                TokenKind::Dot => {
                    let obj_is_super = matches!(e, Expr::Super(_));
                    self.p += 1;
                    if let TokenKind::PrivateName(n) = self.cur().kind.clone() {
                        // `super.#x`: a super property reference may not use a
                        // private name (spec MemberExpression:superPropertyName)
                        if obj_is_super {
                            return Err(self.syn_at("no private identifier allowed after 'super'", tk.loc));
                        }
                        let a = self.intern(&n);
                        self.p += 1;
                        self.use_private(a.clone(), tk.loc)?;
                        e = Expr::Member { obj: Box::new(e), prop: MemberProp::Private(a), computed: false, optional: false, loc: tk.loc };
                        continue;
                    }
                    if obj_is_super {
                        self.require_super_member(tk.loc)?;
                    }
                    let (a, _) = self.prop_name()?;
                    e = Expr::Member { obj: Box::new(e), prop: MemberProp::Ident(a), computed: false, optional: false, loc: tk.loc };
                }
                TokenKind::LBracket => {
                    let obj_is_super = matches!(e, Expr::Super(_));
                    self.p += 1;
                    let saved = std::mem::replace(&mut self.no_in, false);
                    let bmark = self.covers.len();
                    let prop = self.expression()?;
                    self.no_in = saved;
                    self.covers_done(bmark)?;
                    self.expect(TokenKind::RBracket)?;
                    if obj_is_super {
                        self.require_super_member(tk.loc)?;
                    }
                    e = Expr::Member { obj: Box::new(e), prop: MemberProp::Expr(Box::new(prop)), computed: true, optional: false, loc: tk.loc };
                }
                TokenKind::PrivateName(n) => {
                    self.p += 1;
                    let a = self.intern(&n);
                    self.use_private(a.clone(), tk.loc)?;
                    e = Expr::Member { obj: Box::new(e), prop: MemberProp::Private(a), computed: false, optional: false, loc: tk.loc };
                }
                TokenKind::LParen => {
                    if matches!(e, Expr::Super(_)) {
                        self.require_super_call(tk.loc)?;
                    }
                    let args = self.call_args()?;
                    e = Expr::Call { callee: Box::new(e), args, optional: false, loc: tk.loc };
                }
                TokenKind::OptionalChain => {
                    // `super?.x` / `super?.()` are SyntaxErrors (spec
                    // OptionalChainingPunctuation disallows a super base)
                    if matches!(e, Expr::Super(_)) {
                        return Err(self.syn_at("optional chaining is not allowed after 'super'", tk.loc));
                    }
                    self.p += 1;
                    chained = true;
                    match self.cur().kind {
                        TokenKind::LParen => {
                            let args = self.call_args()?;
                            e = Expr::Call { callee: Box::new(e), args, optional: true, loc: tk.loc };
                        }
                        TokenKind::LBracket => {
                            self.p += 1;
                            let saved = std::mem::replace(&mut self.no_in, false);
                            let prop = self.expression()?;
                            self.no_in = saved;
                            self.expect(TokenKind::RBracket)?;
                            e = Expr::Member { obj: Box::new(e), prop: MemberProp::Expr(Box::new(prop)), computed: true, optional: true, loc: tk.loc };
                        }
                        _ => {
                            let (a, _) = self.prop_name()?;
                            e = Expr::Member { obj: Box::new(e), prop: MemberProp::Ident(a), computed: false, optional: true, loc: tk.loc };
                        }
                    }
                }
                TokenKind::Template { head: true, .. } => {
                    // spec OptionalChain: a tagged template may not be the
                    // TAIL of an optional chain (`a?.fn\`x\``, `a?.[i]\`x\``)
                    if chained {
                        return Err(self.syn_at("tagged template is not allowed after optional chaining", tk.loc));
                    }
                    let mut t = self.template(true)?;
                    if let Expr::Template { tag, .. } = &mut t {
                        *tag = Some(Box::new(e));
                    }
                    e = t;
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn call_args(&mut self) -> JsResult<Vec<CallArg>> {
        self.expect(TokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at_eof() {
            if self.eat(TokenKind::Comma) {
                continue;
            }
            let arg_mark = self.covers.len();
            if self.eat(TokenKind::Ellipsis) {
                args.push(CallArg::Spread(self.assign()?));
            } else {
                args.push(CallArg::Expr(self.assign()?));
            }
            // an argument is a plain AssignmentExpression: no covers survive
            self.covers_done(arg_mark)?;
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(args)
    }

    fn new_expr(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let new_escaped = self.cur().escaped;
        let loc = self.expect_kw(Keyword::New)?;
        if self.at(TokenKind::Dot) {
            // `new.target` is a literal punctuator pair: BOTH keywords must
            // be spelt out (`\u006eew.target` / `new.t\u0061rget` are
            // SyntaxError — each escapes to a plain IdentifierName)
            if !new_escaped {
                if let Token { kind: TokenKind::Ident(a), escaped: false, .. } = self.ahead(1) {
                    if a.as_str() == "target" {
                        self.p += 2;
                        // new.target ONLY inside a non-arrow function body
                        // (spec 15.1.1.1; ng-pinned at module/script top)
                        if !self.nt_ok {
                            return Err(self.syn_at("new.target only allowed within functions", loc));
                        }
                        return Ok(Expr::NewTarget(loc));
                    }
                }
            }
            return Err(self.syn_at("invalid new expression", loc));
        }
        // `new import(...)` is a SyntaxError (spec NewExpression: a
        // dynamic import is not a constructor call; node-verified). The
        // check is token-level because parens are transparent in the AST:
        // `new (import(...))` IS valid (the ImportCall is covered).
        if self.at_kw(Keyword::Import) {
            return Err(self.syn_at("cannot use 'import' with new", loc));
        }
        let callee = if self.at_kw(Keyword::New) {
            self.new_expr()?
        } else {
            self.primary()?
        };
        let mut callee = callee;
        loop {
            match self.cur().kind {
                TokenKind::Dot => {
                    self.p += 1;
                    if let TokenKind::PrivateName(n) = self.cur().kind.clone() {
                        let a = self.intern(&n);
                        self.p += 1;
                        callee = Expr::Member { obj: Box::new(callee), prop: MemberProp::Private(a), computed: false, optional: false, loc: self.loc() };
                        continue;
                    }
                    let (a, _) = self.prop_name()?;
                    callee = Expr::Member { obj: Box::new(callee), prop: MemberProp::Ident(a), computed: false, optional: false, loc: self.loc() };
                }
                TokenKind::LBracket => {
                    self.p += 1;
                    let prop = self.expression()?;
                    self.expect(TokenKind::RBracket)?;
                    callee = Expr::Member { obj: Box::new(callee), prop: MemberProp::Expr(Box::new(prop)), computed: true, optional: false, loc: self.loc() };
                }
                _ => break,
            }
        }
        // `new super` is not valid: `super(...)` is a call, not something
        // `new` applies to. `new super.K(...)` (member above) is fine.
        if matches!(callee, Expr::Super(_)) {
            return Err(self.syn_at("invalid use of 'super'", loc));
        }
        let args = if self.at(TokenKind::LParen) { self.call_args()? } else { Vec::new() };
        Ok(Expr::New { callee: Box::new(callee), args, loc })
    }

    fn primary(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let tk = self.cur().clone();
        let str_bad = tk.str_strict_bad;
        match tk.kind {
            TokenKind::Number(n) => {
                self.reject_octal(&tk)?;
                self.p += 1;
                Ok(Expr::Number(n, tk.loc))
            }
            TokenKind::Str(s) => {
                // Annex B legacy escapes (`\1`, `\8`…): strict code rejects
                if self.strict && str_bad {
                    return Err(self.syn_at("octal escape sequences are forbidden in strict mode", tk.loc));
                }
                // `12n` (BigInt) arrives here as Str("12n") - kept verbatim.
                self.p += 1;
                Ok(Expr::Str(s, tk.loc))
            }
            TokenKind::Ident(_) => {
                let (a, l) = self.ident_req()?;
                // class field initializer / static block: these bodies are
                // anonymous functions with NO `arguments` (spec 15.7.7);
                // plain functions disarm the flag, arrows inherit it
                if self.field_track && a.as_str() == "arguments" {
                    return Err(self.syn_at("'arguments' identifier is not allowed in class field initializer", l));
                }
                Ok(Expr::Ident(a, l))
            }
            TokenKind::Keyword(Keyword::True) => {
                self.p += 1;
                Ok(Expr::Bool(true, tk.loc))
            }
            TokenKind::Keyword(Keyword::False) => {
                self.p += 1;
                Ok(Expr::Bool(false, tk.loc))
            }
            TokenKind::Keyword(Keyword::Null) => {
                self.p += 1;
                Ok(Expr::Null(tk.loc))
            }
            TokenKind::Template { .. } => self.template(false),
            TokenKind::RegExp(p, f) => {
                self.p += 1;
                // An invalid regexp LITERAL is an early (parse-time)
                // SyntaxError (spec 12.6.2): `var x = /(/` must throw before
                // any surrounding expression evaluates, so the harness's
                // `$DONOTEVALUATE()` scripts report phase `parse`. Compiling
                // at eval would run the statements that precede the literal
                // first.
                if !regexp_flags_ok(&f) {
                    return Err(self.syn_at("invalid regular expression flags", tk.loc));
                }
                crate::regexp::compile(&p, crate::regexp::LreFlags::parse(&f))
                    .map_err(|e| {
                        JsError::syntax(format!("Invalid regular expression: {}", e), tk.loc)
                    })?;
                Ok(Expr::RegExp { pattern: p, flags: f, loc: tk.loc })
            }
            TokenKind::LParen => {
                self.p += 1;
                // cover span: CoverInitializedNames recorded INSIDE this
                // group are legal ONLY if the group is immediately followed
                // by `=` (destructuring) or `=>` (arrow params) — spec's
                // re-analysis, ng-pinned (`(({a=1})={})` rejects: the inner
                // group closes before the `=`)
                let mark = self.covers.len();
                let saved = std::mem::replace(&mut self.no_in, false);
                let e = self.expression()?;
                self.no_in = saved;
                self.expect(TokenKind::RParen)?;
                if matches!(self.cur().kind, TokenKind::Assign) || matches!(self.cur().kind, TokenKind::Arrow) {
                    self.covers.truncate(mark); // consumed by the target
                } else {
                    self.covers_done(mark)?;
                }
                Ok(e)
            }
            TokenKind::LBracket => {
                self.p += 1;
                let mut items: Vec<ArrayItem> = Vec::new();
                // rest element must be last: set the flag when a spread is
                // followed by a comma / element / elision (cover re-check)
                let mut rest_comma = false;
                let mut seen_rest = false;
                while !self.at(TokenKind::RBracket) && !self.at_eof() {
                    if self.eat(TokenKind::Comma) {
                        if seen_rest {
                            rest_comma = true;
                        }
                        items.push(ArrayItem::Hole);
                        continue;
                    }
                    if self.eat(TokenKind::Ellipsis) {
                        seen_rest = true;
                        items.push(ArrayItem::Spread(self.assign()?));
                    } else {
                        items.push(ArrayItem::Expr(self.assign()?));
                    }
                    if self.eat(TokenKind::Comma) {
                        if seen_rest {
                            rest_comma = true;
                        }
                        continue;
                    }
                    break;
                }
                self.expect(TokenKind::RBracket)?;
                Ok(Expr::Array { items, loc: tk.loc, rest_comma })
            }
            TokenKind::LBrace => self.object_literal(),
            TokenKind::Keyword(Keyword::Function) => Ok(Expr::Function(Rc::new(self.function(None, false, tk.start)?), tk.loc)),
            TokenKind::Keyword(Keyword::Async) if !tk.escaped && self.ahead(1).kind == TokenKind::Keyword(Keyword::Function) && !self.ahead(1).lf => {
                self.p += 1;
                Ok(Expr::Function(Rc::new(self.function(Some(true), false, tk.start)?), tk.loc))
            }
            TokenKind::Keyword(Keyword::Class) => Ok(Expr::Class(Rc::new(self.class()?), tk.loc)),
            TokenKind::Keyword(Keyword::This) => {
                self.p += 1;
                Ok(Expr::This(tk.loc))
            }
            TokenKind::Keyword(Keyword::Super) => {
                self.p += 1;
                // a bare `super` is legal ONLY as a super() callee or the base
                // of a member access, and both need a [[HomeObject]] context
                // (spec 12.3.7)
                if self.at(TokenKind::LParen) {
                    self.require_super_call(tk.loc)?;
                } else if self.at(TokenKind::Dot) || self.at(TokenKind::LBracket) {
                    self.require_super_member(tk.loc)?;
                } else {
                    return Err(self.syn_at("invalid use of 'super'", tk.loc));
                }
                Ok(Expr::Super(tk.loc))
            }
            TokenKind::Keyword(Keyword::Import) => {
                self.p += 1;
                self.expect(TokenKind::LParen)?;
                let arg = self.assign()?;
                // second argument (import attributes) parses, is not honored
                let opts = if self.eat(TokenKind::Comma) && !self.at(TokenKind::RParen) {
                    Some(Box::new(self.assign()?))
                } else {
                    None
                };
                self.expect(TokenKind::RParen)?;
                Ok(Expr::ImportCall(Box::new(arg), opts, tk.loc))
            }
            TokenKind::Keyword(kw) if contextual(kw).is_some() => {
                // `yield` is a reserved word in strict code (spec ReservedWord:
                // Yield); it becomes an identifier only in sloppy non-generator
                // code. `await` remains an identifier (this engine has no
                // async-fn parse mode, see the runner's honest-skip gate).
                if matches!(kw, Keyword::Yield) && self.strict {
                    return Err(self.syn_at("invalid identifier 'yield' in strict mode", tk.loc));
                }
                let (a, l) = self.ident_req()?;
                Ok(Expr::Ident(a, l))
            }
            _ => Err(self.syn_at("unexpected token in expression", tk.loc)),
        }
    }

    fn object_literal(&mut self) -> JsResult<Expr> {
        let loc = self.expect(TokenKind::LBrace)?;
        let mut props: Vec<ObjectProp> = Vec::new();
        // rest property must be last: `,` or another prop after `...r`
        // flags the literal rest-target-invalid (cover re-check)
        let mut rest_comma = false;
        let mut seen_spread = false;
        while !self.at(TokenKind::RBrace) && !self.at_eof() {
            if self.eat(TokenKind::Comma) {
                if seen_spread {
                    rest_comma = true;
                }
                continue;
            }
            if self.eat(TokenKind::Ellipsis) {
                seen_spread = true;
                props.push(ObjectProp { key: PropKey::Ident(self.intern("__spread")), kind: ObjectPropKind::Spread(self.assign()?) });
                if !self.at(TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let tk = self.cur().clone();
            let mut is_gen = false;
            let mut is_async = false;
            let mut getset: Option<bool> = None;
            if self.at(TokenKind::Bin(BinOpTok::Mul)) {
                self.p += 1;
                is_gen = true;
            } else if self.at_kw_lit(Keyword::Get) && self.name_follows(1) {

                self.p += 1;
                getset = Some(true);
            } else if self.at_kw_lit(Keyword::Set) && self.name_follows(1) {
                self.p += 1;
                getset = Some(false);
            } else if self.at_kw_lit(Keyword::Async) && self.name_follows(1) && !self.ahead(1).lf {
                self.p += 1;
                is_async = true;
            }
            let key = self.prop_key()?;
            // private names exist only in class bodies (spec PropertyName
            // allows PrivateIdentifier only in ClassElementList)
            if let PropKey::Private(a) = &key {
                return Err(self.syn_at(&format!("private identifiers are not allowed in object literals: #{}", a.as_str()), tk.loc));
            }
            if self.at(TokenKind::LParen) {
                if is_gen && getset.is_some() {
                    return Err(self.syn_at("accessor cannot be a generator", tk.loc));
                }
                let mut f = self.method_body(is_async, is_gen, tk.start)?;
                f.name = None;
                let kind = match getset {
                    Some(true) => {
                        if !f.params.is_empty() {
                            return Err(self.syn_at("getter cannot have parameters", tk.loc));
                        }
                        ObjectPropKind::Getter(Rc::new(f))
                    }
                    Some(false) => {
                        if f.params.len() != 1 || f.params[0].rest {
                            return Err(self.syn_at("setter requires exactly one parameter", tk.loc));
                        }
                        ObjectPropKind::Setter(Rc::new(f))
                    }
                    None => ObjectPropKind::Method(Rc::new(f)),
                };
                props.push(ObjectProp { key, kind });
            } else if is_gen || is_async || getset.is_some() {
                return Err(self.syn_at("invalid object literal property", tk.loc));
            } else if self.eat(TokenKind::Colon) {
                let v = self.assign()?;
                props.push(ObjectProp { key, kind: ObjectPropKind::Value(v) });
            } else {
                match &key {
                    PropKey::Ident(a) => {
                        // shorthand requires an IdentifierReference (spec
                        // 13.2.5-1): a word reserved in the current mode
                        // cannot be shorthand (`{ if }` always, `{ static }`
                        // strict); contextual keywords (`{ get }`) are legal
                        if matches!(tk.kind, TokenKind::Keyword(kw) if reserved_kw(kw, self.strict)) {
                            return Err(self.syn_at(&format!("invalid shorthand property: '{}'", a.as_str()), tk.loc));
                        }
                        if self.eat(TokenKind::Assign) {
                            // CoverInitializedName: legal ONLY if the object
                            // is immediately consumed as a destructuring
                            // target (bind_target / to_assign_target clear the
                            // ledger); a leftover cover is rejected when the
                            // statement completes (see Parser::covers)
                            self.covers.push((a.clone(), tk.loc));
                            let saved = std::mem::replace(&mut self.no_in, false);
                            let init = self.assign()?;
                            self.no_in = saved;
                            let kind = ObjectPropKind::Value(Expr::Assign {
                                target: Box::new(AssignTarget::Ident(a.clone(), tk.loc)),
                                op: AssignOp::Set,
                                value: Box::new(init),
                                loc: tk.loc,
                                lhs_paren: false,
                            });
                            props.push(ObjectProp { key: key.clone(), kind });
                        } else {
                            props.push(ObjectProp { key: key.clone(), kind: ObjectPropKind::Shorthand(a.clone()) })
                        }
                    }
                    _ => return Err(self.syn_at("invalid shorthand property", tk.loc)),
                }
            }
            if seen_spread {
                rest_comma = true;
            }
            if !self.at(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBrace)?;
        Ok(Expr::Object { props, loc, rest_comma })
    }

    /// a property-name token follows at offset n (get/set/accessor probe)
    fn name_follows(&self, n: usize) -> bool {
        match &self.ahead(n).kind {
            TokenKind::Ident(_) | TokenKind::Str(_) | TokenKind::Number(_) | TokenKind::LBracket | TokenKind::PrivateName(_) => true,
            TokenKind::Keyword(kw) => matches!(kw, Keyword::If | Keyword::Else | Keyword::In | Keyword::New | Keyword::Try | Keyword::Do | Keyword::While | Keyword::Class | Keyword::Function | Keyword::Let | Keyword::Super | Keyword::Of | Keyword::Async | Keyword::Get | Keyword::Set | Keyword::Static | Keyword::Yield | Keyword::Await | Keyword::Delete | Keyword::Void | Keyword::Return | Keyword::This | Keyword::Null | Keyword::True | Keyword::False | Keyword::Var | Keyword::Const | Keyword::For | Keyword::Switch | Keyword::Default | Keyword::Import | Keyword::Export),
            _ => false,
        }
    }

    /// spec B.1 / 12.2.6.1: a zero-led integer literal (legacy octal or
    /// nonoctal `08`/`09`) is a SyntaxError in strict mode; the scanner
    /// flags it, every literal-use site routes through here.
    fn reject_octal(&self, tk: &Token) -> JsResult<()> {
        if self.strict && tk.octal {
            return Err(self.syn_at("octal integer literals are forbidden in strict mode", tk.loc));
        }
        Ok(())
    }

    fn reject_str_octal(&self, tk: &Token) -> JsResult<()> {
        if self.strict && tk.str_strict_bad {
            return Err(self.syn_at("octal escape sequences are forbidden in strict mode", tk.loc));
        }
        Ok(())
    }

    fn prop_key(&mut self) -> JsResult<PropKey> {
        let _d = self.enter()?;
        let tk = self.cur().clone();
        let str_bad = tk.str_strict_bad;
        match tk.kind {
            TokenKind::LBracket => {
                self.p += 1;
                let saved = std::mem::replace(&mut self.no_in, false);
                let e = self.assign()?;
                self.no_in = saved;
                self.expect(TokenKind::RBracket)?;
                Ok(PropKey::Computed(e))
            }
            TokenKind::Str(s) => {
                if self.strict && str_bad {
                    return Err(self.syn_at("octal escape sequences are forbidden in strict mode", tk.loc));
                }
                self.p += 1;
                Ok(PropKey::Str(s))
            }
            TokenKind::Number(n) => {
                self.reject_octal(&tk)?;
                self.p += 1;
                Ok(PropKey::Num(n))
            }
            TokenKind::PrivateName(n) => {
                self.p += 1;
                Ok(PropKey::Private(self.intern(&n)))
            }
            TokenKind::Ident(a) => {
                self.p += 1;
                Ok(PropKey::Ident(self.intern(&a)))
            }
            TokenKind::Keyword(kw) => {
                self.p += 1;
                Ok(PropKey::Ident(self.intern(kw.as_str())))
            }
            _ => Err(self.syn_at("invalid property key", tk.loc)),
        }
    }

    /// `` `text` `` / `` `a${expr}b${expr}c` ``.
    /// Parse a template literal. `tagged` marks it as the tail of a tagged
    /// template (`f` + backtick). An invalid escape (no cooked value) is an
    /// early SyntaxError when untagged; when tagged it is permitted here and
    /// becomes a runtime TypeError when the template object is built (spec
    /// 12.8.6, node-pinned).
    fn template(&mut self, tagged: bool) -> JsResult<Expr> {
        let tk = self.cur().clone();
        let (raw, cooked, tail) = match tk.kind {
            TokenKind::Template { raw, cooked, tail, .. } => (raw, cooked, tail),
            _ => return Err(self.syn_at("expected template literal", tk.loc)),
        };
        self.p += 1;
        let mut parts: Vec<Rc<str>> = vec![raw];
        let mut cooked_parts: Vec<Option<Rc<str>>> = vec![cooked];
        let mut exprs: Vec<Expr> = Vec::new();
        if !tail {
            loop {
                let saved = std::mem::replace(&mut self.no_in, false);
                let e = self.expression()?;
                self.no_in = saved;
                exprs.push(e);
                let t2 = self.cur().clone();
                match t2.kind {
                    TokenKind::Template { raw, cooked, tail, head: _ } => {
                        parts.push(raw);
                        cooked_parts.push(cooked);
                        self.p += 1;
                        if tail {
                            break;
                        }
                    }
                    _ => return Err(self.syn_at("unterminated template literal", t2.loc)),
                }
            }
        }
        let all_cooked: Option<Vec<Rc<str>>> = cooked_parts.into_iter().collect();
        match all_cooked {
            Some(cooked) => Ok(Expr::Template { parts, cooked: Some(cooked), exprs, tag: None, loc: tk.loc }),
            None if tagged => Ok(Expr::Template { parts, cooked: None, exprs, tag: None, loc: tk.loc }),
            None => Err(self.syn_at("invalid escape sequence in template literal", tk.loc)),
        }
    }

    // ————————————————————— functions / classes —————————————————————

    /// `function` decl/expr. `async` preset by caller; generator from `*`.
    /// `name_ctx`: Some(true)=declaration (name required), Some(false)=export
    /// default (name optional), None=expression.
    fn function(&mut self, is_async: Option<bool>, _force: bool, start_off: u32) -> JsResult<FunctionDef> {
        let _d = self.enter()?;
        self.jctx.push(JC::Func);
        let r = self.function_inner(is_async.unwrap_or(false), start_off);
        self.jctx.pop();
        r
    }

    fn function_inner(&mut self, is_async: bool, start_off: u32) -> JsResult<FunctionDef> {
        let loc = self.expect_kw(Keyword::Function)?;
        let is_gen = self.eat(TokenKind::Bin(BinOpTok::Mul));
        let name = match &self.cur().kind {
            k if is_ident_kind(k) => {
                let (a, _) = self.ident_req()?;
                Some(a)
            }
            _ => None,
        };
        let params = self.formals()?;
        let saved_strict = self.strict;
        // self.p sits ON the body's `{`; the directive prologue starts AFTER it
        let body_strict_here = prologue_strict_here(&self.t, self.p.saturating_add(1));
        if body_strict_here {
            self.strict = true;
        }
        // a plain function closes `super`: no [[HomeObject]] (spec 12.3.7),
        // `super.x` and `super()` are both illegal at and below this point
        // (arrows are the only lexical scope that re-exposes it)
        self.home.push(false);
        self.ctor.push(false);
        // a plain function OPENS `new.target` legality for its body (and
        // for direct eval inside it); restored so outer code stays closed
        let saved_nt = std::mem::replace(&mut self.nt_ok, true);
        // generator body: `yield` becomes the YieldExpression operator
        let saved_in_gen = std::mem::replace(&mut self.in_gen, is_gen);
        let saved_in_fnc = std::mem::replace(&mut self.in_fnc, true);
        // function goal: `return` legal; the field/static early-error
        // contexts close (a plain function owns its `arguments`)
        let saved_nr = std::mem::replace(&mut self.no_return, false);
        let saved_sr = std::mem::replace(&mut self.st_ret, false);
        let saved_ft = std::mem::replace(&mut self.field_track, false);
        let body = self.block_body()?;
        self.field_track = saved_ft;
        self.st_ret = saved_sr;
        self.no_return = saved_nr;
        self.in_gen = saved_in_gen;
        self.in_fnc = saved_in_fnc;
        self.home.pop();
        self.ctor.pop();
        self.nt_ok = saved_nt;
        let strict = self.strict;
        self.strict = saved_strict;
        check_strict_body_params(&params, body_strict_here, loc)?;
        if strict {
            if let Some(n) = &name {
                if is_strict_reserved(n.as_str()) {
                    return Err(self.syn_at("invalid function name in strict mode", loc));
                }
            }
        }
        check_param_dupes(&params, false, is_gen, strict, loc)?;
        check_lex_param_collision(&params, &body, loc)?;
        let scope = scope_of(&params, &body.stmts, strict, false);
        Ok(FunctionDef { needs_arguments: needs_arguments_block(&body), name, params, body, is_arrow: false, is_async, is_generator: is_gen, is_expr_body: false, is_strict: strict, scope, loc, span: (start_off, self.end_of_prev()) })
    }

    /// body of an object/class method: `(params) { ... }`
    fn method_body(&mut self, is_async: bool, is_gen: bool, start_off: u32) -> JsResult<FunctionDef> {
        let _d = self.enter()?;
        self.jctx.push(JC::Func);
        let r = self.method_body_inner(is_async, is_gen, start_off);
        self.jctx.pop();
        r
    }

    fn method_body_inner(&mut self, is_async: bool, is_gen: bool, start_off: u32) -> JsResult<FunctionDef> {
        let loc = self.loc();
        // a method body provides a [[HomeObject]]: `super.x` is legal inside
        // it (spec 12.8.5); `super()` is gated separately by `ctor`, which
        // the class-element caller pushes around this call
        // generator body: `yield` becomes the YieldExpression operator
        let saved_in_gen = std::mem::replace(&mut self.in_gen, is_gen);
        let saved_in_fnc = std::mem::replace(&mut self.in_fnc, true);
        let saved_nr = std::mem::replace(&mut self.no_return, false);
        let saved_sr = std::mem::replace(&mut self.st_ret, false);
        let saved_ft = std::mem::replace(&mut self.field_track, false);
        self.home.push(true);
        let saved_nt = std::mem::replace(&mut self.nt_ok, true);
        let params = self.formals()?;
        let body = self.block_body()?;
        self.field_track = saved_ft;
        self.st_ret = saved_sr;
        self.no_return = saved_nr;
        self.home.pop();
        self.nt_ok = saved_nt;
        self.in_gen = saved_in_gen;
        self.in_fnc = saved_in_fnc;
        let body_strict = prologue_strict(&body);
        let strict = self.strict || body_strict;
        check_strict_body_params(&params, body_strict, loc)?;
        // MethodDefinition takes UniqueFormalParameters (spec grammar): a
        // concise method rejects duplicate parameter names in ANY mode, even
        // sloppy `({ m(a, a) {} })` — unlike a plain sloppy `function`
        check_param_dupes(&params, false, is_gen, true, loc)?;
        check_lex_param_collision(&params, &body, loc)?;
        let scope = scope_of(&params, &body.stmts, strict, false);
        Ok(FunctionDef { needs_arguments: needs_arguments_block(&body), name: None, params, body, is_arrow: false, is_async, is_generator: is_gen, is_expr_body: false, is_strict: strict, scope, loc, span: (start_off, self.end_of_prev()) })
    }

    fn formals(&mut self) -> JsResult<Vec<FormalParam>> {
        self.expect(TokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.at(TokenKind::RParen) && !self.at_eof() {
            if self.eat(TokenKind::Comma) {
                continue;
            }
            if self.eat(TokenKind::Ellipsis) {
                let t = self.bind_target()?;
                params.push(FormalParam { pattern: param_pattern(t), default: None, rest: true });
                break;
            }
            let t = self.bind_target()?;
            let default = if self.eat(TokenKind::Assign) { Some(self.assign()?) } else { None };
            params.push(FormalParam { pattern: param_pattern(t), default, rest: false });
            if !self.at(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        Ok(params)
    }

    fn class(&mut self) -> JsResult<ClassDecl> {
        let _d = self.enter()?;
        let loc = self.expect_kw(Keyword::Class)?;
        let start_off = self.start_at(self.p.wrapping_sub(1));
        // BindingIdentifier for a class: IdentifierName but not a ReservedWord
        // (spec 16.1). A contextual keyword that is reserved in any mode
        // (let/yield/static/public/…) cannot name a class even sloppy;
        // get/set/of/async/await can. Escaping never relaxes this.
        let name = match &self.cur().kind {
            TokenKind::Ident(a) => {
                let a = a.clone();
                self.p += 1;
                Some(a)
            }
            TokenKind::Keyword(kw) => {
                let kw = *kw;
                if reserved_kw(kw, true) {
                    None
                } else {
                    let a = self.intern(kw.as_str());
                    self.p += 1;
                    Some(a)
                }
            }
            _ => None,
        };
        // ClassHeritage is evaluated BEFORE this class exists, so the frame
        // carrying its private names is pushed only afterwards: a private
        // reference inside the heritage belongs to the ENCLOSING class
        // (`extends (this.#o)` resolves there, `extends class { x =
        // this.#foo; } { #foo; }` is a SyntaxError). `super` in a heritage
        // also belongs to the enclosing scope, so `extends (super.x)` stays
        // legal inside a method.
        let super_class = if self.eat_kw(Keyword::Extends) { Some(self.lhs_no_class_body()?) } else { None };
        let has_super_class = super_class.is_some();
        self.expect(TokenKind::LBrace)?;
        // class bodies are ALWAYS strict code (spec 15.7.1): early errors
        // like `delete x` / octal literals / `\0` fire inside them regardless
        // of the surrounding script mode
        let saved_strict_class = self.strict;
        self.strict = true;
        // private-name chain: frame pushed here, closed after `}`
        self.priv_scopes.push(PrivFrame { bounds: Vec::new(), refs: Vec::new() });
        let saved_cur_derived = std::mem::replace(&mut self.cur_derived, has_super_class);
        // field initializers and static blocks are function code: `new.target`
        // parses legally there (ng-pinned), regardless of the outer position
        let saved_nt_class = std::mem::replace(&mut self.nt_ok, true);
        let mut elements: Vec<ClassElement> = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at_eof() {
            if self.eat(TokenKind::Semi) {
                continue;
            }
            let el = self.class_element()?;
            if let PropKey::Private(a) = &el.key {
                self.priv_scopes.last_mut().unwrap().bounds.push(a.clone());
            }
            elements.push(el);
        }
        self.nt_ok = saved_nt_class;
        self.cur_derived = saved_cur_derived;
        self.strict = saved_strict_class;
        self.expect(TokenKind::RBrace)?;
        self.check_class_body(&elements, loc)?;
        // resolve every private reference recorded while this frame was
        // innermost: own bounds (order-independent) first, then bubble
        let frame = self.priv_scopes.pop().unwrap();
        for (a, l) in frame.refs {
            if !frame.bounds.iter().any(|b| b == &a) {
                match self.priv_scopes.last_mut() {
                    Some(p) => p.refs.push((a, l)),
                    None => return Err(self.syn_at(&format!("invalid private name #{}", a.as_str()), l)),
                }
            }
        }
        let mut mdefs: Vec<Stmt> = Vec::new();
        for el in &elements {
            if let ClassElementKind::Method(f) | ClassElementKind::Getter(f) | ClassElementKind::Setter(f) = &el.kind {
                mdefs.push(Stmt::FunctionDef(f.clone()));
            }
        }
        let scope = scope_of(&[], &mdefs, self.strict, false);
        Ok(ClassDecl { name, super_class, elements, scope, loc, span: (start_off, self.end_of_prev()) })
    }

    /// Record a `#name` reference (spec PrivateIdentifier early errors).
    /// Inside a class body the reference is recorded on the innermost open
    /// class frame and resolved when that frame closes (bounds only become
    /// complete once every element has parsed, so declaration order never
    /// matters: `class C { [this.#f](){} #f; }` is legal). Anywhere else a
    /// private name is an immediate SyntaxError.
    fn use_private(&mut self, a: Atom, loc: Loc) -> JsResult<()> {
        match self.priv_scopes.last_mut() {
            Some(f) => {
                f.refs.push((a, loc));
                Ok(())
            }
            None => Err(self.syn_at(&format!("invalid private name #{}", a.as_str()), loc)),
        }
    }

    /// `super.x` / `super[x]`: legal only with an enclosing [[HomeObject]]
    /// (method body, static block, object-literal method, field initializer);
    /// plain functions close the chain, arrows inherit (spec 12.8.5).
    fn require_super_member(&self, loc: Loc) -> JsResult<()> {
        match self.home.last() {
            Some(true) => Ok(()),
            _ => Err(self.syn_at("'super' is only valid in a method", loc)),
        }
    }

    /// `super(...)`: legal only in the body of a DERIVED class constructor
    /// (arrows inherit that answer, everything else closes it, spec 12.3.7).
    fn require_super_call(&self, loc: Loc) -> JsResult<()> {
        match self.ctor.last() {
            Some(true) => Ok(()),
            _ => Err(self.syn_at("super() is only valid in a derived class constructor", loc)),
        }
    }

    /// Class-body early errors (spec 15.7.1 + 15.7.7):
    /// - at most one `constructor`, and it must be a plain non-generator
    ///   non-async method (getters/setters/fields named `constructor` are
    ///   ordinary members except fields, which are forbidden outright)
    /// - a `static` member may not be named `prototype` (string or identifier;
    ///   computed keys are evaluated at class definition time and legal)
    /// - no private name may be `#constructor` (spec 2023+: PrivateName
    ///   StringValue "#constructor" is illegal everywhere)
    /// - private names are duplicated on (name, staticness): `#x` twice, or
    ///   `#x` instance + `#x` static, is an error; `get #x` + `set #x` is the
    ///   same accessor pair and legal
    fn check_class_body(&self, elements: &[ClassElement], loc: Loc) -> JsResult<()> {
        let mut ctor_count = 0usize;
        let mut privates: Vec<(Atom, bool, bool, bool)> = Vec::new();
        for el in elements {
            // non-computed key text: Ident/Str fold to the property name
            let key_name = match &el.key {
                PropKey::Ident(a) => Some(a.as_str().to_string()),
                PropKey::Str(s) => Some(s.as_ref().to_string()),
                _ => None,
            };
            if el.is_static {
                if let Some(n) = &key_name {
                    if n == "prototype" {
                        return Err(self.syn_at("classes may not have a static property named 'prototype'", loc));
                    }
                }
            }
            // constructor shape
            match &el.kind {
                ClassElementKind::Method(_) => {
                    if !el.is_static && key_name.as_deref() == Some("constructor") {
                        ctor_count += 1;
                    }
                }
                ClassElementKind::Field(_) => {
                    if key_name.as_deref() == Some("constructor") {
                        return Err(self.syn_at("classes may not have a field named 'constructor'", loc));
                    }
                }
                ClassElementKind::Getter(_) | ClassElementKind::Setter(_) => {
                    if !el.is_static && key_name.as_deref() == Some("constructor") {
                        return Err(self.syn_at("'constructor' cannot be a getter or setter", loc));
                    }
                }
                ClassElementKind::StaticInit(_) => {}
            }
            // async/generator constructor
            if !el.is_static && key_name.as_deref() == Some("constructor") {
                if let ClassElementKind::Method(f) = &el.kind {
                    if f.is_async || f.is_generator {
                        return Err(self.syn_at("'constructor' cannot be async or a generator", loc));
                    }
                }
            }
            // private names are unique per NAME across the whole body, not
            // per (name, staticness): `static #m() {} #m() {}` collides
            // (node-pinned). The only legal repeat is a getter + setter pair
            // of the SAME staticness — `static get #x(){}` pairs with
            // `static set #x(){}` but never with an instance accessor.
            if let PropKey::Private(a) = &el.key {
                if a.as_str() == "constructor" {
                    return Err(self.syn_at("classes may not have a private name '#constructor'", loc));
                }
                let is_acc = matches!(el.kind, ClassElementKind::Getter(_) | ClassElementKind::Setter(_));
                let is_get = matches!(el.kind, ClassElementKind::Getter(_));
                for (n, st, acc, get) in &privates {
                    if n == a {
                        let legal_pair = is_acc && *acc && is_get != *get && *st == el.is_static;
                        if !legal_pair {
                            return Err(self.syn_at("duplicate private name in class body", loc));
                        }
                    }
                }
                privates.push((a.clone(), el.is_static, is_acc, is_get));
            }
        }
        if ctor_count > 1 {
            return Err(self.syn_at("a class may have only one constructor", loc));
        }
        Ok(())
    }

    /// `eval`/`arguments` may not be assigned to nor bound by a destructuring
    /// pattern (node-verified across all assignment/pattern forms).
    #[inline]
    fn ident_restricted(&self, a: &Atom) -> bool {
        self.strict && matches!(a.as_str(), "eval" | "arguments")
    }

    fn restricted_err(&self, loc: crate::ast::Loc) -> JsError {
        self.syn_at("unexpected eval or arguments in strict mode", loc)
    }

    fn check_restricted_assign(&self, t: &AssignTarget, loc: crate::ast::Loc) -> JsResult<()> {
        match t {
            AssignTarget::Ident(a, _) => {
                if self.ident_restricted(a) {
                    return Err(self.restricted_err(loc));
                }
                Ok(())
            }
            AssignTarget::Pattern(p, _) => self.check_restricted_pattern(p, loc),
            AssignTarget::Member { .. } => Ok(()),
        }
    }

    /// spec 14.1.1 / 14.7.1.2 & friends (ng-pinned): declarations may not
    /// sit in single-statement position, with one web-compat exception —
    /// a BARE function in an `if` body parses in SLOPPY code (Annex B
    /// `if (x) function f(){}`); adding a label (`if (x) lbl: function`)
    /// kills the exception, loops never grant it, and classes/lexical
    /// declarations reject in every position and mode. A Block body is its
    /// own StatementList and stays legal everywhere.
    fn check_single_stmt(s: &Stmt, loc: crate::ast::Loc, pos: StmtPos, strict: bool) -> JsResult<()> {
        match s {
            Stmt::FunctionDef(_) => match pos {
                StmtPos::IfBody if !strict => Ok(()),
                _ => Err(JsError::syntax("function declarations can't appear in single-statement context", loc)),
            },
            Stmt::ClassDef(_) => Err(JsError::syntax("class declarations can't appear in single-statement context", loc)),
            Stmt::Var { kind, .. } if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) => {
                Err(JsError::syntax("lexical declaration cannot appear in a single-statement context", loc))
            }
            Stmt::Labeled { body, .. } => {
                // a label through the Annex-B `if` exception: `if (x) lbl: function`
                // is NOT web-compat (the exception grammar only covers the bare
                // production); every other position stays transparent
                let inner = match pos {
                    StmtPos::IfBody => StmtPos::Label,
                    p => p,
                };
                Self::check_single_stmt(body, loc, inner, strict)
            }
            _ => Ok(()),
        }
    }

    /// spec 14.7.5 ForBinding: a lexical enumerate head may not bind `let`,
    /// and its bound names must be pairwise distinct.
    fn check_lex_head_names(&self, decls: &[VarDeclarator], loc: Loc) -> JsResult<()> {
        let mut seen: Vec<String> = Vec::new();
        for d in decls {
            for n in crate::runtime::bind_names(&d.target) {
                if n.as_str() == "let" {
                    return Err(self.syn_at("'let' is not a valid lexical identifier", loc));
                }
                if seen.iter().any(|s| *s == n.as_str()) {
                    return Err(self.syn_at("invalid redefinition of lexical identifier", loc));
                }
                seen.push(n.as_str().to_string());
            }
        }
        Ok(())
    }

    /// Cover grammar re-check for a bare enumerate head (`for ([...] of x)`):
    /// shapes the expression parse accepted but no binding target allows —
    /// a rest not in last position (or followed by a comma/another element),
    /// a rest carrying an initializer, comma sequences / calls / method
    /// definitions nested inside the pattern (ng-pinned).
    fn check_cover_target(&self, e: &Expr, loc: Loc) -> JsResult<()> {
        match e {
            Expr::Array { items, loc, rest_comma } => {
                // a rest must be the LAST element: the literal loop flags a
                // rest followed by a comma/element (cover path keeps commas
                // invisible in the AST otherwise)
                if *rest_comma {
                    return Err(self.syn_at("rest element must be the last one", *loc));
                }
                for it in items {
                    match it {
                        ArrayItem::Spread(inner) => match inner {
                            Expr::Ident(..) | Expr::Member { .. } => {}
                            Expr::Array { .. } | Expr::Object { .. } => self.check_cover_target(inner, *loc)?,
                            _ => return Err(self.syn_at("invalid destructuring target", *loc)),
                        },
                        ArrayItem::Expr(inner) => self.check_cover_elem(inner, *loc)?,
                        ArrayItem::Hole => {}
                    }
                }
                Ok(())
            }
            Expr::Object { props, loc, rest_comma } => {
                // a rest property must be the LAST property
                if *rest_comma {
                    return Err(self.syn_at("assignment rest property must be last", *loc));
                }
                for op in props {
                    match &op.kind {
                        ObjectPropKind::Value(v) => self.check_cover_elem(v, *loc)?,
                        ObjectPropKind::Shorthand(_) => {}
                        ObjectPropKind::Spread(inner) => match inner {
                            Expr::Ident(..) | Expr::Member { .. } => {}
                            _ => return Err(self.syn_at("invalid destructuring target", *loc)),
                        },
                        ObjectPropKind::Getter(_) | ObjectPropKind::Setter(_) | ObjectPropKind::Method(_) => {
                            return Err(self.syn_at("invalid destructuring target", *loc));
                        }
                    }
                }
                Ok(())
            }
            Expr::Assign { target, .. } => match &**target {
                AssignTarget::Ident(..) | AssignTarget::Member { .. } => Ok(()),
                AssignTarget::Pattern(_, _) => Ok(()),
            },
            // a bare identifier / member is the common legal target
            Expr::Ident(..) | Expr::Member { .. } => Ok(()),
            // anything else (literals, calls, sequences, arrows…) never binds
            other => Err(self.syn_at("invalid for-in/of left hand-side", first_loc(other))),
        }
    }

    /// One element of a cover pattern: assignment targets nest; defaults are
    /// free expressions but their TARGET must itself nest; sequences, calls
    /// and literals never bind.
    fn check_cover_elem(&self, e: &Expr, loc: Loc) -> JsResult<()> {
        match e {
            Expr::Ident(..) | Expr::Member { .. } => Ok(()),
            Expr::Array { .. } | Expr::Object { .. } => self.check_cover_target(e, loc),
            Expr::Assign { target, .. } => match &**target {
                AssignTarget::Ident(..) | AssignTarget::Member { .. } => Ok(()),
                AssignTarget::Pattern(..) => Ok(()),
            },
            _ => Err(self.syn_at("invalid destructuring target", loc)),
        }
    }

    /// spec 13.13.1: reject let/const/class/function declarations written
    /// directly as a `with` body (labels transparent).
    fn check_with_body(s: &Stmt, loc: crate::ast::Loc) -> JsResult<()> {
        match s {
            Stmt::Var { kind, .. } if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) => {
                Err(JsError::syntax("Lexical declaration cannot appear in a single-statement context", loc))
            }
            Stmt::FunctionDef(_) | Stmt::ClassDef(_) => Err(JsError::syntax("function/class declaration cannot appear in a single-statement context", loc)),
            Stmt::Labeled { body, .. } => Self::check_with_body(body, loc),
            _ => Ok(()),
        }
    }

    fn check_restricted_pattern(&self, p: &Pattern, loc: crate::ast::Loc) -> JsResult<()> {
        match p {
            // a member target writes a property, it never BINDS a name
            Pattern::Target(_) => Ok(()),
            Pattern::Ident(a) => {
                if self.ident_restricted(a) {
                    return Err(self.restricted_err(loc));
                }
                Ok(())
            }
            Pattern::Array { items, rest } => {
                for it in items {
                    match it {
                        PatternItem::Pat(inner) => self.check_restricted_pattern(inner, loc)?,
                        // the default VALUE may read eval/arguments freely;
                        // only the bound target is restricted
                        PatternItem::Default { target, .. } => self.check_restricted_pattern(target, loc)?,
                        PatternItem::Hole => {}
                    }
                }
                if let Some(r) = rest {
                    self.check_restricted_pattern(r, loc)?;
                }
                Ok(())
            }
            Pattern::Object { props, rest } => {
                for pp in props {
                    match &pp.value {
                        // { eval: v } — the KEY is a plain property name and
                        // stays legal; only the bound target matters
                        Some(v) => self.check_restricted_cover(v, loc)?,
                        // shorthand { eval } binds the name itself
                        None => {
                            if let PropKey::Ident(a) = &pp.key {
                                if self.ident_restricted(a) {
                                    return Err(self.restricted_err(loc));
                                }
                            }
                        }
                    }
                }
                if let Some(r) = rest {
                    self.check_restricted_pattern(r, loc)?;
                }
                Ok(())
            }
        }
    }

    /// A destructuring position that is still stored as a coverExpr
    /// (`{k: eval}`, `{k: [eval]}`, `{k: eval = 1}`): the inner names are
    /// BindingIdentities.
    fn check_restricted_cover(&self, e: &Expr, loc: crate::ast::Loc) -> JsResult<()> {
        match e {
            Expr::Ident(a, _) => {
                if self.ident_restricted(a) {
                    return Err(self.restricted_err(loc));
                }
                Ok(())
            }
            Expr::Array { items, .. } => {
                for it in items {
                    match it {
                        ArrayItem::Expr(inner) | ArrayItem::Spread(inner) => self.check_restricted_cover(inner, loc)?,
                        ArrayItem::Hole => {}
                    }
                }
                Ok(())
            }
            Expr::Object { props, .. } => {
                for op in props {
                    match &op.kind {
                        ObjectPropKind::Value(inner) => self.check_restricted_cover(inner, loc)?,
                        ObjectPropKind::Shorthand(a) => {
                            if self.ident_restricted(a) {
                                return Err(self.restricted_err(loc));
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            Expr::Assign { target, .. } => self.check_restricted_assign(target, loc),
            _ => Ok(()),
        }
    }

    /// extends expression: no class-body / argument lookahead traps.
    fn lhs_no_class_body(&mut self) -> JsResult<Expr> {
        let _d = self.enter()?;
        let mut e = if self.at_kw(Keyword::New) { self.new_expr()? } else { self.primary()? };
        loop {
            let tk = self.cur().clone();
            match tk.kind {
                TokenKind::Dot => {
                    self.p += 1;
                    if let TokenKind::PrivateName(n) = self.cur().kind.clone() {
                        let a = self.intern(&n);
                        self.p += 1;
                        e = Expr::Member { obj: Box::new(e), prop: MemberProp::Private(a), computed: false, optional: false, loc: tk.loc };
                        continue;
                    }
                    let (a, _) = self.prop_name()?;
                    e = Expr::Member { obj: Box::new(e), prop: MemberProp::Ident(a), computed: false, optional: false, loc: tk.loc };
                }
                TokenKind::LBracket => {
                    self.p += 1;
                    let prop = self.expression()?;
                    self.expect(TokenKind::RBracket)?;
                    e = Expr::Member { obj: Box::new(e), prop: MemberProp::Expr(Box::new(prop)), computed: true, optional: false, loc: tk.loc };
                }
                TokenKind::LParen => {
                    let args = self.call_args()?;
                    e = Expr::Call { callee: Box::new(e), args, optional: false, loc: tk.loc };
                }
                TokenKind::Template { head: true, .. } => {
                    let mut t = self.template(true)?;
                    if let Expr::Template { tag, .. } = &mut t {
                        *tag = Some(Box::new(e));
                    }
                    e = t;
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn class_element(&mut self) -> JsResult<ClassElement> {
        let _d = self.enter()?;
        let loc = self.loc();
        let head_start = self.start_at(self.p);
        let mut is_static = false;
        let mut is_gen = false;
        let mut is_async = false;
        let mut getset: Option<bool> = None;
        // markers require UNescaped keywords (escaped spellings are plain
        // IdentifierNames: `st\u0061tic m(){}` / `g\u0065t x(){}` are field
        // names followed by an illegal method, i.e. SyntaxError — node pins)
        if self.at_kw_lit(Keyword::Static) {
            if self.ahead(1).kind == TokenKind::LBrace {
                self.p += 1;
                // `static { }` has a [[HomeObject]] (the class itself):
                // `super.x` legal, `super()` never (spec 15.7.1 + 12.3.7)
                self.home.push(true);
                self.ctor.push(false);
                self.jctx.push(JC::Func);
                let saved_in_fnc = std::mem::replace(&mut self.in_fnc, true);
                // static block: `return` is banned at its own level (arrows
                // inherit, functions clear); the field-initializer
                // early-error analysis is armed (a bare `arguments` is a
                // SyntaxError; plain functions disarm, nested class field
                // initializers re-arm)
                let saved_nr = std::mem::replace(&mut self.no_return, false);
                let saved_sr = std::mem::replace(&mut self.st_ret, true);
                let saved_ft = std::mem::replace(&mut self.field_track, true);
                let block = self.block_body();
                self.field_track = saved_ft;
                self.st_ret = saved_sr;
                self.no_return = saved_nr;
                self.home.pop();
                self.ctor.pop();
                self.jctx.pop();
                self.in_fnc = saved_in_fnc;
                let block = block?;
                return Ok(ClassElement { key: PropKey::Ident(self.intern("static")), kind: ClassElementKind::StaticInit(block), is_static: true });
            }
            // `static` is a modifier only when a member name follows:
            // `static;` / `static = 1;` declare an ordinary field called
            // "static" (spec ClassElementName is any LiteralPropertyName);
            // `*` (generator marker) also counts
            else if self.name_follows(1) || self.ahead(1).kind == TokenKind::Bin(BinOpTok::Mul) {
                is_static = true;
                self.p += 1;
            }
        }
        match self.cur().kind {
            TokenKind::Bin(BinOpTok::Mul) => {
                self.p += 1;
                is_gen = true;
            }
            TokenKind::Keyword(Keyword::Get) if !self.cur().escaped && self.name_follows(1) => {
                self.p += 1;
                getset = Some(true);
            }
            TokenKind::Keyword(Keyword::Set) if !self.cur().escaped && self.name_follows(1) => {
                self.p += 1;
                getset = Some(false);
            }
            TokenKind::Keyword(Keyword::Async) if !self.cur().escaped && self.name_follows(1) && !self.ahead(1).lf => {
                self.p += 1;
                is_async = true;
            }
            _ => {}
        }
        let key = self.prop_key()?;
        if self.at(TokenKind::LParen) {
            // `super()` is legal only inside a DERIVED class's constructor
            // body — pushed before the parameters so a constructor's own
            // default-value `super()`/`super.x` (arrows included) is in scope
            let is_ctor = !is_static && matches!(&key, PropKey::Ident(a) if a.as_str() == "constructor")
                || matches!(&key, PropKey::Str(s) if s.as_ref() == "constructor");
            self.ctor.push(is_ctor && self.cur_derived);
            let mut f = self.method_body(is_async, is_gen, head_start);
            self.ctor.pop();
            let mut f = f?;
            if let Some(is_get) = getset {
                if is_get && !f.params.is_empty() {
                    return Err(self.syn_at("getter cannot have parameters", loc));
                }
                if !is_get && (f.params.len() != 1 || f.params[0].rest) {
                    return Err(self.syn_at("setter requires exactly one parameter", loc));
                }
            }
            f.name = match &key {
                PropKey::Ident(a) => Some(a.clone()),
                _ => None,
            };
            let kind = match getset {
                Some(true) => ClassElementKind::Getter(Rc::new(f)),
                Some(false) => ClassElementKind::Setter(Rc::new(f)),
                None => ClassElementKind::Method(Rc::new(f)),
            };
            return Ok(ClassElement { key, kind, is_static });
        }
        if getset.is_some() || is_gen {
            return Err(self.syn_at("accessor or generator requires a method body", loc));
        }
        if is_async {
            return Err(self.syn_at("invalid class field", loc));
        }
        let is_ctor_field = (!is_static && matches!(&key, PropKey::Ident(a) if a.as_str() == "constructor"))
            || matches!(&key, PropKey::Str(s) if s.as_ref() == "constructor");
        // A field initializer is an anonymous method body with the class as
        // [[HomeObject]] (spec FieldDefinition): `super.x` reads the base
        // class (node-pinned), `super()` is permitted only in a DERIVED
        // constructor's fields, plain functions below it close both.
        // ng field fd: `super()` is NEVER legal in a field initializer
        // (the `is_ctor_field` exception was wrong; ng-pinned)
        self.home.push(true);
        self.ctor.push(false);
        // arm the field-initializer early-error analysis while parsing the
        // init expression (bare `arguments` is a SyntaxError there; a
        // nested plain function disarms, a nested class re-arms)
        let saved_ft = std::mem::replace(&mut self.field_track, true);
        let saved_nr = std::mem::replace(&mut self.no_return, false);
        let init = if self.eat(TokenKind::Assign) { Some(self.assign()?) } else { None };
        self.no_return = saved_nr;
        self.field_track = saved_ft;
        self.home.pop();
        self.ctor.pop();
        // wrap the value in a FieldInit marker: the EVALUATOR runs it in
        // ng's field function-def context (`new.target` undefined, direct
        // eval seeds `arguments`/`super()` closed)
        let init = init.map(|e| Expr::FieldInit { init: Box::new(e), loc });
        if let Some(e) = &init {
            // Early errors for FieldDefinition (spec 15.7.7 + 10.2.1.3):
            // field initializers are anonymous functions that may not contain
            // `arguments` or a `super` *reference* — `typeof super.x` is the
            // only exception (typeof guards it); nested arrow functions bind
            // their own `arguments`, but `super` stays lexically the class.
            if mentions_forbidden_field(e, false) {
                return Err(self.syn_at("`arguments` or `super` is not allowed in a class field initializer", loc));
            }
        }
        self.semi()?;
        Ok(ClassElement { key, kind: ClassElementKind::Field(ClassField { init }), is_static })
    }
}

// ——————————————————————————————————————————————— helpers ———————————————————————————————————————————————

fn tok_name(k: &TokenKind) -> String {
    match k {
        TokenKind::LParen => "(".into(),
        TokenKind::RParen => ")".into(),
        TokenKind::LBrace => "{".into(),
        TokenKind::RBrace => "}".into(),
        TokenKind::LBracket => "[".into(),
        TokenKind::RBracket => "]".into(),
        TokenKind::Semi => ";".into(),
        TokenKind::Comma => ",".into(),
        TokenKind::Colon => ":".into(),
        TokenKind::Dot => ".".into(),
        TokenKind::Arrow => "=>".into(),
        TokenKind::Ellipsis => "...".into(),
        TokenKind::EOF => "end of input".into(),
        other => format!("{:?}", other),
    }
}

/// contextual keywords: reserved in some positions, identifiers in others.
fn contextual(kw: Keyword) -> Option<&'static str> {
    Some(match kw {
        Keyword::Let => "let",
        Keyword::Static => "static",
        Keyword::Async => "async",
        Keyword::Yield => "yield",
        Keyword::Await => "await",
        Keyword::Of => "of",
        Keyword::Get => "get",
        Keyword::Set => "set",
        Keyword::Implements => "implements",
        Keyword::Interface => "interface",
        Keyword::Package => "package",
        Keyword::Private => "private",
        Keyword::Protected => "protected",
        Keyword::Public => "public",
        Keyword::Enum => "enum",
        Keyword::Using => "using",
        _ => return None,
    })
}

fn is_strict_reserved(s: &str) -> bool {
    matches!(s, "implements" | "interface" | "package" | "private" | "protected" | "public" | "enum" | "static" | "yield" | "eval" | "arguments")
}

/// Is this keyword RESERVED in the current mode, i.e. cannot be an
/// IdentifierReference/BindingIdentifier? Escaping never changes this
/// (node-verified: strict `{ st\u0061tic }` and `{ static }` both throw).
/// Contextual keywords (get/set/of/async/await) are never reserved; the
/// future-reserved set (static/public/private/…) binds only in strict.
fn reserved_kw(kw: Keyword, strict: bool) -> bool {
    match kw {
        Keyword::Await | Keyword::Async | Keyword::Get | Keyword::Set | Keyword::Of => false,
        Keyword::Let | Keyword::Yield | Keyword::Implements | Keyword::Interface | Keyword::Package | Keyword::Private | Keyword::Protected | Keyword::Public | Keyword::Static | Keyword::Using => strict,
        _ => true,
    }
}

fn decl_kind(k: &TokenKind) -> VarKind {
    match k {
        TokenKind::Keyword(Keyword::Var) => VarKind::Var,
        TokenKind::Keyword(Keyword::Const) => VarKind::Const,
        _ => VarKind::Let,
    }
}

fn is_ident_kind(k: &TokenKind) -> bool {
    match k {
        TokenKind::Ident(_) => true,
        TokenKind::Keyword(kw) => contextual(*kw).is_some(),
        _ => false,
    }
}

fn ident_text(k: &TokenKind) -> Option<String> {
    match k {
        TokenKind::Ident(a) => Some(a.as_str().to_string()),
        TokenKind::Keyword(kw) => contextual(*kw).map(|s| s.to_string()),
        _ => None,
    }
}

fn assign_op_of(k: &TokenKind) -> Option<AssignOp> {
    match k {
        TokenKind::Assign => Some(AssignOp::Set),
        TokenKind::OpAssign(op) => Some(*op),
        _ => None,
    }
}

/// Early-error walker for class field initializers (spec 15.7.7 RS
/// FieldDefinition + 10.2.1.3, node-verified): the initializer is an
/// anonymous function body — a bare `arguments` identifier is illegal (until
/// a nested non-arrow function binds its own), any bare `super` or
/// `super()` call is illegal, but `super.x` (computed) is legal.
/// `in_fn` = deeper than the initializer's own scope via a non-arrow
/// function (which owns `arguments` but not `super`).
fn mentions_forbidden_field(e: &Expr, in_fn: bool) -> bool {
    match e {
        Expr::Ident(a, _) => !in_fn && a.as_str() == "arguments",
        Expr::Super(_) => true,
        Expr::This(_) | Expr::NewTarget(_) | Expr::Bool(..) | Expr::Number(..) | Expr::Str(..) | Expr::Null(_) | Expr::RegExp { .. } => false,
        Expr::Yield { arg, .. } => arg.as_ref().map_or(false, |x| mentions_forbidden_field(x, in_fn)),
        Expr::Await(x, _) => mentions_forbidden_field(x, in_fn),
        Expr::Array { items, .. } => items.iter().any(|it| match it {
            ArrayItem::Expr(x) | ArrayItem::Spread(x) => mentions_forbidden_field(x, in_fn),
            ArrayItem::Hole => false,
        }),
        Expr::Object { props, .. } => props.iter().any(|p| match &p.kind {
            ObjectPropKind::Value(x) | ObjectPropKind::Spread(x) => mentions_forbidden_field(x, in_fn),
            ObjectPropKind::Shorthand(_) => false,
            ObjectPropKind::Getter(f) | ObjectPropKind::Setter(f) => fn_forbidden(f, true),
            ObjectPropKind::Method(f) => fn_forbidden(f, true),
        }),
        Expr::Seq(v, _) => v.iter().any(|x| mentions_forbidden_field(x, in_fn)),
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => mentions_forbidden_field(arg, in_fn),
        Expr::Binary { lhs, rhs, .. } | Expr::Logical { lhs, rhs, .. } => mentions_forbidden_field(lhs, in_fn) || mentions_forbidden_field(rhs, in_fn),
        Expr::Assign { target, value, .. } => assign_target_forbidden(target, in_fn) || mentions_forbidden_field(value, in_fn),
        Expr::Cond { cond, cons, alt, .. } => mentions_forbidden_field(cond, in_fn) || mentions_forbidden_field(cons, in_fn) || mentions_forbidden_field(alt, in_fn),
        Expr::Call { callee, args, .. } => mentions_forbidden_field(callee, in_fn) || args.iter().any(|a| match a {
            CallArg::Expr(x) | CallArg::Spread(x) => mentions_forbidden_field(x, in_fn),
        }),
        Expr::New { callee, args, .. } => mentions_forbidden_field(callee, in_fn) || args.iter().any(|a| match a {
            CallArg::Expr(x) | CallArg::Spread(x) => mentions_forbidden_field(x, in_fn),
        }),
        // super as a member BASE is the legal form; the base itself is a
        // bare `super` token and NOT descended
        Expr::Member { obj, prop, .. } => {
            if matches!(**obj, Expr::Super(_)) {
                matches!(prop, MemberProp::Expr(boxed) if mentions_forbidden_field(boxed, in_fn))
            } else {
                mentions_forbidden_field(obj, in_fn) || matches!(prop, MemberProp::Expr(boxed) if mentions_forbidden_field(boxed, in_fn))
            }
        }
        Expr::Template { exprs, tag, .. } => exprs.iter().any(|x| mentions_forbidden_field(x, in_fn)) || tag.as_ref().map_or(false, |t| mentions_forbidden_field(t, in_fn)),
        Expr::ImportCall(spec, opts, _) => mentions_forbidden_field(spec, in_fn) || opts.as_ref().map_or(false, |o| mentions_forbidden_field(o, in_fn)),
        // arrow keeps the enclosing scope (arguments flag INHERITS through
        // it — an arrow owns no `arguments`); a non-arrow function binds its
        // own `arguments` but has no home for `super`, so bare `super`
        // stays illegal inside it
        Expr::Arrow(f, _) => fn_forbidden(f, in_fn),
        Expr::Function(f, _) => fn_forbidden(f, true),
        Expr::FieldInit { init, .. } => mentions_forbidden_field(init, false),
        // a nested class has its own element scoping: not descended (deep)
        Expr::Class(_, _) => false,
        // brand check: only the object operand can mention forbidden names
        Expr::BrandCheck(_, obj, _) => mentions_forbidden_field(obj, in_fn),
    }
}

fn fn_forbidden(f: &FunctionDef, in_fn: bool) -> bool {
    // defaults are evaluated in the enclosing scope; params bind names, so
    // `arguments` in an arrow's default is still illegal only if the arrow
    // is the initializer itself (spec: initializer is one anonymous fn)
    if f.params.iter().any(|p| match &p.default {
        Some(d) => mentions_forbidden_field(d, false),
        None => false,
    }) {
        return true;
    }
    f.body.stmts.iter().any(|s| stmt_forbidden(s, in_fn))
}

fn stmt_forbidden(s: &Stmt, in_fn: bool) -> bool {
    match s {
        Stmt::Expr { expr, .. } | Stmt::Return { arg: Some(expr), .. } => mentions_forbidden_field(expr, in_fn),
        Stmt::Throw { arg, .. } => mentions_forbidden_field(arg, in_fn),
        _ => false,
    }
}

fn assign_target_forbidden(t: &AssignTarget, in_fn: bool) -> bool {
    match t {
        AssignTarget::Ident(a, _) => !in_fn && a.as_str() == "arguments",
        AssignTarget::Member { obj, prop, .. } => {
            if matches!(prop, MemberProp::Private(_)) {
                return false;
            }
            // super is the legal member BASE (spec: only a bare `super` and
            // `super()` are forbidden in a field initializer)
            if matches!(**obj, Expr::Super(_)) {
                return matches!(prop, MemberProp::Expr(boxed) if mentions_forbidden_field(boxed, in_fn));
            }
            mentions_forbidden_field(obj, in_fn)
        }
        AssignTarget::Pattern(_, _) => false,
    }
}

/// First-token location of an expression (for parent-node Locs).
fn first_loc(e: &Expr) -> Loc {
    match e {
        Expr::Bool(_, l) | Expr::Number(_, l) | Expr::Str(_, l) | Expr::Null(l) | Expr::Ident(_, l) | Expr::This(l) | Expr::Super(l) | Expr::NewTarget(l) => *l,
        Expr::Array { loc, .. } | Expr::Object { loc, .. } | Expr::Seq(_, loc) | Expr::Unary { loc, .. } | Expr::Update { loc, .. } | Expr::Binary { loc, .. } | Expr::Logical { loc, .. } | Expr::Assign { loc, .. } | Expr::Cond { loc, .. } | Expr::FieldInit { loc, .. } | Expr::Call { loc, .. } | Expr::New { loc, .. } | Expr::Member { loc, .. } | Expr::Template { loc, .. } | Expr::RegExp { loc, .. } | Expr::Arrow(_, loc) | Expr::Function(_, loc) | Expr::Class(_, loc) | Expr::Yield { loc, .. } | Expr::Await(_, loc) | Expr::ImportCall(_, _, loc) | Expr::BrandCheck(_, _, loc) => *loc,
    }
}

fn target_pattern(t: AssignTarget) -> Pattern {
    match t {
        AssignTarget::Ident(a, _) => Pattern::Ident(a),
        AssignTarget::Pattern(p, _) => p,
        AssignTarget::Member { loc, .. } => {
            Pattern::Ident(Atom::from(format!("<member {}:{}>", loc.line, loc.col).as_str()))
        }
    }
}

fn target_expr(t: &AssignTarget) -> Expr {
    match t {
        AssignTarget::Ident(a, l) => Expr::Ident(a.clone(), *l),
        AssignTarget::Member { obj, prop, computed, optional, loc } => Expr::Member { obj: obj.clone(), prop: prop.clone(), computed: *computed, optional: *optional, loc: *loc },
        AssignTarget::Pattern(p, l) => pattern_as_expr(p, *l),
    }
}

/// Re-materialize a destructuring pattern as an expression (`ObjectPatProp.value`).
fn pattern_as_expr(p: &Pattern, loc: Loc) -> Expr {
    match p {
        Pattern::Target(e) => e.clone(),
        Pattern::Ident(a) => Expr::Ident(a.clone(), loc),
        Pattern::Array { items, rest } => {
            let mut out: Vec<ArrayItem> = Vec::new();
            for it in items {
                match it {
                    PatternItem::Pat(inner) => out.push(ArrayItem::Expr(pattern_as_expr(inner, loc))),
                    PatternItem::Default { target, default } => out.push(ArrayItem::Expr(Expr::Assign {
                        target: Box::new(AssignTarget::Pattern(target.clone(), loc)),
                        op: AssignOp::Set,
                        value: Box::new(default.clone()),
                        loc,
                        lhs_paren: false,
                    })),
                    PatternItem::Hole => out.push(ArrayItem::Hole),
                }
            }
            if let Some(r) = rest {
                out.push(ArrayItem::Spread(pattern_as_expr(r, loc)));
            }
            Expr::Array { items: out, loc, rest_comma: false }
        }
        Pattern::Object { props, rest } => {
            let mut out: Vec<ObjectProp> = Vec::new();
            for pp in props {
                match &pp.value {
                    Some(v) => {
                        let kind = match &pp.default {
                            Some(d) => ObjectPropKind::Value(Expr::Assign {
                                target: Box::new(to_assign_target(v.clone()).unwrap_or(AssignTarget::Ident(Atom::from("_"), loc))),
                                op: AssignOp::Set,
                                value: Box::new(d.clone()),
                                loc,
                                lhs_paren: false,
                            }),
                            None => ObjectPropKind::Value(v.clone()),
                        };
                        out.push(ObjectProp { key: pp.key.clone(), kind });
                    }
                    None => {
                        if let PropKey::Ident(a) = &pp.key {
                            let kind = match &pp.default {
                                Some(d) => ObjectPropKind::Value(Expr::Assign {
                                    target: Box::new(AssignTarget::Ident(a.clone(), loc)),
                                    op: AssignOp::Set,
                                    value: Box::new(d.clone()),
                                    loc,
                                    lhs_paren: false,
                                }),
                                None => ObjectPropKind::Shorthand(a.clone()),
                            };
                            out.push(ObjectProp { key: pp.key.clone(), kind });
                        }
                    }
                }
            }
            if let Some(r) = rest {
                out.push(ObjectProp { key: PropKey::Ident(Atom::from("__rest")), kind: ObjectPropKind::Spread(pattern_as_expr(r, loc)) });
            }
            Expr::Object { props: out, loc, rest_comma: false }
        }
    }
}

fn param_pattern(t: AssignTarget) -> ParamPattern {
    match t {
        AssignTarget::Ident(a, _) => ParamPattern::Ident(a),
        AssignTarget::Pattern(p, _) => ParamPattern::Destruct(p),
        AssignTarget::Member { loc, .. } => ParamPattern::Destruct(Pattern::Ident(Atom::from(format!("<member {}:{}>", loc.line, loc.col).as_str()))),
    }
}

/// Identifier atom of a simple loop-head declarator target.
fn atom_of_target(t: &AssignTarget) -> JsResult<Atom> {
    match t {
        AssignTarget::Ident(a, _) => Ok(a.clone()),
        _ => Err(JsError::syntax("invalid for-in/of head", Loc::UNKNOWN)),
    }
}

fn head_target(decls: &[VarDeclarator]) -> JsResult<AssignTarget> {
    match decls.first() {
        Some(d) if decls.len() == 1 && d.init.is_none() => Ok(d.target.clone()),
        _ => Err(JsError::syntax("invalid for-in/of head", Loc::UNKNOWN)),
    }
}

/// Cover grammar: reinterpret a parsed expression as an assignment target.
fn to_assign_target(e: Expr) -> JsResult<AssignTarget> {
    let loc = first_loc(&e);
    match e {
        Expr::Ident(a, l) => Ok(AssignTarget::Ident(a, l)),
        // spec 13.15: `a?.b = 1` is an early SyntaxError — an optional
        // chain is not a MemberExpression AssignmentTarget
        Expr::Member { optional: true, .. } => Err(JsError::syntax("optional chain is not a valid assignment target", loc)),
        Expr::Member { obj, prop, computed, optional, loc } => Ok(AssignTarget::Member { obj, prop, computed, optional, loc }),
        Expr::Array { .. } | Expr::Object { .. } => Ok(AssignTarget::Pattern(to_pattern(e)?, loc)),
        _ => Err(JsError::syntax("invalid assignment target", loc)),
    }
}

/// Cover grammar: expression parsed from destructuring source -> Pattern.
fn to_pattern(e: Expr) -> JsResult<Pattern> {
    let loc = first_loc(&e);
    match e {
        Expr::Ident(a, _) => Ok(Pattern::Ident(a)),
        // `[o.p] = x`, `{...o.p} = x` — a MemberExpression is a legal
        // DestructuringAssignmentAssignmentTarget (property write)
        Expr::Member { .. } => Ok(Pattern::Target(e)),
        Expr::Assign { target, op, value, .. } if op == AssignOp::Set => match *target {
            AssignTarget::Pattern(p, _) => Ok(p),
            AssignTarget::Ident(a, _) => Ok(Pattern::Ident(a)),
            AssignTarget::Member { obj, prop, computed, optional, loc } => Ok(Pattern::Target(Expr::Member { obj, prop, computed, optional, loc })),
        },
        Expr::Array { items, .. } => {
            let mut out: Vec<PatternItem> = Vec::new();
            let mut rest = None;
            for it in items {
                match it {
                    ArrayItem::Expr(inner) => out.push(pattern_item(inner)?),
                    ArrayItem::Spread(inner) => rest = Some(Box::new(to_pattern(inner)?)),
                    ArrayItem::Hole => out.push(PatternItem::Hole),
                }
            }
            Ok(Pattern::Array { items: out, rest })
        }
        Expr::Object { props, .. } => {
            let mut out: Vec<ObjectPatProp> = Vec::new();
            let mut rest = None;
            for pp in props {
                match pp.kind {
                    ObjectPropKind::Shorthand(a) => out.push(ObjectPatProp { key: pp.key, value: None, default: None }),
                    ObjectPropKind::Value(v) => {
                        match v {
                            Expr::Assign { target, op, value, .. } if op == AssignOp::Set => {
                                let t = *target;
                                match t {
                                    AssignTarget::Ident(a, _) => out.push(ObjectPatProp { key: pp.key, value: Some(Expr::Ident(a, loc)), default: Some(*value) }),
                                    AssignTarget::Pattern(inner, _) => {
                                        let val = pattern_as_expr(&inner, loc);
                                        out.push(ObjectPatProp { key: pp.key, value: Some(val), default: Some(*value) })
                                    }
                                    // `{ k: o.p = d }` — member target default
                                    AssignTarget::Member { obj, prop, computed, optional, loc } => out.push(ObjectPatProp { key: pp.key, value: Some(Expr::Member { obj, prop, computed, optional, loc }), default: Some(*value) }),
                                }
                            }
                            other => out.push(ObjectPatProp { key: pp.key, value: Some(other), default: None }),
                        }
                    }
                    ObjectPropKind::Spread(v) => rest = Some(Box::new(to_pattern(v)?)),
                    _ => return Err(JsError::syntax("invalid destructuring property", loc)),
                }
            }
            Ok(Pattern::Object { props: out, rest })
        }
        _ => Err(JsError::syntax("invalid destructuring target", loc)),
    }
}

fn pattern_item(e: Expr) -> JsResult<PatternItem> {
    match e {
        Expr::Assign { target, op, value, .. } if op == AssignOp::Set => match *target {
            AssignTarget::Ident(a, _) => Ok(PatternItem::Default { target: Pattern::Ident(a), default: *value }),
            AssignTarget::Pattern(p, _) => Ok(PatternItem::Default { target: p, default: *value }),
            // `[o.p = d] = x` — member element target with a default
            AssignTarget::Member { obj, prop, computed, optional, loc } => Ok(PatternItem::Default { target: Pattern::Target(Expr::Member { obj, prop, computed, optional, loc }), default: *value }),
        },
        other => Ok(PatternItem::Pat(to_pattern(other)?)),
    }
}

fn prologue_strict(b: &Block) -> bool {
    matches!(b.stmts.first(), Some(Stmt::Expr { expr: Expr::Str(s, _), .. }) if s.as_ref() == "use strict")
}

/// Spec 10.2.1.2 / 15.1 static semantics: the LexicallyDeclaredNames of a
/// FunctionBody may not contain any of the BoundNames of its Formals —
/// `function f(p) { let p; }` / `({ m(p) { const p = 1; } })` /
/// `(p => { class p {} })` are early SyntaxErrors. Only the body's TOP
/// level counts (`{ let p; }` nested is a fresh scope; `for (let p;;)` and
/// `var p` are fine) — node-pinned.
fn check_lex_param_collision(params: &[FormalParam], body: &Block, loc: Loc) -> JsResult<()> {
    let mut formal_names: Vec<String> = Vec::new();
    for p in params {
        match &p.pattern {
            ParamPattern::Ident(a) => formal_names.push(a.as_str().to_string()),
            ParamPattern::Destruct(pat) => pat_names(pat, &mut formal_names),
        }
    }
    if formal_names.is_empty() {
        return Ok(());
    }
    for st in &body.stmts {
        let mut bound: Vec<String> = Vec::new();
        match st {
            Stmt::Var { decls, kind, .. } if matches!(kind, VarKind::Let | VarKind::Const | VarKind::Using | VarKind::AwaitUsing) => {
                for d in decls {
                    pat_names(&target_pattern_of(&d.target), &mut bound);
                }
            }
            Stmt::ClassDef(c) => {
                if let Some(n) = &c.name {
                    bound.push(n.as_str().to_string());
                }
            }
            _ => {}
        }
        for n in bound {
            if formal_names.iter().any(|f| *f == n) {
                return Err(JsError::syntax(&format!("'{}' has already been declared", n), loc));
            }
        }
    }
    Ok(())
}

/// Collect the bound names of an assignment target used as a pattern.
fn target_pattern_of(t: &AssignTarget) -> Pattern {
    match t {
        AssignTarget::Ident(a, _) => Pattern::Ident(a.clone()),
        AssignTarget::Pattern(p, _) => p.clone(),
        AssignTarget::Member { .. } => Pattern::Array { items: Vec::new(), rest: None },
    }
}

/// Does this expression form an un-parenthesized `||` / `&&` chain (the
/// operand shape `??` may not sit next to, spec 13.15)?
fn is_or_and_chain(e: &Expr) -> bool {
    matches!(e, Expr::Logical { op: LogicalOp::Or | LogicalOp::And, .. })
}

/// Spec early error (ECMA-262 15.1 / 10.2.1.2): It is a Syntax Error if
/// FunctionBodyContainsUseStrict of FunctionBody is true and
/// IsSimpleParameterList of FormalParameters is false — the body may not
/// introduce `"use strict"` when a parameter has a default, rest, or
/// destructuring pattern. Unconditional: fires inside classes too
/// (node-pinned `class C { m(a = 1) { "use strict"; } }`).
fn check_strict_body_params(params: &[FormalParam], body_strict: bool, loc: Loc) -> JsResult<()> {
    if body_strict && params.iter().any(|p| p.default.is_some() || p.rest || matches!(p.pattern, ParamPattern::Destruct(_))) {
        return Err(JsError::syntax(r#""use strict" in the body is invalid with non-simple parameters"#, loc));
    }
    Ok(())
}

/// Early error `UniqueFormalParameters` (spec 15.1.1/13.1 RS, node-verified):
/// duplicate parameter names are a SyntaxError —
///  * ALWAYS for arrows (and generators);
///  * for functions/methods only when the parameter list is NOT "simple"
///    (any default value, rest element, or destructuring pattern) or the
///    function is strict. A plain `(a, a)` is legal only in sloppy functions.
fn check_param_dupes(params: &[FormalParam], is_arrow: bool, is_gen: bool, strict: bool, loc: Loc) -> JsResult<()> {
    // non-simple if any param has a default, is rest, or destructures
    let simple = params.iter().all(|p| p.default.is_none() && !p.rest && matches!(p.pattern, ParamPattern::Ident(_)));
    // binding patterns / rest always enforce uniqueness; plain idents only
    // when strict, arrow, generator, or a non-simple list forces uniqueness
    let enforce_dupes = strict || is_arrow || is_gen || !simple;
    let mut seen: Vec<String> = Vec::new();
    for p in params {
        match &p.pattern {
            ParamPattern::Ident(a) => {
                if enforce_dupes && seen.iter().any(|s| s == a.as_str()) {
                    return Err(JsError::syntax("duplicate parameter name", loc));
                }
                seen.push(a.as_str().to_string());
            }
            ParamPattern::Destruct(pat) => {
                // duplicates inside a pattern bind lexically ⇒ always error
                let mut names = Vec::new();
                pat_names(pat, &mut names);
                // a destructuring param also poisons the whole list: any name
                // already seen (plain ident earlier) is now a collision
                for n in names {
                    if seen.iter().any(|s| *s == n) {
                        return Err(JsError::syntax("duplicate parameter name", loc));
                    }
                    seen.push(n);
                }
            }
        }
    }
    Ok(())
}

fn pat_names(p: &Pattern, seen: &mut Vec<String>) {
    match p {
        // member targets bind nothing
        Pattern::Target(_) => {}
        Pattern::Ident(a) => seen.push(a.as_str().to_string()),
        Pattern::Array { items, rest } => {
            for it in items {
                match it {
                    PatternItem::Pat(inner) => pat_names(inner, seen),
                    PatternItem::Default { target, .. } => pat_names(target, seen),
                    PatternItem::Hole => {}
                }
            }
            if let Some(r) = rest {
                pat_names(r, seen);
            }
        }
        Pattern::Object { props, rest } => {
            for pp in props {
                if let Some(v) = &pp.value {
                    pat_expr_names(v, seen);
                } else if let PropKey::Ident(a) = &pp.key {
                    seen.push(a.as_str().to_string());
                }
            }
            if let Some(r) = rest {
                pat_names(r, seen);
            }
        }
    }
}

fn pat_expr_names(e: &Expr, seen: &mut Vec<String>) {
    match e {
        Expr::Ident(a, _) => seen.push(a.as_str().to_string()),
        Expr::Array { items, .. } => {
            for it in items {
                match it {
                    ArrayItem::Expr(inner) => pat_expr_names(inner, seen),
                    ArrayItem::Spread(inner) => pat_expr_names(inner, seen),
                    ArrayItem::Hole => {}
                }
            }
        }
        Expr::Object { props, .. } => {
            for pp in props {
                match &pp.kind {
                    ObjectPropKind::Shorthand(a) => seen.push(a.as_str().to_string()),
                    ObjectPropKind::Value(v) => pat_expr_names(v, seen),
                    ObjectPropKind::Spread(v) => pat_expr_names(v, seen),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// Function-level binding collection: `var`/using names + hoisted function
/// decl names (let/const stay block-scoped at runtime).
/// Conservative `arguments`/`eval` usage scan of a parsed body (see
/// `FunctionDef::needs_arguments`).
pub fn needs_arguments_block(b: &Block) -> bool {
    let s = format!("{:?}", b);
    s.contains("arguments") || s.contains("eval")
}

fn scope_of(params: &[FormalParam], stmts: &[Stmt], strict: bool, has_with: bool) -> Rc<FunctionScope> {
    let mut vars: Vec<ScopeVar> = Vec::new();
    for st in stmts {
        collect_vars(st, &mut vars);
    }
    Rc::new(FunctionScope { vars, is_strict: strict, has_with, param_count: params.len() })
}

// ————————————————————— early errors: redeclaration —————————————————————

/// One lexical scope frame of the redeclaration early-error pass
/// (spec 14.2.1.3 / 15.2.1.3 / 16.2.1.3, ng-pinned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DFrame {
    /// function/module/script var scope: `function` declarations bind as
    /// VARS here (fn+fn and fn+var duplicates are legal)
    Root,
    /// block / CaseBlock: `function` declarations bind as LEXICAL
    Block,
    /// catch scope: parameter is lexical, escaping `var`s are exempt
    /// (`catch(e){ var e }` parses)
    Catch,
    /// lexical for-head scope the body merges into (`for (let f;;) { var f }` throws)
    Loop,
}

struct DScope {
    kind: DFrame,
    lex: Vec<(Atom, Loc)>,
    vars: Vec<(Atom, Loc)>,
}

struct DeclCheck {
    err: Option<(Loc, &'static str)>,
    /// module code: top-level `function` is a LEXICAL binding and a `var`
    /// may not precede it (ng-pinned asymmetry: `function x(){} var x;`
    /// parses, `var x; function x(){}` is a SyntaxError)
    module: bool,
}

/// Post-parse redeclaration early errors over a parsed Program: in every
/// lexical scope the BoundNames of lexical declarations must be unique, and
/// no var-scoped name reaching the scope may collide with one of them.
pub fn check_decl_conflicts(prog: &Program, module: bool) -> JsResult<()> {
    let mut dc = DeclCheck { err: None, module };
    let mut stack = vec![DScope { kind: DFrame::Root, lex: Vec::new(), vars: Vec::new() }];
    if module {
        // import bindings are lexical names of the module var scope
        for imp in &prog.imports {
            let u = Loc::UNKNOWN;
            if let Some(d) = &imp.default_local {
                dc.add_lex(&mut stack[0], d.clone(), u);
            }
            if let Some(n) = &imp.namespace_local {
                dc.add_lex(&mut stack[0], n.clone(), u);
            }
            for (_, local) in &imp.named {
                dc.add_lex(&mut stack[0], local.clone(), u);
            }
        }
    }
    dc.stmts(&prog.stmts, &mut stack, DFrame::Root);
    match dc.err.take() {
        Some((loc, msg)) => Err(JsError::syntax(msg, loc)),
        None => Ok(()),
    }
}

impl DeclCheck {
    fn fail(&mut self, loc: Loc) {
        if self.err.is_none() {
            self.err = Some((loc, "identifier has already been declared"));
        }
    }

    fn add_lex(&mut self, fr: &mut DScope, name: Atom, loc: Loc) {
        if fr.lex.iter().any(|(n, _)| *n == name) {
            self.fail(loc);
        } else {
            fr.lex.push((name, loc));
        }
    }
    fn add_var(&mut self, fr: &mut DScope, name: Atom, loc: Loc) {
        if !fr.vars.iter().any(|(n, _)| *n == name) {
            fr.vars.push((name, loc));
        }
    }
    /// close-time collision: var names reaching the frame vs its lex names
    fn check_frame(&mut self, fr: &DScope) {
        if self.err.is_some() || fr.kind == DFrame::Catch {
            return;
        }
        if let Some((_, l)) = fr.vars.iter().find(|(n, _)| fr.lex.iter().any(|(m, _)| m == n)) {
            self.fail(*l);
        }
    }

    /// open a frame, run the list, close it: lex dies, vars escape upward
    fn stmts(&mut self, list: &[Stmt], stack: &mut Vec<DScope>, kind: DFrame) {
        stack.push(DScope { kind, lex: Vec::new(), vars: Vec::new() });
        let fi = stack.len() - 1;
        for st in list {
            self.stmt(st, stack, fi);
        }
        self.close(stack);
    }

    /// push+bind params (function bodies): params are vars of the new Root
    fn fn_body(&mut self, params: &[FormalParam], stmts: &[Stmt], stack: &mut Vec<DScope>) {
        stack.push(DScope { kind: DFrame::Root, lex: Vec::new(), vars: Vec::new() });
        let fi = stack.len() - 1;
        for prm in params {
            match &prm.pattern {
                ParamPattern::Ident(a) => self.add_var(&mut stack[fi], a.clone(), Loc::UNKNOWN),
                ParamPattern::Destruct(p) => {
                    for n in pattern_lex_names(p) {
                        self.add_var(&mut stack[fi], n, Loc::UNKNOWN);
                    }
                }
            }
            if let Some(d) = &prm.default {
                self.expr(d, stack);
            }
        }
        for st in stmts {
            self.stmt(st, stack, fi);
        }
        self.close(stack);
    }

    /// close the top frame: collision check, then vars escape to the parent
    /// — EXCEPT function/module var scopes (Root): `var` never escapes a
    /// function boundary
    fn close(&mut self, stack: &mut Vec<DScope>) {
        self.check_frame(&stack[stack.len() - 1]);
        let done = stack.pop().unwrap();
        if done.kind == DFrame::Root {
            return;
        }
        let top = stack.last_mut().unwrap();
        for (n, l) in done.vars {
            self.add_var(top, n, l);
        }
    }

    /// statement in single-statement position: a Block opens its own scope;
    /// a bare (Annex-B) function binds as VAR at the current level
    fn single(&mut self, s: &Stmt, stack: &mut Vec<DScope>, fi: usize) {
        match s {
            Stmt::Block(b) => self.stmts(&b.stmts, stack, DFrame::Block),
            Stmt::FunctionDef(f) => {
                if let Some(n) = &f.name {
                    self.add_var(&mut stack[fi], n.clone(), f.loc);
                }
                self.fn_body(&f.params, &f.body.stmts, stack);
            }
            other => self.stmt(other, stack, fi),
        }
    }

    fn stmt(&mut self, st: &Stmt, stack: &mut Vec<DScope>, fi: usize) {
        match st {
            Stmt::Var { decls, kind, loc } => {
                let lexical = !matches!(kind, VarKind::Var);
                for d in decls {
                    if let Some(e) = &d.init {
                        self.expr(e, stack);
                    }
                    for n in crate::runtime::bind_names(&d.target) {
                        if lexical {
                            self.add_lex(&mut stack[fi], n, *loc);
                        } else {
                            self.add_var(&mut stack[fi], n, *loc);
                        }
                    }
                }
            }
            Stmt::FunctionDef(f) => {
                if let Some(n) = &f.name {
                    if stack[fi].kind == DFrame::Root && !self.module {
                        self.add_var(&mut stack[fi], n.clone(), f.loc);
                    } else if stack[fi].kind == DFrame::Root {
                        // module top: fn is lexical; collides with ANY earlier
                        // name (lexical dup OR var-before-fn) — ng-pinned
                        if stack[fi].lex.iter().any(|(m, _)| m == n) || stack[fi].vars.iter().any(|(m, _)| m == n) {
                            self.fail(f.loc);
                        } else {
                            stack[fi].lex.push((n.clone(), f.loc));
                        }
                    } else {
                        self.add_lex(&mut stack[fi], n.clone(), f.loc);
                    }
                }
                self.fn_body(&f.params, &f.body.stmts, stack);
            }
            Stmt::ClassDef(c) => {
                if let Some(n) = &c.name {
                    self.add_lex(&mut stack[fi], n.clone(), c.loc);
                }
                self.class_body(c, stack);
            }
            Stmt::Block(b) => self.stmts(&b.stmts, stack, DFrame::Block),
            Stmt::If { cond, then, els, .. } => {
                self.expr(cond, stack);
                self.single(then, stack, fi);
                if let Some(e) = els {
                    self.single(e, stack, fi);
                }
            }
            Stmt::While { cond, body, .. } => {
                self.expr(cond, stack);
                self.single(body, stack, fi);
            }
            Stmt::DoWhile { body, cond, .. } => {
                self.single(body, stack, fi);
                self.expr(cond, stack);
            }
            Stmt::For(f) => self.for_stmt(f, stack, fi),
            Stmt::Switch { disc, cases, .. } => {
                self.expr(disc, stack);
                // the whole CaseBlock is one lexical scope
                stack.push(DScope { kind: DFrame::Block, lex: Vec::new(), vars: Vec::new() });
                let si = stack.len() - 1;
                for c in cases {
                    for s in &c.body {
                        self.stmt(s, stack, si);
                    }
                }
                self.close(stack);
            }
            Stmt::Try { body, catch, finally, .. } => {
                self.stmts(&body.stmts, stack, DFrame::Block);
                if let Some(c) = catch {
                    stack.push(DScope { kind: if c.target.is_some() { DFrame::Catch } else { DFrame::Block }, lex: Vec::new(), vars: Vec::new() });
                    let ci = stack.len() - 1;
                    if let Some(t) = &c.target {
                        for n in crate::runtime::bind_names(t) {
                            self.add_lex(&mut stack[ci], n, Loc::UNKNOWN);
                        }
                    }
                    for s in &c.body.stmts {
                        self.stmt(s, stack, ci);
                    }
                    self.close(stack);
                }
                if let Some(f) = finally {
                    self.stmts(&f.stmts, stack, DFrame::Block);
                }
            }
            Stmt::Labeled { body, .. } => self.single(body, stack, fi),
            Stmt::With { obj, body, .. } => {
                self.expr(obj, stack);
                self.single(body, stack, fi);
            }
            Stmt::Export { decl, loc } => {
                match decl {
                    ExportDecl::Var { decls, kind } => {
                        // exported var keeps its VAR binding at module top:
                        // `export var x; var x` is legal (ng-pinned) — only
                        // the EXPORTED NAMES must stay unique (checked in
                        // module_early_errors)
                        let d = Stmt::Var { decls: decls.clone(), kind: *kind, loc: *loc };
                        self.stmt(&d, stack, fi);
                    }
                    ExportDecl::Func(f) => {
                        if let Some(n) = &f.name {
                            if stack[fi].kind == DFrame::Root && self.module {
                                if stack[fi].lex.iter().any(|(m, _)| m == n) || stack[fi].vars.iter().any(|(m, _)| m == n) {
                                    self.fail(f.loc);
                                } else {
                                    stack[fi].lex.push((n.clone(), f.loc));
                                }
                            } else if stack[fi].kind == DFrame::Root {
                                self.add_var(&mut stack[fi], n.clone(), f.loc);
                            } else {
                                self.add_lex(&mut stack[fi], n.clone(), f.loc);
                            }
                        }
                        self.fn_body(&f.params, &f.body.stmts, stack);
                    }
                    ExportDecl::Class(c) => {
                        if let Some(n) = &c.name {
                            self.add_lex(&mut stack[fi], n.clone(), c.loc);
                        }
                        self.class_body(c, stack);
                    }
                    _ => {}
                }
            }
            Stmt::Expr { expr, .. } => self.expr(expr, stack),
            _ => {}
        }
    }

    fn for_stmt(&mut self, f: &ForStmt, stack: &mut Vec<DScope>, fi: usize) {
        let mut head: Vec<(Atom, Loc)> = Vec::new();
        if let Some(ForInit::Var { decls, kind }) = &f.init {
            let lex = !matches!(kind, VarKind::Var);
            for d in decls {
                if let Some(e) = &d.init {
                    self.expr(e, stack);
                }
                for n in crate::runtime::bind_names(&d.target) {
                    if lex {
                        head.push((n, f.loc));
                    } else {
                        self.add_var(&mut stack[fi], n, f.loc);
                    }
                }
            }
        }
        if let Some((t, it)) = &f.enumerate {
            self.expr(it, stack);
            match f.enum_kind {
                Some(k) if !matches!(k, VarKind::Var) => {
                    for n in crate::runtime::bind_names(t) {
                        head.push((n, f.loc));
                    }
                }
                Some(_) => {
                    for n in crate::runtime::bind_names(t) {
                        self.add_var(&mut stack[fi], n, f.loc);
                    }
                }
                None => self.assign_target_binds(t, stack),
            }
        }
        if let Some(e) = &f.test {
            self.expr(e, stack);
        }
        if let Some(e) = &f.update {
            self.expr(e, stack);
        }
        if head.is_empty() {
            self.single(&f.body, stack, fi);
            return;
        }
        stack.push(DScope { kind: DFrame::Loop, lex: head, vars: Vec::new() });
        let li = stack.len() - 1;
        // the loop head's scope IS the body's scope (spec 14.1.4): run the
        // body statement list directly in the loop frame so its own lexical
        // names collide with the head (`for (let f;;) { let f }` rejects)
        match &*f.body {
            Stmt::Block(b) => {
                for st in &b.stmts {
                    self.stmt(st, stack, li);
                }
            }
            other => self.single(other, stack, li),
        }
        self.close(stack);
    }

    fn class_body(&mut self, c: &ClassDecl, stack: &mut Vec<DScope>) {
        if let Some(sc) = &c.super_class {
            self.expr(sc, stack);
        }
        for el in &c.elements {
            match &el.kind {
                ClassElementKind::Method(f) | ClassElementKind::Getter(f) | ClassElementKind::Setter(f) => {
                    self.fn_body(&f.params, &f.body.stmts, stack)
                }
                ClassElementKind::Field(cf) => {
                    if let Some(e) = &cf.init {
                        self.expr(e, stack);
                    }
                }
                ClassElementKind::StaticInit(b) => self.stmts(&b.stmts, stack, DFrame::Block),
            }
        }
    }

    fn expr(&mut self, e: &Expr, stack: &mut Vec<DScope>) {
        match e {
            Expr::Arrow(f, _) | Expr::Function(f, _) => self.fn_body(&f.params, &f.body.stmts, stack),
            Expr::Class(c, _) => self.class_body(c, stack),
            Expr::Yield { arg: Some(a), .. } | Expr::Unary { arg: a, .. } | Expr::Update { arg: a, .. } => {
                self.expr(a, stack)
            }
            Expr::Await(a, _) => self.expr(a, stack),
            Expr::Binary { lhs, rhs, .. } | Expr::Logical { lhs, rhs, .. } => {
                self.expr(lhs, stack);
                self.expr(rhs, stack);
            }
            Expr::Assign { target, value, .. } => {
                self.assign_target_binds(target, stack);
                self.expr(value, stack);
            }
            Expr::Cond { cond, cons, alt, .. } => {
                self.expr(cond, stack);
                self.expr(cons, stack);
                self.expr(alt, stack);
            }
            Expr::Seq(list, _) => {
                for x in list {
                    self.expr(x, stack);
                }
            }
            Expr::Array { items, .. } => {
                for it in items {
                    match it {
                        ArrayItem::Expr(x) | ArrayItem::Spread(x) => self.expr(x, stack),
                        ArrayItem::Hole => {}
                    }
                }
            }
            Expr::Object { props, .. } => {
                for pr in props {
                    match &pr.kind {
                        ObjectPropKind::Value(x) | ObjectPropKind::Spread(x) => self.expr(x, stack),
                        ObjectPropKind::Shorthand(_) => {}
                        ObjectPropKind::Getter(f) | ObjectPropKind::Setter(f) | ObjectPropKind::Method(f) => {
                            self.fn_body(&f.params, &f.body.stmts, stack)
                        }
                    }
                }
            }
            Expr::Template { exprs, .. } => {
                for x in exprs {
                    self.expr(x, stack);
                }
            }
            Expr::FieldInit { init, .. } => self.expr(init, stack),
            Expr::Call { callee, args, .. } | Expr::New { callee, args, .. } => {
                self.expr(callee, stack);
                for a in args {
                    match a {
                        CallArg::Expr(x) | CallArg::Spread(x) => self.expr(x, stack),
                    }
                }
            }
            Expr::Member { obj, prop, .. } => {
                self.expr(obj, stack);
                if let MemberProp::Expr(x) = prop {
                    self.expr(x, stack);
                }
            }
            Expr::ImportCall(a, b, _) => {
                self.expr(a, stack);
                if let Some(b) = b {
                    self.expr(b, stack);
                }
            }
            Expr::BrandCheck(_, obj, _) => self.expr(obj, stack),
            _ => {}
        }
    }

    /// an assignment target can be a destructuring pattern whose defaults
    /// are expressions (nested functions matter); the names bind at the
    /// CURRENT level as vars? NO — plain assignment patterns never bind
    /// new names outside destructuring: they are targets of plain
    /// assignments (var/lex already handled at declaration sites)
    fn assign_target_binds(&mut self, t: &AssignTarget, stack: &mut Vec<DScope>) {
        if let AssignTarget::Pattern(p, _) = t {
            self.pattern_exprs(p, stack);
        }
    }

    /// walk the default values / member bases of an assignment pattern
    fn pattern_exprs(&mut self, p: &Pattern, stack: &mut Vec<DScope>) {
        match p {
            Pattern::Target(e) => self.expr(e, stack),
            Pattern::Array { items, rest } => {
                for it in items {
                    match it {
                        PatternItem::Pat(x) => self.pattern_exprs(x, stack),
                        PatternItem::Default { target, default } => {
                            self.pattern_exprs(target, stack);
                            self.expr(default, stack);
                        }
                        PatternItem::Hole => {}
                    }
                }
                if let Some(r) = rest {
                    self.pattern_exprs(r, stack);
                }
            }
            Pattern::Object { props, rest } => {
                for pr in props {
                    if let Some(v) = &pr.value {
                        self.expr(v, stack);
                    }
                    if let Some(d) = &pr.default {
                        self.expr(d, stack);
                    }
                }
                if let Some(r) = rest {
                    self.pattern_exprs(r, stack);
                }
            }
            Pattern::Ident(_) => {}
        }
    }
}

/// BoundNames of a destructuring pattern (params / catch / heads).
fn pattern_lex_names(p: &crate::ast::Pattern) -> Vec<Atom> {
    fn go(p: &crate::ast::Pattern, out: &mut Vec<Atom>) {
        use crate::ast::Pattern;
        match p {
            Pattern::Ident(a) => out.push(a.clone()),
            Pattern::Target(_) => {}
            Pattern::Array { items, rest } => {
                for it in items {
                    match it {
                        crate::ast::PatternItem::Pat(x) => go(x, out),
                        crate::ast::PatternItem::Default { target, .. } => go(target, out),
                        crate::ast::PatternItem::Hole => {}
                    }
                }
                if let Some(r) = rest {
                    go(r, out);
                }
            }
            Pattern::Object { props, rest } => {
                for pr in props {
                    match &pr.value {
                        // `{a: b}` binds b; shorthand `{a}` binds the key
                        Some(Expr::Ident(a, _)) => out.push(a.clone()),
                        Some(Expr::Assign { target, .. }) => {
                            if let AssignTarget::Pattern(pp, _) = &**target {
                                go(pp, out);
                            }
                        }
                        None => {
                            if let Some(a) = prop_key_atom(&pr.key) {
                                out.push(a.clone());
                            }
                        }
                        Some(_) => {}
                    }
                }
                if let Some(r) = rest {
                    go(r, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    go(p, &mut out);
    out
}

fn prop_key_atom(k: &PropKey) -> Option<Atom> {
    match k {
        PropKey::Ident(a) => Some(a.clone()),
        PropKey::Str(s) => Some(Atom::from(&**s)),
        _ => None,
    }
}

fn collect_vars(st: &Stmt, out: &mut Vec<ScopeVar>) {
    match st {
        Stmt::Var { decls, kind, .. } => {
            if matches!(kind, VarKind::Var | VarKind::Using | VarKind::AwaitUsing) {
                for d in decls {
                    for n in crate::runtime::bind_names(&d.target) {
                        push_var(out, n, *kind);
                    }
                }
            }
        }
        Stmt::FunctionDef(f) => {
            if let Some(n) = &f.name {
                push_var(out, n.clone(), VarKind::Var);
            }
        }
        Stmt::Block(b) => {
            for s in &b.stmts {
                collect_vars(s, out);
            }
        }
        Stmt::If { then, els, .. } => {
            collect_vars(then, out);
            if let Some(e) = els {
                collect_vars(e, out);
            }
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } | Stmt::With { body, .. } => collect_vars(body, out),
        Stmt::For(f) => {
            if let Some(ForInit::Var { decls, kind }) = &f.init {
                if matches!(kind, VarKind::Var | VarKind::Using | VarKind::AwaitUsing) {
                    for d in decls {
                        for n in crate::runtime::bind_names(&d.target) {
                            push_var(out, n, *kind);
                        }
                    }
                }
            }
            if let Some((_, e)) = &f.enumerate {
                let _ = e;
            }
            collect_vars(&f.body, out);
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                for s in &c.body {
                    collect_vars(s, out);
                }
            }
        }
        Stmt::Try { body, catch, finally, .. } => {
            for s in &body.stmts {
                collect_vars(s, out);
            }
            if let Some(c) = catch {
                for s in &c.body.stmts {
                    collect_vars(s, out);
                }
            }
            if let Some(f) = finally {
                for s in &f.stmts {
                    collect_vars(s, out);
                }
            }
        }
        Stmt::Export { decl, .. } => {
            if let ExportDecl::Var { decls, kind } = decl {
                if matches!(kind, VarKind::Var) {
                    for d in decls {
                        for n in crate::runtime::bind_names(&d.target) {
                            push_var(out, n, *kind);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn push_var(out: &mut Vec<ScopeVar>, name: Atom, kind: VarKind) {
    if !out.iter().any(|v| v.name == name) {
        out.push(ScopeVar { name, kind });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;

    fn ok(src: &str) -> Program {
        let mut cx = Context::new();
        parse_script(&mut cx, src).unwrap_or_else(|e| panic!("parse failed for {src:?}: {e}"))
    }
    /// module-goal parse (import/export declarations are module-only syntax)
    fn okm(src: &str) -> Program {
        let mut cx = Context::new();
        parse_script_as_module(&mut cx, src).unwrap_or_else(|e| panic!("parse failed for {src:?}: {e}"))
    }
    fn bad(src: &str) -> JsError {
        let mut cx = Context::new();
        match parse_script(&mut cx, src) {
            Ok(_) => panic!("expected syntax error for {src:?}"),
            Err(e) => e,
        }
    }
    /// last-statement helper
    fn last(src: &str) -> Stmt {
        ok(src).stmts.into_iter().next_back().unwrap()
    }

    // ——— literals & operators ———

    #[test]
    fn literals() {
        assert!(matches!(last("1"), Stmt::Expr { expr: Expr::Number(1.0, _), .. }));
        assert!(matches!(last("-3"), Stmt::Expr { expr: Expr::Number(-3.0, _), .. }));
        assert!(matches!(last("0x10"), Stmt::Expr { expr: Expr::Number(n, _), .. } if n == 16.0));
        assert!(matches!(last("0b101"), Stmt::Expr { expr: Expr::Number(n, _), .. } if n == 5.0));
        assert!(matches!(last("0o17"), Stmt::Expr { expr: Expr::Number(n, _), .. } if n == 15.0));
        assert!(matches!(last("1_000"), Stmt::Expr { expr: Expr::Number(n, _), .. } if n == 1000.0));
        assert!(matches!(last("1.5e3"), Stmt::Expr { expr: Expr::Number(n, _), .. } if n == 1500.0));
        assert!(matches!(last("true"), Stmt::Expr { expr: Expr::Bool(true, _), .. }));
        assert!(matches!(last("null"), Stmt::Expr { expr: Expr::Null(_), .. }));
        assert!(matches!(last("\"hi\""), Stmt::Expr { expr: Expr::Str(s, _), .. } if &*s == "hi"));
        assert!(matches!(last("'\\x41\\u{42}\\n'"), Stmt::Expr { expr: Expr::Str(s, _), .. } if &*s == "AB\n"));
    }

    #[test]
    fn bigint_str_encoding() {
        assert!(matches!(last("42n"), Stmt::Expr { expr: Expr::Str(s, _), .. } if &*s == "42n"));
    }

    #[test]
    fn precedence_and_assoc() {
        // 1 + 2 * 3 => Add(1, Mul(2,3))
        let e = match last("1 + 2 * 3") { Stmt::Expr { expr, .. } => expr, _ => panic!() };
        match e {
            Expr::Binary { op: BinaryOp::Add, lhs, rhs, .. } => {
                assert!(matches!(*lhs, Expr::Number(1.0, _)));
                assert!(matches!(*rhs, Expr::Binary { op: BinaryOp::Mul, .. }));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn pow_right_assoc() {
        // 2 ** 3 ** 4 => Pow(2, Pow(3,4))
        match last("2 ** 3 ** 4") {
            Stmt::Expr { expr: Expr::Binary { op: BinaryOp::Pow, rhs, .. }, .. } => {
                assert!(matches!(*rhs, Expr::Binary { op: BinaryOp::Pow, .. }));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn left_assoc_sub_shift() {
        match last("a - b - c") {
            Stmt::Expr { expr: Expr::Binary { op: BinaryOp::Sub, lhs, .. }, .. } => {
                assert!(matches!(*lhs, Expr::Binary { op: BinaryOp::Sub, .. }));
            }
            other => panic!("{other:?}"),
        }
        match last("a << b >> c") {
            Stmt::Expr { expr: Expr::Binary { op: BinaryOp::Shr, lhs, .. }, .. } => {
                assert!(matches!(*lhs, Expr::Binary { op: BinaryOp::Shl, .. }));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn logical_and_coalesce_chain() {
        match last("a && b || c") {
            Stmt::Expr { expr: Expr::Logical { op: LogicalOp::Or, lhs, .. }, .. } => {
                assert!(matches!(*lhs, Expr::Logical { op: LogicalOp::And, .. }));
            }
            other => panic!("{other:?}"),
        }
        match last("a ?? b") {
            Stmt::Expr { expr: Expr::Logical { op: LogicalOp::Coalesce, .. }, .. } => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn ternary_and_comma() {
        assert!(matches!(last("a ? b : c"), Stmt::Expr { expr: Expr::Cond { .. }, .. }));
        match last("a, b, c") {
            Stmt::Expr { expr: Expr::Seq(parts, _), .. } => assert_eq!(parts.len(), 3),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn unary_update() {
        assert!(matches!(last("typeof x"), Stmt::Expr { expr: Expr::Unary { op: UnaryOp::TypeOf, .. }, .. }));
        assert!(matches!(last("!x"), Stmt::Expr { expr: Expr::Unary { op: UnaryOp::Not, .. }, .. }));
        assert!(matches!(last("~x"), Stmt::Expr { expr: Expr::Unary { op: UnaryOp::BNot, .. }, .. }));
        assert!(matches!(last("void 0"), Stmt::Expr { expr: Expr::Unary { op: UnaryOp::Void, .. }, .. }));
        assert!(matches!(last("delete o.x"), Stmt::Expr { expr: Expr::Unary { op: UnaryOp::Delete, .. }, .. }));
        assert!(matches!(last("++x"), Stmt::Expr { expr: Expr::Update { prefix: true, inc: true, .. }, .. }));
        assert!(matches!(last("x--"), Stmt::Expr { expr: Expr::Update { prefix: false, inc: false, .. }, .. }));
    }

    #[test]
    fn all_compound_assigns() {
        for src in ["a = 1", "a += 1", "a -= 1", "a *= 2", "a /= 2", "a %= 2", "a **= 2", "a <<= 1", "a >>= 1", "a >>>= 1", "a &= 1", "a ^= 1", "a |= 1", "a &&= 1", "a ||= 1", "a ??= 1"] {
            assert!(matches!(last(src), Stmt::Expr { expr: Expr::Assign { .. }, .. }), "{src}");
        }
    }

    #[test]
    fn member_call_new() {
        assert!(matches!(last("a.b.c"), Stmt::Expr { expr: Expr::Member { computed: false, .. }, .. }));
        assert!(matches!(last("a[0][1]"), Stmt::Expr { expr: Expr::Member { computed: true, .. }, .. }));
        assert!(matches!(last("f(1, 2)"), Stmt::Expr { expr: Expr::Call { .. }, .. }));
        assert!(matches!(last("new Foo(1)"), Stmt::Expr { expr: Expr::New { .. }, .. }));
        assert!(matches!(last("new Foo"), Stmt::Expr { expr: Expr::New { args, .. }, .. } if args.is_empty()));
        assert!(matches!(last("new new Foo()()"), Stmt::Expr { expr: Expr::New { callee, .. }, .. } if matches!(*callee, Expr::New { .. })));
        // new.target parses only inside function code (spec 19.2.1.1)
        assert!(matches!(last("function f(){ new.target; }"), Stmt::FunctionDef(_)));
        bad("new.target");
        assert!(matches!(last("f(...xs)"), Stmt::Expr { expr: Expr::Call { args, .. }, .. } if matches!(args[0], CallArg::Spread(_))));
    }

    #[test]
    fn optional_chaining() {
        assert!(matches!(last("a?.b"), Stmt::Expr { expr: Expr::Member { optional: true, .. }, .. }));
        assert!(matches!(last("a?.(1)"), Stmt::Expr { expr: Expr::Call { optional: true, .. }, .. }));
        assert!(matches!(last("a?.[0]"), Stmt::Expr { expr: Expr::Member { optional: true, computed: true, .. }, .. }));
        assert!(matches!(last("a?.b.c"), Stmt::Expr { expr: Expr::Member { optional: false, .. }, .. }));
    }

    #[test]
    fn objects() {
        assert!(matches!(last("({})"), Stmt::Expr { expr: Expr::Object { props, .. }, .. } if props.is_empty()));
        match last("({ a: 1, b, ...c, get x(){ return 1 }, set y(v){}, m(){}, async n(){}, *g(){} })") {
            Stmt::Expr { expr: Expr::Object { props, .. }, .. } => {
                assert_eq!(props.len(), 8);
                assert!(matches!(props[0].kind, ObjectPropKind::Value(_)));
                assert!(matches!(props[1].kind, ObjectPropKind::Shorthand(_)));
                assert!(matches!(props[2].kind, ObjectPropKind::Spread(_)));
                assert!(matches!(props[3].kind, ObjectPropKind::Getter(_)));
                assert!(matches!(props[4].kind, ObjectPropKind::Setter(_)));
                assert!(matches!(props[5].kind, ObjectPropKind::Method(_)));
                assert!(matches!(&props[6].kind, ObjectPropKind::Method(f) if f.is_async));
                assert!(matches!(&props[7].kind, ObjectPropKind::Method(f) if f.is_generator));
            }
            other => panic!("{other:?}"),
        }
        // computed & numeric & string keys
        match last("({ [a]: 1, 2: 3, \"k\": 4 })") {
            Stmt::Expr { expr: Expr::Object { props, .. }, .. } => {
                assert!(matches!(props[0].key, PropKey::Computed(_)));
                assert!(matches!(props[1].key, PropKey::Num(n) if n == 2.0));
                assert!(matches!(&props[2].key, PropKey::Str(s) if &**s == "k"));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn arrays_with_holes_and_spread() {
        match last("[1, , 2, ...b]") {
            Stmt::Expr { expr: Expr::Array { items, .. }, .. } => {
                assert_eq!(items.len(), 4);
                assert!(matches!(items[1], ArrayItem::Hole));
                assert!(matches!(items[3], ArrayItem::Spread(_)));
            }
            other => panic!("{other:?}"),
        }
    }

    // ——— templates ———

    #[test]
    fn templates() {
        match last("`abc`") {
            Stmt::Expr { expr: Expr::Template { parts, exprs, .. }, .. } => {
                assert_eq!(parts.len(), 1);
                assert!(exprs.is_empty());
            }
            other => panic!("{other:?}"),
        }
        match last("`a${b}c${d + 1}e`") {
            Stmt::Expr { expr: Expr::Template { parts, exprs, .. }, .. } => {
                assert_eq!(parts.len(), 3);
                assert_eq!(exprs.len(), 2);
            }
            other => panic!("{other:?}"),
        }
        // nested template
        assert!(matches!(last("`a${`b${c}d`}e`"), Stmt::Expr { expr: Expr::Template { exprs, .. }, .. } if exprs.len() == 1));
        // tagged
        match last("tag`x${y}z`") {
            Stmt::Expr { expr: Expr::Template { tag: Some(t), .. }, .. } => {
                assert!(matches!(*t, Expr::Ident(_, _)));
            }
            other => panic!("{other:?}"),
        }
    }

    // ——— ASI ———

    #[test]
    fn asi() {
        assert_eq!(ok("a\nb").stmts.len(), 2);
        assert_eq!(ok("a\n").stmts.len(), 1);
        assert_eq!(ok("{ a }").stmts.len(), 1); // block containing a
        assert_eq!(ok("let x = 1\nlet y = 2").stmts.len(), 2);
        // ASI inside a function body: `return` takes no operand across the
        // newline, `5;` is a separate statement. Top level bans `return`
        // outright (ng-pinned, test262 S12.9_A1_*).
        assert_eq!(ok("function f(){ return\n5 }").stmts.len(), 1);
        assert!(matches!(
            &ok("function f(){ return\n5 }").stmts[0],
            Stmt::FunctionDef(f) if f.body.stmts.len() == 2
        ));
    }

    // ——— statements ———

    #[test]
    fn control_flow() {
        assert!(matches!(last("if (a) b; else c;"), Stmt::If { els: Some(_), .. }));
        assert!(matches!(last("while (a) { b }"), Stmt::While { .. }));
        assert!(matches!(last("do b; while (a)"), Stmt::DoWhile { .. }));
        assert!(matches!(last("for (;;) break;"), Stmt::For(..)));
        assert!(matches!(last("for (var i = 0; i < 2; i++) x;"), Stmt::For(..)));
        assert!(matches!(last("for (var k in o) x;"), Stmt::For(f) if f.enumerate.is_some() && !f.is_of));
        assert!(matches!(last("for (const v of a) x;"), Stmt::For(f) if f.enumerate.is_some() && f.is_of));
        assert!(matches!(last("for (x in o) x;"), Stmt::For(f) if f.enumerate.is_some()));
        assert!(matches!(last("for ([a, b] of pairs) x;"), Stmt::For(f) if f.enumerate.is_some() && f.is_of));
        assert!(matches!(last("for await (const x of s) y;"), Stmt::For(f) if f.is_await));
        assert!(matches!(last("switch (a) { case 1: b; break; default: c; }"), Stmt::Switch { cases, .. } if cases.len() == 2));
        assert!(matches!(last("try { a } catch { b } finally { c }"), Stmt::Try { catch: Some(_), finally: Some(_), .. }));
        assert!(matches!(last("try { a } catch (e) { b }"), Stmt::Try { catch: Some(CatchClause { target: Some(_), .. }), finally: None, .. }));
        assert!(matches!(last("try { a } finally { b }"), Stmt::Try { catch: None, finally: Some(_), .. }));
        assert!(matches!(last("lbl: for (;;) continue lbl;"), Stmt::Labeled { .. }));
        assert!(matches!(last("debugger;"), Stmt::Debugger(_)));
        assert!(matches!(last("throw 1;"), Stmt::Throw { .. }));
    }

    #[test]
    fn with_statement() {
        assert!(matches!(last("with (o) { x }"), Stmt::With { .. }));
    }

    #[test]
    fn var_let_const_destructuring() {
        match last("var [a, , b = 2, ...r] = arr") {
            Stmt::Var { decls, kind: VarKind::Var, .. } => match &decls[0].target {
                AssignTarget::Pattern(Pattern::Array { items, rest }, _) => {
                    assert_eq!(items.len(), 3);
                    assert!(matches!(items[0], PatternItem::Pat(Pattern::Ident(_))));
                    assert!(matches!(items[1], PatternItem::Hole));
                    assert!(matches!(items[2], PatternItem::Default { .. }));
                    assert!(rest.is_some());
                }
                t => panic!("{t:?}"),
            },
            other => panic!("{other:?}"),
        }
        match last("let { a, b: c = 1, ...rest } = obj") {
            Stmt::Var { kind: VarKind::Let, .. } => {}
            other => panic!("{other:?}"),
        }
        assert!(matches!(last("const x = 1"), Stmt::Var { kind: VarKind::Const, .. }));
        assert_eq!(ok("var a, b;").stmts.len(), 1);
    }

    #[test]
    fn assignment_destructuring_cover() {
        assert!(matches!(last("[a, b] = c"), Stmt::Expr { expr: Expr::Assign { .. }, .. }));
        assert!(matches!(last("({a, b} = c)"), Stmt::Expr { expr: Expr::Assign { .. }, .. }));
        match last("a.b = c") { Stmt::Expr { expr: Expr::Assign { target, .. }, .. } => assert!(matches!(*target, AssignTarget::Member { .. })), other => panic!("{other:?}") }
    }

    #[test]
    fn functions() {
        match last("function f(a, b = 1, ...r) { return a; }") {
            Stmt::FunctionDef(f) => {
                assert_eq!(f.params.len(), 3);
                assert_eq!(f.name.as_ref().map(|n| n.as_str().to_string()), Some("f".into()));
                assert_eq!(f.scope.param_count, 3);
                assert!(matches!(f.params[2].pattern, ParamPattern::Ident(_)));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(last("function* g() { yield 1; }"), Stmt::FunctionDef(f) if f.is_generator));
        assert!(matches!(last("async function h() { await p; }"), Stmt::FunctionDef(f) if f.is_async));
        assert!(matches!(last("(function () {})"), Stmt::Expr { expr: Expr::Function(..), .. }));
        assert!(matches!(last("(function* () {})"), Stmt::Expr { expr: Expr::Function(f, _), .. } if f.is_generator));
        assert!(matches!(last("(async function () {})"), Stmt::Expr { expr: Expr::Function(f, _), .. } if f.is_async));
        assert_eq!(ok("function f() { var x; } function f() { var y; }").stmts.len(), 2);
    }

    #[test]
    fn arrow_functions() {
        assert!(matches!(last("(x => x + 1)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if f.is_arrow && f.is_expr_body));
        match last("x, y => x + y") {
            Stmt::Expr { expr: Expr::Seq(parts, _), .. } => {
                assert_eq!(parts.len(), 2);
                assert!(matches!(&parts[1], Expr::Arrow(f, _) if f.params.len() == 1));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(last("(() => {})"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if !f.is_expr_body && f.params.is_empty()));
        assert!(matches!(last("(async x => x)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if f.is_async));
        assert!(matches!(last("(async (a, b) => a + b)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if f.is_async && f.params.len() == 2));
        assert!(matches!(last("(({a, b}) => a)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if matches!(f.params[0].pattern, ParamPattern::Destruct(Pattern::Object { .. }))));
        assert!(matches!(last("(([a, b]) => a)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if matches!(f.params[0].pattern, ParamPattern::Destruct(Pattern::Array { .. }))));
        assert!(matches!(last("((...r) => r)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if f.params[0].rest));
        assert!(matches!(last("((a = 1) => a)"), Stmt::Expr { expr: Expr::Arrow(f, _), .. } if f.params[0].default.is_some()));
    }

    #[test]
    fn classes() {
        match last("class A extends B { constructor(x) { super(x); } m() {} get p() { return 1 } set p(v) {} static s() {} #f = 1; g = 2; static t = 3; [comp]() {} static { let x = 1; } }") {
            Stmt::ClassDef(c) => {
                assert_eq!(c.name.as_ref().map(|n| n.as_str().to_string()), Some("A".into()));
                assert!(matches!(c.super_class, Some(Expr::Ident(..))));
                assert_eq!(c.elements.len(), 10);
                assert!(matches!(c.elements[0].kind, ClassElementKind::Method(_)));
                assert!(matches!(c.elements[1].kind, ClassElementKind::Method(_)));
                assert!(matches!(c.elements[2].kind, ClassElementKind::Getter(_)));
                assert!(matches!(c.elements[3].kind, ClassElementKind::Setter(_)));
                assert!(matches!(c.elements[4].kind, ClassElementKind::Method(_)) && c.elements[4].is_static);
                assert!(matches!(c.elements[5].key, PropKey::Private(_)));
                assert!(matches!(&c.elements[5].kind, ClassElementKind::Field(f) if f.init.is_some()));
                assert!(matches!(&c.elements[6].kind, ClassElementKind::Field(f) if f.init.is_some()));
                assert!(matches!(&c.elements[7].key, PropKey::Ident(a) if a.as_str() == "t"));
                assert!(matches!(&c.elements[7].kind, ClassElementKind::Field(ClassField { init: Some(_) })) && c.elements[7].is_static);
                assert!(matches!(c.elements[8].key, PropKey::Computed(_)));
                assert!(matches!(c.elements[9].kind, ClassElementKind::StaticInit(_)));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(last("(class {})"), Stmt::Expr { expr: Expr::Class(c, _), .. } if c.name.is_none()));
        assert!(matches!(last("class A { async m() {} *gen() {} }"), Stmt::ClassDef(c) if matches!(&c.elements[0].kind, ClassElementKind::Method(f) if f.is_async) && matches!(&c.elements[1].kind, ClassElementKind::Method(f) if f.is_generator)));
        assert!(matches!(last("class A extends B {}"), Stmt::ClassDef(c) if c.super_class.is_some()));
        assert!(matches!(last("class A extends (B) {}"), Stmt::ClassDef(c) if c.super_class.is_some()));
        // private member access + private methods
        assert!(matches!(last("class A { #m() {} f() { return this.#m; } }"), Stmt::ClassDef(c) if c.elements.len() == 2));
    }

    #[test]
    fn modules_import_export() {
        let p = okm("import a from 'm'; import { x, y as z } from 'm'; import * as ns from 'm'; import 'm';");
        assert_eq!(p.imports.len(), 4);
        assert_eq!(p.imports[0].default_local.as_ref().unwrap().as_str(), "a");
        assert_eq!(p.imports[1].named.len(), 2);
        assert_eq!(p.imports[1].named[1].1.as_str(), "z");
        assert_eq!(p.imports[2].namespace_local.as_ref().unwrap().as_str(), "ns");
        assert_eq!(&*p.imports[3].source, "m");
        // a module may have ONE default export, so the default variants are
        // exercised in separate parses; the rest share a legal module body
        let p = okm("export default 1;");
        assert!(matches!(p.exports[0], ExportDecl::DefaultExpr(_)));
        let p = okm("export default function f(){}");
        assert!(matches!(p.exports[0], ExportDecl::DefaultFunc(_)));
        let p = okm("export default class C {}");
        assert!(matches!(p.exports[0], ExportDecl::DefaultClass(_)));
        let p = okm("var a, b; export const x = 1; export function g(){}; export class D {}; export { a, b as c }; export * from 'm';");
        assert_eq!(p.exports.len(), 5);
        assert!(matches!(p.exports[0], ExportDecl::Var { kind: VarKind::Const, .. }));
        assert!(matches!(p.exports[1], ExportDecl::Func(_)));
        assert!(matches!(p.exports[2], ExportDecl::Class(_)));
        assert!(matches!(&p.exports[3], ExportDecl::Named { names, .. } if names.len() == 2));
        assert!(matches!(&p.exports[4], ExportDecl::All { .. }));
        // dynamic import is an expression statement
        assert!(matches!(last("import('m')"), Stmt::Expr { expr: Expr::ImportCall(..), .. }));
    }

    #[test]
    fn strict_prologue() {
        assert!(ok("\"use strict\";").strict);
        let mut cx = Context::new();
        let p = parse_script(&mut cx, "function f(){ \"use strict\"; return 1; }").unwrap();
        match &p.stmts[0] {
            Stmt::FunctionDef(f) => assert!(f.is_strict),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn scope_collects_vars() {
        let p = ok("var a; var b = 1; let c; { var d; } function f(){ var inner; }");
        let names: Vec<String> = p.scope.vars.iter().map(|v| v.name.as_str().to_string()).collect();
        assert!(names.contains(&"a".to_string()));
        assert!(names.contains(&"b".to_string()));
        assert!(!names.contains(&"c".to_string()));
        assert!(names.contains(&"d".to_string()));
        assert!(names.contains(&"f".to_string()));
        assert!(!names.contains(&"inner".to_string()));
    }

    #[test]
    fn seq_in_parens_and_in_operator() {
        assert!(matches!(last("for (var k in o);"), Stmt::For(..)));
        assert!(matches!(last("a in b"), Stmt::Expr { expr: Expr::Binary { op: BinaryOp::In, .. }, .. }));
        assert!(matches!(last("a instanceof B"), Stmt::Expr { expr: Expr::Binary { op: BinaryOp::InstanceOf, .. }, .. }));
        // `a, b` comma
        match last("(a, b)") {
            Stmt::Expr { expr: Expr::Seq(..), .. } => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn regex_literals() {
        assert!(matches!(last("/ab+c/gi"), Stmt::Expr { expr: Expr::RegExp { .. }, .. }));
        match last("/a\\/b/") { Stmt::Expr { expr: Expr::RegExp { pattern, .. }, .. } => assert_eq!(&*pattern, "a\\/b"), other => panic!("{other:?}") }
        assert!(matches!(last("typeof /re/"), Stmt::Expr { expr: Expr::Unary { .. }, .. })); // regex after keyword
    }

    #[test]
    fn expression_positions() {
        assert!(matches!(last("new Foo().bar()"), Stmt::Expr { expr: Expr::Call { callee, .. }, .. } if matches!(*callee, Expr::Member { .. })));
        // spec ExponentiationExpression :: UpdateExpression: a prefix unary
        // BASE is an early SyntaxError (ambiguity guard, node-pinned) —
        // `(-x) ** 2` / `-(x ** 2)` parse, `-x ** 2` does not
        assert!(matches!(last("(-x) ** 2"), Stmt::Expr { expr: Expr::Binary { op: BinaryOp::Pow, .. }, .. }));
        assert!(matches!(last("2 ** -x"), Stmt::Expr { expr: Expr::Binary { op: BinaryOp::Pow, rhs, .. }, .. } if matches!(*rhs, Expr::Unary { op: UnaryOp::Neg, .. })));
        bad("-x ** 2");
        bad("void 1 ** 2");
        assert!(matches!(last("await p"), Stmt::Expr { expr: Expr::Await(..), .. }));
        assert!(matches!(last("let await = 1"), Stmt::Var { .. })); // sloppy: await ok as ident
        assert!(matches!(last("f`tpl`"), Stmt::Expr { expr: Expr::Template { tag: Some(_), .. }, .. }));
    }

    // ——— syntax errors ———

    #[test]
    fn syntax_error_cases() {
        // 1
        let e = bad("if (");
        assert!(matches!(e, JsError::Syntax(_, _)));
        // 2 missing semicolon can't happen via ASI; use real error
        // 2 unclosed string
        assert!(matches!(bad("\"abc"), JsError::Syntax(_, _)));
        // 3 unterminated block comment
        assert!(matches!(bad("/* abc"), JsError::Syntax(_, _)));
        // 4 unterminated regex
        assert!(bad("x = /abc").kind_message().map_or(false, |(k, _)| k == "SyntaxError" || k == "InternalError"));
        // 5 const without init
        assert!(matches!(bad("const x;"), JsError::Syntax(_, _)));
        // 6 missing catch/finally
        assert!(matches!(bad("try { 1 }"), JsError::Syntax(_, _)));
        // 7 invalid class name position
        assert!(matches!(bad("class"), JsError::Syntax(_, _)));
        // 8 named export invalid form
        assert!(matches!(bad("export 1;"), JsError::Syntax(_, _)));
        // 9 function decl missing name
        assert!(matches!(bad("function () {}"), JsError::Syntax(_, _)));
        // 10 bad for head
        assert!(matches!(bad("for (;;"), JsError::Syntax(_, _)));
        // 11 bad token in expression
        assert!(matches!(bad("1 + + +"), JsError::Syntax(_, _)));
        // 12 unterminated template
        assert!(matches!(bad("`abc${def"), JsError::Syntax(_, _)));
        // 13 invalid binding
        assert!(matches!(bad("var = 1;"), JsError::Syntax(_, _)));
        // 14 with in strict
        assert!(matches!(bad("\"use strict\"; with (o) {}"), JsError::Syntax(_, _)));
        // 15 getter with params
        assert!(matches!(bad("({ get x(a) {} })"), JsError::Syntax(_, _)));
        // 16 setter zero params
        assert!(matches!(bad("class A { set x() {} }"), JsError::Syntax(_, _)));
        // 17 throw newline restriction
        assert!(matches!(bad("throw\n1;"), JsError::Syntax(_, _)));
        // 18 reserved as strict binding
        assert!(matches!(bad("\"use strict\"; var public = 1;"), JsError::Syntax(_, _)));
        // 19 invalid `new`
        assert!(matches!(bad("new .foo"), JsError::Syntax(_, _)));
        // 20 invalid hex escape
        assert!(matches!(bad("\"\\xZZ\""), JsError::Syntax(_, _)));
    }

    #[test]
    fn syntax_error_loc_accurate() {
        let mut cx = Context::new();
        let e = parse_script(&mut cx, "let x = 1;\n\n  const ;").unwrap_err();
        match e {
            JsError::Syntax(_, loc) => {
                assert_eq!(loc.line, 3);
                assert!(loc.col >= 8 && loc.col <= 9);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_block_api() {
        let mut cx = Context::new();
        let b = parse_block(&mut cx, "{ let a = 1; b(); }").unwrap();
        assert_eq!(b.stmts.len(), 2);
        let b2 = parse_block(&mut cx, "a; b").unwrap();
        assert_eq!(b2.stmts.len(), 2);
    }
}
