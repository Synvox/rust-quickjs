//! Tree-walking evaluator over the frozen AST.
//!
//! Control flow travels as `Err(JsError::Flow(..))`; every boundary that can
//! absorb it (loops, `switch`, `try`, function entry) catches and interprets
//! it. Typed engine errors (`Type`/`Range`/`Reference`/`Syntax`) are upgraded
//! to real Error objects where JS can observe them (`catch`, script top).
//!
//! Labels: `Labeled` owns its label. When its body is a loop the label is
//! pushed so the loop pops it as *its own* (`loop_child` + `absorb_loop`) and
//! absorbs matching break/continue there; for a non-loop body the label is not
//! pushed, so `break outer` inside a nested loop bubbles past that loop and
//! lands back on the `Labeled` statement.
//!
//! Documented gaps (pragmatic subset):
//! * generators / `await` / `for await` raise `TypeError` (no resumable frames).
//! * `FnBody` carries no strictness flag → function strictness follows
//!   `Context::strict`; no per-function `"use strict"` detection.
//! * `const` has no true TDZ: frozen `Environment::define` refuses to
//!   overwrite a `Const` slot, so consts bind at their declarator site
//!   (`let` does get a TDZ placeholder).
//! * `arguments` is a dense array copy, not the mapped arguments exotic object.
//! * instance fields initialize before an explicit constructor body rather
//!   than immediately after its `super()` call.
//! * `super(...)` against a *native* base constructs it, then copies its own
//!   properties onto `this` (property-forwarding approximation).
//! * private names are hidden instance properties keyed `Atom("#name")`;
//!   `#x in obj` brand checks are not implemented.
//! * loop enumeration heads carry no `VarKind` in the AST; an unbound head
//!   name is treated as a fresh `let` with per-iteration copies.
//! * dynamic `import()` runs the target script against the realm and returns
//!   a flat namespace snapshot (no module graph / live bindings).

use crate::ast::{
    ArrayItem, AssignOp, AssignTarget, BinaryOp, Block, CallArg, CatchClause, ClassDecl,
    ClassElement, ClassElementKind, Expr, ExportDecl, ForInit, ForStmt, FormalParam, LogicalOp,
    MemberProp, ObjectProp, ObjectPropKind, ParamPattern, Pattern, PropKey, Stmt, SwitchCase,
    UnaryOp, VarKind, VarDeclarator,
};
use crate::context::{Context, StickyPin};
use crate::error::{JsError, JsResult};
use crate::object::{
    FnBody, FnFlavor, ObjectData, Prop, PropFlags, PropKey as HeapKey, Shape, ObjKind, JSObject,
};
use crate::runtime::destructure::{
    bind_pattern, canonical_key, member_key, member_key_fast, obj_key_value, rest_array, var_scope,
    BindMode, MemberKey,
};
use crate::runtime::{
    bind_names, hoist_var_scope, make_function, nested_var_hoist, Environment, ExecCtx, Flow,
    PreferredType, SlotKind, VarSlot,
};
use crate::value::{JsStr,Atom, JSValue};
use std::cell::Cell;
use std::rc::Rc;

// ——— optional-chain latch & new.target staging ———

thread_local! {
    /// Set when an optional link bails on a nullish base; consumed by the
    /// next link of the same chain, cleared at statement boundaries.
    static CHAIN_BAIL: Cell<bool> = const { Cell::new(false) };
    /// `new.target` staged for a JS constructor about to run, tagged with the
    /// function object it belongs to (native ctors never pop it themselves).
    static NEW_TARGETS: std::cell::RefCell<Vec<(JSObject, JSValue)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn bail() {
    CHAIN_BAIL.with(|c| c.set(true));
}

/// Take the latch (consumed at any boundary that is NOT a chain link: the
/// chain is finished there and a bailed head completes `undefined`).
#[inline]
fn take_bail() -> bool {
    CHAIN_BAIL.with(|c| c.replace(false))
}

/// Peek the latch (kept set so the *parent link* of the same optional chain
/// still sees it: `a?.b.c` / `a?.b()` skip past the bailed base).
#[inline]
fn peek_bail() -> bool {
    CHAIN_BAIL.with(|c| c.get())
}

#[inline]
fn stage_new_target(func: JSObject, nt: JSValue) {
    NEW_TARGETS.with(|s| s.borrow_mut().push((func, nt)));
}

#[inline]
fn take_new_target(func: JSObject) -> JSValue {
    NEW_TARGETS.with(|s| {
        let mut v = s.borrow_mut();
        match v.last() {
            Some((f, _)) if *f == func => v.pop().map(|(_, nt)| nt).unwrap_or(JSValue::Undefined),
            _ => JSValue::Undefined,
        }
    })
}

#[inline]
fn unstage_new_target(func: JSObject) {
    NEW_TARGETS.with(|s| {
        let mut v = s.borrow_mut();
        if v.last().map(|(f, _)| *f == func).unwrap_or(false) {
            v.pop();
        }
    });
}

// ——— statements ———

/// Evaluate one statement; its completion value.
pub fn eval_stmt(cx: &mut Context, ec: &mut ExecCtx, st: &Stmt) -> JsResult<JSValue> {
    cx.tick_frame(st_loc(st));
    // safe point: statement boundary, no expression frame in flight. The
    // frame registers itself so its env/this/new.target/cur_func are roots
    // for any collect fired from here on down.
    cx.ec_scratch.push(ec.clone());
    cx.gc_tick();
    let r = eval_stmt_inner(cx, ec, st);
    cx.ec_scratch.pop();
    r
}

fn eval_stmt_inner(cx: &mut Context, ec: &mut ExecCtx, st: &Stmt) -> JsResult<JSValue> {
    match st {
        Stmt::Expr { expr, .. } => {
            let v = eval_expr(cx, ec, expr)?;
            *ec.eval_ret.borrow_mut() = v.clone();
            Ok(v)
        }
        Stmt::Block(b) => eval_block(cx, ec, b),
        Stmt::Empty(_) | Stmt::Debugger(_) => Ok(JSValue::Undefined),
        Stmt::Var { decls, kind, .. } => {
            eval_var(cx, ec, decls, *kind)?;
            Ok(JSValue::Undefined)
        }
        Stmt::If { cond, then, els, .. } => {
            // head reset (ng set_eval_ret_undefined): a branch that completes
            // without publishing leaves the if's value at undefined
            *ec.eval_ret.borrow_mut() = JSValue::Undefined;
            if Context::to_boolean(eval_expr(cx, ec, cond)?) {
                eval_stmt(cx, ec, then)?;
            } else if let Some(e) = els {
                eval_stmt(cx, ec, e)?;
            }
            Ok(ec.eval_ret.borrow().clone())
        }
        Stmt::While { cond, body, .. } => {
            let (mut child, mine) = loop_child(ec);
            // V lives in the shared eval_ret slot the body publishes into;
            // the head reset is the loop's single `V = empty` marker
            *child.eval_ret.borrow_mut() = JSValue::Undefined;
            loop {
                if !Context::to_boolean(eval_expr(cx, &mut child, cond)?) {
                    break;
                }
                match eval_stmt(cx, &mut child, body) {
                    Ok(_) => {}
                    Err(JsError::Flow(f)) => match absorb_loop(mine.as_ref(), f) {
                        LoopFlow::Break => break,
                        LoopFlow::Continue => {}
                        LoopFlow::Bubble(f) => return Err(JsError::Flow(f)),
                    },
                    Err(e) => return Err(e),
                }
            }
            let rv = child.eval_ret.borrow().clone();
            Ok(rv)
        }
        Stmt::DoWhile { body, cond, .. } => {
            let (mut child, mine) = loop_child(ec);
            *child.eval_ret.borrow_mut() = JSValue::Undefined;
            loop {
                match eval_stmt(cx, &mut child, body) {
                    Ok(_) => {}
                    Err(JsError::Flow(f)) => match absorb_loop(mine.as_ref(), f) {
                        LoopFlow::Break => break,
                        LoopFlow::Continue => {}
                        LoopFlow::Bubble(f) => return Err(JsError::Flow(f)),
                    },
                    Err(e) => return Err(e),
                }
                if !Context::to_boolean(eval_expr(cx, &mut child, cond)?) {
                    break;
                }
            }
            let rv = child.eval_ret.borrow().clone();
            Ok(rv)
        }
        Stmt::For(f) => eval_for(cx, ec, f),
        Stmt::Continue { label, .. } => Err(JsError::Flow(Flow::Continue(label.clone()))),
        Stmt::Break { label, .. } => Err(JsError::Flow(Flow::Break(label.clone()))),
        Stmt::Return { arg, .. } => {
            let v = match arg {
                Some(a) => eval_expr(cx, ec, a)?,
                None => JSValue::Undefined,
            };
            Err(JsError::Flow(Flow::Return(v)))
        }
        Stmt::Throw { arg, .. } => Err(JsError::throw(eval_expr(cx, ec, arg)?)),
        Stmt::Switch { disc, cases, .. } => eval_switch(cx, ec, disc, cases),
        Stmt::Try { body, catch, finally, .. } => eval_try(cx, ec, body, catch.as_ref(), finally.as_ref()),
        Stmt::Labeled { label, body, .. } => {
            if body_is_loop(body) {
                // the loop pops this label as `mine` and absorbs matching flow
                let mut child = ec.clone();
                child.labels.push(Some(label.clone()));
                return eval_stmt(cx, &mut child, body);
            }
            let mut child = ec.clone();
            match eval_stmt(cx, &mut child, body) {
                Ok(v) => Ok(v),
                // only `break <label>` targets the label; an unlabeled `break`
                // belongs to the innermost enclosing loop and bubbles up
                // (bug741: `while (i < 3) label: { break }` exits the loop)
                Err(JsError::Flow(Flow::Break(t))) if t.as_ref() == Some(label) => { let rv = child.eval_ret.borrow().clone(); Ok(rv) }
                Err(JsError::Flow(f)) => Err(JsError::Flow(f)),
                Err(e) => return Err(e),
            }
        }
        // hoisted into the var scope when the scope is entered
        Stmt::FunctionDef(_) => Ok(JSValue::Undefined),
        Stmt::ClassDef(c) => {
            let ctor = eval_class(cx, ec, c)?;
            if let Some(n) = &c.name {
                ec.env.define(n, VarSlot { value: ctor, kind: SlotKind::Const, initialized: true });
            }
            Ok(JSValue::Undefined)
        }
        Stmt::With { obj, body, .. } => {
            if ec.in_strict || cx.strict {
                return Err(JsError::syntax("'with' is not allowed in strict mode", st_loc(st)));
            }
            let ov = eval_expr(cx, ec, obj)?;
            let o = cx.to_object(ov)?;
            let mut child = ec.clone();
            child.env = Environment::with_scope(Some(ec.env.clone()), o);
            *child.eval_ret.borrow_mut() = JSValue::Undefined;
            eval_stmt(cx, &mut child, body)?;
            let rv = child.eval_ret.borrow().clone();
            Ok(rv)
        }
        // static module syntax is linked by the module loader, not evaluated
        Stmt::Import { .. } => Ok(JSValue::Undefined),
        Stmt::Export { decl, .. } => eval_export(cx, ec, decl),
    }
}

fn body_is_loop(b: &Stmt) -> bool {
    matches!(b, Stmt::For(_) | Stmt::While { .. } | Stmt::DoWhile { .. })
}

/// Run a block in a fresh lexical env: `let` appears in TDZ; `var`/function
/// declarations hoist to the enclosing var scope.
/// True when a statement list creates bindings that need a fresh lexical
/// scope at block entry, or hoists `var`s that must exist *before* any
/// statement runs (`{ print(x); var x = 1; }` ⇒ undefined, not TDZ — so
/// var counts too). Descends through control-flow bodies; stops at
/// function/class boundaries (var does not cross them). Binding-free blocks
/// — the overwhelmingly common loop body — skip the per-entry Rc alloc
/// (profiled).
fn block_needs_env(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|st| match st {
        Stmt::Var { .. } | Stmt::FunctionDef(_) | Stmt::ClassDef(_) => true,
        Stmt::Block(b) => block_needs_env(&b.stmts),
        Stmt::If { then, els, .. } => {
            block_needs_env_stmt(then) || els.as_deref().is_some_and(block_needs_env_stmt)
        }
        Stmt::DoWhile { body, .. } | Stmt::While { body, .. } => block_needs_env_stmt(body),
        Stmt::For(f) => {
            block_needs_env_stmt(&f.body)
                || matches!(&f.init, Some(ForInit::Var { .. }))
        }
        Stmt::Switch { cases, .. } => {
            cases.iter().any(|c| block_needs_env(&c.body))
        }
        Stmt::Try { body, catch, finally, .. } => {
            block_needs_env(&body.stmts)
                || catch.as_ref().is_some_and(|c| block_needs_env(&c.body.stmts))
                || finally.as_ref().is_some_and(|f| block_needs_env(&f.stmts))
        }
        Stmt::Labeled { body, .. } => block_needs_env_stmt(body),
        _ => false,
    })
}

fn block_needs_env_stmt(st: &Stmt) -> bool {
    match st {
        Stmt::Block(b) => block_needs_env(&b.stmts),
        other => block_needs_env(std::slice::from_ref(other)),
    }
}

fn eval_block(cx: &mut Context, ec: &mut ExecCtx, b: &Block) -> JsResult<JSValue> {
    if !block_needs_env(&b.stmts) {
        return run_seq(cx, ec, &b.stmts);
    }
    let env = Environment::new(Some(ec.env.clone()), false);
    hoist_var_scope(cx, &b.stmts, &var_scope(&ec.env));
    declare_let(&b.stmts, &env);
    let mut child = ec.clone();
    child.env = env;
    run_seq(cx, &mut child, &b.stmts)
}

/// Evaluate statements in order, yielding the last completion value.
fn run_seq(cx: &mut Context, ec: &mut ExecCtx, stmts: &[Stmt]) -> JsResult<JSValue> {
    for st in stmts {
        eval_stmt(cx, ec, st)?;
    }
    // the frame's completion value is the shared eval_ret slot: expression
    // statements publish into it; declarations and empty statements leave it
    Ok(ec.eval_ret.borrow().clone())
}

/// StatementList completion with the spec's *empty* distinction: `None` for
/// an empty list (spec V = «empty»), `Some(v)` for the last body value.
fn run_seq_completion(cx: &mut Context, ec: &mut ExecCtx, stmts: &[Stmt]) -> Result<Option<JSValue>, JsError> {
    for st in stmts {
        eval_stmt(cx, ec, st)?;
    }
    Ok(Some(ec.eval_ret.borrow().clone()))
}

fn kind_slot(kind: VarKind) -> SlotKind {
    match kind {
        VarKind::Var => SlotKind::Var,
        VarKind::Let => SlotKind::Let,
        // `using` / `await using` bind immutably (resource disposal unsupported)
        VarKind::Const | VarKind::Using | VarKind::AwaitUsing => SlotKind::Const,
    }
}

/// Pre-declare `let` bindings uninitialized (TDZ). `const` is deliberately
/// skipped: frozen `Environment::define` never overwrites a `Const` slot, so
/// a TDZ placeholder const could never receive its initializer.
fn declare_let(stmts: &[Stmt], env: &Environment) {
    for st in stmts {
        if let Stmt::Var { decls, kind: VarKind::Let, .. } = st {
            for d in decls {
                for n in crate::runtime::bind_names(&d.target) {
                    env.define(&n, VarSlot { value: JSValue::Undefined, kind: SlotKind::Let, initialized: false });
                }
            }
        }
    }
}

fn eval_var(cx: &mut Context, ec: &mut ExecCtx, decls: &[VarDeclarator], kind: VarKind) -> JsResult<()> {
    if kind != VarKind::Var {
        let scope = ec.env.clone();
        for d in decls {
            let v = match &d.init {
                Some(e) => eval_expr(cx, ec, e)?,
                None => JSValue::Undefined,
            };
            // NamedEvaluation (spec 10.2.1.3, quickjs-ng OP_set_name): an
            // anonymous function/class/arrow assigned to a bare Identifier
            // adopts that name
            if let (Some(e), AssignTarget::Ident(a, _)) = (&d.init, &d.target) {
                name_init(cx, e, &v, a.as_str());
            }
            bind_target(cx, ec, &d.target, v, &scope, BindMode::Declare(kind_slot(kind)))?;
        }
        return Ok(());
    }
    let vscope = var_scope(&ec.env);
    let inside_with = crate::runtime::destructure::chain_has_with(&ec.env);
    for d in decls {
        let Some(e) = &d.init else {
            // uninitialized `var x`: ensure the binding exists; an existing
            // value (param, outer var, hoist-initialized) is never clobbered
            if let AssignTarget::Ident(a, _) = &d.target {
                vscope.ensure_binding(cx, a, false, JSValue::Undefined);
            }
            continue;
        };
        let v = eval_expr(cx, ec, e)?;
        if let AssignTarget::Ident(a, _) = &d.target {
            name_init(cx, e, &v, a.as_str());
        }
        // spec 13.3.2.2 / 13.11: inside `with` the initializer is a PutValue
        // resolved on the LIVE chain — a with object owning the name takes
        // the write, and the hoisted var binding stays undefined. Without
        // `with` it binds at the var scope (the normal var-declaration path)
        let mode = if inside_with { BindMode::Assign } else { BindMode::Var };
        bind_target(cx, ec, &d.target, v, &vscope, mode)?;
    }
    Ok(())
}

/// NamedEvaluation: if `init` *directly* produces a fresh anonymous
/// function/arrow/class (spec 10.2.1.3 RS; quickjs-ng emits `OP_set_name`
/// only for `OP_fclosure`/`OP_define_class`), give it `name`. A comma
/// expression, conditional, call, etc. never names (the produced object was
/// created elsewhere or the node is opaque) — pinned by test262's `xCover`
/// assertions. Non-functions and already-named functions are untouched.
pub(crate) fn name_init(cx: &mut Context, init: &Expr, v: &JSValue, name: &str) {
    // peek through the FieldInit marker (field values name like any other
    // NamedEvaluation target)
    let init = match init {
        Expr::FieldInit { init, .. } => init.as_ref(),
        other => other,
    };
    let nameable = match init {
        Expr::Function(f, _) => f.name.is_none(),
        Expr::Arrow(f, _) => f.name.is_none(),
        Expr::Class(c, _) => c.name.is_none(),
        _ => false,
    };
    if nameable {
        cx.set_anon_name(v.clone(), name);
    }
}

/// Property key rendered for NamedEvaluation / SetFunctionName (spec
/// 7.11.5.3): a symbol becomes `"[desc]"` (empty when description-less),
/// everything else stringifies normally.
pub(crate) fn key_display(cx: &mut Context, key: &JSValue) -> String {
    if key.as_symbol().is_some() {
        return format!("[{}]", cx.symbol_desc(key.clone()).unwrap_or(""));
    }
    cx.to_string(key.clone()).map(|s| s.to_string()).unwrap_or_default()
}

/// Bind an [`AssignTarget`] in declaration context (`env` receives slots).
fn bind_target(cx: &mut Context, ec: &mut ExecCtx, t: &AssignTarget, v: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match t {
        AssignTarget::Ident(a, _) => bind_pattern(cx, ec, &Pattern::Ident(a.clone()), v, env, mode),
        AssignTarget::Pattern(p, _) => bind_pattern(cx, ec, p, v, env, mode),
        AssignTarget::Member { obj, prop, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            let key = member_key(cx, ec, prop)?;
            cx.set(base, key, v, ec.in_strict)
        }
    }
}

// ——— loops ———

enum LoopFlow {
    Break,
    Continue,
    Bubble(Flow),
}

/// Child context for a loop body. A label placed directly above this loop by
/// `Labeled` is popped off and handed back as `mine`.
fn loop_child(ec: &ExecCtx) -> (ExecCtx, Option<Atom>) {
    let mut c = ec.clone();
    let mine = c.labels.pop().flatten();
    (c, mine)
}

/// Consume flow at a loop boundary: unlabeled break/continue always; labeled
/// flow only when it addresses this loop's own label — anything else bubbles.
fn absorb_loop(mine: Option<&Atom>, f: Flow) -> LoopFlow {
    match &f {
        Flow::Break(None) => LoopFlow::Break,
        Flow::Continue(None) => LoopFlow::Continue,
        Flow::Break(n) | Flow::Continue(n) if n.as_ref() == mine && mine.is_some() => match f {
            Flow::Break(_) => LoopFlow::Break,
            _ => LoopFlow::Continue,
        },
        _ => LoopFlow::Bubble(f),
    }
}

fn eval_for(cx: &mut Context, ec: &mut ExecCtx, f: &ForStmt) -> JsResult<JSValue> {
    if f.is_await {
        return Err(JsError::type_err("`for await` unsupported (no async iteration)"));
    }
    if let Some((target, iter_expr)) = &f.enumerate {
        // ng 'for' head reset (shared slot); the enumeration completes with it
        *ec.eval_ret.borrow_mut() = JSValue::Undefined;
        return if f.is_of {
            let src = eval_expr(cx, ec, iter_expr)?;
            let rec = cx.get_iterator_record(src)?;
            // quickjs destructures a non-array head value inline: the
            // pattern opens iterators while binding, then OP_iterator_close
            // (behind OP_source_loc at the loop position) closes them
            let destructure = matches!(target, AssignTarget::Pattern(Pattern::Array { .. }, _));
            run_enumeration(cx, ec, target, &f.body, Some(rec), None, f.loc, destructure, f.enum_kind)
        } else {
            let v = eval_expr(cx, ec, iter_expr)?;
            if v.is_undefined() || v.is_null() {
                return Ok(JSValue::Undefined);
            }
            let o = cx.to_object(v)?;
            let keys = cx.for_in_keys_trap(o)?;
            run_enumeration(cx, ec, target, &f.body, None, Some(keys), f.loc, false, f.enum_kind)
        };
    }
    let lexical = match &f.init {
        Some(ForInit::Var { kind, .. }) if *kind != VarKind::Var => Some(kind_slot(*kind)),
        _ => None,
    };
    let head_names: Vec<Atom> = match &f.init {
        Some(ForInit::Var { decls, .. }) => decls.iter().flat_map(|d| crate::runtime::bind_names(&d.target)).collect(),
        _ => Vec::new(),
    };
    let base = match &f.init {
        Some(ForInit::Var { decls, kind }) if lexical.is_some() => {
            let init_env = Environment::new(Some(ec.env.clone()), false);
            for d in decls {
                let v = match &d.init {
                    Some(e) => eval_expr(cx, ec, e)?,
                    None => JSValue::Undefined,
                };
                bind_target(cx, ec, &d.target, v, &init_env, BindMode::Declare(kind_slot(*kind)))?;
            }
            init_env
        }
        Some(ForInit::Var { decls, kind }) => {
            eval_var(cx, ec, decls, *kind)?;
            ec.env.clone()
        }
        Some(ForInit::Expr(e)) => {
            eval_expr(cx, ec, e)?;
            ec.env.clone()
        }
        None => ec.env.clone(),
    };
    if lexical.is_none() {
        // var / expression / empty head: the spec runs every iteration on
        // the SAME environment (CreatePerIterationEnvironment is lexical-head
        // only) — one ExecCtx for the whole loop instead of two clones per
        // iteration (profiled: the hot loop's biggest allocator)
        let mut child = ec.clone();
        child.env = base;
        let mine = child.labels.pop().flatten();
        let labels = child.labels.clone();
        *child.eval_ret.borrow_mut() = JSValue::Undefined;
        loop {
            child.labels.clone_from(&labels);
            if let Some(t) = &f.test {
                if !Context::to_boolean(eval_expr(cx, &mut child, t)?) {
                    break;
                }
            }
            match eval_stmt(cx, &mut child, &f.body) {
                Ok(_) => {}
                Err(JsError::Flow(fl)) => match absorb_loop(mine.as_ref(), fl) {
                    LoopFlow::Break => break,
                    LoopFlow::Continue => {}
                    LoopFlow::Bubble(fl) => return Err(JsError::Flow(fl)),
                },
                Err(e) => return Err(e),
            }
            if let Some(u) = &f.update {
                eval_expr(cx, &mut child, u)?;
            }
        }
        return Ok(child.eval_ret.borrow().clone());
    }
    let mut prev = base.clone();
    *ec.eval_ret.borrow_mut() = JSValue::Undefined;
    loop {
        let (mut child, mine) = loop_child(ec);
        // per-iteration binding: a fresh copy so closures capture *this*
        // iteration's value, untouched by the update that follows
        child.env = carry_head(cx, &base, &prev, &head_names);
        if let Some(t) = &f.test {
            if !Context::to_boolean(eval_expr(cx, &mut child, t)?) {
                break;
            }
        }
        match eval_stmt(cx, &mut child, &f.body) {
            Ok(_) => {}
            Err(JsError::Flow(fl)) => match absorb_loop(mine.as_ref(), fl) {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
                LoopFlow::Bubble(fl) => return Err(JsError::Flow(fl)),
            },
            Err(e) => return Err(e),
        }
        // CreatePerIterationEnvironment: the update runs on a *new* copy, so
        // the body's captured bindings keep the value they had.
        let mut next = child.env.clone();
        if lexical.is_some() {
            next = carry_head(cx, &base, &child.env, &head_names);
        }
        if let Some(u) = &f.update {
            let mut uctx = loop_child(ec).0;
            uctx.env = next.clone();
            eval_expr(cx, &mut uctx, u)?;
        }
        prev = next;
    }
    Ok(ec.eval_ret.borrow().clone())
}

/// CreatePerIterationEnvironment: a fresh env seeded with the loop head's
/// current values, so closures capture that iteration's snapshot.
fn carry_head(cx: &mut Context, base: &Rc<Environment>, prev: &Rc<Environment>, names: &[Atom]) -> Rc<Environment> {
    let fresh = Environment::new(Some(base.clone()), false);
    for n in names {
        if let Ok(v) = prev.get(cx, n) {
            fresh.define(n, VarSlot { value: v, kind: SlotKind::Let, initialized: true });
        }
    }
    fresh
}

/// Shared for-in / for-of driver. The AST carries no `VarKind` on
/// enumeration heads, so an unbound head name is treated as a fresh `let`
/// (per-iteration copies); otherwise the head assigns to what exists.
fn run_enumeration(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, body: &Stmt, it: Option<(JSObject, JSValue)>, keys: Option<Vec<JSValue>>, loop_loc: crate::ast::Loc, destructure: bool, ek: Option<crate::ast::VarKind>) -> JsResult<JSValue> {
    let names = crate::runtime::bind_names(target);
    let lexical = match ek {
        // an explicit head kind decides: `var` binds the var scope (must
        // ensure the binding exists BEFORE the first assignment, else the
        // Set walks to Object.prototype and fires a prototype accessor),
        // `let`/`const` create per-iteration bindings even over shadows
        Some(k) => k != crate::ast::VarKind::Var && !matches!(target, AssignTarget::Member { .. }),
        None => !matches!(target, AssignTarget::Member { .. }) && names.iter().any(|n| !ec.env.has(cx, n)),
    };
    if ek == Some(crate::ast::VarKind::Var) {
        let vscope = var_scope(&ec.env);
        for n in &names {
            vscope.ensure_binding(cx, n, false, JSValue::Undefined);
        }
    }
    // the spine installs `__proto__` enumerable on Object.prototype; the spec
    // excludes it from for-in, so drop it here.
    let keys = keys.map(|k| k.into_iter().filter(|v| !matches!(v, JSValue::Str(s) if &**s == "__proto__")).collect::<Vec<_>>());
    let base = if lexical { Environment::new(Some(ec.env.clone()), false) } else { ec.env.clone() };
    let mut prev = base.clone();
    let mut i: usize = 0;
    let mut bubbled: Option<Flow> = None;
    // engine-locals of the whole loop: the iterator pair and the pre-bound
    // key/value of the current iteration must survive body-tick collects
    let _it_pin: Vec<StickyPin> = match &it {
        Some((o, next)) => {
            let mut p = Vec::with_capacity(2);
            p.extend(cx.sticky(&JSValue::Object(*o)));
            p.extend(cx.sticky(next));
            p
        }
        None => Vec::new(),
    };
    let _keys_pin: Vec<StickyPin> = keys.iter().flatten().filter_map(|k| cx.sticky(k)).collect();
    // quickjs nulls the iterator once `done` is seen (also when `next()`
    // throws), so the loop's trailing close — OP_iterator_close behind
    // OP_source_loc at the loop's own position — only fires when a
    // break/throw abandons a live iterator.
    let mut iter_done = false;
    loop {
        let v = if let Some(k) = &keys {
            match k.get(i) {
                Some(k) => {
                    i += 1;
                    k.clone()
                }
                None => break,
            }
        } else {
            match it {
                Some((o, ref next)) if !iter_done => match cx.iter_step_rec(o, next) {
                    Ok(Some(v)) => v,
                    Ok(None) => {
                        iter_done = true;
                        break;
                    }
                    Err(e) => {
                        iter_done = true;
                        return Err(e);
                    }
                },
                _ => break,
            }
        };
        let v_pin = cx.sticky(&v);
        let (mut child, mine) = loop_child(ec);
        child.env = if lexical { carry_head(cx, &base, &prev, &names) } else { prev.clone() };
        if destructure {
            // open the log window: iterators `bind_pattern` pulls from while
            // destructuring the head value get closed at `loop_loc` below
            cx.iter_log = Some(Vec::new());
        }
        let bind_r = bind_head_value(cx, &mut child, target, v, lexical);
        if destructure {
            let logged = cx.iter_log.take().unwrap_or_default();
            for inner in logged {
                if let Err(e) = cx.iterator_close(inner, bind_r.is_err(), loop_loc) {
                    bind_r?;
                    return Err(e);
                }
            }
        }
        bind_r?;
        match eval_stmt(cx, &mut child, body) {
            Ok(_) => {}
            Err(JsError::Flow(fl)) => match absorb_loop(mine.as_ref(), fl) {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
                LoopFlow::Bubble(fl2) => {
                    bubbled = Some(fl2);
                    break;
                }
            },
            Err(e) => return Err(e),
        }
        prev = child.env.clone();
    }
    if !iter_done {
        if let Some((o, _)) = it {
            // spec IteratorClose at the loop's position: the caller frame
            // ticks to `loop_loc` before `return()` runs, so an error made
            // inside `return()` reports the loop line as its caller row;
            // after a bubbled throw the close is abrupt (`return()`'s own
            // completion is discarded, the original error keeps unwinding)
            cx.tick_frame(loop_loc);
            let abrupt = matches!(bubbled, Some(Flow::Throw(_)));
            cx.iterator_close(o, abrupt, loop_loc)?;
        }
    }
    if let Some(fl) = bubbled {
        return Err(JsError::Flow(fl));
    }
    Ok(ec.eval_ret.borrow().clone())
}

/// Bind a loop / catch head value into the current iteration env.
fn bind_head_value(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, v: JSValue, lexical: bool) -> JsResult<()> {
    if lexical {
        let env = ec.env.clone();
        return bind_target(cx, ec, target, v, &env, BindMode::Declare(SlotKind::Let));
    }
    match target {
        AssignTarget::Ident(a, _) => {
            if !ec.env.set_existing(a, v.clone()) {
                ec.env.set(cx, a, v, ec.in_strict)?;
            }
            Ok(())
        }
        _ => bind_target(cx, ec, target, v, &var_scope(&ec.env), BindMode::Assign),
    }
}

// ——— switch ———

fn eval_switch(cx: &mut Context, ec: &mut ExecCtx, disc: &Expr, cases: &[SwitchCase]) -> JsResult<JSValue> {
    // head reset runs on EVERY path (ng emits set_eval_ret_undefined right
    // after `switch`, before the discriminant): even a switch that matches
    // no clause completes empty
    *ec.eval_ret.borrow_mut() = JSValue::Undefined;
    let d = eval_expr(cx, ec, disc)?;
    // one lexical scope shared by all case bodies (spec's switch scope)
    let env = Environment::new(Some(ec.env.clone()), false);
    for c in cases {
        declare_let(&c.body, &env);
    }
    let mut start: Option<usize> = None;
    let mut default: Option<usize> = None;
    for (i, c) in cases.iter().enumerate() {
        match &c.test {
            Some(t) => {
                let tv = eval_expr(cx, ec, t)?;
                if start.is_none() && loose_eq(cx, &d, &tv)? {
                    start = Some(i);
                }
            }
            None if default.is_none() => default = Some(i),
            None => {}
        }
    }
    let first = match (start, default) {
        (Some(i), _) => i,
        (None, Some(i)) => i,
        (None, None) => return Ok(JSValue::Undefined),
    };
    let mut child = ec.clone();
    child.env = env;
    let mut idx = first;
    // spec 14.11 CaseBlockEvaluation: V = empty (head reset); each executed
    // clause body's expression statements publish into the shared eval_ret
    // slot, empty bodies preserve it; unlabeled break and the clause-walk
    // end both complete with V
    let _d_pin = cx.sticky(&d);
    while idx < cases.len() {
        // `switch` absorbs unlabeled `break` ONLY — `continue` belongs to the
        // enclosing loop and bubbles; so does labeled flow for outer owners
        // (bubbled flows leave the slot for that owner to read).
        match run_seq(cx, &mut child, &cases[idx].body) {
            Ok(_) => {}
            Err(JsError::Flow(Flow::Break(None))) => break,
            Err(JsError::Flow(f)) => return Err(JsError::Flow(f)),
            Err(e) => return Err(e),
        }
        idx += 1;
    }
    let rv = child.eval_ret.borrow().clone();
    Ok(rv)
}

// ——— try / catch / finally ———

enum Completion {
    Done(JSValue),
    Throw(JSValue),
    Brk(Option<Atom>),
    Cont(Option<Atom>),
    Ret(JSValue),
}

fn completion_of(r: JsResult<JSValue>, cx: &mut Context) -> Completion {
    match r {
        Ok(v) => Completion::Done(v),
        Err(JsError::Flow(Flow::Throw(v))) => Completion::Throw(v),
        Err(JsError::Flow(Flow::Return(v))) => Completion::Ret(v),
        Err(JsError::Flow(Flow::Break(l))) => Completion::Brk(l),
        Err(JsError::Flow(Flow::Continue(l))) => Completion::Cont(l),
        Err(e) => Completion::Throw(upgraded(e, cx)),
    }
}

/// Upgrade a typed engine error into a real Error object for JS observers,
/// with `stack` rows from the live frames (and its pinned position, if any).
fn upgraded(e: JsError, cx: &mut Context) -> JSValue {
    match cx.upgraded(e) {
        JsError::Throw(t) => t.0,
        other => other.thrown_value(),
    }
}

fn completion_err(c: Completion) -> JsResult<JSValue> {
    match c {
        Completion::Done(v) => Ok(v),
        Completion::Throw(v) => Err(JsError::Flow(Flow::Throw(v))),
        Completion::Brk(l) => Err(JsError::Flow(Flow::Break(l))),
        Completion::Cont(l) => Err(JsError::Flow(Flow::Continue(l))),
        Completion::Ret(v) => Err(JsError::Flow(Flow::Return(v))),
    }
}

fn eval_try(cx: &mut Context, ec: &mut ExecCtx, body: &Block, catch: Option<&CatchClause>, finally: Option<&Block>) -> JsResult<JSValue> {
    // ng set_eval_ret_undefined at the `try` head: a body that publishes
    // nothing leaves the try's value empty, not the outer accumulator
    *ec.eval_ret.borrow_mut() = JSValue::Undefined;
    let mut outcome = completion_of(eval_block(cx, ec, body), cx);
    // the pending outcome is engine-local: pin it through catch and finally
    let mut outcome_pin = match &outcome {
        Completion::Throw(v) | Completion::Ret(v) | Completion::Done(v) => cx.sticky(v),
        _ => None,
    };
    // only a *thrown* value enters `catch`; break/return flow passes through
    if let Completion::Throw(v) = &outcome {
        if let Some(c) = catch {
            let v = v.clone();
            let env = Environment::new(Some(ec.env.clone()), false);
            let mut child = ec.clone();
            child.env = env.clone();
            if let Some(t) = &c.target {
                bind_target(cx, &mut child, t, v, &env, BindMode::Declare(SlotKind::Catch))?;
            }
            declare_let(&c.body.stmts, &env);
            outcome = completion_of(run_seq(cx, &mut child, &c.body.stmts), cx);
            outcome_pin = match &outcome {
                Completion::Throw(v) | Completion::Ret(v) | Completion::Done(v) => cx.sticky(v),
                _ => None,
            };
        }
    }
    if let Some(f) = finally {
        // finally always runs; a non-trivial completion from it wins. Its
        // expression statements write into eval_ret but ng *restores* the
        // body/catch value afterwards (`finally` updates eval_ret only if
        // not a normal termination), so the slot is saved and put back.
        let mut child = ec.clone();
        child.env = Environment::new(Some(ec.env.clone()), false);
        hoist_var_scope(cx, &f.stmts, &var_scope(&child.env));
        declare_let(&f.stmts, &child.env);
        let saved = child.eval_ret.borrow().clone();
        *child.eval_ret.borrow_mut() = JSValue::Undefined;
        let f_out = completion_of(run_seq(cx, &mut child, &f.stmts), cx);
        *child.eval_ret.borrow_mut() = saved;
        if !matches!(f_out, Completion::Done(_)) {
            drop(outcome_pin);
            outcome = f_out;
        }
    }
    completion_err(outcome)
}

// ——— expressions ———

/// Evaluate one expression. An optional chain that bailed completes
/// `undefined`; the latch is consumed at this boundary so it cannot leak.
pub fn eval_expr(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    let v = eval_expr_link(cx, ec, e)?;
    if take_bail() {
        return Ok(JSValue::Undefined);
    }
    Ok(v)
}

/// Evaluate an expression as a link of an enclosing optional chain: a bailed
/// base is forwarded (the latch stays set) so the parent link skips the rest
/// of the chain.
pub fn eval_expr_link(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    // GC fires ONLY at statement ticks with expr_depth == 0: every local
    // intermediate of a partially-evaluated expression (binary lhs, call
    // args, literal props, spread elements) is rooted by this counter
    cx.expr_depth += 1;
    let r = eval_expr_link_inner(cx, ec, e);
    cx.expr_depth -= 1;
    r
}

fn eval_expr_link_inner(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    match e {
        Expr::Bool(b, _) => Ok(JSValue::from(*b)),
        Expr::Number(n, _) => Ok(JSValue::Number(*n)),
        Expr::Str(s, _) => Ok(JSValue::Str(JsStr::new(s.clone()))),
        Expr::Null(_) => Ok(JSValue::Null),
        Expr::Ident(a, l) => ec.env.get(cx, a).map_err(|e| e.with_loc(*l)),
        Expr::This(_) => Ok(ec.this.clone()),
        // bare `super`: the base constructor bound in derived-class ctor envs
        Expr::Super(_) => ec.env.get(cx, &Atom::from("super")),
        Expr::NewTarget(_) => Ok(ec.new_target.clone()),
        Expr::FieldInit { init, .. } => {
            // ng field-init fd: `new.target` parses but reads undefined;
            // direct eval inside seeds `arguments`/`super()` closed
            let saved_nt = std::mem::replace(&mut ec.new_target, JSValue::Undefined);
            let saved_f = std::mem::replace(&mut ec.in_field, true);
            let r = eval_expr(cx, ec, init);
            ec.new_target = saved_nt;
            ec.in_field = saved_f;
            r
        }
        Expr::Array { items, .. } => eval_array_literal(cx, ec, items),
        Expr::Object { props, .. } => eval_object_literal(cx, ec, props),
        Expr::Seq(v, _) => {
            let mut last = JSValue::Undefined;
            for x in v {
                last = eval_expr(cx, ec, x)?;
            }
            Ok(last)
        }
        Expr::Unary { op, arg, loc } => eval_unary(cx, ec, *op, arg, *loc),
        Expr::Update { prefix, inc, arg, .. } => eval_update(cx, ec, *prefix, *inc, arg),
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_expr_link(cx, ec, lhs)?;
            take_bail();
            let r = eval_expr(cx, ec, rhs)?;
            binary_op(cx, *op, l, r)
        }
        Expr::Logical { op, lhs, rhs, .. } => {
            let l = eval_expr_link(cx, ec, lhs)?;
            take_bail();
            match op {
                LogicalOp::And => {
                    if Context::to_boolean(l.clone()) {
                        eval_expr(cx, ec, rhs)
                    } else {
                        Ok(l)
                    }
                }
                LogicalOp::Or => {
                    if Context::to_boolean(l.clone()) {
                        Ok(l)
                    } else {
                        eval_expr(cx, ec, rhs)
                    }
                }
                LogicalOp::Coalesce => {
                    if l.is_nullish() {
                        eval_expr(cx, ec, rhs)
                    } else {
                        Ok(l)
                    }
                }
            }
        }
        Expr::Assign { target, op, value, lhs_paren, .. } => eval_assign(cx, ec, target, *op, value, *lhs_paren),
        Expr::Cond { cond, cons, alt, .. } => {
            let c = eval_expr_link(cx, ec, cond)?;
            take_bail();
            if Context::to_boolean(c) {
                eval_expr(cx, ec, cons)
            } else {
                eval_expr(cx, ec, alt)
            }
        }
        Expr::Call { callee, args, optional, loc } => eval_call(cx, ec, callee, args, *optional, *loc),
        Expr::New { callee, args, loc } => {
            let ctor = eval_expr_link(cx, ec, callee)?;
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            let co = ctor.as_object().ok_or_else(|| JsError::type_err("not a constructor"))?;
            if !cx.is_ctor(co) {
                return Err(JsError::type_err(format!("{} is not a constructor", cx.typeof_value(ctor))));
            }
            let argv = eval_args(cx, ec, args)?;
            stage_new_target(co, ctor.clone());
            let js_ctor = cx.is_js_fn(co);
            // quickjs sf->is_constructor: a JS ctor entered via `new` gets
            // its frame inside the dispatch (call_obj), at this loc
            if js_ctor {
                cx.pending_frame = Some((*loc, true));
            }
            let r = cx.construct(ctor.clone(), &argv, Some(ctor.clone()));
            cx.pending_frame = None;
            unstage_new_target(co);
            r
        }
        Expr::Member { obj, prop, optional, .. } => {
            if peek_bail() {
                return Ok(JSValue::Undefined);
            }
            if matches!(**obj, Expr::Super(_)) {
                return super_member_get(cx, ec, prop);
            }
            let base = eval_expr_link(cx, ec, obj)?;
            if base.is_nullish() {
                // an inner link already short-circuited: forward (latch kept)
                if *optional || peek_bail() {
                    bail();
                    return Ok(JSValue::Undefined);
                }
                let key = member_key(cx, ec, prop)?;
                return Err(JsError::type_err(crate::context::nullish_read_msg(cx, &base, &key)));
            }
            match prop {
                MemberProp::Private(a) => private_get(cx, ec, base, a),
                _ => match member_key_fast(cx, ec, prop)? {
                    // object base + canonical key: straight to [[Get]] with
                    // the resolved PropKey (no re-canonicalization)
                    MemberKey::Resolved(k) if matches!(base, JSValue::Object(_)) => match base {
                        JSValue::Object(o) => cx.get_obj_key(o, &k),
                        _ => unreachable!(),
                    },
                    MemberKey::Resolved(k) => {
                        let kk = JSValue::Str(crate::value::JsStr::from(match &k {
                            HeapKey::Atom(a) => a.0.clone(),
                            HeapKey::Index(i) => Rc::from(i.to_string().as_str()),
                            HeapKey::Symbol(_) => unreachable!(),
                        }));
                        cx.get(base, kk)
                    }
                    MemberKey::Raw(kv) => cx.get(base, kv),
                },
            }
        }
        Expr::Template { parts, cooked, exprs, tag, .. } => eval_template(cx, ec, parts, cooked.as_deref(), exprs, tag.as_deref()),
        Expr::RegExp { pattern, flags, loc } => regexp_literal(cx, pattern, flags, *loc),
        Expr::Arrow(def, _) => Ok(new_arrow(cx, ec, def)),
        Expr::Function(def, _) => {
            // named function expressions bind their own name for the body
            let inner = Environment::new(Some(ec.env.clone()), false);
            let f = make_function(cx, def, inner.clone());
            if let Some(n) = &def.name {
                inner.define(n, VarSlot { value: f.clone(), kind: SlotKind::Const, initialized: true });
            }
            Ok(f)
        }
        Expr::Class(c, _) => eval_class(cx, ec, c),
        Expr::Yield { .. } | Expr::Await(..) => Err(JsError::type_err("generators/async unsupported")),
        Expr::BrandCheck(a, obj, loc) => {
            // `#x in obj` (spec 13.10.1): non-object ⇒ TypeError, else the
            // object's chain must own the private name
            let ov = eval_expr(cx, ec, obj)?;
            let oo = ov.as_object().ok_or_else(|| JsError::type_err("Cannot use brand check on a non-object"))?;
            let hk = priv_sym(ec, a)?;
            Ok(JSValue::Bool(private_lookup(cx, oo, &hk).is_some()))
        }
        Expr::ImportCall(spec, _opts, _) => eval_import_call(cx, ec, spec),
    }
}

/// An arrow function capturing the current `this` at creation time.
fn new_arrow(cx: &mut Context, ec: &ExecCtx, def: &crate::ast::FunctionDef) -> JSValue {
    let body = FnBody {
        needs_arguments: false,
        // ng: an arrow's fd copies the defining scope (a field-init arrow
        // keeps `arguments` closed for direct eval called from its body)
        in_field: ec.in_field,
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: true,
        is_async: def.is_async,
        is_generator: def.is_generator,
        is_expr_body: def.is_expr_body,
        is_strict: def.is_strict,
        span: def.span,
    };
    let f = cx.new_function_js(body, Some(ec.env.clone()), def.name.clone(), Some(ec.this.clone()));
    if let Some(fo) = f.as_object() {
        // arrows inherit [[HomeObject]] and `new.target` from the defining frame
        let home = ec.cur_func.and_then(|cf| match cx.heap.get(cf) {
            Some(ObjectData::Function { func, .. }) => func.home,
            _ => None,
        });
        let nt = ec.new_target.clone();
        if let Some(ObjectData::Function { func: fd, .. }) = cx.heap.get_mut(fo) {
            fd.arrow_nt = Some(nt);
            fd.home = home;
        }
    }
    f
}

// ——— literals ———

fn eval_array_literal(cx: &mut Context, ec: &mut ExecCtx, items: &[ArrayItem]) -> JsResult<JSValue> {
    let mut elems: Vec<JSValue> = Vec::with_capacity(items.len());
    // elisions record real holes (no descriptor, skipped by forEach/map);
    // the placeholder stays undefined (spec 13.6.4.2 ArrayInitialize)
    let mut holes: Vec<u32> = Vec::new();
    for it in items {
        match it {
            ArrayItem::Expr(e) => elems.push(eval_expr(cx, ec, e)?),
            ArrayItem::Hole => {
                holes.push(elems.len() as u32);
                elems.push(JSValue::Undefined);
            }
            ArrayItem::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                spread_into(cx, v, &mut elems)?;
            }
        }
    }
    Ok(cx.new_array_holes(elems, holes))
}

/// Drain `v`'s iterator onto `out` (spread).
fn spread_into(cx: &mut Context, v: JSValue, out: &mut Vec<JSValue>) -> JsResult<()> {
    let it = cx.get_iterator(v)?;
    loop {
        match cx.iter_step(it) {
            Ok(Some(x)) => out.push(x),
            Ok(None) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}

fn eval_object_literal(cx: &mut Context, ec: &mut ExecCtx, props: &[ObjectProp]) -> JsResult<JSValue> {
    let obj = cx.new_plain();
    let oo = obj.as_object().unwrap();
    // getters + setters for one key merge into a single accessor pair
    let mut acc: Vec<(HeapKey, JSValue, JSValue, bool)> = Vec::new();
    for p in props {
        match &p.kind {
            ObjectPropKind::Shorthand(a) => {
                let v = ec.env.get(cx, a)?;
                let k = cx.intern_rc(a.0.clone());
                cx.define(oo, HeapKey::Atom(k), Prop::data(v, PropFlags::DEFAULT));
            }
            ObjectPropKind::Value(e) => {
                // spec 10.1.1.5: `__proto__: expr` with an IdentifierName or
                // string-literal key is the PROTO SLOT — SetPrototypeOf, never
                // an own property (computed ["__proto__"] IS an own prop)
                if matches!(&p.key, PropKey::Ident(a) if a.as_str() == "__proto__")
                    || matches!(&p.key, PropKey::Str(s) if &**s == "__proto__")
                {
                    let v = eval_expr(cx, ec, e)?;
                    match v {
                        JSValue::Object(po) => {
                            cx.set_prototype_of(oo, Some(po))?;
                        }
                        JSValue::Null => {
                            cx.set_prototype_of(oo, None)?;
                        }
                        _ => {} // primitives are silently ignored (spec)
                    }
                    continue;
                }
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key.clone())?;
                let v = eval_expr(cx, ec, e)?;
                // NamedEvaluation: `{ foo: function(){} }` names from the
                // key (spec 10.2.1.3); `__proto__` is a proto slot, unnamed
                let nm = key_display(cx, &key);
                name_init(cx, e, &v, &nm);
                cx.define(oo, hk, Prop::data(v, PropFlags::DEFAULT));
            }
            ObjectPropKind::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                if v.is_undefined() || v.is_null() {
                    continue; // `{ ...null }` contributes nothing
                }
                let so = cx.to_object(v)?;
                // enumerable own props (incl. array indices), in ES order;
                // trap-aware so a Proxy ownKeys trap throws propagate
                let keys = cx.own_keys_trap(so, true)?;
                let sv = JSValue::Object(so);
                for k in keys {
                    let val = cx.get(sv.clone(), k.clone())?;
                    let hk = cx.to_property_key(k)?;
                    cx.define(oo, hk, Prop::data(val, PropFlags::DEFAULT));
                }
            }
            ObjectPropKind::Getter(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key.clone())?;
                let g = make_method(cx, ec, def, oo);
                // accessor names carry the mode prefix (spec 10.2.1.3 RS
                // AnonymousFunctionDefinitions: "get x" / "set x")
                let nm = format!("get {}", key_display(cx, &key));
                cx.set_anon_name(g.clone(), &nm);
                acc.push((hk, g, JSValue::Undefined, false));
            }
            ObjectPropKind::Setter(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key.clone())?;
                let s = make_method(cx, ec, def, oo);
                let nm = format!("set {}", key_display(cx, &key));
                cx.set_anon_name(s.clone(), &nm);
                acc.push((hk, JSValue::Undefined, s, false));
            }
            ObjectPropKind::Method(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key.clone())?;
                let f = make_method(cx, ec, def, oo);
                let nm = key_display(cx, &key);
                cx.set_anon_name(f.clone(), &nm);
                cx.define(oo, hk, Prop::data(f, PropFlags::DEFAULT));
            }
        }
    }
    merge_accessors(cx, oo, acc);
    Ok(obj)
}

fn merge_accessors(cx: &mut Context, oo: JSObject, acc: Vec<(HeapKey, JSValue, JSValue, bool)>) {
    let mut merged: Vec<(HeapKey, JSValue, JSValue, bool)> = Vec::new();
    for (hk, g, s, pv) in acc {
        match merged.iter_mut().find(|(k, _, _, _)| *k == hk) {
            Some((_, mg, ms, _)) => {
                if !g.is_undefined() {
                    *mg = g;
                }
                if !s.is_undefined() {
                    *ms = s;
                }
            }
            None => merged.push((hk, g, s, pv)),
        }
    }
    for (hk, g, s, pv) in merged {
        if pv {
            // private accessor: hidden brand-table entry (spec
            // PrivateMethodOrAccessorAdd, non-writable/non-configurable)
            add_priv(cx, oo, hk, Prop::Accessor { get: g, set: s, flags: PropFlags { writable: false, enumerable: false, configurable: false } });
        } else {
            cx.define_accessor(oo, hk, g, s, PropFlags::ACCESSOR);
        }
    }
}

/// Build a method / accessor: defining env from `ec`, `home` recorded so
/// `super.x` resolves against the object's prototype.
fn make_method(cx: &mut Context, ec: &ExecCtx, def: &crate::ast::FunctionDef, home: JSObject) -> JSValue {
    let f = if def.is_arrow {
        new_arrow(cx, ec, def)
    } else {
        make_function(cx, def, ec.env.clone())
    };
    set_home(cx, &f, home);
    f
}

fn set_home(cx: &mut Context, f: &JSValue, home: JSObject) {
    if let Some(fo) = f.as_object() {
        if let Some(ObjectData::Function { func, .. }) = cx.heap.get_mut(fo) {
            func.home = Some(home);
        }
    }
}

// ——— unary / update ———

fn eval_unary(cx: &mut Context, ec: &mut ExecCtx, op: UnaryOp, arg: &Expr, loc: crate::ast::Loc) -> JsResult<JSValue> {
    match op {
        UnaryOp::TypeOf => {
            // an undeclared name reports "undefined" instead of throwing; a
            // declared-but-TDZ name still throws (spec)
            if let Expr::Ident(a, _) = arg {
                if !ec.env.has(cx, a) {
                    return Ok(JSValue::from("undefined"));
                }
            }
            let v = eval_expr(cx, ec, arg)?;
            Ok(JSValue::from(cx.typeof_value(v)))
        }
        UnaryOp::Delete => match arg {
            Expr::Member { obj, prop, .. } => {
                let base = eval_expr(cx, ec, obj)?;
                let key = member_key(cx, ec, prop)?;
                match base.as_object() {
                    Some(o) => {
                        let ok = cx.delete(o, key, ec.in_strict)?;
                        Ok(JSValue::from(ok))
                    }
                    None => Err(JsError::type_err("Cannot delete property of a non-object")),
                }
            }
            // `delete <name>` (spec 13.5.1.2): strict ⇒ SyntaxError;
            // sloppy ⇒ unresolvable ⇒ true; resolvable ⇒
            // IsDeletable(ref) (var/let/const/function bindings and
            // params/catch are non-configurable ⇒ false; global object
            // properties and with-object properties ⇒ configurable)
            Expr::Ident(a, _) => {
                if ec.in_strict || cx.strict {
                    Err(JsError::syntax("Cannot delete an unqualified identifier", loc))
                } else {
                    Ok(JSValue::from(ec.env.delete_binding(cx, a)?))
                }
            }
            _ => Ok(JSValue::TRUE),
        },
        UnaryOp::Void => {
            eval_expr(cx, ec, arg)?;
            Ok(JSValue::Undefined)
        }
        UnaryOp::Not => {
            let v = eval_expr(cx, ec, arg)?;
            Ok(JSValue::from(!Context::to_boolean(v)))
        }
        UnaryOp::BNot => {
            let v = eval_expr(cx, ec, arg)?;
            let n = cx.to_number(v)?;
            Ok(JSValue::int(!crate::number::to_int32(n)))
        }
        UnaryOp::Neg => {
            let v = eval_expr(cx, ec, arg)?;
            let n = cx.to_number(v)?;
            Ok(JSValue::number(-n))
        }
        UnaryOp::Pos => {
            let v = eval_expr(cx, ec, arg)?;
            let n = cx.to_number(v)?;
            Ok(JSValue::number(n))
        }
    }
}

fn eval_update(cx: &mut Context, ec: &mut ExecCtx, prefix: bool, inc: bool, arg: &Expr) -> JsResult<JSValue> {
    let delta = if inc { 1.0 } else { -1.0 };
    match arg {
        Expr::Ident(a, _) => {
            let cur = ec.env.get(cx, a)?;
            let old = cx.to_number(cur)?;
            let new = old + delta;
            ec.env.set(cx, a, JSValue::number(new), ec.in_strict)?;
            Ok(JSValue::number(if prefix { new } else { old }))
        }
        Expr::Member { obj, prop, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            let key = member_key(cx, ec, prop)?;
            let cur = cx.get(base.clone(), key.clone())?;
            let old = cx.to_number(cur)?;
            let new = old + delta;
            cx.set(base, key, JSValue::number(new), ec.in_strict)?;
            Ok(JSValue::number(if prefix { new } else { old }))
        }
        _ => Err(JsError::syntax("Invalid increment/decrement target", crate::ast::Loc::UNKNOWN)),
    }
}

// ——— binary ———

fn binary_op(cx: &mut Context, op: BinaryOp, l: JSValue, r: JSValue) -> JsResult<JSValue> {
    // fast path: two canonical numbers skip the double to_primitive walk and
    // the string branch (profiled: hottest arithmetic in loops)
    if let (JSValue::Number(a), JSValue::Number(b)) = (&l, &r) {
        let (a, b) = (*a, *b);
        return Ok(match op {
            BinaryOp::Add => JSValue::number(a + b),
            BinaryOp::Sub => JSValue::number(a - b),
            BinaryOp::Mul => JSValue::number(a * b),
            BinaryOp::Div => JSValue::number(a / b),
            BinaryOp::Mod => JSValue::number(a % b),
            BinaryOp::Pow => JSValue::number(a.powf(b)),
            BinaryOp::Lt => JSValue::from(a < b),
            BinaryOp::Le => JSValue::from(a <= b),
            BinaryOp::Gt => JSValue::from(a > b),
            BinaryOp::Ge => JSValue::from(a >= b),
            BinaryOp::Eq | BinaryOp::Seq => JSValue::from(a == b),
            BinaryOp::Ne | BinaryOp::SNe => JSValue::from(a != b),
            BinaryOp::Shl => JSValue::number((crate::number::to_int32(a) << (crate::number::to_uint32(b) & 31)) as f64),
            BinaryOp::Shr => JSValue::number(crate::number::to_int32(a).wrapping_shr(crate::number::to_uint32(b) & 31) as f64),
            BinaryOp::Ushr => JSValue::number(((crate::number::to_uint32(a) as u64) >> (crate::number::to_uint32(b) & 31)) as f64),
            BinaryOp::BitAnd => JSValue::number((crate::number::to_int32(a) & crate::number::to_int32(b)) as f64),
            BinaryOp::BitOr => JSValue::number((crate::number::to_int32(a) | crate::number::to_int32(b)) as f64),
            BinaryOp::BitXor => JSValue::number((crate::number::to_int32(a) ^ crate::number::to_int32(b)) as f64),
            _ => return binary_op_general(cx, op, l, r),
        });
    }
    binary_op_general(cx, op, l, r)
}

fn binary_op_general(cx: &mut Context, op: BinaryOp, l: JSValue, r: JSValue) -> JsResult<JSValue> {
    match op {
        BinaryOp::Add => {
            let lp = cx.to_primitive(l, PreferredType::Default)?;
            let rp = cx.to_primitive(r, PreferredType::Default)?;
            if lp.is_str() || rp.is_str() {
                let a = cx.to_string(lp)?;
                let b = cx.to_string(rp)?;
                let mut s = String::with_capacity(a.len() + b.len());
                s.push_str(&a);
                s.push_str(&b);
                Ok(JSValue::Str(JsStr::new(Rc::from(s.as_str()))))
            } else {
                num(cx, lp, rp, |a, b| a + b)
            }
        }
        BinaryOp::Sub => num(cx, l, r, |a, b| a - b),
        BinaryOp::Mul => num(cx, l, r, |a, b| a * b),
        BinaryOp::Div => num(cx, l, r, |a, b| a / b),
        BinaryOp::Mod => num(cx, l, r, |a, b| a % b),
        BinaryOp::Pow => num(cx, l, r, |a, b| a.powf(b)),
        BinaryOp::Lt => relational(cx, l, r, RelCmp::Lt),
        BinaryOp::Le => relational(cx, l, r, RelCmp::Le),
        BinaryOp::Gt => relational(cx, l, r, RelCmp::Gt),
        BinaryOp::Ge => relational(cx, l, r, RelCmp::Ge),
        BinaryOp::Eq => Ok(JSValue::from(loose_eq(cx, &l, &r)?)),
        BinaryOp::Ne => Ok(JSValue::from(!loose_eq(cx, &l, &r)?)),
        BinaryOp::Seq => Ok(JSValue::from(strict_eq(&l, &r))),
        BinaryOp::SNe => Ok(JSValue::from(!strict_eq(&l, &r))),
        BinaryOp::Shl => num(cx, l, r, |a, b| (crate::number::to_int32(a) << (crate::number::to_uint32(b) & 31)) as f64),
        BinaryOp::Shr => num(cx, l, r, |a, b| crate::number::to_int32(a).wrapping_shr(crate::number::to_uint32(b) & 31) as f64),
        BinaryOp::Ushr => num(cx, l, r, |a, b| (crate::number::to_uint32(a) >> (crate::number::to_uint32(b) & 31)) as f64),
        BinaryOp::BitAnd => num(cx, l, r, |a, b| (crate::number::to_int32(a) & crate::number::to_int32(b)) as f64),
        BinaryOp::BitOr => num(cx, l, r, |a, b| (crate::number::to_int32(a) | crate::number::to_int32(b)) as f64),
        BinaryOp::BitXor => num(cx, l, r, |a, b| (crate::number::to_int32(a) ^ crate::number::to_int32(b)) as f64),
        BinaryOp::In => Ok(JSValue::from(cx.has(r, canonical_key(l))?)),
        BinaryOp::InstanceOf => Ok(JSValue::from(cx.instance_of(l, r)?)),
    }
}

#[inline]
fn num(cx: &mut Context, l: JSValue, r: JSValue, f: impl Fn(f64, f64) -> f64) -> JsResult<JSValue> {
    let a = cx.to_number(l)?;
    let b = cx.to_number(r)?;
    Ok(JSValue::number(f(a, b)))
}

enum RelCmp {
    Lt,
    Le,
    Gt,
    Ge,
}

fn relational(cx: &mut Context, l: JSValue, r: JSValue, c: RelCmp) -> JsResult<JSValue> {
    let lp = cx.to_primitive(l, PreferredType::Number)?;
    let rp = cx.to_primitive(r, PreferredType::Number)?;
    // two strings: lexicographic over UTF-16 code units
    if let (JSValue::Str(a), JSValue::Str(b)) = (&lp, &rp) {
        let o = a.encode_utf16().cmp(b.encode_utf16());
        use std::cmp::Ordering::*;
        return Ok(JSValue::from(match c {
            RelCmp::Lt => o == Less,
            RelCmp::Le => o != Greater,
            RelCmp::Gt => o == Greater,
            RelCmp::Ge => o != Less,
        }));
    }
    let a = cx.to_number(lp)?;
    let b = cx.to_number(rp)?;
    if a.is_nan() || b.is_nan() {
        return Ok(JSValue::FALSE);
    }
    Ok(JSValue::from(match c {
        RelCmp::Lt => a < b,
        RelCmp::Le => a <= b,
        RelCmp::Gt => a > b,
        RelCmp::Ge => a >= b,
    }))
}

/// `==` coercion: nullish folds true, bool→number, object→primitive,
/// string↔number compares numerically, else primitive identity.
fn loose_eq(cx: &mut Context, l: &JSValue, r: &JSValue) -> JsResult<bool> {
    if l.is_object() {
        let p = cx.to_primitive(l.clone(), PreferredType::Default)?;
        return loose_eq(cx, &p, r);
    }
    if r.is_object() {
        let p = cx.to_primitive(r.clone(), PreferredType::Default)?;
        return loose_eq(cx, l, &p);
    }
    match (l, r) {
        (JSValue::Undefined, JSValue::Undefined | JSValue::Null)
        | (JSValue::Null, JSValue::Undefined | JSValue::Null) => Ok(true),
        (JSValue::Undefined, _) | (JSValue::Null, _) | (_, JSValue::Undefined | JSValue::Null) => Ok(false),
        (JSValue::Bool(_), _) => {
            let n = cx.to_number(l.clone())?;
            loose_eq(cx, &JSValue::number(n), r)
        }
        (_, JSValue::Bool(_)) => {
            let n = cx.to_number(r.clone())?;
            loose_eq(cx, l, &JSValue::number(n))
        }
        (JSValue::Number(_), JSValue::Str(_)) | (JSValue::Str(_), JSValue::Number(_)) => {
            let a = cx.to_number(l.clone())?;
            let b = cx.to_number(r.clone())?;
            Ok(a == b)
        }
        _ => Ok(JSValue::strict_eq_prim(l, r)),
    }
}

/// `===`: primitives direct, objects/symbols by identity.
fn strict_eq(l: &JSValue, r: &JSValue) -> bool {
    match (l, r) {
        (JSValue::Object(a), JSValue::Object(b)) => *a == *b,
        (JSValue::Symbol(a), JSValue::Symbol(b)) => *a == *b,
        (JSValue::Object(_), _) | (_, JSValue::Object(_)) => false,
        _ => JSValue::strict_eq_prim(l, r),
    }
}

// ——— assignment ———

fn eval_assign(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, op: AssignOp, value: &Expr, lhs_paren: bool) -> JsResult<JSValue> {
    // Logical assignment short-circuits before the rhs is evaluated; a plain
    // `=` stores immediately. Both resolve the target only when they write,
    // so the general reference machinery is reserved for compound operators.
    if matches!(op, AssignOp::And | AssignOp::Or | AssignOp::Coalesce) {
        let old = load_target(cx, ec, target)?;
        let keep = match op {
            AssignOp::And => !Context::to_boolean(old.clone()),
            AssignOp::Or => Context::to_boolean(old.clone()),
            _ => !old.is_nullish(),
        };
        if keep {
            return Ok(old);
        }
        let rv = eval_expr(cx, ec, value)?;
        if !lhs_paren {
            if let AssignTarget::Ident(a, _) = target {
                name_init(cx, value, &rv, a.as_str());
            }
        }
        return store_target(cx, ec, target, rv.clone()).map(|()| rv);
    }
    if op == AssignOp::Set {
        let rv = eval_expr(cx, ec, value)?;
        if !lhs_paren {
            if let AssignTarget::Ident(a, _) = target {
                name_init(cx, value, &rv, a.as_str());
            }
        }
        return store_target(cx, ec, target, rv.clone()).map(|()| rv);
    }
    // Compound assignment (spec 13.15.2): the target reference — base object
    // and property key (whose `toString`/getter side effects live here) —
    // resolves *before* the right-hand side is evaluated; the old value is
    // read from the resolved reference first too (so `x += (x = 1)` adds the
    // pre-assignment value), and the resolved base+key drive the final store
    // so obj-eval and ToPropertyKey happen exactly once.
    match target {
        AssignTarget::Ident(a, _) => {
            let old = ec.env.get(cx, a)?;
            let rv = eval_expr(cx, ec, value)?;
            let nv = binary_op(cx, compound_bop(op)?, old, rv)?;
            ec.env.set(cx, a, nv.clone(), ec.in_strict)?;
            Ok(nv)
        }
        AssignTarget::Pattern(_, _) => Err(JsError::syntax("invalid destructuring assignment target", loc_of(target))),
        AssignTarget::Member { obj, prop, optional, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            // spec 13.15.2 order: base, then the key EXPRESSION (its
            // side-effects fire at reference-creation), then GetValue reads
            // the old value. A computed key's ToPropertyKey runs AFTER the
            // nullish check (a poisoned key's toString must not run when the
            // base is nullish ⇒ TypeError; spec GetValue → ToObject first),
            // and exactly once across get+put (S11.13.2_A7, cached-key
            // policy) — the same resolved key drives the store.
            let key = match prop {
                MemberProp::Private(a) => RefKey::Private(a.clone()),
                MemberProp::Ident(a) => RefKey::Key(HeapKey::Atom(a.clone())),
                MemberProp::Expr(e) => {
                    let raw = eval_expr(cx, ec, e)?;
                    if base.is_nullish() {
                        if *optional {
                            return Ok(JSValue::Undefined);
                        }
                        return Err(JsError::type_err(if base.is_null() { "cannot set property of null" } else { "cannot set property of undefined" }));
                    }
                    RefKey::Key(cx.to_property_key(raw)?)
                }
            };
            let old = match &key {
                RefKey::Private(a) => private_get(cx, ec, base.clone(), a)?,
                RefKey::Key(k) => cx.get_key(base.clone(), k)?,
            };
            let rv = eval_expr(cx, ec, value)?;
            let nv = binary_op(cx, compound_bop(op)?, old, rv)?;
            match &key {
                RefKey::Private(a) => private_set_chain(cx, ec, base, a, nv.clone())?,
                RefKey::Key(k) => cx.set_key(base, k, nv.clone(), ec.in_strict)?,
            }
            Ok(nv)
        }
    }
}

/// A resolved member-reference key: an ordinary property key, or a private
/// name that must travel as an Atom (the "#"-prefixed heap key stays a
/// lexical marker, never stringified back).
enum RefKey {
    Key(HeapKey),
    Private(Atom),
}

fn loc_of(target: &AssignTarget) -> crate::ast::Loc {
    match target {
        AssignTarget::Ident(_, l) | AssignTarget::Pattern(_, l) => *l,
        AssignTarget::Member { loc, .. } => *loc,
    }
}

#[inline]
fn compound_bop(op: AssignOp) -> JsResult<BinaryOp> {
    Ok(match op {
        AssignOp::Add => BinaryOp::Add,
        AssignOp::Sub => BinaryOp::Sub,
        AssignOp::Mul => BinaryOp::Mul,
        AssignOp::Div => BinaryOp::Div,
        AssignOp::Mod => BinaryOp::Mod,
        AssignOp::Pow => BinaryOp::Pow,
        AssignOp::Shl => BinaryOp::Shl,
        AssignOp::Shr => BinaryOp::Shr,
        AssignOp::Ushr => BinaryOp::Ushr,
        AssignOp::BitAnd => BinaryOp::BitAnd,
        AssignOp::BitXor => BinaryOp::BitXor,
        AssignOp::BitOr => BinaryOp::BitOr,
        _ => return Err(JsError::syntax("not a compound assignment", crate::ast::Loc::UNKNOWN)),
    })
}

/// Write a `#name` through the class chain (accessor ⇒ setter; writable data
/// ⇒ define). NOT the brand-add path — field initialization has its own
/// synthetic marker in store_target (spec PrivateFieldAdd vs [[Set]]).
/// destructure entry point for private-member writes (spec 7.18.1.d)
pub fn private_set_chain_pub(cx: &mut Context, ec: &ExecCtx, base: JSValue, name: &Atom, v: JSValue) -> JsResult<()> {
    private_set_chain(cx, ec, base, name, v)
}

fn private_set_chain(cx: &mut Context, ec: &ExecCtx, base: JSValue, name: &Atom, v: JSValue) -> JsResult<()> {
    let oo = cx.to_object(base)?;
    let k = priv_sym(ec, name)?;
    match private_lookup(cx, oo, &k) {
        Some((_, Prop::Accessor { set, .. })) => {
            if set.is_undefined() {
                return Err(JsError::type_err(format!("Cannot write private member #{} from an object whose class did not declare a setter function", name.as_str())));
            }
            cx.call(set, JSValue::Object(oo), &[v])?;
        }
        Some((_, Prop::Data { flags, .. })) => {
            if !flags.writable {
                return Err(JsError::type_err(format!("Cannot assign to read only private method #{}", name.as_str())));
            }
            add_priv(cx, oo, k, Prop::data(v, PropFlags { writable: true, enumerable: false, configurable: true }));
        }
        None => return Err(JsError::type_err(format!("Cannot write private member #{} from an object whose class did not declare it", name.as_str()))),
    }
    Ok(())
}

fn load_target(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget) -> JsResult<JSValue> {
    match target {
        AssignTarget::Ident(a, _) => ec.env.get(cx, a),
        AssignTarget::Member { obj, prop, optional, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            if base.is_nullish() {
                if *optional {
                    return Ok(JSValue::Undefined);
                }
                let key = member_key(cx, ec, prop)?;
                return Err(JsError::type_err(crate::context::nullish_read_msg(cx, &base, &key)));
            }
            if let MemberProp::Private(a) = prop {
                return private_get(cx, ec, base, a);
            }
            match member_key_fast(cx, ec, prop)? {
                MemberKey::Resolved(k) if matches!(base, JSValue::Object(_)) => match base {
                    JSValue::Object(o) => cx.get_obj_key(o, &k),
                    _ => unreachable!(),
                },
                MemberKey::Resolved(k) => cx.get(base, key_to_value(k)),
                MemberKey::Raw(kv) => cx.get(base, kv),
            }
        }
        AssignTarget::Pattern(..) => Err(JsError::syntax("Destructuring target has no single value", crate::ast::Loc::UNKNOWN)),
    }
}

fn store_target(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, v: JSValue) -> JsResult<()> {
    match target {
        AssignTarget::Ident(a, _) => ec.env.set(cx, a, v, ec.in_strict),
        AssignTarget::Pattern(p, _) => bind_pattern(cx, ec, p, v, &var_scope(&ec.env), BindMode::Assign),
        AssignTarget::Member { obj, prop, optional, computed, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            if base.is_nullish() {
                if *optional {
                    return Ok(());
                }
                let key = member_key(cx, ec, prop)?;
                return Err(JsError::type_err(format!(
                    "cannot set property '{}' of {}",
                    crate::context::key_hint(cx, &key),
                    if base.is_null() { "null" } else { "undefined" }
                )));
            }
            // `#name` writes resolve through the class chain (spec 13.3.4.5):
            // own/proto accessor ⇒ setter; writable data ⇒ own create/update
            // on the receiver; non-writable data (a private method) ⇒ TypeError
            if let MemberProp::Private(a) = prop {
                let oo = cx.to_object(base)?;
                let hk = priv_sym(ec, a)?;
                // brand-ADD (field initialization): create the own slot, no
                // chain check, no setter (spec PrivateFieldAdd)
                if *computed {
                    add_priv(cx, oo, hk, Prop::data(v, PropFlags { writable: true, enumerable: false, configurable: true }));
                    return Ok(());
                }
                let found = private_lookup(cx, oo, &hk);
                match found {
                    Some((po, Prop::Accessor { set, .. })) => {
                        if set.is_undefined() {
                            return Err(JsError::type_err(format!("Cannot write private member #{} from an object whose class did not declare a setter function", a.as_str())));
                        }
                        let _ = po;
                        cx.call(set, JSValue::Object(oo), &[v])?;
                    }
                    Some((_, Prop::Data { flags, .. })) => {
                        if !flags.writable {
                            return Err(JsError::type_err(format!("Cannot assign to read only private method #{}", a.as_str())));
                        }
                        add_priv(cx, oo, hk, Prop::data(v, PropFlags { writable: true, enumerable: false, configurable: true }));
                    }
                    None => {
                        // brand check fails: the receiver's class never
                        // declared this private name (spec 13.3.4.5 step 5)
                        return Err(JsError::type_err(format!("Cannot write private member #{} from an object whose class did not declare it", a.as_str())));
                    }
                }
                return Ok(());
            }
            // object base + canonical key: direct [[Set]] with the resolved
            // PropKey (no re-canonicalization on every write)
            match member_key_fast(cx, ec, prop)? {
                MemberKey::Resolved(k) if matches!(base, JSValue::Object(_)) => match base {
                    JSValue::Object(o) => cx.set_obj_key(o, &k, v, ec.in_strict),
                    _ => unreachable!(),
                },
                MemberKey::Resolved(k) => cx.set(base, key_to_value(k), v, ec.in_strict),
                MemberKey::Raw(kv) => cx.set(base, kv, v, ec.in_strict),
            }
        }
    }
}

/// A resolved canonical `PropKey` back to the `JSValue` key form (string
/// or symbol) for the general `Context::set`/`get` entry points.
fn key_to_value(k: HeapKey) -> JSValue {
    match k {
        HeapKey::Atom(a) => JSValue::Str(crate::value::JsStr::from(a.0)),
        HeapKey::Index(i) => JSValue::Str(crate::value::JsStr::from(Rc::from(i.to_string().as_str()))),
        HeapKey::Symbol(s) => JSValue::Symbol(s),
    }
}

// ——— calls / construction ———

fn eval_args(cx: &mut Context, ec: &mut ExecCtx, args: &[CallArg]) -> JsResult<Vec<JSValue>> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        match a {
            CallArg::Expr(e) => out.push(eval_expr(cx, ec, e)?),
            CallArg::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                spread_into(cx, v, &mut out)?;
            }
        }
    }
    Ok(out)
}

fn eval_call(cx: &mut Context, ec: &mut ExecCtx, callee: &Expr, args: &[CallArg], optional: bool, call_loc: crate::ast::Loc) -> JsResult<JSValue> {
    if let Expr::Super(_) = callee {
        return eval_super_call(cx, ec, args, call_loc);
    }
    // method call → receiver is the base; plain `f()` → this = undefined
    let mut this = JSValue::Undefined;
    let f = match callee {
        Expr::Member { obj, prop, optional: mo, .. } => {
            if matches!(**obj, Expr::Super(_)) {
                this = ec.this.clone();
                super_member_get(cx, ec, prop)?
            } else {
                let base = eval_expr_link(cx, ec, obj)?;
                if base.is_nullish() {
                    if *mo || optional || peek_bail() {
                        bail();
                        return Ok(JSValue::Undefined);
                    }
                    let key = member_key(cx, ec, prop)?;
                    return Err(JsError::type_err(crate::context::nullish_read_msg(cx, &base, &key)));
                }
                this = base.clone();
                match prop {
                    MemberProp::Private(a) => private_get(cx, ec, base, a)?,
                    _ => {
                        let key = member_key(cx, ec, prop)?;
                        cx.get(base, key)?
                    }
                }
            }
        }
        _ => eval_expr_link(cx, ec, callee)?,
    };
    // an inner chain short-circuited: skip the call, forward the signal
    if peek_bail() {
        return Ok(JSValue::Undefined);
    }
    if optional && f.is_undefined() {
        bail();
        return Ok(JSValue::Undefined);
    }
    let argv = eval_args(cx, ec, args)?;
    // direct eval: runs in the caller's scope (var/function leak into it)
    if let Expr::Ident(a, _) = callee {
        if a.as_str() == "eval" && !optional && is_realm_eval(cx, &f) {
            let src = argv.first().cloned().unwrap_or(JSValue::Undefined);
            if let Some(s) = src.as_str() {
                return direct_eval(cx, ec, s);
            }
            return Ok(src);
        }
    }
    if let JSValue::Object(fo) = f {
        if cx.is_js_fn(fo) {
            // the callee's frame goes in call_obj at this call-site loc
            cx.pending_frame = Some((call_loc, false));
            let r = cx.call(f, this, &argv);
            cx.pending_frame = None;
            return r;
        }
    }
    cx.call(f, this, &argv)
}

fn is_realm_eval(cx: &mut Context, f: &JSValue) -> bool {
    // true until user code overwrites globalThis.eval
    match cx.get(JSValue::Object(cx.realm().global), JSValue::from("eval")) {
        Ok(ev) => ev.same_value(f),
        Err(_) => false,
    }
}

/// Direct eval: parse and run `src` with the caller's environment visible;
/// `var`/function declarations leak into the caller's var scope (sloppy),
/// lexical bindings live in a fresh eval scope. Completion value semantics.
fn direct_eval(cx: &mut Context, ec: &mut ExecCtx, src: &str) -> JsResult<JSValue> {
    let rc_src: Rc<str> = Rc::from(src);
    cx.begin_src(rc_src, Rc::from("<input>"));
    let r = match direct_eval_inner(cx, ec, src) {
        // a SyntaxError raised while parsing the eval text, or a ReferenceError
        // pinned inside it, reports against `<input>` (still current here)
        Err(e @ (JsError::Syntax(..) | JsError::Reference(..))) => Err(cx.upgraded(e)),
        other => other,
    };
    cx.end_src();
    r
}

fn direct_eval_inner(cx: &mut Context, ec: &mut ExecCtx, src: &str) -> JsResult<JSValue> {
    // direct eval inherits the caller's function context: `super.x` is legal
    // when the caller has a [[HomeObject]], `super()` when the caller is a
    // derived constructor (its env binds the `super` const)
    let home = ec.home_override.is_some()
        || ec.cur_func.and_then(|f| match cx.heap.get(f) {
            Some(ObjectData::Function { func, .. }) => func.home,
            _ => None,
        }).is_some();
    // ng copies the CALLER fd flags into the eval compile; a field
    // initializer / static block runs in an fd WITHOUT super()/arguments
    // permission, so eval text there rejects both as SyntaxError before it
    // executes, and `new.target` reads undefined
    let in_field = ec.in_field;
    let ctor = ec.env.has(cx, &Atom::from("super")) && !in_field;
    // direct eval inherits the caller's strictness (spec 19.2.1.1): a
    // zero-led octal in the eval'd source is a SyntaxError there already
    let inherit = ec.in_strict || cx.strict;
    // a `#!` at the START of eval text is a comment (spec A.1.1); blank it
    // out (length-preserving) so spans/line numbers stay untouched
    let sb = crate::lexer::blank_hashbang(src);
    let src = sb.as_deref().unwrap_or(src);
    // private names lexically visible from this frame seed the eval parse
    // (`eval("this.#m")` inside a class member is legal, spec B.evar; a
    // name NO enclosing class declared stays a SyntaxError)
    let mut priv_seed: Vec<Atom> = Vec::new();
    ec.env.priv_seed(&mut priv_seed);
    // field/static-block eval: `new.target` PARSES (ng field fd
    // new_target_allowed=true) and reads undefined — the static-block frame
    // has no nt_ok env flag, so seed it from in_field
    let program = crate::parser::parse_script_eval(cx, src, home, ctor, ec.env.nt_ok.get() || in_field, inherit, &priv_seed, in_field)?;
    let strict = program.strict || ec.in_strict;
    // sloppy: child of caller, non-var-scope so `var` finds the caller scope;
    // strict: isolated fresh var scope
    let eval_env = if strict {
        Environment::new(Some(ec.env.clone()), true)
    } else {
        Environment::new(Some(ec.env.clone()), false)
    };
    if strict {
        hoist_var_scope(cx, &program.stmts, &eval_env);
    } else {
        // sloppy: pre-instantiate on the caller's var scope (spec
        // EvalDeclarationInstantiation 19.2.1.3: with a non-strict caller,
        // var bindings and function declarations land IN the caller's
        // variable environment — `eval("x = 1; var x")` must see its own
        // hoisted `x`, and `eval("function f(){}")` must leave `f` behind
        // for the caller). Function closures still close over eval_env so
        // they observe eval-local `let`s.
        let vscope = var_scope(&ec.env);
        // spec step 8/14 split, ng-observed: function declarations are
        // processed in REVERSE source order; hitting a global name that
        // cannot be redeclared (non-configurable own property, e.g. NaN)
        // aborts the whole initialization pass — silently (ng), and none of
        // the functions get created.
        let mut fns: Vec<&crate::ast::FunctionDef> = Vec::new();
        let mut vars: Vec<&VarDeclarator> = Vec::new();
        for st in &program.stmts {
            match st {
                Stmt::Var { decls, kind: VarKind::Var, .. } => vars.extend(decls.iter()),
                Stmt::FunctionDef(f) => fns.push(f),
                _ => nested_var_hoist(cx, st, &vscope),
            }
        }
        for d in &vars {
            for n in bind_names(&d.target) {
                vscope.ensure_binding(cx, &n, false, JSValue::Undefined);
            }
        }
        if !vscope.is_global || {
            let mut ok = true;
            for f in fns.iter().rev() {
                if let Some(n) = &f.name {
                    let gk = crate::object::PropKey::from_atom(n.clone());
                    // CanDeclareGlobalFunction (spec 18.2.1.5): an existing
                    // own non-configurable property blocks creation unless
                    // it is writable DATA (then the value updates and the
                    // attributes stay). Accessors and frozen data throw.
                    let blocked = cx
                        .find_own(cx.realm().global, &gk)
                        .map(|(_, p)| {
                            let f = p.flags();
                            !f.configurable
                                && !(f.writable && matches!(p, crate::object::Prop::Data { .. }))
                        })
                        .unwrap_or(false);
                    if blocked {
                        ok = false;
                        break;
                    }
                }
            }
            ok
        } {
            for f in &fns {
                if let Some(n) = &f.name {
                    let fv = make_function(cx, f, eval_env.clone());
                    vscope.ensure_binding(cx, n, true, fv);
                }
            }
        }
    }
    let mut ec2 = ExecCtx::new(eval_env, ec.this.clone());
    ec2.in_strict = strict;
    ec2.new_target = ec.new_target.clone();
    ec2.in_field = in_field;
    // eval'd code runs in the *caller's* function frame (quickjs): `home`
    // (`super`), strictness and the frame-name for stack rows carry over.
    ec2.cur_func = ec.cur_func.clone();
    for st in &program.stmts {
        match eval_stmt(cx, &mut ec2, st) {
            Ok(_) => {}
            Err(JsError::Flow(Flow::Throw(v))) => return Err(JsError::Throw(crate::error::Thrown(v))),
            Err(e) => return Err(e),
        }
    }
    // eval()'s completion is the eval_ret slot (spec 19.2.1.1.6)
    let rv = ec2.eval_ret.borrow().clone();
    Ok(rv)
}

/// `super.m` / `super[k]`: OrdinaryGet on the home object's prototype, with
/// the current `this` as receiver (setters fire against `this`).
fn super_member_get(cx: &mut Context, ec: &ExecCtx, prop: &MemberProp) -> JsResult<JSValue> {
    let home = home_of(cx, ec)?;
    let proto = cx.heap.proto_of(home).flatten().ok_or_else(|| JsError::type_err("'super' has no prototype"))?;
    match prop {
        MemberProp::Private(a) => private_get(cx, ec, JSValue::Object(proto), a),
        _ => {
            let mut pec = ec.clone();
            let key = member_key(cx, &mut pec, prop)?;
            cx.get(JSValue::Object(proto), key)
        }
    }
}

/// `super(...)`: invoke the base constructor on our allocated `this`.
fn eval_super_call(cx: &mut Context, ec: &mut ExecCtx, args: &[CallArg], call_loc: crate::ast::Loc) -> JsResult<JSValue> {
    let argv = eval_args(cx, ec, args)?;
    let base = ec.env.get(cx, &Atom::from("super"))?;
    let bo = base.as_object().ok_or_else(|| JsError::type_err("Class has no base constructor"))?;
    let base_is_js = matches!(
        cx.heap.get(bo),
        Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::Js(_))
    );
    if base_is_js {
        // plain call: `this` stays ours, `new.target` stays visible.
        // `super()` IS a [[Construct]] of the base (spec InitializeThisValue:
        // the base runs in constructor mode), so stamp the ctor marker for
        // the duration — a class base is not otherwise plain-callable
        stage_new_target(bo, ec.new_target.clone());
        cx.pending_frame = Some((call_loc, false));
        cx.ctor_pending.push(bo);
        let r = cx.call(base, ec.this.clone(), &argv);
        cx.ctor_pending.pop();
        cx.pending_frame = None;
        unstage_new_target(bo);
        let rv = r?;
        // InitializeThisValue: the base CONSTRUCTOR completed with an
        // object (`class Base { constructor(o){ return o } }`) — our `this`
        // re-binds to it, and fields/`this.x` after super() land on it
        // (ng: JS_CallInternal the_return re-points this_val)
        if rv.is_object() {
            let f = ec.cur_func.ok_or_else(|| JsError::type_err("super() outside a constructor"))?;
            cx.pending_adopts.push((f, rv.clone()));
            ec.this = rv;
        }
        // a native super() deeper in the base chain adopted a `this` — the
        // adopt propagates up the JS super chain (InitializeThisValue)
        if cx.pending_adopts.last().map(|(f, _)| *f == bo).unwrap_or(false) {
            if let Some((_, v)) = cx.pending_adopts.pop() {
                let f = ec.cur_func.ok_or_else(|| JsError::type_err("super() outside a constructor"))?;
                cx.pending_adopts.push((f, v.clone()));
                ec.this = v;
            }
        }
        return Ok(JSValue::Undefined);
    }
    // native base: spec InitializeThisValue — exotic base state cannot be
    // copied onto the allocated `this`, so the constructed object IS adopted:
    // record it against this frame's constructor and [[Construct]] hands it
    // back when the body completes normally (ng: JS_CallInternal this_val)
    let nt = ec.new_target.clone();
    let made = cx.construct(base, &argv, if nt.is_undefined() { None } else { Some(nt) })?;
    let f = ec.cur_func.ok_or_else(|| JsError::type_err("super() outside a constructor"))?;
    cx.pending_adopts.push((f, made.clone()));
    ec.this = made;
    Ok(JSValue::Undefined)
}

fn home_of(cx: &Context, ec: &ExecCtx) -> JsResult<JSObject> {
    if let Some(h) = ec.home_override {
        return Ok(h);
    }
    ec.cur_func
        .and_then(|f| match cx.heap.get(f) {
            Some(ObjectData::Function { func, .. }) => func.home,
            _ => None,
        })
        .ok_or_else(|| JsError::syntax("'super' used outside a method", crate::ast::Loc::UNKNOWN))
}

// ——— template / regexp / import() ———

fn eval_template(cx: &mut Context, ec: &mut ExecCtx, parts: &[Rc<str>], cooked: Option<&[Rc<str>]>, exprs: &[Expr], tag: Option<&Expr>) -> JsResult<JSValue> {
    if let Some(t) = tag {
        // tagged template: f`a${x}` → f(["a", ""], x). The strings array
        // carries the COOKED parts; an invalid escape means cooked is None —
        // the template object creation is a TypeError (spec 12.8.6.1)
        let cooked = cooked.ok_or_else(|| JsError::type_err("invalid escape sequence in template literal"))?;
        let strs = cx.new_array_of(cooked.iter().map(|p| JSValue::Str(JsStr::new(p.clone()))).collect());
        let so = strs.as_object().unwrap();
        let raw = cx.new_array_of(parts.iter().map(|p| JSValue::Str(JsStr::new(p.clone()))).collect());
        let raw_key = cx.intern("raw");
        cx.define(so, HeapKey::Atom(raw_key), Prop::data(raw, PropFlags::READ_ONLY));
        let mut argv = vec![strs];
        for x in exprs {
            argv.push(eval_expr(cx, ec, x)?);
        }
        let tagf = eval_expr(cx, ec, t)?;
        return cx.call(tagf, JSValue::Undefined, &argv);
    }
    // untagged templates evaluate the cooked text (`a\nb` is 3 chars); the
    // parser rejects invalid escapes before eval, raw is the fallback only
    // for hand-built ASTs
    let chunks: &[Rc<str>] = cooked.unwrap_or(parts);
    let mut s = String::new();
    for (i, chunk) in chunks.iter().enumerate() {
        s.push_str(chunk);
        if let Some(x) = exprs.get(i) {
            let v = eval_expr(cx, ec, x)?;
            s.push_str(&cx.to_string(v)?);
        }
    }
    Ok(JSValue::Str(JsStr::new(Rc::from(s.as_str()))))
}

/// Regexp literal evaluation: every evaluation produces a NEW RegExp object
/// (fresh `lastIndex`, spec 22.2.5) but the COMPILED program is shared
/// across evaluations of the same literal (ng caches it in the const pool).
/// The key is the AST's stable `Rc<str>` pointer pair; the cache entry
/// retains Rc clones, so a pointer hit cannot alias reused addresses and
/// guarantees identical content. Failing compiles are never cached (every
/// evaluation re-throws).
fn regexp_literal(cx: &mut Context, pattern: &Rc<str>, flags: &Rc<str>, loc: crate::ast::Loc) -> JsResult<JSValue> {
    let key = (
        Rc::as_ptr(pattern) as *const () as usize,
        Rc::as_ptr(flags) as *const () as usize,
    );
    let re = match cx.regexp_cache.get(&key) {
        Some((p, f, re)) if Rc::ptr_eq(p, pattern) && Rc::ptr_eq(f, flags) => re.clone(),
        _ => {
            let re = Rc::new(
                crate::regexp::compile(pattern, crate::regexp::LreFlags::parse(flags))
                    .map_err(|e| JsError::syntax(format!("Invalid regular expression: {}", e), loc))?,
            );
            // cap: re-parsed sources (eval, dynamic import) mint fresh Rc
            // keys; a bounded table keeps those pins from growing forever
            if cx.regexp_cache.len() >= 512 {
                cx.regexp_cache.clear();
            }
            cx.regexp_cache.insert(key, (pattern.clone(), flags.clone(), re.clone()));
            re
        }
    };
    let proto = cx.realm().regexp_proto;
    // own `lastIndex` (spec 22.2.3.1: writable, hidden, non-configurable —
    // quickjs-ng/node parity)
    let mut props = crate::object::PropMap::new();
    props.set(crate::object::PropKey::Atom(cx.intern("lastIndex")), crate::object::Prop::data(JSValue::number(0.0), crate::object::PropFlags { writable: true, enumerable: false, configurable: false }));
    Ok(JSValue::Object(cx.heap.alloc(ObjectData::RegExp {
        shape: Shape::new(ObjKind::RegExp, Atom::from("RegExp")),
        proto: Some(proto),
        props,
        source: pattern.clone(),
        flags: flags.clone(),
        re: Some(re),
    })))
}

/// Dynamic `import(spec)`: read the file beside the running script, parse and
/// run it, then snapshot its explicit exports (or all new globals for a plain
/// script) into a namespace object. No module graph / live bindings.
fn eval_import_call(cx: &mut Context, ec: &mut ExecCtx, spec: &Expr) -> JsResult<JSValue> {
    let v0 = eval_expr(cx, ec, spec)?;
    let spec_s = cx.to_string(v0)?;
    let path = {
        let p = std::path::Path::new(spec_s.as_ref());
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::path::Path::new(cx.filename.as_ref())
                .parent()
                .map(|d| d.join(p))
                .unwrap_or_else(|| p.to_path_buf())
        }
    };
    let src = std::fs::read_to_string(&path)
        .map_err(|e| JsError::type_err(format!("Could not load module '{}': {}", path.display(), e)))?;
    let saved = cx.filename.clone();
    cx.filename = Rc::from(path.display().to_string());
    let prog = crate::parser::parse_script(cx, &src);
    let r = match prog {
        Ok(prog) => {
            let env = Environment::new(None, true);
            hoist_var_scope(cx, &prog.stmts, &env);
            declare_let(&prog.stmts, &env);
            let mut seec = ExecCtx::new(env.clone(), cx.global_value());
            seec.in_strict = prog.strict || cx.strict;
            let mut err: Option<JsError> = None;
            for st in &prog.stmts {
                if let Err(e) = eval_stmt(cx, &mut seec, st) {
                    err = Some(e);
                    break;
                }
            }
            let res = match err {
                Some(e) => Err(e),
                None => {
                    let ns = cx.new_plain();
                    let nso = ns.as_object().unwrap();
                    let exports: Vec<(Atom, Atom)> = prog
                        .exports
                        .iter()
                        .flat_map(|ex| match ex {
                            ExportDecl::Named { names, .. } => names.clone(),
                            ExportDecl::DefaultFunc(f) => f.name.clone().map(|n| (n, Atom::from("default"))).into_iter().collect(),
                            ExportDecl::DefaultClass(c) => c.name.clone().map(|n| (n, Atom::from("default"))).into_iter().collect(),
                            ExportDecl::Var { decls, .. } => decls.iter().flat_map(|d| crate::runtime::bind_names(&d.target)).map(|n| (n.clone(), n)).collect(),
                            ExportDecl::Func(f) => f.name.clone().map(|n| (n.clone(), n.clone())).into_iter().collect(),
                            ExportDecl::Class(c) => c.name.clone().map(|n| (n.clone(), n.clone())).into_iter().collect(),
                            ExportDecl::DefaultExpr(_) | ExportDecl::All { .. } => Vec::new(),
                        })
                        .collect();
                    if exports.is_empty() {
                        let g = cx.realm().global;
                        for k in cx.own_keys(g) {
                            let v = cx.get(JSValue::Object(g), k.clone())?;
                            let hk = cx.to_property_key(k)?;
                            cx.define(nso, hk, Prop::data(v, PropFlags::DEFAULT));
                        }
                    } else {
                        for (local, exported) in exports {
                            let v = seec.env.get(cx, &local).unwrap_or(JSValue::Undefined);
                            let ek = exported.0.clone();
                            let hk = cx.to_property_key(JSValue::Str(JsStr::new(ek)))?;
                            cx.define(nso, hk, Prop::data(v, PropFlags::DEFAULT));
                        }
                        // re-exports: accessors reading through the source ns
                        let mut reexports: Vec<(Atom, Rc<str>, Atom)> = Vec::new();
                        for ex in &prog.exports {
                            if let ExportDecl::Named { names, source: Some(src) } = ex {
                                for (local, exported) in names {
                                    reexports.push((exported.clone(), src.clone(), local.clone()));
                                }
                            }
                        }
                        let fname = cx.filename.clone();
                        for (exported, src, local) in reexports {
                            let path = crate::runtime::resolve_module_path(cx, &fname, &src);
                            let Ok(v) = crate::runtime::link_namespace(cx, &path) else { continue };
                            let Some(so) = v.as_object() else { continue };
                            let g = cx.new_native_fn_with_home("get", 0, crate::runtime::ns_star_getter, JSValue::Str(JsStr::new(local.0.clone())), so);
                            let hk = cx.to_property_key(JSValue::Str(JsStr::new(exported.0.clone())))?;
                            cx.define_accessor(nso, hk, g, JSValue::Undefined, PropFlags { writable: false, enumerable: true, configurable: false });
                        }
                    }
                    Ok(ns)
                }
            };
            cx.filename = saved;
            res
        }
        Err(e) => {
            cx.filename = saved;
            Err(e)
        }
    };
    r
}

// ——— classes ———

/// Build a class: a real JS constructor whose generated body initializes
/// instance fields (and forwards `super(...$args)` when there is no explicit
/// constructor). Methods live on `.prototype`; statics and static fields land
/// on the constructor. Private names are hidden `#name` properties.
/// Execute an export declaration's *runtime effect* (bindings + default value).
/// Names are collected by the namespace object; here we only create bindings.
fn eval_export(cx: &mut Context, ec: &mut ExecCtx, decl: &crate::ast::ExportDecl) -> JsResult<JSValue> {
    use crate::ast::ExportDecl as E;
    match decl {
        E::DefaultExpr(e) => {
            let v = eval_expr(cx, ec, e)?;
            ec.env.define(&Atom::from("default"), VarSlot { value: v, kind: SlotKind::Const, initialized: true });
        }
        E::DefaultFunc(f) => {
            let def = (**f).clone();
            let def = crate::ast::FunctionDef { name: Some(Atom::from("default")), ..def };
            let fv = make_function(cx, &def, ec.env.clone());
            ec.env.define(&Atom::from("default"), VarSlot { value: fv, kind: SlotKind::FnDecl, initialized: true });
        }
        E::DefaultClass(c) => {
            let c2 = crate::ast::ClassDecl { name: Some(Atom::from("default")), ..(**c).clone() };
            let ctor = eval_class(cx, ec, &c2)?;
            ec.env.define(&Atom::from("default"), VarSlot { value: ctor, kind: SlotKind::Const, initialized: true });
        }
        E::Var { decls, kind } => {
            for d in decls {
                let init = match &d.init {
                    Some(e) => eval_expr(cx, ec, e)?,
                    None => JSValue::Undefined,
                };
                let mode = if *kind == crate::ast::VarKind::Var { BindMode::Var } else { BindMode::Declare(kind_slot(*kind)) };
                let env = ec.env.clone();
                bind_target(cx, ec, &d.target, init, &env, mode)?;
            }
        }
        E::Func(f) => {
            if let Some(n) = &f.name {
                let fv = make_function(cx, f, ec.env.clone());
                ec.env.define(n, VarSlot { value: fv, kind: SlotKind::FnDecl, initialized: true });
            }
        }
        E::Class(c) => {
            if let Some(n) = &c.name {
                let ctor = eval_class(cx, ec, c)?;
                ec.env.define(n, VarSlot { value: ctor, kind: SlotKind::Const, initialized: true });
            }
        }
        E::Named { .. } | E::All { .. } => {}
    }
    Ok(JSValue::Undefined)
}

fn eval_class(cx: &mut Context, ec: &mut ExecCtx, c: &ClassDecl) -> JsResult<JSValue> {
    let loc = c.loc;
    let mut super_v = JSValue::Undefined;
    // ctor / prototype / element-loop methods live in engine locals across
    // many nested eval ticks — pinned against collects
    let mut _cls_pin: Vec<StickyPin> = Vec::new();
    if let Some(sc) = &c.super_class {
        super_v = eval_expr(cx, ec, sc)?;
        // spec 15.7.14 ClassDefinitionEvaluation: the superclass is either
        // null or a constructor — `extends undefined`, `extends 42` and
        // `extends {}` are TypeErrors AT EVALUATION, before any element is
        // added; a constructor whose `.prototype` is neither object nor null
        // (`function(){}.bind()`, `Math.abs`) is rejected too
        if super_v.is_undefined() {
            return Err(JsError::type_err("parent class must be constructor"));
        }
        if !super_v.is_null() {
            match super_v.as_object() {
                None => return Err(JsError::type_err("parent class must be constructor")),
                Some(bo) => {
                    if !cx.is_ctor(bo) {
                        return Err(JsError::type_err("parent class must be constructor"));
                    }
                    let sp = cx.get(super_v.clone(), JSValue::from("prototype"))?;
                    if !sp.is_object() && !sp.is_null() {
                        return Err(JsError::type_err("parent prototype must be an object or null"));
                    }
                }
            }
        }
    }
    let ctor_def = c
        .elements
        .iter()
        .find(|el| !el.is_static && matches!(el.kind, ClassElementKind::Method(_)) && key_is(el, "constructor"));
    let field_stmts = field_initializers(c, loc)?;
    let params: Vec<FormalParam> = match ctor_def {
        Some(el) => match &el.kind {
            ClassElementKind::Method(m) => m.params.clone(),
            _ => Vec::new(),
        },
        None => vec![FormalParam { pattern: ParamPattern::Ident(Atom::from("$args")), default: None, rest: true }],
    };
    let mut ctor_body: Vec<Stmt> = Vec::new();
    if super_v.is_object() && ctor_def.is_none() {
        ctor_body.push(Stmt::Expr {
            expr: Expr::Call {
                callee: Box::new(Expr::Super(loc)),
                args: vec![CallArg::Spread(Expr::Ident(Atom::from("$args"), loc))],
                optional: false,
                loc,
            },
            loc,
        });
    }
    // fields run ahead of the body (ng order); a super() adopt re-points
    // `this`, so field writes land on the adopted object (this.o re-reads
    // ec.this at assignment time)
    ctor_body.extend(field_stmts);
    if let Some(el) = ctor_def {
        if let ClassElementKind::Method(m) = &el.kind {
            ctor_body.extend(m.body.stmts.clone());
        }
    }
    // per-class-evaluation private-name scope: one FRESH symbol per
    // declared `#name` (get/set pairs share one identity). Two evaluations
    // of the same class source mint disjoint brands; the scope hangs off
    // the ctor/method/static-block closure envs so every `#x` reference in
    // this class's code resolves through the env chain (spec
    // PrivateIdentifier identity, ng-pinned)
    let class_env = Environment::new(Some(ec.env.clone()), false);
    let mut _priv_syms: Vec<JSValue> = Vec::new();
    let mut minted: Vec<Atom> = Vec::new();
    for el in &c.elements {
        if let PropKey::Private(a) = &el.key {
            if minted.iter().any(|x| x == a) {
                continue; // the legal get/set pair shares one identity
            }
            minted.push(a.clone());
            let s = cx.new_symbol(Some(&format!("#{}", a.as_str())));
            _priv_syms.push(s.clone());
            class_env.add_priv(a, s);
        }
    }
    // the constructor's closure env binds `super` and the class name
    let ctor_env = Environment::new(Some(class_env.clone()), false);
    if super_v.is_object() {
        ctor_env.define(&Atom::from("super"), VarSlot { value: super_v.clone(), kind: SlotKind::Const, initialized: true });
    }
    let ctor_body_blk = Block { stmts: ctor_body, loc };
    let needs_args = crate::parser::needs_arguments_block(&ctor_body_blk);
    let body = Rc::new(FnBody {
        needs_arguments: needs_args,
        in_field: false,
        params,
        body: ctor_body_blk,
        is_arrow: false,
        is_async: false,
        is_generator: false,
        is_expr_body: false,
        // class bodies are ALWAYS strict (spec 15.7.1); the parser marks
        // methods accordingly but the synthesized ctor carries the flag here
        is_strict: true,
        span: c.span,
    });
    let ctor = cx.new_function_js((*body).clone(), Some(ctor_env.clone()), c.name.clone(), None);
    let ctor_o = ctor.as_object().unwrap();
    // a class constructor is NOT plain-callable (`C.call({})`,
    // `Function.prototype.apply.call(C, …)` → TypeError; ng-pinned).
    // `construct()` stamps a per-call marker; `call_obj` refuses a class
    // ctor whose frame was not entered through [[Construct]].
    if let Some(ObjectData::Function { func: fd, .. }) = cx.heap.get_mut(ctor_o) {
        fd.class_ctor = true;
    }
    _cls_pin.extend(cx.sticky(&ctor));
    _cls_pin.extend(cx.sticky(&super_v));
    // the constructor's [[HomeObject]] is the class prototype: `super.X` in
    // its body (incl. `new super.K(...)`) resolves through it
    if let Some(po) = cx.get(ctor.clone(), JSValue::from("prototype"))?.as_object() {
        set_home(cx, &ctor, po);
    }
    if let Some(n) = &c.name {
        ctor_env.define(n, VarSlot { value: ctor.clone(), kind: SlotKind::Const, initialized: true });
    }
    // prototype chain for `extends` (`extends null` → instances have no proto)
    if super_v.is_null() {
        let proto_v = cx.get(ctor.clone(), JSValue::from("prototype"))?;
        if let Some(po) = proto_v.as_object() {
            if let Some(ObjectData::Ordinary { proto, .. }) = cx.heap.get_mut(po) {
                *proto = None;
            }
        }
    } else if let Some(bo) = super_v.as_object() {
        if let Some(ObjectData::Function { proto: fp, .. }) = cx.heap.get_mut(ctor_o) {
            *fp = Some(bo);
        }
        let proto_v = cx.get(ctor.clone(), JSValue::from("prototype"))?;
        let super_proto_v = cx.get(JSValue::Object(bo), JSValue::from("prototype"))?;
        if let (Some(po), Some(sp)) = (proto_v.as_object(), super_proto_v.as_object()) {
            if let Some(ObjectData::Ordinary { proto, .. }) = cx.heap.get_mut(po) {
                *proto = Some(sp);
            }
        }
    }
    // methods / accessors
    let proto_v = cx.get(ctor.clone(), JSValue::from("prototype"))?;
    let proto_o = proto_v.as_object().unwrap();
    // method closures see the class's brand table (their var scope parents
    // through class_env; outer scope stays reachable via its parent)
    let mut mec = ec.clone();
    mec.env = class_env.clone();
    let mut inst_acc: Vec<(HeapKey, JSValue, JSValue, bool)> = Vec::new();
    let mut stat_acc: Vec<(HeapKey, JSValue, JSValue, bool)> = Vec::new();
    for el in &c.elements {
        if !el.is_static && matches!(el.kind, ClassElementKind::Method(_)) && key_is(el, "constructor") {
            continue;
        }
        let target = if el.is_static { ctor_o } else { proto_o };
        let (key, disp) = match &el.key {
            PropKey::Private(a) => (priv_sym(&mec, a)?, format!("#{}", a.as_str())),
            k => {
                // computed keys evaluate in the CLASS frame: `[self.#f]`
                // references a private name declared by this very body
                let kv = obj_key_value(cx, &mut mec, k)?;
                let s = key_display(cx, &kv);
                (cx.to_property_key(kv)?, s)
            }
        };
        match &el.kind {
            ClassElementKind::Method(m) => {
                let f = make_method(cx, &mec, m, target);
                // method names adopt the key (spec 10.2.1.3 RS
                // AnonymousFunctionDefinitions): literal names are already
                // baked by the parser, computed/private/symbol here
                cx.set_anon_name(f.clone(), &disp);
                if matches!(el.key, PropKey::Private(_)) {
                    // private methods land in the hidden brand table:
                    // non-writable/non-configurable (spec PrivateMethodAdd)
                    add_priv(cx, target, key, Prop::data(f, PropFlags { writable: false, enumerable: false, configurable: false }));
                    continue;
                }
                // private methods are non-writable, non-enumerable,
                // non-configurable (spec 15.7.1.3 RS AddNonEnumerableProperty);
                // public methods are writable+configurable, hidden
                let flags = if matches!(el.key, PropKey::Private(_)) {
                    PropFlags { writable: false, enumerable: false, configurable: false }
                } else {
                    PropFlags::HIDDEN
                };
                cx.define(target, key, Prop::data(f, flags));
            }
            ClassElementKind::Getter(m) => {
                let f = make_method(cx, &mec, m, target);
                let nm = format!("get {}", disp);
                cx.set_anon_name(f.clone(), &nm);
                _cls_pin.extend(cx.sticky(&f));
                let pv = matches!(el.key, PropKey::Private(_));
                if el.is_static {
                    stat_acc.push((key, f, JSValue::Undefined, pv));
                } else {
                    inst_acc.push((key, f, JSValue::Undefined, pv));
                }
            }
            ClassElementKind::Setter(m) => {
                let f = make_method(cx, &mec, m, target);
                let nm = format!("set {}", disp);
                cx.set_anon_name(f.clone(), &nm);
                _cls_pin.extend(cx.sticky(&f));
                let pv = matches!(el.key, PropKey::Private(_));
                if el.is_static {
                    stat_acc.push((key, JSValue::Undefined, f, pv));
                } else {
                    inst_acc.push((key, JSValue::Undefined, f, pv));
                }
            }
            ClassElementKind::Field(_) => {}
            ClassElementKind::StaticInit(b) => {
                let mut child = mec.clone();
                child.this = ctor.clone();
                child.in_field = true;
                child.new_target = JSValue::Undefined;
                child.home_override = super_v.as_object();
                run_seq(cx, &mut child, &b.stmts)?;
            }
        }
    }
    merge_accessors(cx, proto_o, inst_acc);
    merge_accessors(cx, ctor_o, stat_acc);
    // static fields / static blocks, `this` = the constructor
    for el in &c.elements {
        if !el.is_static {
            continue;
        }
        match &el.kind {
            ClassElementKind::Field(f) => {
                let (key, disp) = match &el.key {
                    PropKey::Private(a) => (priv_sym(&mec, a)?, format!("#{}", a.as_str())),
                    k => {
                        let kv = obj_key_value(cx, &mut mec, k)?;
                        let s = key_display(cx, &kv);
                        (cx.to_property_key(kv)?, s)
                    }
                };
                let v = match &f.init {
                    Some(e) => {
                        let mut child = mec.clone();
                        child.this = ctor.clone();
                        let vv = eval_expr(cx, &mut child, e)?;
                        // field NamedEvaluation (spec 10.2.1.3): the anonymous
                        // initializer adopts the field key
                        name_init(cx, e, &vv, &disp);
                        vv
                    }
                    None => JSValue::Undefined,
                };
                if matches!(key, HeapKey::Symbol(_)) {
                    add_priv(cx, ctor_o, key, Prop::data(v, PropFlags { writable: true, enumerable: false, configurable: false }));
                } else {
                    cx.define(ctor_o, key, Prop::data(v, PropFlags::DEFAULT));
                }
            }
            ClassElementKind::StaticInit(b) => {
                let mut child = mec.clone();
                child.this = ctor.clone();
                child.in_field = true;
                child.new_target = JSValue::Undefined;
                child.home_override = super_v.as_object();
                run_seq(cx, &mut child, &b.stmts)?;
            }
            _ => {}
        }
    }
    Ok(ctor)
}

fn field_initializers(c: &ClassDecl, loc: crate::ast::Loc) -> JsResult<Vec<Stmt>> {
    let mut out = Vec::new();
    for el in &c.elements {
        if el.is_static {
            continue;
        }
        if let ClassElementKind::Field(f) = &el.kind {
            let prop = member_prop_of(&el.key)?;
            let is_private = matches!(&el.key, PropKey::Private(_));
            // brand-ADD first (spec PrivateFieldAdd: undefined, own, hidden;
            // `computed:true` on a Private target is the synthetic marker
            // only this code path emits), then run the initializer through the
            // ordinary private-set chain (an `undefined` brand means an
            // initializer may read the field and see undefined)
            out.push(Stmt::Expr {
                expr: Expr::Assign {
                    target: Box::new(AssignTarget::Member { obj: Box::new(Expr::This(loc)), prop: prop.clone(), computed: is_private, optional: false, loc }),
                    op: AssignOp::Set,
                    // `this.undefined` binds the real undefined global
                    value: Box::new(Expr::Ident(Atom::from("undefined"), loc)),
                    loc,
                    lhs_paren: false,
                },
                loc,
            });
            if let Some(init) = &f.init {
                out.push(Stmt::Expr {
                    expr: Expr::Assign {
                        target: Box::new(AssignTarget::Member { obj: Box::new(Expr::This(loc)), prop, computed: false, optional: false, loc }),
                        op: AssignOp::Set,
                        value: Box::new(init.clone()),
                        loc,
                        lhs_paren: false,
                    },
                    loc,
                });
            }
        }
    }
    Ok(out)
}

fn key_is(el: &ClassElement, name: &str) -> bool {
    match &el.key {
        PropKey::Ident(a) => a.as_str() == name,
        PropKey::Str(s) => s.as_ref() == name,
        _ => false,
    }
}

fn member_prop_of(k: &PropKey) -> JsResult<MemberProp> {
    match k {
        PropKey::Ident(a) => Ok(MemberProp::Ident(a.clone())),
        PropKey::Private(a) => Ok(MemberProp::Private(a.clone())),
        PropKey::Str(s) => Ok(MemberProp::Expr(Box::new(Expr::Str(s.clone(), crate::ast::Loc::UNKNOWN)))),
        PropKey::Num(n) => Ok(MemberProp::Expr(Box::new(Expr::Number(*n, crate::ast::Loc::UNKNOWN)))),
        PropKey::Computed(e) => Ok(MemberProp::Expr(Box::new(e.clone()))),
    }
}

/// Resolve `#name` to the symbol minted by the lexically nearest class
/// evaluation that declared it (spec PrivateIdentifier resolution).
fn priv_sym(ec: &ExecCtx, a: &Atom) -> JsResult<HeapKey> {
    match ec.env.priv_lookup(a) {
        Some(JSValue::Symbol(o)) => Ok(HeapKey::Symbol(o)),
        Some(_) => unreachable!(),
        None => Err(JsError::syntax(format!("invalid private name #{}", a.as_str()), crate::ast::Loc::UNKNOWN)),
    }
}

/// Private slot on the object itself (never a visible property).
fn add_priv(cx: &mut Context, o: JSObject, k: HeapKey, p: Prop) {
    if let Some(pr) = cx.heap.props_of_mut(o) {
        pr.priv_add(k, p);
    }
}

/// Resolve a private slot through the object's chain: own first, then
/// prototypes (private methods/accessors live on the class prototype).
fn private_lookup(cx: &Context, oo: JSObject, k: &HeapKey) -> Option<(JSObject, Prop)> {
    if let Some(p) = cx.heap.props_of(oo).and_then(|pr| pr.priv_get(k)) {
        return Some((oo, p.clone()));
    }
    let mut cur = cx.heap.proto_of(oo).flatten();
    while let Some(po) = cur {
        if let Some(p) = cx.heap.props_of(po).and_then(|pr| pr.priv_get(k)) {
            return Some((po, p.clone()));
        }
        cur = cx.heap.proto_of(po).flatten();
    }
    None
}

fn private_get(cx: &mut Context, ec: &ExecCtx, base: JSValue, name: &Atom) -> JsResult<JSValue> {
    let oo = cx.to_object(base)?;
    let k = priv_sym(ec, name)?;
    // spec PrivateField vs PrivateMethod: fields bind OWN on the instance;
    // methods/accessors live on the (static) class prototype, found by the
    // ordinary [[Get]] chain walk (spec 13.3.4.2)
    match private_lookup(cx, oo, &k) {
        Some((_, Prop::Data { value, .. })) => Ok(value),
        Some((_, Prop::Accessor { get, .. })) => {
            if get.is_undefined() {
                return Err(JsError::type_err(format!("Cannot read private member #{} from an object that does not have an accessor with a [[Get]] method", name.as_str())));
            }
            cx.call(get, JSValue::Object(oo), &[])
        }
        None => Err(JsError::type_err(format!("Cannot read private member #{} from an object that does not have it", name.as_str()))),
    }
}

// ——— function invocation ———

/// Invoke a JS function: fresh var scope over the closure env, positional
/// parameters bound left-to-right (default when the incoming arg is
/// `undefined`, trailing rest gathers), `arguments` for non-arrows, body
/// hoisting, then the body with `return` absorbed; a stray `break`/`continue`
/// raises `TypeError`.
pub fn eval_function(
    cx: &mut Context,
    func: JSObject,
    this: JSValue,
    args: &[JSValue],
    env: Option<Rc<Environment>>,
    body: &Rc<FnBody>,
) -> JsResult<JSValue> {
    if body.is_generator || body.is_async {
        return Err(JsError::type_err("generators/async unsupported"));
    }
    let captured = env.unwrap_or_else(|| Environment::new(None, true));
    let var_env = Environment::new(Some(captured.clone()), true);
    // a NON-arrow function body opens `new.target` legality (direct eval
    // inside it parses under that permission); arrows keep the captured flag
    var_env.nt_ok.set(captured.nt_ok.get() || !body.is_arrow);
    // strictness is LEXICAL (spec 10.2.1.3): the function's own parsed flag
    // — `cx.strict` alone would miss "use strict" scripts and method bodies
    let strict = body.is_strict || cx.strict;
    // sloppy-mode `this` boxes to the global object
    let this = if !strict && this.is_undefined() { cx.global_value() } else { this };
    // Resolve `new.target` once before the parameters bind: a default
    // parameter expression runs under its own context but still sees the
    // constructor's `new.target` (quickjs stages it in the callee frame for
    // the whole invocation), so direct eval inside a default reads it too.
    let nt = take_new_target(func);
    let mut rest_at: Option<usize> = None;
    for (i, p) in body.params.iter().enumerate() {
        if p.rest {
            rest_at = Some(i);
            break;
        }
        let mut v = args.get(i).cloned().unwrap_or(JSValue::Undefined);
        if v.is_undefined() {
            if let Some(d) = &p.default {
                let mut pec = ExecCtx::new(var_env.clone(), this.clone());
                pec.new_target = nt.clone();
                v = eval_expr(cx, &mut pec, d)?;
            }
        }
        match &p.pattern {
            ParamPattern::Ident(a) => var_env.define(a, VarSlot { value: v, kind: SlotKind::Param, initialized: true }),
            ParamPattern::Destruct(pat) => {
                let mut pec = ExecCtx::new(var_env.clone(), this.clone());
                pec.new_target = nt.clone();
                bind_pattern(cx, &mut pec, pat, v, &var_env, BindMode::Param)?;
            }
        }
    }
    if let Some(i) = rest_at {
        let ra = rest_array(cx, args, i);
        match &body.params[i].pattern {
            ParamPattern::Ident(a) => var_env.define(a, VarSlot { value: ra, kind: SlotKind::Param, initialized: true }),
            ParamPattern::Destruct(pat) => {
                let mut pec = ExecCtx::new(var_env.clone(), this.clone());
                pec.new_target = nt.clone();
                bind_pattern(cx, &mut pec, pat, ra, &var_env, BindMode::Param)?;
            }
        }
    }
    if !body.is_arrow && body.needs_arguments {
        let arguments = cx.new_array_of(args.to_vec());
        var_env.define(&Atom::from("arguments"), VarSlot { value: arguments, kind: SlotKind::Var, initialized: true });
    }
    hoist_var_scope(cx, &body.body.stmts, &var_env);
    declare_let(&body.body.stmts, &var_env);
    let mut ec = ExecCtx::new(var_env, this.clone());
    ec.in_strict = strict;
    ec.cur_func = Some(func);
    // arrows defined in a field/static block keep the closed context
    // (plain functions and methods opened a fresh frame: false)
    ec.in_field = body.in_field;
    // the staged entry was already taken before the parameters bound; the
    // body sees the same `new.target` as the defaults did
    ec.new_target = nt.clone();
    if ec.new_target.is_undefined() && body.is_arrow {
        ec.new_target = cx.fn_arrow_nt(func).unwrap_or(JSValue::Undefined);
    }
    if body.is_expr_body {
        if let Some(Stmt::Expr { expr, .. }) = body.body.stmts.first() {
            return eval_expr(cx, &mut ec, expr);
        }
    }
    for st in &body.body.stmts {
        match eval_stmt(cx, &mut ec, st) {
            Ok(_) => {}
            Err(JsError::Flow(Flow::Return(v))) => return Ok(v),
            Err(JsError::Flow(Flow::Break(_))) | Err(JsError::Flow(Flow::Continue(_))) => {
                return Err(JsError::type_err("Illegal break/continue in function body"))
            }
            Err(e) => return Err(e),
        }
    }
    // quickjs JS_Call semantics: a normal completion yields `undefined` —
    // only an explicit `return` produces a value (constructors returning the
    // last statement's value would hijack `new` results otherwise).
    Ok(JSValue::Undefined)
}

/// Location carried by a statement, for error reporting sites.
pub fn st_loc(st: &Stmt) -> crate::ast::Loc {
    match st {
        Stmt::Expr { loc, .. }
        | Stmt::Empty(loc)
        | Stmt::Debugger(loc)
        | Stmt::Var { loc, .. }
        | Stmt::If { loc, .. }
        | Stmt::DoWhile { loc, .. }
        | Stmt::While { loc, .. }
        | Stmt::Continue { loc, .. }
        | Stmt::Break { loc, .. }
        | Stmt::Return { loc, .. }
        | Stmt::Throw { loc, .. }
        | Stmt::Switch { loc, .. }
        | Stmt::Try { loc, .. }
        | Stmt::Labeled { loc, .. }
        | Stmt::With { loc, .. }
        | Stmt::Import { loc, .. }
        | Stmt::Export { loc, .. } => *loc,
        Stmt::Block(b) => b.loc,
        Stmt::For(f) => f.loc,
        Stmt::FunctionDef(f) => f.loc,
        Stmt::ClassDef(c) => c.loc,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{
        ClassField, FunctionDef, FunctionScope, Loc, ObjectPatProp, PatternItem, Program,
    };
    use std::rc::Rc;

    const L: Loc = Loc::UNKNOWN;

    // ——— expression constructors ———

    fn num(x: f64) -> Expr {
        Expr::Number(x, L)
    }
    fn str_(x: &str) -> Expr {
        Expr::Str(Rc::from(x), L)
    }
    fn id(a: &str) -> Expr {
        Expr::Ident(Atom::from(a), L)
    }
    fn this_() -> Expr {
        Expr::This(L)
    }
    fn bool_(b: bool) -> Expr {
        Expr::Bool(b, L)
    }
    fn nul() -> Expr {
        Expr::Null(L)
    }
    /// `undefined` literal (there is no dedicated AST node): `void 0`.
    fn undf() -> Expr {
        un(UnaryOp::Void, num(0.0))
    }
    fn ntgt() -> Expr {
        Expr::NewTarget(L)
    }
    fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
        Expr::Binary { op, lhs: Box::new(l), rhs: Box::new(r), loc: L }
    }
    fn un(op: UnaryOp, arg: Expr) -> Expr {
        Expr::Unary { op, arg: Box::new(arg), loc: L }
    }
    fn upd(prefix: bool, inc: bool, arg: Expr) -> Expr {
        Expr::Update { prefix, inc, arg: Box::new(arg), loc: L }
    }
    fn log(op: LogicalOp, l: Expr, r: Expr) -> Expr {
        Expr::Logical { op, lhs: Box::new(l), rhs: Box::new(r), loc: L }
    }
    fn mem(obj: Expr, prop: &str) -> Expr {
        Expr::Member { obj: Box::new(obj), prop: MemberProp::Ident(Atom::from(prop)), computed: false, optional: false, loc: L }
    }
    fn memq(obj: Expr, prop: &str) -> Expr {
        Expr::Member { obj: Box::new(obj), prop: MemberProp::Ident(Atom::from(prop)), computed: false, optional: true, loc: L }
    }
    fn call(c: Expr, args: &[Expr]) -> Expr {
        Expr::Call { callee: Box::new(c), args: args.iter().cloned().map(CallArg::Expr).collect(), optional: false, loc: L }
    }
    fn call_spread(c: Expr, args: &[Expr]) -> Expr {
        Expr::Call { callee: Box::new(c), args: args.iter().cloned().map(CallArg::Spread).collect(), optional: false, loc: L }
    }
    fn callq(c: Expr, args: &[Expr]) -> Expr {
        Expr::Call { callee: Box::new(c), args: args.iter().cloned().map(CallArg::Expr).collect(), optional: true, loc: L }
    }
    fn new_(c: Expr, args: &[Expr]) -> Expr {
        Expr::New { callee: Box::new(c), args: args.iter().cloned().map(CallArg::Expr).collect(), loc: L }
    }
    fn set(name: &str, v: Expr) -> Expr {
        assign(AssignOp::Set, name, v)
    }
    fn assign(op: AssignOp, name: &str, v: Expr) -> Expr {
        Expr::Assign { target: Box::new(AssignTarget::Ident(Atom::from(name), L)), op, value: Box::new(v), loc: L, lhs_paren: false }
    }
    fn set_mem(obj: Expr, prop: &str, v: Expr) -> Expr {
        Expr::Assign {
            target: Box::new(AssignTarget::Member { obj: Box::new(obj), prop: MemberProp::Ident(Atom::from(prop)), computed: false, optional: false, loc: L }),
            op: AssignOp::Set,
            value: Box::new(v),
            loc: L,
            lhs_paren: false,
        }
    }
    fn assign_pat(p: Pattern, v: Expr) -> Expr {
        Expr::Assign { target: Box::new(AssignTarget::Pattern(p, L)), op: AssignOp::Set, value: Box::new(v), loc: L, lhs_paren: false }
    }
    fn arr(items: Vec<ArrayItem>) -> Expr {
        Expr::Array { items, loc: L, rest_comma: false }
    }
    fn e_(e: Expr) -> ArrayItem {
        ArrayItem::Expr(e)
    }
    fn spr(e: Expr) -> ArrayItem {
        ArrayItem::Spread(e)
    }
    fn obj(props: Vec<ObjectProp>) -> Expr {
        Expr::Object { props, loc: L, rest_comma: false }
    }
    fn kv(k: &str, v: Expr) -> ObjectProp {
        ObjectProp { key: PropKey::Ident(Atom::from(k)), kind: ObjectPropKind::Value(v) }
    }
    fn ospread(v: Expr) -> ObjectProp {
        ObjectProp { key: PropKey::Ident(Atom::from("")), kind: ObjectPropKind::Spread(v) }
    }
    fn ckv(key: Expr, v: Expr) -> ObjectProp {
        ObjectProp { key: PropKey::Computed(key), kind: ObjectPropKind::Value(v) }
    }
    fn tmpl(parts: &[&str], exprs: Vec<Expr>) -> Expr {
        Expr::Template { parts: parts.iter().map(|p| Rc::from(*p)).collect(), cooked: Some(parts.iter().map(|p| Rc::from(*p)).collect()), exprs, tag: None, loc: L }
    }
    fn seq(v: Vec<Expr>) -> Expr {
        Expr::Seq(v, L)
    }
    fn cond(c: Expr, a: Expr, b: Expr) -> Expr {
        Expr::Cond { cond: Box::new(c), cons: Box::new(a), alt: Box::new(b), loc: L }
    }
    fn super_call(args: &[Expr]) -> Expr {
        Expr::Call { callee: Box::new(Expr::Super(L)), args: args.iter().cloned().map(CallArg::Expr).collect(), optional: false, loc: L }
    }
    fn super_mem(name: &str) -> Expr {
        Expr::Member { obj: Box::new(Expr::Super(L)), prop: MemberProp::Ident(Atom::from(name)), computed: false, optional: false, loc: L }
    }

    // ——— statement constructors ———

    fn ex(e: Expr) -> Stmt {
        Stmt::Expr { expr: e, loc: L }
    }
    fn ret(e: Expr) -> Stmt {
        Stmt::Return { arg: Some(e), loc: L }
    }
    fn decl(kind: VarKind, name: &str, init: Option<Expr>) -> Stmt {
        Stmt::Var { decls: vec![VarDeclarator { target: AssignTarget::Ident(Atom::from(name), L), init }], kind, loc: L }
    }
    fn decl_p(kind: VarKind, p: Pattern, init: Expr) -> Stmt {
        Stmt::Var { decls: vec![VarDeclarator { target: AssignTarget::Pattern(p, L), init: Some(init) }], kind, loc: L }
    }
    fn blk(stmts: Vec<Stmt>) -> Stmt {
        Stmt::Block(Block { stmts, loc: L })
    }
    fn block_(stmts: Vec<Stmt>) -> Block {
        Block { stmts, loc: L }
    }
    fn if_(c: Expr, then: Stmt, els: Option<Stmt>) -> Stmt {
        Stmt::If { cond: Box::new(c), then: Box::new(then), els: els.map(Box::new), loc: L }
    }
    fn while_(c: Expr, body: Stmt) -> Stmt {
        Stmt::While { cond: Box::new(c), body: Box::new(body), loc: L }
    }
    fn dowhile(body: Stmt, c: Expr) -> Stmt {
        Stmt::DoWhile { body: Box::new(body), cond: Box::new(c), loc: L }
    }
    fn for_var(name: &str, from: Expr, test: Expr, bump: Expr, body: Stmt) -> Stmt {
        Stmt::For(Box::new(ForStmt {
            init: Some(ForInit::Var { decls: vec![VarDeclarator { target: AssignTarget::Ident(Atom::from(name), L), init: Some(from) }], kind: VarKind::Var }),
            test: Some(test),
            update: Some(bump),
            body: Box::new(body),
            enumerate: None,
            is_of: false,
            is_await: false,
            enum_kind: None,
            loc: L,
        }))
    }
    fn for_let(name: &str, from: Expr, test: Expr, bump: Expr, body: Stmt) -> Stmt {
        Stmt::For(Box::new(ForStmt {
            init: Some(ForInit::Var { decls: vec![VarDeclarator { target: AssignTarget::Ident(Atom::from(name), L), init: Some(from) }], kind: VarKind::Let }),
            test: Some(test),
            update: Some(bump),
            body: Box::new(body),
            enumerate: None,
            is_of: false,
            is_await: false,
            enum_kind: None,
            loc: L,
        }))
    }
    fn for_in(name: &str, o: Expr, body: Stmt) -> Stmt {
        Stmt::For(Box::new(ForStmt { init: None, test: None, update: None, body: Box::new(body), enumerate: Some((AssignTarget::Ident(Atom::from(name), L), o)), is_of: false, is_await: false, enum_kind: None, loc: L }))
    }
    fn for_of(t: AssignTarget, it: Expr, body: Stmt) -> Stmt {
        Stmt::For(Box::new(ForStmt { init: None, test: None, update: None, body: Box::new(body), enumerate: Some((t, it)), is_of: true, is_await: false, enum_kind: None, loc: L }))
    }
    fn throw(e: Expr) -> Stmt {
        Stmt::Throw { arg: Box::new(e), loc: L }
    }
    fn brk(label: Option<&str>) -> Stmt {
        Stmt::Break { label: label.map(Atom::from), loc: L }
    }
    fn cont(label: Option<&str>) -> Stmt {
        Stmt::Continue { label: label.map(Atom::from), loc: L }
    }
    fn labeled(label: &str, body: Stmt) -> Stmt {
        Stmt::Labeled { label: Atom::from(label), body: Box::new(body), loc: L }
    }
    fn case(test: Option<Expr>, body: Vec<Stmt>) -> SwitchCase {
        SwitchCase { test, body }
    }
    fn switch(disc: Expr, cases: Vec<SwitchCase>) -> Stmt {
        Stmt::Switch { disc: Box::new(disc), cases, loc: L }
    }
    fn try_full(body: Vec<Stmt>, catch: Option<(Option<AssignTarget>, Vec<Stmt>)>, finally: Option<Vec<Stmt>>) -> Stmt {
        Stmt::Try {
            body: block_(body),
            catch: catch.map(|(t, b)| CatchClause { target: t, body: block_(b) }),
            finally: finally.map(block_),
            loc: L,
        }
    }

    // ——— functions / classes ———

    fn scope() -> Rc<FunctionScope> {
        Rc::new(FunctionScope { vars: Vec::new(), is_strict: false, has_with: false, param_count: 0 })
    }
    fn fdef(name: Option<&str>, params: Vec<FormalParam>, body: Block, is_arrow: bool, expr_body: bool) -> Rc<FunctionDef> {
        // mirror the parser: a hand-built body that mentions `arguments`
        // (or `eval`) still gets the per-call array bound
        let needs_args = !is_arrow && crate::parser::needs_arguments_block(&body);
        Rc::new(FunctionDef {
            name: name.map(Atom::from),
            params,
            body,
            is_arrow,
            is_async: false,
            is_generator: false,
            is_expr_body: expr_body,
            is_strict: false,
            scope: scope(),
            loc: L,
            span: (0, 0),
            needs_arguments: needs_args,
        })
    }
    fn fun(name: Option<&str>, params: Vec<FormalParam>, body: Vec<Stmt>) -> Expr {
        Expr::Function(fdef(name, params, block_(body), false, false), L)
    }
    fn arrow(params: Vec<FormalParam>, body: Expr) -> Expr {
        Expr::Arrow(fdef(None, params, block_(vec![ret(body)]), true, true), L)
    }
    fn arrow_blk(params: Vec<FormalParam>, body: Vec<Stmt>) -> Expr {
        Expr::Arrow(fdef(None, params, block_(body), true, false), L)
    }
    fn param(a: &str) -> FormalParam {
        FormalParam { pattern: ParamPattern::Ident(Atom::from(a)), default: None, rest: false }
    }
    fn dparam(a: &str, d: Expr) -> FormalParam {
        FormalParam { pattern: ParamPattern::Ident(Atom::from(a)), default: Some(d), rest: false }
    }
    fn restp(a: &str) -> FormalParam {
        FormalParam { pattern: ParamPattern::Ident(Atom::from(a)), default: None, rest: true }
    }
    fn method(name: &str, params: Vec<FormalParam>, body: Vec<Stmt>) -> ClassElement {
        ClassElement { key: PropKey::Ident(Atom::from(name)), kind: ClassElementKind::Method(fdef(Some(name), params, block_(body), false, false)), is_static: false }
    }
    fn field(name: &str, init: Expr) -> ClassElement {
        ClassElement { key: PropKey::Ident(Atom::from(name)), kind: ClassElementKind::Field(ClassField { init: Some(init) }), is_static: false }
    }
    fn field_s(name: &str, init: Expr) -> ClassElement {
        ClassElement { key: PropKey::Ident(Atom::from(name)), kind: ClassElementKind::Field(ClassField { init: Some(init) }), is_static: true }
    }
    fn cls_stmt(name: &str, super_class: Option<Expr>, elements: Vec<ClassElement>) -> Stmt {
        Stmt::ClassDef(Rc::new(ClassDecl { name: Some(Atom::from(name)), super_class, elements, scope: scope(), loc: L, span: (0, 0) }))
    }

    // ——— harness ———

    fn ctx() -> Context {
        Context::new()
    }
    fn root() -> ExecCtx {
        ExecCtx::new(Environment::new(None, true), JSValue::Undefined)
    }
    /// Run statements in a fresh root var scope; returns (last, ec).
    fn run(cx: &mut Context, stmts: &[Stmt]) -> (JSValue, ExecCtx) {
        let mut ec = root();
        hoist_var_scope(cx, stmts, &ec.env);
        let mut last = JSValue::Undefined;
        for st in stmts {
            last = eval_stmt(cx, &mut ec, st).expect("statement must not throw");
        }
        (last, ec)
    }
    fn ev(cx: &mut Context, ec: &mut ExecCtx, e: Expr) -> JSValue {
        eval_expr(cx, ec, &e).expect("expression must not throw")
    }
    fn ev0(cx: &mut Context, e: Expr) -> JSValue {
        let mut ec = root();
        eval_expr(cx, &mut ec, &e).expect("expression must not throw")
    }
    /// A call whose callee is already a live function value.
    fn invoke(cx: &mut Context, f: &JSValue, args: &[JSValue]) -> JSValue {
        cx.call(f.clone(), JSValue::Undefined, args).expect("call must not throw")
    }
    fn vn(x: f64) -> JSValue {
        JSValue::number(x)
    }

    fn n(v: JSValue) -> f64 {
        match v {
            JSValue::Number(x) => x,
            other => panic!("expected number, got {other:?}"),
        }
    }
    fn s(v: JSValue) -> String {
        match v {
            JSValue::Str(x) => x.to_string(),
            other => panic!("expected string, got {other:?}"),
        }
    }
    fn boo(v: JSValue) -> bool {
        match v {
            JSValue::Bool(x) => x,
            other => panic!("expected boolean, got {other:?}"),
        }
    }
    fn undef(v: JSValue) -> bool {
        v.is_undefined()
    }
    fn elems(cx: &mut Context, v: JSValue) -> Vec<JSValue> {
        let o = v.as_object().expect("array expected");
        cx.array_elems(o)
    }
    fn nums(v: &[JSValue]) -> Vec<f64> {
        v.iter().map(|x| n(x.clone())).collect()
    }

    // ——— arithmetic & relational ———

    #[test]
    fn arithmetic() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Add, num(2.0), num(3.0)))), 5.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Sub, num(9.0), num(4.0)))), 5.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Mul, num(6.0), num(7.0)))), 42.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Div, num(1.0), num(4.0)))), 0.25);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Mod, num(17.0), num(5.0)))), 2.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Pow, num(2.0), num(10.0)))), 1024.0);
        let pinf = n(ev0(&mut cx, bin(BinaryOp::Div, num(1.0), num(0.0))));
        let ninf = n(ev0(&mut cx, bin(BinaryOp::Div, num(-1.0), num(0.0))));
        assert!(pinf.is_infinite() && pinf > 0.0);
        assert!(ninf.is_infinite() && ninf < 0.0);
        assert!(n(ev0(&mut cx, bin(BinaryOp::Div, num(0.0), num(0.0)))).is_nan());
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Mod, num(-7.0), num(3.0)))), -1.0);
    }

    #[test]
    fn relational_and_nan() {
        let mut cx = ctx();
        let nan = num(f64::NAN);
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Lt, nan.clone(), num(1.0)))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Ge, nan.clone(), num(1.0)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::SNe, nan, num(1.0)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Lt, str_("a"), str_("b")))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Le, str_("b"), str_("b")))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Gt, num(2.0), str_("1")))));
    }

    // ——— string concatenation ———

    #[test]
    fn string_concat() {
        let mut cx = ctx();
        assert_eq!(s(ev0(&mut cx, bin(BinaryOp::Add, str_("a"), str_("b")))), "ab");
        assert_eq!(s(ev0(&mut cx, bin(BinaryOp::Add, str_("x"), num(1.0)))), "x1");
        assert_eq!(s(ev0(&mut cx, bin(BinaryOp::Add, num(1.0), str_("x")))), "1x");
        assert_eq!(s(ev0(&mut cx, bin(BinaryOp::Add, str_("n="), nul()))), "n=null");
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Add, num(2.0), num(3.0)))), 5.0);
        assert_eq!(s(ev0(&mut cx, bin(BinaryOp::Add, str_("a"), arr(vec![])))), "a");
    }

    // ——— unary ———

    #[test]
    fn unary_typeof() {
        let mut cx = ctx();
        assert_eq!(s(ev0(&mut cx, un(UnaryOp::TypeOf, id("nope")))), "undefined");
        assert_eq!(s(ev0(&mut cx, un(UnaryOp::TypeOf, num(1.0)))), "number");
        assert_eq!(s(ev0(&mut cx, un(UnaryOp::TypeOf, str_("x")))), "string");
        assert_eq!(s(ev0(&mut cx, un(UnaryOp::TypeOf, nul()))), "object");
        assert_eq!(s(ev0(&mut cx, un(UnaryOp::TypeOf, bool_(true)))), "boolean");
        assert!(undef(ev0(&mut cx, un(UnaryOp::Void, num(1.0)))));
    }

    #[test]
    fn unary_ops() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, un(UnaryOp::Neg, num(5.0)))), -5.0);
        assert_eq!(n(ev0(&mut cx, un(UnaryOp::Pos, str_("42")))), 42.0);
        assert!(boo(ev0(&mut cx, un(UnaryOp::Not, num(0.0)))));
        assert!(boo(ev0(&mut cx, un(UnaryOp::Not, str_("")))));
        assert_eq!(n(ev0(&mut cx, un(UnaryOp::BNot, num(0.0)))), -1.0);
        assert_eq!(n(ev0(&mut cx, un(UnaryOp::BNot, num(5.0)))), -6.0);
    }

    // ——— equality matrix ———

    #[test]
    fn loose_and_strict_equality() {
        let mut cx = ctx();
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Eq, num(0.0), str_("")))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Eq, bool_(false), str_("0")))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Eq, nul(), undf()))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Eq, nul(), bool_(false)))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Eq, undf(), bool_(false)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Eq, num(1.0), bool_(true)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Eq, str_("1"), bool_(true)))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Seq, num(f64::NAN), num(f64::NAN)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::SNe, num(f64::NAN), num(f64::NAN)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Seq, num(0.0), num(-0.0)))));
        assert!(boo(ev0(&mut cx, bin(BinaryOp::Seq, str_("ab"), str_("ab")))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::Seq, str_("ab"), str_("AB")))));
    }

    // ——— bitwise ———

    #[test]
    fn bitwise() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::BitAnd, num(6.0), num(3.0)))), 2.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::BitOr, num(6.0), num(3.0)))), 7.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::BitXor, num(6.0), num(3.0)))), 5.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Shl, num(1.0), num(10.0)))), 1024.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Shr, num(-1.0), num(31.0)))), -1.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Ushr, num(-1.0), num(0.0)))), 4294967295.0);
        assert_eq!(n(ev0(&mut cx, bin(BinaryOp::Ushr, num(-8.0), num(2.0)))), 1073741822.0);
    }

    // ——— update / delete ———

    #[test]
    fn update_pre_post() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "i", Some(num(5.0)))]);
        assert_eq!(n(ev(&mut cx, &mut ec, upd(true, true, id("i")))), 6.0);
        assert_eq!(n(ev(&mut cx, &mut ec, upd(false, true, id("i")))), 6.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("i"))), 7.0);
        assert_eq!(n(ev(&mut cx, &mut ec, upd(true, false, id("i")))), 6.0);
        // inside an array literal: [i++, i]
        let a = ev(&mut cx, &mut ec, arr(vec![e_(upd(false, true, id("i"))), e_(id("i"))]));
        assert_eq!(nums(&elems(&mut cx, a)), vec![6.0, 7.0]);
    }

    #[test]
    fn member_update_and_delete() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "o", Some(obj(vec![kv("x", num(10.0))])))]);
        assert_eq!(n(ev(&mut cx, &mut ec, upd(true, true, mem(id("o"), "x")))), 11.0);
        assert_eq!(n(ev(&mut cx, &mut ec, mem(id("o"), "x"))), 11.0);
        assert!(boo(ev(&mut cx, &mut ec, un(UnaryOp::Delete, mem(id("o"), "x")))));
        assert!(undef(ev(&mut cx, &mut ec, mem(id("o"), "x"))));
    }

    // ——— calls / closures ———

    #[test]
    fn spread_call() {
        let mut cx = ctx();
        let sum3 = arrow(vec![param("a"), param("b"), param("c")], bin(BinaryOp::Add, id("a"), bin(BinaryOp::Add, id("b"), id("c"))));
        let args = arr(vec![e_(num(1.0)), e_(num(2.0)), e_(num(3.0))]);
        assert_eq!(n(ev0(&mut cx, call_spread(sum3, &[args]))), 6.0);
    }

    #[test]
    fn iife_closure_counter() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, call(arrow(vec![], num(7.0)), &[]))), 7.0);
        // (() => { let n = 0; return () => ++n })(), called twice
        let body = vec![decl(VarKind::Let, "n", Some(num(0.0))), ret(arrow(vec![], upd(true, true, id("n"))))];
        let counter = ev0(&mut cx, call(arrow_blk(vec![], body), &[]));
        assert_eq!(n(invoke(&mut cx, &counter, &[])), 1.0);
        assert_eq!(n(invoke(&mut cx, &counter, &[])), 2.0);
    }

    #[test]
    fn rest_default_params_and_length() {
        let mut cx = ctx();
        let body = vec![ret(arr(vec![e_(id("a")), e_(id("b")), e_(mem(id("r"), "length"))]))];
        let f = fun(Some("f"), vec![param("a"), dparam("b", num(5.0)), restp("r")], body);
        let fv = ev0(&mut cx, f);
        let r1 = invoke(&mut cx, &fv, &[vn(1.0)]);
        assert_eq!(nums(&elems(&mut cx, r1)), vec![1.0, 5.0, 0.0]);
        let r2 = invoke(&mut cx, &fv, &[vn(1.0), vn(2.0), vn(3.0), vn(4.0)]);
        assert_eq!(nums(&elems(&mut cx, r2)), vec![1.0, 2.0, 2.0]);
        assert_eq!(n(cx.get(fv, JSValue::from("length")).unwrap()), 1.0);
    }

    #[test]
    fn length_stops_at_first_default() {
        // spec 10.2.1.2 / 20.2.4.3: [[Length]] counts leading params without
        // initializers only — `(a=1, b)`, `(a, b=2, c)` ⇒ 0, `(a=1, ...r)` ⇒ 0
        let mut cx = ctx();
        let body = vec![ret(num(7.0))];
        let f1 = ev0(&mut cx, fun(Some("g1"), vec![dparam("a", num(1.0)), param("b")], body.clone()));
        assert_eq!(n(cx.get(f1, JSValue::from("length")).unwrap()), 0.0);
        let f2 = ev0(&mut cx, fun(Some("g2"), vec![param("a"), dparam("b", num(2.0)), param("c")], body.clone()));
        assert_eq!(n(cx.get(f2, JSValue::from("length")).unwrap()), 1.0);
        let f3 = ev0(&mut cx, fun(Some("g3"), vec![dparam("a", num(1.0)), restp("r")], body));
        assert_eq!(n(cx.get(f3, JSValue::from("length")).unwrap()), 0.0);
    }

    #[test]
    fn arguments_length() {
        let mut cx = ctx();
        let f = fun(None, vec![], vec![ret(mem(id("arguments"), "length"))]);
        let fv = ev0(&mut cx, f);
        assert_eq!(n(invoke(&mut cx, &fv, &[vn(1.0), vn(2.0), vn(3.0)])), 3.0);
        assert_eq!(n(invoke(&mut cx, &fv, &[])), 0.0);
    }

    // ——— logical ———

    #[test]
    fn logical_operators() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::And, num(1.0), num(2.0)))), 2.0);
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::And, num(0.0), num(2.0)))), 0.0);
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::Or, num(0.0), num(3.0)))), 3.0);
        assert_eq!(s(ev0(&mut cx, log(LogicalOp::Or, str_("keep"), num(3.0)))), "keep");
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::Coalesce, num(0.0), num(9.0)))), 0.0);
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::Coalesce, nul(), num(9.0)))), 9.0);
        assert!(undef(ev0(&mut cx, log(LogicalOp::Coalesce, nul(), undf()))));
        // short-circuit: rhs never evaluated (`ghost` is undeclared)
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::Or, num(1.0), id("ghost")))), 1.0);
        assert_eq!(n(ev0(&mut cx, log(LogicalOp::And, num(0.0), id("ghost")))), 0.0);
        assert!(matches!(eval_expr(&mut cx, &mut root(), &log(LogicalOp::And, num(1.0), id("ghost"))), Err(JsError::Reference(..))));
    }

    #[test]
    fn logical_assignment() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "x", Some(nul())), decl(VarKind::Var, "y", Some(num(0.0)))]);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Or, "x", num(1.0)))), 1.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Coalesce, "x", num(2.0)))), 1.0);
        // ?? leaves a falsy-but-present value alone
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Coalesce, "y", num(7.0)))), 0.0);
        // &&= assigns only through a truthy base
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::And, "y", num(5.0)))), 0.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("y"))), 0.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::And, "x", num(5.0)))), 5.0);
    }

    #[test]
    fn compound_assign_ops() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "a", Some(num(10.0))), decl(VarKind::Var, "t", Some(str_("a")))]);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Add, "a", num(5.0)))), 15.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Sub, "a", num(3.0)))), 12.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Mul, "a", num(2.0)))), 24.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Div, "a", num(4.0)))), 6.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Mod, "a", num(4.0)))), 2.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Pow, "a", num(3.0)))), 8.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::Shl, "a", num(1.0)))), 16.0);
        assert_eq!(n(ev(&mut cx, &mut ec, assign(AssignOp::BitOr, "a", num(1.0)))), 17.0);
        assert_eq!(s(ev(&mut cx, &mut ec, assign(AssignOp::Add, "t", num(1.0)))), "a1");
    }

    // ——— optional chaining ———

    #[test]
    fn optional_chain_bails() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "o", Some(nul())), decl(VarKind::Var, "hit", Some(bool_(false)))]);
        assert!(undef(ev(&mut cx, &mut ec, memq(id("o"), "b"))));
        assert!(undef(ev(&mut cx, &mut ec, memq(memq(id("o"), "b"), "c"))));
        assert!(undef(ev(&mut cx, &mut ec, callq(memq(id("o"), "f"), &[]))));
        // nothing after the bail ran; the latch cleared at the next statement
        assert!(!boo(ev(&mut cx, &mut ec, id("hit"))));
        assert_eq!(n(ev(&mut cx, &mut ec, bin(BinaryOp::Add, num(1.0), num(2.0)))), 3.0);
    }

    #[test]
    fn optional_chain_passes_through() {
        let mut cx = ctx();
        let deep = obj(vec![kv("b", obj(vec![kv("c", num(42.0))]))]);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "o", Some(deep))]);
        assert_eq!(n(ev(&mut cx, &mut ec, memq(memq(id("o"), "b"), "c"))), 42.0);
        assert!(undef(ev(&mut cx, &mut ec, memq(memq(id("o"), "b"), "missing"))));
    }

    // ——— template literals ———

    #[test]
    fn template_literal() {
        let mut cx = ctx();
        let two = bin(BinaryOp::Add, num(1.0), num(1.0));
        assert_eq!(s(ev0(&mut cx, tmpl(&["a", "b"], vec![two]))), "a2b");
        assert_eq!(s(ev0(&mut cx, tmpl(&["x=", ""], vec![nul()]))), "x=null");
        assert_eq!(s(ev0(&mut cx, tmpl(&["plain"], vec![]))), "plain");
    }

    // ——— destructuring ———

    #[test]
    fn array_destructure_defaults_rest_holes() {
        let mut cx = ctx();
        // let [a = 5, b = 7, ...r] = [1]
        let p = Pattern::Array {
            items: vec![
                PatternItem::Default { target: Pattern::Ident(Atom::from("a")), default: num(5.0) },
                PatternItem::Default { target: Pattern::Ident(Atom::from("b")), default: num(7.0) },
            ],
            rest: Some(Box::new(Pattern::Ident(Atom::from("r")))),
        };
        let (_, mut ec) = run(&mut cx, &[decl_p(VarKind::Let, p, arr(vec![e_(num(1.0))]))]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("a"))), 1.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("b"))), 7.0);
        let rv = ev(&mut cx, &mut ec, id("r"));
        assert!(elems(&mut cx, rv).is_empty());
        // rest captures the tail
        let p2 = Pattern::Array { items: vec![PatternItem::Pat(Pattern::Ident(Atom::from("x")))], rest: Some(Box::new(Pattern::Ident(Atom::from("tail")))) };
        let src = arr(vec![e_(num(1.0)), e_(num(2.0)), e_(num(3.0))]);
        let (_, mut ec2) = run(&mut cx, &[decl_p(VarKind::Let, p2, src)]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("x"))), 1.0);
        let tailv = ev(&mut cx, &mut ec2, id("tail"));
        assert_eq!(nums(&elems(&mut cx, tailv)), vec![2.0, 3.0]);
        // hole + default on a short source
        let p3 = Pattern::Array { items: vec![PatternItem::Hole, PatternItem::Default { target: Pattern::Ident(Atom::from("z")), default: num(9.0) }], rest: None };
        let (_, mut ec3) = run(&mut cx, &[decl_p(VarKind::Let, p3, arr(vec![e_(num(1.0))]))]);
        assert_eq!(n(ev(&mut cx, &mut ec3, id("z"))), 9.0);
    }

    #[test]
    fn object_destructure_rename_default_rest() {
        let mut cx = ctx();
        let src = obj(vec![kv("a", num(1.0)), kv("b", num(2.0)), kv("c", num(3.0))]);
        let props = vec![
            ObjectPatProp { key: PropKey::Ident(Atom::from("a")), value: None, default: None },
            ObjectPatProp { key: PropKey::Ident(Atom::from("b")), value: Some(id("bb")), default: Some(num(8.0)) },
        ];
        let p = Pattern::Object { props, rest: Some(Box::new(Pattern::Ident(Atom::from("rest")))) };
        let (_, mut ec) = run(&mut cx, &[decl_p(VarKind::Let, p, src)]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("a"))), 1.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("bb"))), 2.0);
        let rest = ev(&mut cx, &mut ec, id("rest"));
        assert_eq!(n(cx.get(rest.clone(), JSValue::from("c")).unwrap()), 3.0);
        assert!(undef(cx.get(rest, JSValue::from("a")).unwrap()));
        // renamed + missing → default fires
        let p2 = Pattern::Object { props: vec![ObjectPatProp { key: PropKey::Ident(Atom::from("q")), value: Some(id("t")), default: Some(num(7.0)) }], rest: None };
        let (_, mut ec2) = run(&mut cx, &[decl_p(VarKind::Let, p2, obj(vec![kv("other", num(1.0))]))]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("t"))), 7.0);
    }

    #[test]
    fn nested_default_ordering() {
        let mut cx = ctx();
        // let [p = 1, q = p + 1] = []  → defaults evaluate left-to-right
        let dp = PatternItem::Default { target: Pattern::Ident(Atom::from("p")), default: num(1.0) };
        let dq = PatternItem::Default { target: Pattern::Ident(Atom::from("q")), default: bin(BinaryOp::Add, id("p"), num(1.0)) };
        let p = Pattern::Array { items: vec![dp, dq], rest: None };
        let (_, mut ec) = run(&mut cx, &[decl_p(VarKind::Let, p, arr(vec![]))]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("p"))), 1.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("q"))), 2.0);
    }

    #[test]
    fn assignment_destructuring() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "a", Some(num(0.0))), decl(VarKind::Var, "b", Some(num(0.0)))]);
        // [a, b] = [1, 2]  → the completion value is the rhs (the array)
        let p = Pattern::Array { items: vec![PatternItem::Pat(Pattern::Ident(Atom::from("a"))), PatternItem::Pat(Pattern::Ident(Atom::from("b")))], rest: None };
        let src = arr(vec![e_(num(1.0)), e_(num(2.0))]);
        let done = ev(&mut cx, &mut ec, assign_pat(p, src));
        assert_eq!(nums(&elems(&mut cx, done)), vec![1.0, 2.0]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("a"))), 1.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("b"))), 2.0);
        // ({x} = {x: 7}) completes with the rhs object
        let op = Pattern::Object { props: vec![ObjectPatProp { key: PropKey::Ident(Atom::from("x")), value: None, default: None }], rest: None };
        let done2 = ev(&mut cx, &mut ec, assign_pat(op, obj(vec![kv("x", num(7.0))])));
        assert!(done2.is_object());
        assert_eq!(n(ev(&mut cx, &mut ec, id("x"))), 7.0);
    }

    // ——— object literals ———

    #[test]
    fn object_spread_and_computed_keys() {
        let mut cx = ctx();
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "k", Some(str_("dyn")))]);
        let props = vec![kv("a", num(1.0)), ospread(obj(vec![kv("b", num(2.0))])), ckv(id("k"), num(3.0))];
        let o = ev(&mut cx, &mut ec, obj(props));
        assert_eq!(n(cx.get(o.clone(), JSValue::from("a")).unwrap()), 1.0);
        assert_eq!(n(cx.get(o.clone(), JSValue::from("b")).unwrap()), 2.0);
        assert_eq!(n(cx.get(o, JSValue::from("dyn")).unwrap()), 3.0);
        // spreading an array yields numeric keys
        let o2 = ev(&mut cx, &mut ec, obj(vec![ospread(arr(vec![e_(num(7.0)), e_(num(8.0))]))]));
        assert_eq!(n(cx.get(o2.clone(), JSValue::from("0")).unwrap()), 7.0);
        assert_eq!(n(cx.get(o2, JSValue::from("1")).unwrap()), 8.0);
    }

    #[test]
    fn object_literal_getter() {
        let mut cx = ctx();
        let g = fdef(None, vec![], block_(vec![ret(bin(BinaryOp::Add, mem(this_(), "v"), num(1.0)))]), false, false);
        let props = vec![kv("v", num(41.0)), ObjectProp { key: PropKey::Ident(Atom::from("peek")), kind: ObjectPropKind::Getter(g) }];
        let o = ev0(&mut cx, obj(props));
        // cx.get fires the accessor with the object as receiver
        assert_eq!(n(cx.get(o, JSValue::from("peek")).unwrap()), 42.0);
    }

    // ——— loops ———

    #[test]
    fn while_and_do_while() {
        let mut cx = ctx();
        let body = blk(vec![ex(assign(AssignOp::Add, "sum", id("i"))), ex(upd(true, true, id("i")))]);
        let (_, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "i", Some(num(1.0))), decl(VarKind::Var, "sum", Some(num(0.0))), while_(bin(BinaryOp::Le, id("i"), num(5.0)), body)],
        );
        assert_eq!(n(ev(&mut cx, &mut ec, id("sum"))), 15.0);
        // do-while body runs at least once
        let (_, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "n", Some(num(0.0))), dowhile(ex(assign(AssignOp::Add, "n", num(1.0))), bool_(false))]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("n"))), 1.0);
    }

    #[test]
    fn classic_for_break_continue() {
        let mut cx = ctx();
        // for (var i=0; i<10; i++) { if (i==3) continue; if (i>5) break; sum+=i }
        let body = blk(vec![
            if_(bin(BinaryOp::Eq, id("i"), num(3.0)), cont(None), None),
            if_(bin(BinaryOp::Gt, id("i"), num(5.0)), brk(None), None),
            ex(assign(AssignOp::Add, "sum", id("i"))),
        ]);
        let (_, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "sum", Some(num(0.0))), for_var("i", num(0.0), bin(BinaryOp::Lt, id("i"), num(10.0)), upd(false, true, id("i")), body)],
        );
        assert_eq!(n(ev(&mut cx, &mut ec, id("sum"))), 12.0); // 0+1+2+4+5
    }

    #[test]
    fn per_iteration_let_closures() {
        let mut cx = ctx();
        let push = ex(call(mem(id("fns"), "push"), &[arrow(vec![], id("i"))]));
        let (_, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "fns", Some(arr(vec![]))), for_let("i", num(0.0), bin(BinaryOp::Lt, id("i"), num(3.0)), upd(false, true, id("i")), push)],
        );
        let fns = ev(&mut cx, &mut ec, id("fns"));
        let fo = cx.to_object(fns).unwrap();
        let got: Vec<f64> = (0..3)
            .map(|k| {
                // canonical string index: `Context::to_property_key` takes
                // string/symbol keys, so `arr[k]` goes through the string form
                let f = cx.get(JSValue::Object(fo), JSValue::from(k.to_string().as_str())).unwrap();
                n(invoke(&mut cx, &f, &[]))
            })
            .collect();
        assert_eq!(got, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn for_of_over_native_array() {
        let mut cx = ctx();
        // graceful skip if the Array iterator is not installed in this build
        let it_key = cx.realm().wks.iterator.clone();
        let installed = cx.get(JSValue::Object(cx.realm().array_proto), it_key).map(|m| !m.is_undefined()).unwrap_or(false);
        if !installed {
            return;
        }
        let src = arr(vec![e_(num(10.0)), e_(num(20.0)), e_(num(30.0))]);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "sum", Some(num(0.0))), for_of(AssignTarget::Ident(Atom::from("v"), L), src, ex(assign(AssignOp::Add, "sum", id("v"))))]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("sum"))), 60.0);
        // destructuring head
        let pair = Pattern::Array { items: vec![PatternItem::Pat(Pattern::Ident(Atom::from("a"))), PatternItem::Pat(Pattern::Ident(Atom::from("b")))], rest: None };
        let src2 = arr(vec![e_(arr(vec![e_(num(1.0)), e_(num(2.0))])), e_(arr(vec![e_(num(3.0)), e_(num(4.0))]))]);
        let addab = blk(vec![ex(assign(AssignOp::Add, "sum", bin(BinaryOp::Add, id("a"), id("b"))))]);
        let (_, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "sum", Some(num(0.0))), for_of(AssignTarget::Pattern(pair, L), src2, addab)]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("sum"))), 10.0);
    }

    #[test]
    fn for_in_keys_and_break() {
        let mut cx = ctx();
        let o = obj(vec![kv("a", num(1.0)), kv("b", num(2.0))]);
        let body = blk(vec![ex(assign(AssignOp::Add, "cnt", num(1.0))), ex(assign(AssignOp::Add, "keys", id("k")))]);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "cnt", Some(num(0.0))), decl(VarKind::Var, "keys", Some(str_(""))), for_in("k", o, body)]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("cnt"))), 2.0);
        assert_eq!(s(ev(&mut cx, &mut ec, id("keys"))), "ab");
        // early break stops after one key
        let o2 = obj(vec![kv("a", num(1.0)), kv("b", num(2.0))]);
        let body2 = blk(vec![ex(assign(AssignOp::Add, "cnt", num(1.0))), brk(None)]);
        let (_, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "cnt", Some(num(0.0))), for_in("k", o2, body2)]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("cnt"))), 1.0);
    }

    #[test]
    fn labeled_break_nested_loop() {
        let mut cx = ctx();
        // outer: for i { for j { if (j>0) break outer; hits++ } }
        let inner_body = blk(vec![if_(bin(BinaryOp::Gt, id("j"), num(0.0)), brk(Some("outer")), None), ex(assign(AssignOp::Add, "hits", num(1.0)))]);
        let inner = for_var("j", num(0.0), bin(BinaryOp::Lt, id("j"), num(3.0)), upd(false, true, id("j")), inner_body);
        let outer = for_var("i", num(0.0), bin(BinaryOp::Lt, id("i"), num(3.0)), upd(false, true, id("i")), inner);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "hits", Some(num(0.0))), labeled("outer", outer)]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("hits"))), 1.0);
        // unlabeled break stops only the inner loop
        let inner2 = for_var("j", num(0.0), bin(BinaryOp::Lt, id("j"), num(3.0)), upd(false, true, id("j")), brk(None));
        let outer_body = blk(vec![ex(assign(AssignOp::Add, "hits", num(1.0))), inner2]);
        let outer2 = for_var("i", num(0.0), bin(BinaryOp::Lt, id("i"), num(2.0)), upd(false, true, id("i")), outer_body);
        let (_, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "hits", Some(num(0.0))), outer2]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("hits"))), 2.0);
    }

    // ——— switch ———

    #[test]
    fn switch_fallthru_default_loose_match() {
        let mut cx = ctx();
        let cases = vec![
            case(Some(num(0.0)), vec![ex(assign(AssignOp::Add, "out", str_("a")))]),
            case(Some(num(1.0)), vec![ex(assign(AssignOp::Add, "out", str_("b"))), ex(assign(AssignOp::Add, "out", str_("c"))), brk(None)]),
            case(Some(num(2.0)), vec![ex(assign(AssignOp::Add, "out", str_("X")))]),
            case(None, vec![ex(assign(AssignOp::Add, "out", str_("D")))]),
        ];
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "out", Some(str_(""))), switch(num(1.0), cases)]);
        assert_eq!(s(ev(&mut cx, &mut ec, id("out"))), "bc");
        // unmatched → default, then fall through
        let cases2 = vec![
            case(Some(num(0.0)), vec![ex(assign(AssignOp::Add, "out", str_("a")))]),
            case(None, vec![ex(assign(AssignOp::Add, "out", str_("D")))]),
            case(None, vec![ex(assign(AssignOp::Add, "out", str_("E")))]),
        ];
        let (_, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "out", Some(str_(""))), switch(num(7.0), cases2)]);
        assert_eq!(s(ev(&mut cx, &mut ec2, id("out"))), "DE");
        // case tests match loosely (== not ===)
        let cases3 = vec![case(Some(num(1.0)), vec![ex(set("hit", bool_(true)))])];
        let (_, mut ec3) = run(&mut cx, &[decl(VarKind::Var, "hit", Some(bool_(false))), switch(str_("1"), cases3)]);
        assert!(boo(ev(&mut cx, &mut ec3, id("hit"))));
    }

    // ——— try / catch / finally ———

    #[test]
    fn try_catch_finally_order() {
        let mut cx = ctx();
        let body = vec![ex(assign(AssignOp::Add, "log", str_("1"))), throw(num(42.0)), ex(assign(AssignOp::Add, "log", str_("skip")))];
        let catch_body = vec![ex(assign(AssignOp::Add, "log", str_("2")))];
        let fin_body = vec![ex(assign(AssignOp::Add, "log", str_("3")))];
        let target = Some(AssignTarget::Ident(Atom::from("e"), L));
        let (v, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "log", Some(str_(""))), try_full(body, Some((target, catch_body)), Some(fin_body))],
        );
        assert_eq!(s(ev(&mut cx, &mut ec, id("log"))), "123");
        // the try-statement completes with the catch block's value
        assert_eq!(s(v), "12");
    }

    #[test]
    fn catch_binding_and_unbound_form() {
        let mut cx = ctx();
        let catch_body = vec![ex(set("caught", id("err")))];
        let target = Some(AssignTarget::Ident(Atom::from("err"), L));
        let (_, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "caught", Some(str_(""))), try_full(vec![throw(str_("boom"))], Some((target, catch_body)), None)],
        );
        assert_eq!(s(ev(&mut cx, &mut ec, id("caught"))), "boom");
        // catch without a binding still swallows the throw
        let ran = ex(set("ran", bool_(true)));
        let (v, mut ec2) = run(&mut cx, &[decl(VarKind::Var, "ran", Some(bool_(false))), try_full(vec![throw(num(1.0))], Some((None, vec![ran])), None)]);
        assert!(boo(v));
        assert!(boo(ev(&mut cx, &mut ec2, id("ran"))));
    }

    #[test]
    fn finally_runs_and_can_override_completion() {
        let mut cx = ctx();
        // try { return 1 } finally { side = 9 }  → 1, side effect kept
        let side = ex(set("side", num(9.0)));
        let f = fun(Some("f"), vec![], vec![try_full(vec![ret(num(1.0))], None, Some(vec![side]))]);
        let fv = ev0(&mut cx, f);
        assert_eq!(n(invoke(&mut cx, &fv, &[])), 1.0);
        // a return inside finally wins over the pending return
        let fin2 = ret(num(2.0));
        let g = fun(Some("g"), vec![], vec![try_full(vec![ret(num(1.0))], None, Some(vec![fin2]))]);
        let gv = ev0(&mut cx, g);
        assert_eq!(n(invoke(&mut cx, &gv, &[])), 2.0);
        // finally can swallow a throw entirely
        let fin3 = ret(num(3.0));
        let h = fun(Some("h"), vec![], vec![try_full(vec![throw(num(1.0))], None, Some(vec![fin3]))]);
        let hv = ev0(&mut cx, h);
        assert_eq!(n(invoke(&mut cx, &hv, &[])), 3.0);
    }

    #[test]
    fn catch_sees_engine_errors_as_error_objects() {
        let mut cx = ctx();
        let target = Some(AssignTarget::Ident(Atom::from("e"), L));
        let kind_body = vec![ex(set("kind", mem(id("e"), "name")))];
        let (_, mut ec) = run(
            &mut cx,
            &[decl(VarKind::Var, "kind", Some(str_(""))), try_full(vec![ex(mem(nul(), "nope"))], Some((target.clone(), kind_body)), None)],
        );
        assert_eq!(s(ev(&mut cx, &mut ec, id("kind"))), "TypeError");
        // undeclared identifier → ReferenceError naming the identifier
        let msg_body = vec![ex(set("msg", mem(id("e"), "message")))];
        let (_, mut ec2) = run(
            &mut cx,
            &[decl(VarKind::Var, "msg", Some(str_(""))), try_full(vec![ex(id("ghost"))], Some((target, msg_body)), None)],
        );
        assert!(s(ev(&mut cx, &mut ec2, id("msg"))).contains("ghost"));
    }

    #[test]
    fn tdz_let_before_declaration() {
        let mut cx = ctx();
        let mut ec = root();
        let use_then_decl = blk(vec![ex(id("x")), decl(VarKind::Let, "x", Some(num(1.0)))]);
        let r = eval_stmt(&mut cx, &mut ec, &use_then_decl);
        assert!(matches!(r, Err(JsError::Reference(..))), "expected ReferenceError, got {r:?}");
        // typeof on a declared-but-TDZ name still throws
        let mut ec2 = root();
        declare_let(&[decl(VarKind::Let, "x", Some(num(1.0)))], &ec2.env);
        let r2 = eval_expr(&mut cx, &mut ec2, &un(UnaryOp::TypeOf, id("x")));
        assert!(matches!(r2, Err(JsError::Reference(..))), "expected ReferenceError, got {r2:?}");
        // after initialization the binding is live
        let (_, mut ec3) = run(&mut cx, &[decl(VarKind::Let, "y", Some(num(2.0)))]);
        assert_eq!(n(ev(&mut cx, &mut ec3, id("y"))), 2.0);
    }

    // ——— in / instanceof / new.target ———

    #[test]
    fn in_operator() {
        let mut cx = ctx();
        let o = obj(vec![kv("a", num(1.0))]);
        assert!(boo(ev0(&mut cx, bin(BinaryOp::In, str_("a"), o.clone()))));
        assert!(!boo(ev0(&mut cx, bin(BinaryOp::In, str_("b"), o))));
        let nine = arr(vec![e_(num(9.0))]);
        assert!(boo(ev0(&mut cx, bin(BinaryOp::In, num(0.0), nine))));
    }

    #[test]
    fn instanceof_plain_constructor() {
        let mut cx = ctx();
        let mk = decl(VarKind::Var, "inst", Some(new_(id("P"), &[])));
        let (_, mut ec) = run(&mut cx, &[cls_stmt("P", None, vec![]), mk]);
        assert!(boo(ev(&mut cx, &mut ec, bin(BinaryOp::InstanceOf, id("inst"), id("P")))));
        assert!(!boo(ev(&mut cx, &mut ec, bin(BinaryOp::InstanceOf, num(1.0), id("P")))));
    }

    #[test]
    fn new_target_is_the_constructor() {
        let mut cx = ctx();
        // class K { constructor(){ this.ntype = typeof new.target } }
        let ctor_body = vec![ex(set_mem(this_(), "ntype", un(UnaryOp::TypeOf, ntgt())))];
        let (_, mut ec) = run(&mut cx, &[cls_stmt("K", None, vec![method("constructor", vec![], ctor_body)])]);
        let inst = ev(&mut cx, &mut ec, new_(id("K"), &[]));
        assert_eq!(s(cx.get(inst, JSValue::from("ntype")).unwrap()), "function");
        // outside any construction new.target is undefined
        assert!(undef(ev(&mut cx, &mut ec, ntgt())));
    }

    // ——— this / arrows / methods ———

    #[test]
    fn arrow_captures_defining_this() {
        let mut cx = ctx();
        let maker = fun(Some("maker"), vec![], vec![ret(arrow(vec![], mem(this_(), "x")))]);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "holder", Some(obj(vec![kv("x", num(99.0))])))]);
        let mv = ev(&mut cx, &mut ec, maker);
        let holder = ev(&mut cx, &mut ec, id("holder"));
        let f = cx.call(mv, holder, &[]).unwrap();
        // even called with undefined, the arrow keeps the holder as `this`
        assert_eq!(n(invoke(&mut cx, &f, &[])), 99.0);
    }

    #[test]
    fn object_method_receiver() {
        let mut cx = ctx();
        let m = fdef(Some("get"), vec![], block_(vec![ret(mem(this_(), "v"))]), false, false);
        let props = vec![ObjectProp { key: PropKey::Ident(Atom::from("get")), kind: ObjectPropKind::Method(m) }, kv("v", num(5.0))];
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "o", Some(obj(props)))]);
        let o = ev(&mut cx, &mut ec, id("o"));
        let f = cx.get(o.clone(), JSValue::from("get")).unwrap();
        assert_eq!(n(cx.call(f, o, &[]).unwrap()), 5.0);
    }

    // ——— classes ———

    #[test]
    fn class_field_method_instanceof() {
        let mut cx = ctx();
        let speak = method("speak", vec![], vec![ret(bin(BinaryOp::Add, str_("woof "), mem(this_(), "name")))]);
        let mk = decl(VarKind::Var, "inst", Some(new_(id("Dog"), &[])));
        let (_, mut ec) = run(&mut cx, &[cls_stmt("Dog", None, vec![field("name", str_("rex")), speak]), mk]);
        let inst = ev(&mut cx, &mut ec, id("inst"));
        assert_eq!(s(cx.get(inst.clone(), JSValue::from("name")).unwrap()), "rex");
        let speakf = cx.get(inst.clone(), JSValue::from("speak")).unwrap();
        assert_eq!(s(cx.call(speakf, inst.clone(), &[]).unwrap()), "woof rex");
        let instv = ev(&mut cx, &mut ec, id("inst"));
        let dogf = ev(&mut cx, &mut ec, id("Dog"));
        assert!(cx.instance_of(instv, dogf).unwrap());
        let dogc = ev(&mut cx, &mut ec, id("Dog"));
        assert_eq!(cx.typeof_value(dogc), "function");
    }

    #[test]
    fn class_static_field_explicit_ctor() {
        let mut cx = ctx();
        let ctor = method("constructor", vec![param("x")], vec![ex(set_mem(this_(), "x", id("x")))]);
        let (_, mut ec) = run(&mut cx, &[cls_stmt("C", None, vec![field_s("count", num(7.0)), ctor])]);
        let cval = ev(&mut cx, &mut ec, id("C"));
        assert_eq!(n(cx.get(cval.clone(), JSValue::from("count")).unwrap()), 7.0);
        let inst = cx.construct(cval, &[vn(3.0)], None).unwrap();
        assert_eq!(n(cx.get(inst, JSValue::from("x")).unwrap()), 3.0);
    }

    #[test]
    fn class_extends_super_call_inherits_state() {
        let mut cx = ctx();
        let bctor = method("constructor", vec![param("v")], vec![ex(set_mem(this_(), "v", id("v")))]);
        let bget = method("get", vec![], vec![ret(mem(this_(), "v"))]);
        let dctor_body = vec![ex(super_call(&[num(5.0)])), ex(set_mem(this_(), "w", num(1.0)))];
        let dctor = method("constructor", vec![], dctor_body);
        let mk = decl(VarKind::Var, "inst", Some(new_(id("D"), &[])));
        let (_, mut ec) = run(
            &mut cx,
            &[cls_stmt("B", None, vec![bctor, bget]), cls_stmt("D", Some(id("B")), vec![dctor]), mk],
        );
        let inst = ev(&mut cx, &mut ec, id("inst"));
        assert_eq!(n(cx.get(inst.clone(), JSValue::from("v")).unwrap()), 5.0);
        assert_eq!(n(cx.get(inst.clone(), JSValue::from("w")).unwrap()), 1.0);
        let getf = cx.get(inst.clone(), JSValue::from("get")).unwrap();
        let got = cx.call(getf, inst.clone(), &[]).unwrap();
        assert_eq!(n(got), 5.0);
        let bctorv = ev(&mut cx, &mut ec, id("B"));
        let dctorv = ev(&mut cx, &mut ec, id("D"));
        assert!(cx.instance_of(inst.clone(), bctorv).unwrap());
        assert!(cx.instance_of(inst, dctorv).unwrap());
    }

    #[test]
    fn class_super_member_call() {
        let mut cx = ctx();
        // class D extends B { who(){ return "D:" + super.who() } }
        let bwho = method("who", vec![], vec![ret(str_("B"))]);
        let dbody = vec![ret(bin(BinaryOp::Add, str_("D:"), call(super_mem("who"), &[])))];
        let dwho = method("who", vec![], dbody);
        let mk = decl(VarKind::Var, "inst", Some(new_(id("D"), &[])));
        let (_, mut ec) = run(&mut cx, &[cls_stmt("B", None, vec![bwho]), cls_stmt("D", Some(id("B")), vec![dwho]), mk]);
        let inst = ev(&mut cx, &mut ec, id("inst"));
        let who = cx.get(inst.clone(), JSValue::from("who")).unwrap();
        assert_eq!(s(cx.call(who, inst, &[]).unwrap()), "D:B");
    }

    // ——— hoisting & scoping ———

    #[test]
    fn hoisting_var_and_function() {
        let mut cx = ctx();
        let fdef_stmt = Stmt::FunctionDef(fdef(Some("f"), vec![], block_(vec![ret(num(8.0))]), false, false));
        let stmts = vec![
            ex(set("first", id("x"))),
            ex(set("called", call(id("f"), &[]))),
            decl(VarKind::Var, "x", Some(num(3.0))),
            fdef_stmt,
        ];
        let (_, mut ec) = run(&mut cx, &stmts);
        assert!(undef(ev(&mut cx, &mut ec, id("first"))));
        assert_eq!(n(ev(&mut cx, &mut ec, id("called"))), 8.0);
        assert_eq!(n(ev(&mut cx, &mut ec, id("x"))), 3.0);
    }

    #[test]
    fn block_scoping_let_vs_var() {
        let mut cx = ctx();
        let shadow = blk(vec![decl(VarKind::Let, "outer", Some(num(2.0)))]);
        let (_, mut ec) = run(&mut cx, &[decl(VarKind::Var, "outer", Some(num(1.0))), shadow]);
        assert_eq!(n(ev(&mut cx, &mut ec, id("outer"))), 1.0);
        // `var` inside a block lands in the enclosing var scope
        let inblock = blk(vec![decl(VarKind::Var, "w", Some(num(4.0)))]);
        let (_, mut ec2) = run(&mut cx, &[inblock]);
        assert_eq!(n(ev(&mut cx, &mut ec2, id("w"))), 4.0);
    }

    // ——— spine integration ———

    #[test]
    fn eval_program_last_value_and_throw() {
        let mut cx = ctx();
        let stmts = vec![decl(VarKind::Var, "a", Some(num(2.0))), ex(assign(AssignOp::Mul, "a", num(3.0))), ex(id("a"))];
        let prog = Program { stmts, scope: scope(), strict: false, imports: Vec::new(), exports: Vec::new() };
        assert_eq!(n(crate::runtime::eval_program(&mut cx, &prog).unwrap()), 6.0);
        let prog2 = Program { stmts: vec![throw(str_("nope"))], scope: scope(), strict: false, imports: Vec::new(), exports: Vec::new() };
        let r = crate::runtime::eval_program(&mut cx, &prog2);
        assert!(matches!(r, Err(JsError::Throw(_))));
        assert_eq!(s(r.unwrap_err().thrown_value()), "nope");
    }

    // ——— misc ———

    #[test]
    fn sequence_conditional_and_spread_literal() {
        let mut cx = ctx();
        assert_eq!(n(ev0(&mut cx, seq(vec![num(1.0), num(2.0), num(3.0)]))), 3.0);
        assert_eq!(s(ev0(&mut cx, cond(bin(BinaryOp::Gt, num(2.0), num(1.0)), str_("y"), str_("n")))), "y");
        let a = ev0(&mut cx, arr(vec![e_(num(1.0)), spr(arr(vec![e_(num(2.0)), e_(num(3.0))])), e_(num(4.0))]));
        assert_eq!(nums(&elems(&mut cx, a)), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn function_return_and_illegal_break() {
        let mut cx = ctx();
        // while (n>0) { sum+=n; n-- }  return sum
        let body = vec![
            decl(VarKind::Var, "sum", Some(num(0.0))),
            while_(bin(BinaryOp::Gt, id("n"), num(0.0)), blk(vec![ex(assign(AssignOp::Add, "sum", id("n"))), ex(upd(false, false, id("n")))])),
            ret(id("sum")),
        ];
        let f = fun(Some("f"), vec![param("n")], body);
        let fv = ev0(&mut cx, f);
        assert_eq!(n(invoke(&mut cx, &fv, &[vn(4.0)])), 10.0);
        // a break escaping to function entry is a TypeError
        let g = fun(Some("g"), vec![], vec![brk(None)]);
        let gv = ev0(&mut cx, g);
        assert!(matches!(cx.call(gv, JSValue::Undefined, &[]), Err(JsError::Type(_))));
    }

    #[test]
    fn generators_and_await_rejected() {
        let mut cx = ctx();
        assert!(matches!(eval_expr(&mut cx, &mut root(), &Expr::Await(Box::new(num(1.0)), L)), Err(JsError::Type(_))));
        let y = Expr::Yield { arg: None, delegate: false, loc: L };
        assert!(matches!(eval_expr(&mut cx, &mut root(), &y), Err(JsError::Type(_))));
    }
}
