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
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{
    FnBody, FnFlavor, ObjectData, Prop, PropFlags, PropKey as HeapKey, Shape, ObjKind, JSObject,
};
use crate::runtime::destructure::{
    bind_pattern, member_key, obj_key_value, rest_array, var_scope, BindMode,
};
use crate::runtime::{
    hoist_var_scope, make_function, Environment, ExecCtx, Flow, PreferredType, SlotKind, VarSlot,
};
use crate::value::{Atom, JSValue};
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

#[inline]
fn take_bail() -> bool {
    CHAIN_BAIL.with(|c| c.replace(false))
}

#[inline]
fn clear_bail() {
    CHAIN_BAIL.with(|c| c.set(false));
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
    clear_bail();
    match st {
        Stmt::Expr { expr, .. } => eval_expr(cx, ec, expr),
        Stmt::Block(b) => eval_block(cx, ec, b),
        Stmt::Empty(_) | Stmt::Debugger(_) => Ok(JSValue::Undefined),
        Stmt::Var { decls, kind, .. } => {
            eval_var(cx, ec, decls, *kind)?;
            Ok(JSValue::Undefined)
        }
        Stmt::If { cond, then, els, .. } => {
            if Context::to_boolean(eval_expr(cx, ec, cond)?) {
                eval_stmt(cx, ec, then)
            } else if let Some(e) = els {
                eval_stmt(cx, ec, e)
            } else {
                Ok(JSValue::Undefined)
            }
        }
        Stmt::While { cond, body, .. } => {
            let (mut child, mine) = loop_child(ec);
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
            Ok(JSValue::Undefined)
        }
        Stmt::DoWhile { body, cond, .. } => {
            let (mut child, mine) = loop_child(ec);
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
            Ok(JSValue::Undefined)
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
                // unlabeled `break` targets this label when the body is no loop
                Err(JsError::Flow(Flow::Break(t))) if t.is_none() || t.as_ref() == Some(label) => Ok(JSValue::Undefined),
                Err(JsError::Flow(f)) => Err(JsError::Flow(f)),
                Err(e) => Err(e),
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
            eval_stmt(cx, &mut child, body)
        }
        // static module syntax is linked by the module loader, not evaluated
        Stmt::Import { .. } | Stmt::Export { .. } => Ok(JSValue::Undefined),
    }
}

fn body_is_loop(b: &Stmt) -> bool {
    matches!(b, Stmt::For(_) | Stmt::While { .. } | Stmt::DoWhile { .. })
}

/// Run a block in a fresh lexical env: `let` appears in TDZ; `var`/function
/// declarations hoist to the enclosing var scope.
fn eval_block(cx: &mut Context, ec: &mut ExecCtx, b: &Block) -> JsResult<JSValue> {
    let env = Environment::new(Some(ec.env.clone()), false);
    hoist_var_scope(cx, &b.stmts, &var_scope(&ec.env));
    declare_let(&b.stmts, &env);
    let mut child = ec.clone();
    child.env = env;
    run_seq(cx, &mut child, &b.stmts)
}

/// Evaluate statements in order, yielding the last completion value.
fn run_seq(cx: &mut Context, ec: &mut ExecCtx, stmts: &[Stmt]) -> JsResult<JSValue> {
    let mut last = JSValue::Undefined;
    for st in stmts {
        last = eval_stmt(cx, ec, st)?;
    }
    Ok(last)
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
    let mode = if kind == VarKind::Var { BindMode::Var } else { BindMode::Declare(kind_slot(kind)) };
    let scope = if kind == VarKind::Var { var_scope(&ec.env) } else { ec.env.clone() };
    for d in decls {
        let v = match &d.init {
            Some(e) => eval_expr(cx, ec, e)?,
            None => JSValue::Undefined,
        };
        bind_target(cx, ec, &d.target, v, &scope, mode)?;
    }
    Ok(())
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
        return if f.is_of {
            let src = eval_expr(cx, ec, iter_expr)?;
            let it = cx.get_iterator(src)?;
            run_enumeration(cx, ec, target, &f.body, Some(it), None)
        } else {
            let v = eval_expr(cx, ec, iter_expr)?;
            if v.is_undefined() || v.is_null() {
                return Ok(JSValue::Undefined);
            }
            let o = cx.to_object(v)?;
            let keys = cx.for_in_keys(o);
            run_enumeration(cx, ec, target, &f.body, None, Some(keys))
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
    let mut prev = base.clone();
    loop {
        let (mut child, mine) = loop_child(ec);
        child.env = if lexical.is_some() { carry_head(cx, &base, &prev, &head_names) } else { prev.clone() };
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
        prev = child.env.clone();
    }
    Ok(JSValue::Undefined)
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
fn run_enumeration(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, body: &Stmt, it: Option<JSObject>, keys: Option<Vec<JSValue>>) -> JsResult<JSValue> {
    let names = crate::runtime::bind_names(target);
    let lexical = !matches!(target, AssignTarget::Member { .. }) && names.iter().any(|n| !ec.env.has(cx, n));
    let base = if lexical { Environment::new(Some(ec.env.clone()), false) } else { ec.env.clone() };
    let mut prev = base.clone();
    let mut i: usize = 0;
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
                Some(o) => match cx.iter_step(o) {
                    Ok(Some(v)) => v,
                    Ok(None) => break,
                    Err(e) => return Err(e),
                },
                None => break,
            }
        };
        let (mut child, mine) = loop_child(ec);
        child.env = if lexical { carry_head(cx, &base, &prev, &names) } else { prev.clone() };
        bind_head_value(cx, &mut child, target, v, lexical)?;
        match eval_stmt(cx, &mut child, body) {
            Ok(_) => {}
            Err(JsError::Flow(fl)) => match absorb_loop(mine.as_ref(), fl) {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
                LoopFlow::Bubble(fl) => return Err(JsError::Flow(fl)),
            },
            Err(e) => return Err(e),
        }
        prev = child.env.clone();
    }
    Ok(JSValue::Undefined)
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
    while idx < cases.len() {
        // `switch` absorbs unlabeled break; labeled flow belongs to owners above
        match run_seq(cx, &mut child, &cases[idx].body) {
            Ok(_) => {}
            Err(JsError::Flow(f)) => match absorb_loop(None, f) {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
                LoopFlow::Bubble(f) => return Err(JsError::Flow(f)),
            },
            Err(e) => return Err(e),
        }
        idx += 1;
    }
    Ok(JSValue::Undefined)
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

/// Upgrade a typed engine error into a real Error object for JS observers.
fn upgraded(e: JsError, cx: &mut Context) -> JSValue {
    match e.kind_message() {
        Some((kind, msg)) => cx.new_error(kind, &msg),
        None => e.thrown_value(),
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
    let mut outcome = completion_of(eval_block(cx, ec, body), cx);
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
        }
    }
    if let Some(f) = finally {
        // finally always runs; a non-trivial completion from it wins
        let mut child = ec.clone();
        child.env = Environment::new(Some(ec.env.clone()), false);
        hoist_var_scope(cx, &f.stmts, &var_scope(&child.env));
        declare_let(&f.stmts, &child.env);
        let f_out = completion_of(run_seq(cx, &mut child, &f.stmts), cx);
        if !matches!(f_out, Completion::Done(_)) {
            outcome = f_out;
        }
    }
    completion_err(outcome)
}

// ——— expressions ———

/// Evaluate one expression.
pub fn eval_expr(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    match e {
        Expr::Bool(b, _) => Ok(JSValue::from(*b)),
        Expr::Number(n, _) => Ok(JSValue::Number(*n)),
        Expr::Str(s, _) => Ok(JSValue::Str(s.clone())),
        Expr::Null(_) => Ok(JSValue::Null),
        Expr::Ident(a, _) => ec.env.get(cx, a),
        Expr::This(_) => Ok(ec.this.clone()),
        // bare `super`: the base constructor bound in derived-class ctor envs
        Expr::Super(_) => ec.env.get(cx, &Atom::from("super")),
        Expr::NewTarget(_) => Ok(ec.new_target.clone()),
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
            let l = eval_expr(cx, ec, lhs)?;
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            let r = eval_expr(cx, ec, rhs)?;
            binary_op(cx, *op, l, r)
        }
        Expr::Logical { op, lhs, rhs, .. } => {
            let l = eval_expr(cx, ec, lhs)?;
            match op {
                LogicalOp::And => Ok(if Context::to_boolean(l.clone()) { eval_expr(cx, ec, rhs)? } else { l }),
                LogicalOp::Or => Ok(if Context::to_boolean(l.clone()) { l } else { eval_expr(cx, ec, rhs)? }),
                LogicalOp::Coalesce => Ok(if l.is_nullish() { eval_expr(cx, ec, rhs)? } else { l }),
            }
        }
        Expr::Assign { target, op, value, .. } => eval_assign(cx, ec, target, *op, value),
        Expr::Cond { cond, cons, alt, .. } => {
            if Context::to_boolean(eval_expr(cx, ec, cond)?) {
                eval_expr(cx, ec, cons)
            } else {
                eval_expr(cx, ec, alt)
            }
        }
        Expr::Call { callee, args, optional, .. } => eval_call(cx, ec, callee, args, *optional),
        Expr::New { callee, args, .. } => {
            let ctor = eval_expr(cx, ec, callee)?;
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            let co = ctor.as_object().ok_or_else(|| JsError::type_err("not a constructor"))?;
            if !cx.is_ctor(co) {
                return Err(JsError::type_err(format!("{} is not a constructor", cx.typeof_value(ctor))));
            }
            let argv = eval_args(cx, ec, args)?;
            stage_new_target(co, ctor.clone());
            let r = cx.construct(ctor.clone(), &argv, Some(ctor.clone()));
            unstage_new_target(co);
            r
        }
        Expr::Member { obj, prop, optional, .. } => {
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            if matches!(**obj, Expr::Super(_)) {
                return super_member_get(cx, ec, prop);
            }
            let base = eval_expr(cx, ec, obj)?;
            if base.is_nullish() {
                if *optional {
                    bail();
                    return Ok(JSValue::Undefined);
                }
                return Err(JsError::type_err(if base.is_null() { "Cannot read properties of null" } else { "Cannot read properties of undefined" }));
            }
            match prop {
                MemberProp::Private(a) => private_get(cx, base, a),
                _ => {
                    let key = member_key(cx, ec, prop)?;
                    cx.get(base, key)
                }
            }
        }
        Expr::Template { parts, exprs, tag, .. } => eval_template(cx, ec, parts, exprs, tag.as_deref()),
        Expr::RegExp { pattern, flags, loc } => compile_regexp(cx, pattern, flags, *loc),
        Expr::Arrow(def, _) => Ok(new_arrow(cx, ec, def)),
        Expr::Function(def, _) => Ok(make_function(cx, def, ec.env.clone())),
        Expr::Class(c, _) => eval_class(cx, ec, c),
        Expr::Yield { .. } | Expr::Await(..) => Err(JsError::type_err("generators/async unsupported")),
        Expr::ImportCall(spec, _) => eval_import_call(cx, ec, spec),
    }
}

/// An arrow function capturing the current `this` at creation time.
fn new_arrow(cx: &mut Context, ec: &ExecCtx, def: &crate::ast::FunctionDef) -> JSValue {
    let body = FnBody {
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: true,
        is_async: def.is_async,
        is_generator: def.is_generator,
        is_expr_body: def.is_expr_body,
    };
    cx.new_function_js(body, Some(ec.env.clone()), def.name.clone(), Some(ec.this.clone()))
}

// ——— literals ———

fn eval_array_literal(cx: &mut Context, ec: &mut ExecCtx, items: &[ArrayItem]) -> JsResult<JSValue> {
    let mut elems: Vec<JSValue> = Vec::with_capacity(items.len());
    for it in items {
        clear_bail();
        match it {
            ArrayItem::Expr(e) => elems.push(eval_expr(cx, ec, e)?),
            ArrayItem::Hole => elems.push(JSValue::Undefined),
            ArrayItem::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                spread_into(cx, v, &mut elems)?;
            }
        }
    }
    Ok(cx.new_array_of(elems))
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
    let mut acc: Vec<(HeapKey, JSValue, JSValue)> = Vec::new();
    for p in props {
        clear_bail();
        match &p.kind {
            ObjectPropKind::Shorthand(a) => {
                let v = ec.env.get(cx, a)?;
                let k = cx.intern_rc(a.0.clone());
                cx.define(oo, HeapKey::Atom(k), Prop::data(v, PropFlags::DEFAULT));
            }
            ObjectPropKind::Value(e) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key)?;
                let v = eval_expr(cx, ec, e)?;
                cx.define(oo, hk, Prop::data(v, PropFlags::DEFAULT));
            }
            ObjectPropKind::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                if v.is_undefined() || v.is_null() {
                    continue; // `{ ...null }` contributes nothing
                }
                let so = cx.to_object(v)?;
                // enumerable own props (incl. array indices), in ES order
                let keys = cx.own_keys(so);
                let sv = JSValue::Object(so);
                for k in keys {
                    let val = cx.get(sv.clone(), k.clone())?;
                    let hk = cx.to_property_key(k)?;
                    cx.define(oo, hk, Prop::data(val, PropFlags::DEFAULT));
                }
            }
            ObjectPropKind::Getter(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key)?;
                let g = make_method(cx, ec, def, oo);
                acc.push((hk, g, JSValue::Undefined));
            }
            ObjectPropKind::Setter(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key)?;
                let s = make_method(cx, ec, def, oo);
                acc.push((hk, JSValue::Undefined, s));
            }
            ObjectPropKind::Method(def) => {
                let key = obj_key_value(cx, ec, &p.key)?;
                let hk = cx.to_property_key(key)?;
                let f = make_method(cx, ec, def, oo);
                cx.define(oo, hk, Prop::data(f, PropFlags::DEFAULT));
            }
        }
    }
    merge_accessors(cx, oo, acc);
    Ok(obj)
}

fn merge_accessors(cx: &mut Context, oo: JSObject, acc: Vec<(HeapKey, JSValue, JSValue)>) {
    let mut merged: Vec<(HeapKey, JSValue, JSValue)> = Vec::new();
    for (hk, g, s) in acc {
        match merged.iter_mut().find(|(k, _, _)| *k == hk) {
            Some((_, mg, ms)) => {
                if !g.is_undefined() {
                    *mg = g;
                }
                if !s.is_undefined() {
                    *ms = s;
                }
            }
            None => merged.push((hk, g, s)),
        }
    }
    for (hk, g, s) in merged {
        cx.define_accessor(oo, hk, g, s, PropFlags::ACCESSOR);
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
            Expr::Ident(_, _) => {
                if ec.in_strict || cx.strict {
                    Err(JsError::syntax("Cannot delete an unqualified identifier", loc))
                } else {
                    Ok(JSValue::TRUE)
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
                Ok(JSValue::Str(Rc::from(s.as_str())))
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
        BinaryOp::In => Ok(JSValue::from(cx.has(r, l)?)),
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

fn eval_assign(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, op: AssignOp, value: &Expr) -> JsResult<JSValue> {
    // logical assignment short-circuits before the rhs is evaluated
    match op {
        AssignOp::And | AssignOp::Or | AssignOp::Coalesce => {
            let old = load_target(cx, ec, target)?;
            let keep = match op {
                AssignOp::And => !Context::to_boolean(old.clone()),
                AssignOp::Or => Context::to_boolean(old.clone()),
                _ => !old.is_nullish(),
            };
            if keep {
                return Ok(old);
            }
        }
        _ => {}
    }
    let rv = eval_expr(cx, ec, value)?;
    if op == AssignOp::Set {
        store_target(cx, ec, target, rv.clone())?;
        return Ok(rv);
    }
    let old = load_target(cx, ec, target)?;
    let bop = match op {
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
        _ => unreachable!(),
    };
    let nv = binary_op(cx, bop, old, rv)?;
    store_target(cx, ec, target, nv.clone())?;
    Ok(nv)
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
                return Err(JsError::type_err("Cannot read properties of nullish base"));
            }
            let key = member_key(cx, ec, prop)?;
            cx.get(base, key)
        }
        AssignTarget::Pattern(..) => Err(JsError::syntax("Destructuring target has no single value", crate::ast::Loc::UNKNOWN)),
    }
}

fn store_target(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, v: JSValue) -> JsResult<()> {
    match target {
        AssignTarget::Ident(a, _) => ec.env.set(cx, a, v, ec.in_strict),
        AssignTarget::Pattern(p, _) => bind_pattern(cx, ec, p, v, &var_scope(&ec.env), BindMode::Assign),
        AssignTarget::Member { obj, prop, optional, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            if base.is_nullish() {
                if *optional {
                    return Ok(());
                }
                return Err(JsError::type_err("Cannot set properties of nullish base"));
            }
            let key = member_key(cx, ec, prop)?;
            // `#name` writes stay hidden engine properties
            if let MemberProp::Private(a) = prop {
                let oo = cx.to_object(base)?;
                let hk = HeapKey::Atom(private_atom(cx, a));
                cx.define(oo, hk, Prop::data(v, PropFlags::HIDDEN));
                return Ok(());
            }
            cx.set(base, key, v, ec.in_strict)
        }
    }
}

// ——— calls / construction ———

fn eval_args(cx: &mut Context, ec: &mut ExecCtx, args: &[CallArg]) -> JsResult<Vec<JSValue>> {
    let mut out = Vec::with_capacity(args.len());
    for a in args {
        clear_bail();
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

fn eval_call(cx: &mut Context, ec: &mut ExecCtx, callee: &Expr, args: &[CallArg], optional: bool) -> JsResult<JSValue> {
    if let Expr::Super(_) = callee {
        return eval_super_call(cx, ec, args);
    }
    if take_bail() {
        return Ok(JSValue::Undefined);
    }
    // method call → receiver is the base; plain `f()` → this = undefined
    let mut this = JSValue::Undefined;
    let f = match callee {
        Expr::Member { obj, prop, optional: mo, .. } => {
            if matches!(**obj, Expr::Super(_)) {
                this = ec.this.clone();
                super_member_get(cx, ec, prop)?
            } else {
                let base = eval_expr(cx, ec, obj)?;
                if base.is_nullish() {
                    if *mo || optional {
                        bail();
                        return Ok(JSValue::Undefined);
                    }
                    return Err(JsError::type_err(if base.is_null() { "Cannot read properties of null" } else { "Cannot read properties of undefined" }));
                }
                this = base.clone();
                match prop {
                    MemberProp::Private(a) => private_get(cx, base, a)?,
                    _ => {
                        let key = member_key(cx, ec, prop)?;
                        cx.get(base, key)?
                    }
                }
            }
        }
        _ => eval_expr(cx, ec, callee)?,
    };
    if optional && f.is_undefined() {
        bail();
        return Ok(JSValue::Undefined);
    }
    let argv = eval_args(cx, ec, args)?;
    cx.call(f, this, &argv)
}

/// `super.m` / `super[k]`: OrdinaryGet on the home object's prototype, with
/// the current `this` as receiver (setters fire against `this`).
fn super_member_get(cx: &mut Context, ec: &ExecCtx, prop: &MemberProp) -> JsResult<JSValue> {
    let home = home_of(cx, ec)?;
    let proto = cx.heap.proto_of(home).flatten().ok_or_else(|| JsError::type_err("'super' has no prototype"))?;
    match prop {
        MemberProp::Private(a) => private_get(cx, JSValue::Object(proto), a),
        _ => {
            let mut pec = ec.clone();
            let key = member_key(cx, &mut pec, prop)?;
            cx.get(JSValue::Object(proto), key)
        }
    }
}

/// `super(...)`: invoke the base constructor on our allocated `this`.
fn eval_super_call(cx: &mut Context, ec: &mut ExecCtx, args: &[CallArg]) -> JsResult<JSValue> {
    let argv = eval_args(cx, ec, args)?;
    let base = ec.env.get(cx, &Atom::from("super"))?;
    let bo = base.as_object().ok_or_else(|| JsError::type_err("Class has no base constructor"))?;
    let base_is_js = matches!(
        cx.heap.get(bo),
        Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::Js(_))
    );
    if base_is_js {
        // plain call: `this` stays ours, `new.target` stays visible
        stage_new_target(bo, ec.new_target.clone());
        let r = cx.call(base, ec.this.clone(), &argv);
        unstage_new_target(bo);
        r?;
        return Ok(JSValue::Undefined);
    }
    // native base: construct, then adopt own properties onto `this`
    let nt = ec.new_target.clone();
    let made = cx.construct(base, &argv, if nt.is_undefined() { None } else { Some(nt) })?;
    let mo = made.as_object().unwrap();
    let this_o = cx.to_object(ec.this.clone())?;
    let names = cx.own_property_names(mo);
    let mv = JSValue::Object(mo);
    for k in names {
        let hk = cx.to_property_key(k.clone())?;
        if let Some(p) = cx.heap.own_prop(mo, &hk).cloned() {
            cx.define(this_o, hk, p);
        }
        let _ = mv.clone();
    }
    Ok(JSValue::Undefined)
}

fn home_of(cx: &Context, ec: &ExecCtx) -> JsResult<JSObject> {
    ec.cur_func
        .and_then(|f| match cx.heap.get(f) {
            Some(ObjectData::Function { func, .. }) => func.home,
            _ => None,
        })
        .ok_or_else(|| JsError::syntax("'super' used outside a method", crate::ast::Loc::UNKNOWN))
}

// ——— template / regexp / import() ———

fn eval_template(cx: &mut Context, ec: &mut ExecCtx, parts: &[Rc<str>], exprs: &[Expr], tag: Option<&Expr>) -> JsResult<JSValue> {
    if let Some(t) = tag {
        // tagged template: f`a${x}` → f(["a", ""], x); `raw` mirrors cooked
        // (gap: the AST stores only cooked parts)
        let strs = cx.new_array_of(parts.iter().map(|p| JSValue::Str(p.clone())).collect());
        let so = strs.as_object().unwrap();
        let raw = cx.new_array_of(parts.iter().map(|p| JSValue::Str(p.clone())).collect());
        let raw_key = cx.intern("raw");
        cx.define(so, HeapKey::Atom(raw_key), Prop::data(raw, PropFlags::READ_ONLY));
        let mut argv = vec![strs];
        for x in exprs {
            argv.push(eval_expr(cx, ec, x)?);
        }
        let tagf = eval_expr(cx, ec, t)?;
        return cx.call(tagf, JSValue::Undefined, &argv);
    }
    let mut s = String::new();
    for (i, p) in parts.iter().enumerate() {
        s.push_str(p);
        if let Some(x) = exprs.get(i) {
            let v = eval_expr(cx, ec, x)?;
            s.push_str(&cx.to_string(v)?);
        }
    }
    Ok(JSValue::Str(Rc::from(s.as_str())))
}

fn compile_regexp(cx: &mut Context, pattern: &str, flags: &str, loc: crate::ast::Loc) -> JsResult<JSValue> {
    let re = crate::regexp::compile(pattern, crate::regexp::LreFlags::parse(flags))
        .map_err(|e| JsError::syntax(format!("Invalid regular expression: {}", e), loc))?;
    let proto = cx.realm().regexp_proto;
    Ok(JSValue::Object(cx.heap.alloc(ObjectData::RegExp {
        shape: Shape::new(ObjKind::RegExp, Atom::from("RegExp")),
        proto: Some(proto),
        props: crate::object::PropMap::new(),
        source: Rc::from(pattern),
        flags: Rc::from(flags),
        re: Some(Rc::new(re)),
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
                            ExportDecl::Named { names } => names.clone(),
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
                            let hk = cx.to_property_key(JSValue::Str(ek))?;
                            cx.define(nso, hk, Prop::data(v, PropFlags::DEFAULT));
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
fn eval_class(cx: &mut Context, ec: &mut ExecCtx, c: &ClassDecl) -> JsResult<JSValue> {
    let loc = c.loc;
    let mut super_v = JSValue::Undefined;
    if let Some(sc) = &c.super_class {
        super_v = eval_expr(cx, ec, sc)?;
        if !super_v.is_undefined() && !super_v.is_object() && !super_v.is_null() {
            return Err(JsError::type_err("Class extends value is not a constructor or null"));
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
    // gap: fields run before an explicit constructor body, not after its super()
    ctor_body.extend(field_stmts);
    if let Some(el) = ctor_def {
        if let ClassElementKind::Method(m) = &el.kind {
            ctor_body.extend(m.body.stmts.clone());
        }
    }
    // the constructor's closure env binds `super` and the class name
    let ctor_env = Environment::new(Some(ec.env.clone()), false);
    if super_v.is_object() {
        ctor_env.define(&Atom::from("super"), VarSlot { value: super_v.clone(), kind: SlotKind::Const, initialized: true });
    }
    let body = Rc::new(FnBody {
        params,
        body: Block { stmts: ctor_body, loc },
        is_arrow: false,
        is_async: false,
        is_generator: false,
        is_expr_body: false,
    });
    let ctor = cx.new_function_js((*body).clone(), Some(ctor_env.clone()), c.name.clone(), None);
    let ctor_o = ctor.as_object().unwrap();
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
    let mut inst_acc: Vec<(HeapKey, JSValue, JSValue)> = Vec::new();
    let mut stat_acc: Vec<(HeapKey, JSValue, JSValue)> = Vec::new();
    for el in &c.elements {
        if !el.is_static && matches!(el.kind, ClassElementKind::Method(_)) && key_is(el, "constructor") {
            continue;
        }
        let target = if el.is_static { ctor_o } else { proto_o };
        let key = match &el.key {
            PropKey::Private(a) => HeapKey::Atom(private_atom(cx, a)),
            k => {
                let kv = obj_key_value(cx, ec, k)?;
                cx.to_property_key(kv)?
            }
        };
        match &el.kind {
            ClassElementKind::Method(m) => {
                let f = make_method(cx, ec, m, target);
                cx.define(target, key, Prop::data(f, PropFlags::HIDDEN));
            }
            ClassElementKind::Getter(m) => {
                let f = make_method(cx, ec, m, target);
                if el.is_static {
                    stat_acc.push((key, f, JSValue::Undefined));
                } else {
                    inst_acc.push((key, f, JSValue::Undefined));
                }
            }
            ClassElementKind::Setter(m) => {
                let f = make_method(cx, ec, m, target);
                if el.is_static {
                    stat_acc.push((key, JSValue::Undefined, f));
                } else {
                    inst_acc.push((key, JSValue::Undefined, f));
                }
            }
            ClassElementKind::Field(_) => {}
            ClassElementKind::StaticInit(b) => {
                let mut child = ec.clone();
                child.this = ctor.clone();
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
                let key = match &el.key {
                    PropKey::Private(a) => HeapKey::Atom(private_atom(cx, a)),
                    k => {
                        let kv = obj_key_value(cx, ec, k)?;
                        cx.to_property_key(kv)?
                    }
                };
                let v = match &f.init {
                    Some(e) => {
                        let mut child = ec.clone();
                        child.this = ctor.clone();
                        eval_expr(cx, &mut child, e)?
                    }
                    None => JSValue::Undefined,
                };
                cx.define(ctor_o, key, Prop::data(v, PropFlags::DEFAULT));
            }
            ClassElementKind::StaticInit(b) => {
                let mut child = ec.clone();
                child.this = ctor.clone();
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
            let init = f.init.clone().unwrap_or(Expr::Null(loc));
            out.push(Stmt::Expr {
                expr: Expr::Assign {
                    target: Box::new(AssignTarget::Member { obj: Box::new(Expr::This(loc)), prop, computed: false, optional: false, loc }),
                    op: AssignOp::Set,
                    value: Box::new(init),
                    loc,
                },
                loc,
            });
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

fn private_atom(cx: &mut Context, a: &Atom) -> Atom {
    let s = format!("#{}", a.as_str());
    cx.intern(&s)
}

fn private_get(cx: &mut Context, base: JSValue, name: &Atom) -> JsResult<JSValue> {
    let oo = cx.to_object(base)?;
    let a = private_atom(cx, name);
    let k = HeapKey::Atom(a);
    match cx.heap.own_prop(oo, &k) {
        Some(Prop::Data { value, .. }) => Ok(value.clone()),
        _ => Err(JsError::type_err(format!("Cannot read private member #{} from an object that does not have it", name.as_str()))),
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
    let strict = cx.strict;
    // sloppy-mode `this` boxes to the global object
    let this = if !strict && this.is_undefined() { cx.global_value() } else { this };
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
                v = eval_expr(cx, &mut pec, d)?;
            }
        }
        match &p.pattern {
            ParamPattern::Ident(a) => var_env.define(a, VarSlot { value: v, kind: SlotKind::Param, initialized: true }),
            ParamPattern::Destruct(pat) => {
                let mut pec = ExecCtx::new(var_env.clone(), this.clone());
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
                bind_pattern(cx, &mut pec, pat, ra, &var_env, BindMode::Param)?;
            }
        }
    }
    if !body.is_arrow {
        let arguments = cx.new_array_of(args.to_vec());
        var_env.define(&Atom::from("arguments"), VarSlot { value: arguments, kind: SlotKind::Var, initialized: true });
    }
    hoist_var_scope(cx, &body.body.stmts, &var_env);
    declare_let(&body.body.stmts, &var_env);
    let mut ec = ExecCtx::new(var_env, this.clone());
    ec.in_strict = strict;
    ec.cur_func = Some(func);
    ec.new_target = take_new_target(func);
    if body.is_expr_body {
        if let Some(Stmt::Expr { expr, .. }) = body.body.stmts.first() {
            return eval_expr(cx, &mut ec, expr);
        }
    }
    let mut result = JSValue::Undefined;
    for st in &body.body.stmts {
        match eval_stmt(cx, &mut ec, st) {
            Ok(v) => result = v,
            Err(JsError::Flow(Flow::Return(v))) => return Ok(v),
            Err(JsError::Flow(Flow::Break(_))) | Err(JsError::Flow(Flow::Continue(_))) => {
                return Err(JsError::type_err("Illegal break/continue in function body"))
            }
            Err(e) => return Err(e),
        }
    }
    Ok(result)
}

/// Location carried by a statement, for error reporting sites.
fn st_loc(st: &Stmt) -> crate::ast::Loc {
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
