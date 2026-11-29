//! Tree-walking evaluator over the frozen AST.
//!
//! Control flow travels as `Err(JsError::Flow(..))`; every boundary that can
//! absorb it (loops, `switch`, `try`, function entry) catches and interprets
//! it. Typed engine errors (`Type`/`Range`/`Reference`/`Syntax`) are upgraded
//! to real Error objects at the points where JS can observe them (`catch`,
//! and the `eval_program` boundary).
//!
//! Labels follow the ES shape: a `Labeled` statement owns its label and is
//! the only place that consumes a labeled `break`; loops absorb *unlabeled*
//! `break`/`continue` and pass labeled flows outward, so `break outer` skips
//! every loop beneath `outer` naturally.
//!
//! Documented gaps (pragmatic subset):
//! * generators / `await` / `for await` raise `TypeError` (no resumable frames).
//! * `FnBody` carries no strictness flag → function-level `"use strict"` falls
//!   back to `Context::strict`.
//! * `arguments` is a dense array, not the mapped arguments exotic.
//! * instance fields run *before* an explicit constructor body, not after the
//!   `super()` call inside it.
//! * `super(...)` against a *native* base constructs and copies own props
//!   onto `this` (JS bases call through normally).
//! * private names are instance props keyed `Atom("#name")`; `#x in obj` and
//!   brand checks are not implemented.
//! * `import()` evaluates the target script sloppy against the global object
//!   and returns a namespace snapshot (no live bindings, no module graph).

use crate::ast::{
    ArrayItem, AssignOp, AssignTarget, BinaryOp, Block, CallArg, CatchClause, ClassDecl,
    ClassElementKind, Expr, ExportDecl, ForInit, ForStmt, LogicalOp, MemberProp, ObjectProp,
    ObjectPropKind, ParamPattern, Pattern, PropKey, Stmt, SwitchCase, UnaryOp, VarKind,
    VarDeclarator,
};
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{
    FnBody, ObjectData, Prop, PropFlags, PropKey as HeapKey, PropMap, Shape, ObjKind, JSObject,
};
use crate::runtime::destructure::{
    bind_pattern, dense_elems, leftover, member_key, obj_key_value, rest_array, var_scope,
    BindMode,
};
use crate::runtime::{hoist_var_scope, make_function, Environment, ExecCtx, Flow, SlotKind, VarSlot};
use crate::value::{Atom, JSValue};
use std::cell::Cell;
use std::rc::Rc;

/// Short-circuit latch for optional chains: set when an optional member /
/// call bails on a nullish base, consumed by the next link of the chain or
/// cleared at the next statement boundary.
thread_local! {
    static CHAIN_BAIL: Cell<bool> = const { Cell::new(false) };
    /// `new.target` handed to the ctor body being entered, paired with the
    /// function object it belongs to.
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

// ——— statements ———

pub fn eval_stmt(cx: &mut Context, ec: &mut ExecCtx, st: &Stmt) -> JsResult<JSValue> {
    clear_bail();
    match st {
        Stmt::Expr { expr, .. } => {
            eval_expr(cx, ec, expr)?;
            Ok(JSValue::Undefined)
        }
        Stmt::Block(b) => eval_block(cx, ec, b),
        Stmt::Empty(_) | Stmt::Debugger(_) => Ok(JSValue::Undefined),
        Stmt::Var { decls, kind, .. } => eval_var(cx, ec, decls, *kind),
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
            let mut child = loop_child(ec);
            loop {
                if !Context::to_boolean(eval_expr(cx, &mut child, cond)?) {
                    break;
                }
                match eval_stmt(cx, &mut child, body) {
                    Ok(_) => {}
                    Err(JsError::Flow(f)) => match absorb_loop(&child, f)? {
                        LoopFlow::Break => break,
                        LoopFlow::Continue => {}
                    },
                    Err(e) => return Err(e),
                }
            }
            Ok(JSValue::Undefined)
        }
        Stmt::DoWhile { body, cond, .. } => {
            let mut child = loop_child(ec);
            loop {
                match eval_stmt(cx, &mut child, body) {
                    Ok(_) => {}
                    Err(JsError::Flow(f)) => match absorb_loop(&child, f)? {
                        LoopFlow::Break => break,
                        LoopFlow::Continue => {}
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
            let mut child = ec.clone();
            child.labels.push(Some(label.clone()));
            match eval_stmt(cx, &mut child, body) {
                Ok(v) => Ok(v),
                // unlabeled `break` also targets this label when the labeled
                // statement is not a loop (a loop absorbs it first)
                Err(JsError::Flow(Flow::Break(t))) if t.is_none() || &t == Some(label) => Ok(JSValue::Undefined),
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
                return Err(JsError::syntax("'with' is not allowed in strict mode", loc(st)));
            }
            let o = cx.to_object(eval_expr(cx, ec, obj)?)?;
            let mut child = ec.clone();
            child.env = Environment::with_scope(Some(ec.env.clone()), o);
            eval_stmt(cx, &mut child, body)
        }
        // static module syntax is linked by the module loader, not evaluated
        Stmt::Import { .. } | Stmt::Export { .. } => Ok(JSValue::Undefined),
    }
}

/// Run a block in a fresh lexical env: `let` bindings appear in TDZ,
/// `var`/function declarations hoist to the enclosing var scope.
fn eval_block(cx: &mut Context, ec: &mut ExecCtx, b: &Block) -> JsResult<JSValue> {
    let env = Environment::new(Some(ec.env.clone()), false);
    hoist_var_scope(cx, &b.stmts, &var_scope(&ec.env));
    declare_lexical(&b.stmts, &env);
    let mut child = ec.clone();
    child.env = env;
    run_seq(cx, &mut child, &b.stmts)
}

/// Evaluate statements in order, returning the last completion value.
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
        // `using` / `await using` behave as immutable bindings here
        VarKind::Const | VarKind::Using | VarKind::AwaitUsing => SlotKind::Const,
    }
}

/// Introduce `let` bindings uninitialized (TDZ) for a statement list.
///
/// `const` is deliberately *not* pre-declared: `Environment::define` refuses
/// to overwrite an existing `Const` slot, so a TDZ-held const could never be
/// initialized through the frozen spine API. Consts therefore bind directly at
/// their declaration site (a narrower TDZ window — documented gap).
fn declare_lexical(stmts: &[Stmt], env: &Rc<Environment>) {
    for st in stmts {
        if let Stmt::Var { decls, kind, .. } = st {
            if *kind != VarKind::Let {
                continue;
            }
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

/// Bind an [`AssignTarget`] in declaration context (`env` receives the slots).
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
}

/// Child context for a loop body: inherits labels so labeled flows can reach
/// out to owners further up.
fn loop_child(ec: &ExecCtx) -> ExecCtx {
    ec.clone()
}

/// Does this loop sit under a visible label (`break outer` must skip it)?
fn label_visible(ec: &ExecCtx, name: &Atom) -> bool {
    ec.labels.iter().any(|l| l.as_ref() == Some(name))
}

/// Absorb an *unlabeled* break/continue at a loop boundary. A flow addressed
/// to a visible outer label bubbles untouched; an unresolvable label bubbles
/// too (turning into a `TypeError` at function entry / script boundary).
fn absorb_loop(ec: &ExecCtx, f: Flow) -> JsResult<LoopFlow> {
    match f {
        Flow::Break(None) => Ok(LoopFlow::Break),
        Flow::Continue(None) => Ok(LoopFlow::Continue),
        Flow::Break(Some(n)) | Flow::Continue(Some(n)) if label_visible(ec, &n) => Err(JsError::Flow(f)),
        Flow::Break(Some(n)) | Flow::Continue(Some(n)) => Err(JsError::Flow(f)),
        other => Err(JsError::Flow(other)),
    }
}

/// Outcome of a protected statement region (try / finally / function body).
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

fn flow_of(c: Completion) -> Option<JsError> {
    match c {
        Completion::Done(_) => None,
        Completion::Throw(v) => Some(JsError::Flow(Flow::Throw(v))),
        Completion::Brk(l) => Some(JsError::Flow(Flow::Break(l))),
        Completion::Cont(l) => Some(JsError::Flow(Flow::Continue(l))),
        Completion::Ret(v) => Some(JsError::Flow(Flow::Return(v))),
    }
}

/// Upgrade a typed engine error into a real Error object once JS observes it.
fn upgraded(e: JsError, cx: &mut Context) -> JSValue {
    match e.kind_message() {
        Some((kind, msg)) => cx.new_error(kind, &msg),
        None => e.thrown_value(),
    }
}

fn eval_for(cx: &mut Context, ec: &mut ExecCtx, f: &ForStmt) -> JsResult<JSValue> {
    if f.is_await {
        return Err(JsError::type_err("generators/async unsupported"));
    }
    if let Some((target, iter_expr)) = &f.enumerate {
        return if f.is_of { eval_for_of(cx, ec, target, iter_expr) } else { eval_for_in(cx, ec, target, iter_expr) };
    }
    // classic three-part for
    let lexical = match &f.init {
        Some(ForInit::Var { kind, decls }) if *kind != VarKind::Var => Some(kind_slot(*kind)),
        _ => None,
    };
    let head_names: Vec<Atom> = match &f.init {
        Some(ForInit::Var { decls, .. }) => decls.iter().flat_map(|d| crate::runtime::bind_names(&d.target)).collect(),
        _ => Vec::new(),
    };
    let base = match &f.init {
        Some(ForInit::Var { decls, kind }) => {
            if lexical.is_some() {
                // lexical head: a fresh scope for the whole loop, seeded by the
                // initializers; iterations get per-iteration copies
                let init_env = Environment::new(Some(ec.env.clone()), false);
                for d in decls {
                    let v = match &d.init {
                        Some(e) => eval_expr(cx, ec, e)?,
                        None => JSValue::Undefined,
                    };
                    bind_target(cx, ec, &d.target, v, &init_env, BindMode::Declare(kind_slot(*kind)))?;
                }
                init_env
            } else {
                eval_var(cx, ec, decls, *kind)?;
                ec.env.clone()
            }
        }
        Some(ForInit::Expr(e)) => {
            eval_expr(cx, ec, e)?;
            ec.env.clone()
        }
        None => ec.env.clone(),
    };
    let mut prev = base.clone();
    loop {
        let mut child = loop_child(ec);
        child.env = if lexical.is_some() {
            carry_head(cx, &base, &prev, &head_names)
        } else {
            prev.clone()
        };
        if let Some(t) = &f.test {
            if !Context::to_boolean(eval_expr(cx, &mut child, t)?) {
                break;
            }
        }
        match eval_stmt(cx, &mut child, &f.body) {
            Ok(_) => {}
            Err(JsError::Flow(fl)) => match absorb_loop(&child, fl)? {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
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

/// Copy the loop-head bindings' current values into a fresh child of `base`
/// (spec's CreatePerIterationEnvironment for `for (let i …)`).
fn carry_head(cx: &mut Context, base: &Rc<Environment>, prev: &Rc<Environment>, names: &[Atom]) -> Rc<Environment> {
    let fresh = Environment::new(Some(base.clone()), false);
    for n in names {
        if let Ok(v) = prev.get(cx, n) {
            fresh.define(n, VarSlot { value: v, kind: SlotKind::Let, initialized: true });
        }
    }
    fresh
}

fn eval_for_of(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, iter_expr: &Expr) -> JsResult<JSValue> {
    let src = eval_expr(cx, ec, iter_expr)?;
    let it = cx.get_iterator(src)?;
    run_enumeration(cx, ec, target, Some(it), None)
}

fn eval_for_in(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, obj_expr: &Expr) -> JsResult<JSValue> {
    let v = eval_expr(cx, ec, obj_expr)?;
    if v.is_undefined() || v.is_null() {
        return Ok(JSValue::Undefined);
    }
    let o = cx.to_object(v)?;
    let keys = cx.for_in_keys(o);
    run_enumeration(cx, ec, target, None, Some(keys))
}

/// Shared for-in / for-of driver. `lexical` is inferred from scope presence:
/// the AST does not carry a [`VarKind`] for enumeration heads, so a head name
/// that is not already bound must be a fresh `let` declaration (which then
/// gets per-iteration copies); otherwise the head assigns to what exists.
fn run_enumeration(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, it: Option<JSObject>, keys: Option<Vec<JSValue>>) -> JsResult<JSValue> {
    let names = crate::runtime::bind_names(target);
    let lexical = !matches!(target, AssignTarget::Member { .. }) && names.iter().any(|n| !ec.env.has(n));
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
                None => return Ok(JSValue::Undefined),
            }
        } else {
            match it {
                Some(o) => match cx.iter_step(o)? {
                    Some(v) => v,
                    None => return Ok(JSValue::Undefined),
                },
                None => return Ok(JSValue::Undefined),
            }
        };
        let mut child = loop_child(ec);
        child.env = if lexical {
            carry_head(cx, &base, &prev, &names)
        } else {
            prev.clone()
        };
        bind_head_value(cx, &mut child, target, v, lexical)?;
        match eval_stmt(cx, &mut child, &f_body_placeholder()) {
            Ok(_) => {}
            Err(JsError::Flow(fl)) => match absorb_loop(&child, fl)? {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
            },
            Err(e) => return Err(e),
        }
        prev = child.env.clone();
    }
    Ok(JSValue::Undefined)
}

fn f_body_placeholder() -> &'static Stmt {
    &Stmt::Empty(crate::ast::Loc::UNKNOWN)
}

/// Bind a loop head / catch head value into the iteration env.
fn bind_head_value(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, v: JSValue, lexical: bool) -> JsResult<()> {
    if lexical {
        return bind_target(cx, ec, target, v, &ec.env, BindMode::Declare(SlotKind::Let));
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
    let env = Environment::new(Some(ec.env.clone()), false);
    for c in cases {
        declare_lexical(&c.body, &env);
    }
    // scan: first loose match wins, else the default clause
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
    let mut it = first;
    while it < cases.len() {
        match run_seq(cx, &mut child, &cases[it].body) {
            Ok(_) => {}
            Err(JsError::Flow(f)) => match absorb_loop(&child, f)? {
                LoopFlow::Break => break,
                LoopFlow::Continue => {}
            },
            Err(e) => return Err(e),
        }
        it += 1;
    }
    Ok(JSValue::Undefined)
}

// ——— try / catch / finally ———

fn eval_try(cx: &mut Context, ec: &mut ExecCtx, body: &Block, catch: Option<&CatchClause>, finally: Option<&Block>) -> JsResult<JSValue> {
    let mut outcome = completion_of(eval_block(cx, ec, body), cx);
    // only a thrown value enters `catch`; break/continue/return pass through
    if let Completion::Throw(v) = outcome {
        match catch {
            Some(c) => {
                let env = Environment::new(Some(ec.env.clone()), false);
                let mut child = ec.clone();
                child.env = env.clone();
                if let Some(t) = &c.target {
                    bind_target(cx, &mut child, t, v, &env, BindMode::Declare(SlotKind::Catch))?;
                }
                declare_lexical(&c.body.stmts, &env);
                outcome = completion_of(run_seq(cx, &mut child, &c.body.stmts), cx);
            }
            None => outcome = Completion::Throw(v),
        }
    }
    if let Some(f) = finally {
        // finally always runs, and its own completion wins
        let mut child = ec.clone();
        child.env = Environment::new(Some(ec.env.clone()), false);
        hoist_var_scope(cx, &f.stmts, &var_scope(&child.env));
        let f_out = completion_of(run_seq(cx, &mut child, &f.stmts), cx);
        if !matches!(f_out, Completion::Done(_)) {
            outcome = f_out;
        }
    }
    match flow_of(outcome) {
        Some(e) => Err(e),
        None => match outcome {
            Completion::Done(v) => Ok(v),
            _ => Ok(JSValue::Undefined),
        },
    }
}

// ——— expressions ———

pub fn eval_expr(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    match e {
        Expr::Bool(b, _) => Ok(JSValue::from(*b)),
        Expr::Number(n, _) => Ok(JSValue::Number(*n)),
        Expr::Str(s, _) => Ok(JSValue::Str(s.clone())),
        Expr::Null(_) => Ok(JSValue::Null),
        Expr::Ident(a, _) => ec.env.get(cx, a),
        Expr::This(_) => Ok(ec.this.clone()),
        // `super` alone: the base constructor bound by a derived class ctor env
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
            if *op == BinaryOp::In || *op == BinaryOp::InstanceOf {
                // rhs must not be evaluated before lhs errors on bail chains
            }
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
        Expr::Call { callee, args, optional } => eval_call(cx, ec, callee, args, *optional),
        Expr::New { callee, args, .. } => {
            let ctor = eval_expr(cx, ec, callee)?;
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            let co = ctor.as_object().ok_or_else(|| JsError::type_err(format!("{} is not a constructor", cx.typeof_value(ctor))))?;
            if !cx.is_ctor(co) {
                return Err(JsError::type_err(format!("{} is not a constructor", cx.typeof_value(ctor))));
            }
            let argv = eval_args(cx, ec, args)?;
            NEW_TARGETS.with(|s| s.borrow_mut().push((co, ctor.clone())));
            let r = cx.construct(ctor.clone(), &argv, Some(ctor.clone()));
            // pop ours if the callee did not consume it (native ctors)
            NEW_TARGETS.with(|s| {
                let mut v = s.borrow_mut();
                if v.last().map(|(f, _)| *f == co).unwrap_or(false) {
                    v.pop();
                }
            });
            r
        }
        Expr::Member { obj, prop, computed: _, optional } => {
            if take_bail() {
                return Ok(JSValue::Undefined);
            }
            // `super.x` / `super[k]`: search the home object's prototype, receiver = this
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
        Expr::Template { parts, exprs, tag } => eval_template(cx, ec, parts, exprs, tag.as_deref()),
        Expr::RegExp { pattern, flags, loc } => compile_regexp(cx, pattern, flags, *loc),
        Expr::Arrow(def, _) => {
            let body = Rc::new(FnBody {
                params: def.params.clone(),
                body: def.body.clone(),
                is_arrow: true,
                is_async: def.is_async,
                is_generator: def.is_generator,
                is_expr_body: def.is_expr_body,
            });
            Ok(cx.new_function_js((*body).clone(), Some(ec.env.clone()), def.name.clone(), Some(ec.this.clone())))
        }
        Expr::Function(def, _) => Ok(make_function(cx, def, ec.env.clone())),
        Expr::Class(c, _) => eval_class(cx, ec, c),
        Expr::Yield { .. } | Expr::Await(..) => Err(JsError::type_err("generators/async unsupported")),
        Expr::ImportCall(spec, _) => eval_import_call(cx, ec, spec),
    }
}

// ——— literals ———

fn eval_array_literal(cx: &mut Context, ec: &mut ExecCtx, items: &[ArrayItem]) -> JsResult<JSValue> {
    let mut elems: Vec<JSValue> = Vec::with_capacity(items.len());
    for it in items {
        match it {
            ArrayItem::Expr(e) => elems.push(eval_expr(cx, ec, e)?),
            ArrayItem::Hole => elems.push(JSValue::Undefined),
            ArrayItem::Spread(e) => {
                let v = eval_expr(cx, ec, e)?;
                push_iter(cx, v, &mut elems)?;
            }
        }
    }
    Ok(cx.new_array_of(elems))
}

/// Drain `v`'s iterator onto `out` (spread).
fn push_iter(cx: &mut Context, v: JSValue, out: &mut Vec<JSValue>) -> JsResult<()> {
    let mut it = cx.get_iterator(v)?;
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
    // getters/setters for one key merge into a single accessor pair
    let mut acc: Vec<(HeapKey, JSValue, JSValue)> = Vec::new();
    for p in props {
        match &p.kind {
            ObjectPropKind::Shorthand(a) => {
                let v = ec.env.get(cx, a)?;
                cx.define(oo, HeapKey::Atom(cx.intern_rc(a.0.clone())), Prop::data(v, PropFlags::DEFAULT));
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
                // enumerable own props only (own_keys filters enumerability)
                for k in cx.own_keys(so) {
                    let hk = cx.to_property_key(k.clone())?;
                    let val = cx.get(JSValue::Object(so), k)?;
                    cx.define(oo, hk, Prop::data(val, PropFlags::DEFAULT));
                }
            }
            ObjectPropKind::Getter(def) => {
                let hk = cx.to_property_key(obj_key_value(cx, ec, &p.key)?)?;
                acc.push((hk, make_method(cx, ec, def, oo), JSValue::Undefined));
            }
            ObjectPropKind::Setter(def) => {
                let hk = cx.to_property_key(obj_key_value(cx, ec, &p.key)?)?;
                acc.push((hk, JSValue::Undefined, make_method(cx, ec, def, oo)));
            }
            ObjectPropKind::Method(def) => {
                let hk = cx.to_property_key(obj_key_value(cx, ec, &p.key)?)?;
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

/// Build a function value for a method/accessor: defining env from `ec`,
/// `home` recorded so `super.x` resolves against the object's prototype.
fn make_method(cx: &mut Context, ec: &ExecCtx, def: &crate::ast::FunctionDef, home: JSObject) -> JSValue {
    let body = Rc::new(FnBody {
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: def.is_arrow,
        is_async: def.is_async,
        is_generator: def.is_generator,
        is_expr_body: def.is_expr_body,
    });
    let f = cx.new_function_js((*body).clone(), Some(ec.env.clone()), def.name.clone(), None);
    if let Some(fo) = f.as_object() {
        if let Some(ObjectData::Function { func, .. }) = cx.heap.get_mut(fo) {
            func.home = Some(home);
        }
    }
    f
}

// ——— unary / update ———

fn eval_unary(cx: &mut Context, ec: &mut ExecCtx, op: UnaryOp, arg: &Expr, loc: crate::ast::Loc) -> JsResult<JSValue> {
    match op {
        UnaryOp::TypeOf => {
            // an undeclared name reports "undefined" instead of throwing; a
            // declared-but-TDZ name still throws (spec)
            if let Expr::Ident(a, _) = arg {
                if !ec.env.has(a) {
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
                    Some(o) => Ok(JSValue::from(cx.delete(o, key, ec.in_strict)?)),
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
        UnaryOp::Not => Ok(JSValue::from(!Context::to_boolean(eval_expr(cx, ec, arg)?))),
        UnaryOp::BNot => Ok(JSValue::int(!crate::number::to_int32(cx.to_number(eval_expr(cx, ec, arg)?)?))),
        UnaryOp::Neg => Ok(JSValue::number(-cx.to_number(eval_expr(cx, ec, arg)?)?)),
        UnaryOp::Pos => Ok(JSValue::number(cx.to_number(eval_expr(cx, ec, arg)?)?)),
    }
}

fn eval_update(cx: &mut Context, ec: &mut ExecCtx, prefix: bool, inc: bool, arg: &Expr) -> JsResult<JSValue> {
    let delta = if inc { 1.0 } else { -1.0 };
    match arg {
        Expr::Ident(a, _) => {
            let old = cx.to_number(ec.env.get(cx, a)?)?;
            let new = old + delta;
            ec.env.set(cx, a, JSValue::number(new), ec.in_strict)?;
            Ok(JSValue::number(if prefix { new } else { old }))
        }
        Expr::Member { obj, prop, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            let key = member_key(cx, ec, prop)?;
            let old = cx.to_number(cx.get(base.clone(), key.clone())?)?;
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
            let lp = cx.to_primitive(l, crate::runtime::PreferredType::Default)?;
            let rp = cx.to_primitive(r, crate::runtime::PreferredType::Default)?;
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
        BinaryOp::Seq => Ok(JSValue::from(strict_eq(cx, &l, &r)?)),
        BinaryOp::SNe => Ok(JSValue::from(!strict_eq(cx, &l, &r)?)),
        BinaryOp::Shl => int_op(cx, l, r, |a, b| (crate::number::to_int32(a) << (crate::number::to_uint32(b) & 31)) as i32 as f64),
        BinaryOp::Shr => int_op(cx, l, r, |a, b| crate::number::to_int32(a) >> (crate::number::to_uint32(b) & 31) as f64),
        BinaryOp::Ushr => int_op(cx, l, r, |a, b| crate::number::to_uint32(a) >> (crate::number::to_uint32(b) & 31) as f64),
        BinaryOp::BitAnd => int_op(cx, l, r, |a, b| (crate::number::to_int32(a) & crate::number::to_int32(b)) as f64),
        BinaryOp::BitOr => int_op(cx, l, r, |a, b| (crate::number::to_int32(a) | crate::number::to_int32(b)) as f64),
        BinaryOp::BitXor => int_op(cx, l, r, |a, b| (crate::number::to_int32(a) ^ crate::number::to_int32(b)) as f64),
        BinaryOp::In => cx.has(r, l).map(JSValue::from),
        BinaryOp::InstanceOf => cx.instance_of(l, r).map(JSValue::from),
    }
}

#[inline]
fn num(cx: &mut Context, l: JSValue, r: JSValue, f: impl Fn(f64, f64) -> f64) -> JsResult<JSValue> {
    let a = cx.to_number(l)?;
    let b = cx.to_number(r)?;
    Ok(JSValue::number(f(a, b)))
}

#[inline]
fn int_op(cx: &mut Context, l: JSValue, r: JSValue, f: impl Fn(f64, f64) -> f64) -> JsResult<JSValue> {
    num(cx, l, r, f)
}

enum RelCmp {
    Lt,
    Le,
    Gt,
    Ge,
}

fn relational(cx: &mut Context, l: JSValue, r: JSValue, c: RelCmp) -> JsResult<JSValue> {
    let lp = cx.to_primitive(l, crate::runtime::PreferredType::Number)?;
    let rp = cx.to_primitive(r, crate::runtime::PreferredType::Number)?;
    // both strings: lexicographic over UTF-16 code units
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

/// `==` coercion table (undefined/null fold true, bool→number, objects →
/// toPrimitive, string↔number numeric compare).
fn loose_eq(cx: &mut Context, l: &JSValue, r: &JSValue) -> JsResult<bool> {
    if l.is_object() {
        let p = cx.to_primitive(l.clone(), crate::runtime::PreferredType::Default)?;
        return loose_eq(cx, &p, r);
    }
    if r.is_object() {
        let p = cx.to_primitive(r.clone(), crate::runtime::PreferredType::Default)?;
        return loose_eq(cx, l, &p);
    }
    match (l, r) {
        (JSValue::Undefined, JSValue::Undefined | JSValue::Null)
        | (JSValue::Null, JSValue::Undefined | JSValue::Null) => Ok(true),
        (JSValue::Undefined, _) | (JSValue::Null, _) => Ok(false),
        (_, JSValue::Undefined | JSValue::Null) => Ok(false),
        (JSValue::Bool(_), _) => {
            let n = cx.to_number(l.clone())?;
            loose_eq(cx, &JSValue::number(n), r)
        }
        (_, JSValue::Bool(_)) => {
            let n = cx.to_number(r.clone())?;
            loose_eq(cx, l, &JSValue::number(n))
        }
        (JSValue::Symbol(_), _) | (_, JSValue::Symbol(_)) => Ok(JSValue::strict_eq_prim(l, r)),
        (JSValue::Number(a), JSValue::Number(b)) => Ok(a == b),
        (JSValue::Number(_), JSValue::Str(_)) | (JSValue::Str(_), JSValue::Number(_)) => {
            let a = cx.to_number(l.clone())?;
            let b = cx.to_number(r.clone())?;
            Ok(a == b)
        }
        (JSValue::Str(a), JSValue::Str(b)) => Ok(a == b),
        _ => Ok(false),
    }
}

/// `===`: primitives direct, objects/symbols by identity.
fn strict_eq(cx: &mut Context, l: &JSValue, r: &JSValue) -> JsResult<bool> {
    Ok(match (l, r) {
        (JSValue::Object(a), JSValue::Object(b)) => a == b,
        (JSValue::Symbol(a), JSValue::Symbol(b)) => a == b,
        (JSValue::Object(_), _) | (_, JSValue::Object(_)) => false,
        _ => JSValue::strict_eq_prim(l, r),
    })
}

// ——— assignment ———

fn eval_assign(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, op: AssignOp, value: &Expr) -> JsResult<JSValue> {
    // logical assignment: short-circuit before the rhs is evaluated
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
        AssignTarget::Pattern(..) => Err(JsError::syntax("Destructuring target has no value", crate::ast::Loc::UNKNOWN)),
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
            cx.set(base, key, v, ec.in_strict)
        }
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
                push_iter(cx, v, &mut out)?;
            }
        }
    }
    Ok(out)
}

fn eval_call(cx: &mut Context, ec: &mut ExecCtx, callee: &Expr, args: &[CallArg], optional: bool) -> JsResult<JSValue> {
    if matches!(callee, Expr::Super(_)) {
        return eval_super_call(cx, ec, args);
    }
    if take_bail() {
        return Ok(JSValue::Undefined);
    }
    // method call: `obj.m()` — receiver is obj; plain `f()` → this=undefined
    let mut this = JSValue::Undefined;
    let f = match callee {
        Expr::Member { obj, prop, optional: mo, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            if matches!(**obj, Expr::Super(_)) {
                this = ec.this.clone();
                super_member_get(cx, ec, prop)?
            } else {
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
                    _ => cx.get(base, member_key(cx, ec, prop)?)?,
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

/// `super.m` / `super[k]`: OrdinaryGet on the home object's prototype with
/// the current `this` as receiver.
fn super_member_get(cx: &mut Context, ec: &ExecCtx, prop: &MemberProp) -> JsResult<JSValue> {
    let home = home_of(cx, ec)?;
    let proto = cx.heap.proto_of(home).flatten().ok_or_else(|| JsError::type_err("'super' has no prototype"))?;
    match prop {
        MemberProp::Private(a) => private_get(cx, JSValue::Object(proto), a),
        _ => {
            let key = member_key(cx, &mut ec.clone(), prop)?;
            cx.get(JSValue::Object(proto), key).or_else(|_| cx.get(ec.this.clone(), key))
        }
    }
}

/// Run `super(...)`: the base constructor on our allocated `this`.
fn eval_super_call(cx: &mut Context, ec: &mut ExecCtx, args: &[CallArg]) -> JsResult<JSValue> {
    let argv = eval_args(cx, ec, args)?;
    let base = ec.env.get(cx, &Atom::from("super"))?;
    let bo = base.as_object().ok_or_else(|| JsError::type_err("Class has no base constructor"))?;
    if cx.is_ctor(bo) && !matches!(cx.heap.get(bo), Some(ObjectData::Function { func, .. }) if matches!(func.flavor, crate::object::FnFlavor::Js(_))) {
        // native base: construct, then adopt its own properties onto `this`
        let nt = ec.new_target.clone();
        let made = cx.construct(base.clone(), &argv, if nt.is_undefined() { None } else { Some(nt) })?;
        let mo = made.as_object().unwrap();
        let this_o = cx.to_object(ec.this.clone())?;
        for k in cx.own_property_names(mo) {
            let hk = cx.to_property_key(k.clone())?;
            if let Some(p) = cx.heap.own_prop(mo, &hk).cloned() {
                cx.define(this_o, hk, p);
            }
        }
        return Ok(JSValue::Undefined);
    }
    cx.call(base, ec.this.clone(), &argv)?;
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
        // tagged template: f`...` → f(["s0",...], v0, ...)
        let strs = cx.new_array_of(parts.iter().map(|p| JSValue::Str(p.clone())).collect());
        let so = strs.as_object().unwrap();
        let raw = cx.new_array_of(parts.iter().map(|p| JSValue::Str(p.clone())).collect());
        cx.define(so, HeapKey::Atom(cx.intern("raw")), Prop::data(raw, PropFlags::READ_ONLY));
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
    Ok(JSValue::Object(cx.heap.alloc(ObjectData::RegExp {
        shape: Shape::new(ObjKind::RegExp, Atom::from("RegExp")),
        proto: Some(cx.realm().regexp_proto),
        props: PropMap::new(),
        source: Rc::from(pattern),
        flags: Rc::from(flags),
        re: Some(Rc::new(re)),
    })))
}

/// Dynamic `import(spec)`: read the file next to the running script, parse
/// and run it sloppy against the global, then snapshot its globals (or its
/// explicit exports) into a plain namespace object.
fn eval_import_call(cx: &mut Context, ec: &mut ExecCtx, spec: &Expr) -> JsResult<JSValue> {
    let spec_s = cx.to_string(eval_expr(cx, ec, spec)?)?;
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
            let mut seec = ExecCtx::new(env.clone(), cx.global_value());
            seec.in_strict = prog.strict || cx.strict;
            for st in &prog.stmts {
                if let Err(e) = eval_stmt(cx, &mut seec, st) {
                    cx.filename = saved;
                    return Err(e);
                }
            }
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
                    ExportDecl::Func(f) => f.name.clone().map(|n| (n.clone(), n)).into_iter().collect(),
                    ExportDecl::Class(c) => c.name.clone().map(|n| (n.clone(), n)).into_iter().collect(),
                    ExportDecl::DefaultExpr(_) | ExportDecl::All { .. } => Vec::new(),
                })
                .collect();
            if exports.is_empty() {
                // sloppy script: snapshot the globals it ran under
                let g = cx.realm().global;
                for k in cx.own_keys(g) {
                    let hk = cx.to_property_key(k.clone())?;
                    let v = cx.get(JSValue::Object(g), k)?;
                    cx.define(nso, hk, Prop::data(v, PropFlags::DEFAULT));
                }
            } else {
                for (local, exported) in exports {
                    let v = seec.env.get(cx, &local).unwrap_or(JSValue::Undefined);
                    let hk = cx.to_property_key(JSValue::Str(exported.0))?;
                    cx.define(nso, hk, Prop::data(v, PropFlags::DEFAULT));
                }
            }
            Ok(ns)
        }
        Err(e) => Err(e),
    };
    cx.filename = saved;
    r
}

// ——— classes ———

/// Build a class: a real JS constructor whose body initialises instance fields
/// (and forwards `super(...$args)` when there is no explicit constructor),
/// methods on `.prototype`, statics and static fields on the constructor,
/// private names as hidden `#name` properties.
fn eval_class(cx: &mut Context, ec: &mut ExecCtx, c: &ClassDecl) -> JsResult<JSValue> {
    let loc = c.loc;
    let mut super_v = JSValue::Undefined;
    if let Some(sc) = &c.super_class {
        super_v = eval_expr(cx, ec, sc)?;
        if !super_v.is_undefined() && !super_v.is_object() {
            return Err(JsError::type_err("Class extends value is not a constructor or null"));
        }
    }
    let ctor_def = c.elements.iter().find(|el| !el.is_static && matches!(el.kind, ClassElementKind::Method(_)) && key_is(el, "constructor"));
    let fields: Vec<&crate::ast::ClassElement> = c.elements.iter().filter(|el| !el.is_static && matches!(el.kind, ClassElementKind::Field(_))).collect();
    // instance fields: `this.k = init`
    let field_stmts: Vec<Stmt> = fields
        .iter()
        .map(|el| {
            let prop = member_prop_of(cx, ec, &el.key)?;
            let init = match &el.kind {
                ClassElementKind::Field(f) => f.init.clone().unwrap_or(Expr::Null(loc)),
                _ => Expr::Null(loc),
            };
            Ok(Stmt::Expr {
                expr: Expr::Assign {
                    target: Box::new(AssignTarget::Member { obj: Box::new(Expr::This(loc)), prop, computed: false, optional: false, loc }),
                    op: AssignOp::Set,
                    value: Box::new(init),
                    loc,
                },
                loc,
            })
        })
        .collect::<JsResult<Vec<_>>>()?;
    let params: Vec<crate::ast::FormalParam> = match ctor_def {
        Some(el) => match &el.kind {
            ClassElementKind::Method(m) => m.params.clone(),
            _ => Vec::new(),
        },
        None => vec![crate::ast::FormalParam { pattern: ParamPattern::Ident(Atom::from("$args")), default: None, rest: true }],
    };
    let mut ctor_body: Vec<Stmt> = Vec::new();
    if super_v.is_object() {
        if ctor_def.is_none() {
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
        ctor_body.extend(field_stmts);
    } else {
        ctor_body.extend(field_stmts);
    }
    if let Some(el) = ctor_def {
        if let ClassElementKind::Method(m) = &el.kind {
            ctor_body.extend(m.body.stmts.clone());
        }
    }
    // ctor env: defines `super` and the class name for recursion / super calls
    let ctor_env = Environment::new(Some(ec.env.clone()), false);
    if super_v.is_object() {
        ctor_env.define(&Atom::from("super"), VarSlot { value: super_v.clone(), kind: SlotKind::Const, initialized: true });
    }
    if let Some(n) = &c.name {
        ctor_env.define(n, VarSlot { value: JSValue::Undefined, kind: SlotKind::Const, initialized: false });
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
    // prototype chain for `extends`
    if let Some(bo) = super_v.as_object() {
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
    // methods / accessors / private methods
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
            k => cx.to_property_key(obj_key_value(cx, ec, k)?)?,
        };
        match &el.kind {
            ClassElementKind::Method(m) => {
                let f = make_method(cx, ec, m, target);
                cx.define(target, key, Prop::data(f, PropFlags::HIDDEN));
            }
            ClassElementKind::Getter(m) => {
                let acc = if el.is_static { &mut stat_acc } else { &mut inst_acc };
                acc.push((key, make_method(cx, ec, m, target), JSValue::Undefined));
            }
            ClassElementKind::Setter(m) => {
                let acc = if el.is_static { &mut stat_acc } else { &mut inst_acc };
                acc.push((key, JSValue::Undefined, make_method(cx, ec, m, target)));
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
    // static fields evaluate now, with `this` = the constructor
    for el in &c.elements {
        if !el.is_static {
            continue;
        }
        if let ClassElementKind::Field(f) = &el.kind {
            let key = match &el.key {
                PropKey::Private(a) => HeapKey::Atom(private_atom(cx, a)),
                k => cx.to_property_key(obj_key_value(cx, ec, k)?)?,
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
    }
    Ok(ctor)
}

fn key_is(el: &crate::ast::ClassElement, name: &str) -> bool {
    match &el.key {
        PropKey::Ident(a) => a.as_str() == name,
        PropKey::Str(s) => s.as_ref() == name,
        _ => false,
    }
}

fn member_prop_of(cx: &mut Context, ec: &mut ExecCtx, k: &PropKey) -> JsResult<MemberProp> {
    match k {
        PropKey::Ident(a) => Ok(MemberProp::Ident(a.clone())),
        PropKey::Private(a) => Ok(MemberProp::Private(a.clone())),
        PropKey::Str(s) => Ok(MemberProp::Expr(Box::new(Expr::Str(s.clone(), crate::ast::Loc::UNKNOWN)))),
        PropKey::Num(n) => Ok(MemberProp::Expr(Box::new(Expr::Number(*n, crate::ast::Loc::UNKNOWN)))),
        PropKey::Computed(e) => Ok(MemberProp::Expr(Box::new(e.clone()))),
    }
}

fn private_atom(cx: &mut Context, a: &Atom) -> Atom {
    cx.intern(&format!("#{a}"))
}

fn private_get(cx: &mut Context, base: JSValue, name: &Atom) -> JsResult<JSValue> {
    let oo = cx.to_object(base)?;
    let k = HeapKey::Atom(private_atom(cx, name));
    match cx.heap.own_prop(oo, &k) {
        Some(Prop::Data { value, .. }) => Ok(value.clone()),
        _ => Err(JsError::type_err(format!("Cannot read private member #{} from an object that does not have it", name.as_str()))),
    }
}

// ——— function invocation ———

/// Invoke a JS function: a fresh var scope over the closure env, positional
/// parameters bound left-to-right with defaults and trailing rest, an
/// `arguments` binding for non-arrows, body hoisting, then the body with
/// `return` absorbed and stray `break`/`continue` rejected.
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
    let this = if !strict && this.is_undefined() { cx.global_value() } else { this.clone() };
    let peek_ec = || ExecCtx::new(var_env.clone(), this.clone());
    let mut rest_at: Option<usize> = None;
    for (i, p) in body.params.iter().enumerate() {
        if p.rest {
            rest_at = Some(i);
            break;
        }
        let mut v = args.get(i).cloned().unwrap_or(JSValue::Undefined);
        // default applies when the incoming arg is undefined (or absent)
        if v.is_undefined() {
            if let Some(d) = &p.default {
                v = eval_expr(cx, &mut peek_ec(), d)?;
            }
        }
        match &p.pattern {
            ParamPattern::Ident(a) => var_env.define(a, VarSlot { value: v, kind: SlotKind::Param, initialized: true }),
            ParamPattern::Destruct(pat) => bind_pattern(cx, &mut peek_ec(), pat, v, &var_env, BindMode::Param)?,
        }
    }
    if let Some(i) = rest_at {
        let ra = rest_array(cx, args, i);
        match &body.params[i].pattern {
            ParamPattern::Ident(a) => var_env.define(a, VarSlot { value: ra, kind: SlotKind::Param, initialized: true }),
            ParamPattern::Destruct(pat) => bind_pattern(cx, &mut peek_ec(), pat, ra, &var_env, BindMode::Param)?,
        }
    }
    if !body.is_arrow {
        var_env.define(&Atom::from("arguments"), VarSlot { value: cx.new_array_of(args.to_vec()), kind: SlotKind::Var, initialized: true });
    }
    hoist_var_scope(cx, &body.body.stmts, &var_env);
    let mut ec = ExecCtx::new(var_env.clone(), this.clone());
    ec.in_strict = strict;
    ec.cur_func = Some(func);
    ec.new_target = take_new_target(cx, func);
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

fn take_new_target(cx: &Context, func: JSObject) -> JSValue {
    NEW_TARGETS.with(|s| {
        let mut v = s.borrow_mut();
        match v.last() {
            Some((f, _)) if *f == func => v.pop().map(|(_, nt)| nt).unwrap_or(JSValue::Undefined),
            _ => JSValue::Undefined,
        }
    })
}

/// Location of a statement's `loc` field (for the few sites that report one).
fn loc(st: &Stmt) -> crate::ast::Loc {
    use crate::ast::Loc;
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

#[allow(dead_code)]
fn _unused(
    _: &ExecCtx,
    _: Dense,
    _: &ForStmt,
) {
    // marker: keeps the destructure imports honest in rustdoc builds
    let _: Option<fn(&mut Context, JSValue) -> Option<Vec<JSValue>>> = Some(dense_elems);
    let _: Option<fn(&mut Context, JSObject, &[HeapKey]) -> JSValue> = Some(leftover);

    enum Dense {}
}
