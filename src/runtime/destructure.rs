//! Destructuring: binding and assignment of patterns.
//!
//! Two entry families:
//!   * [`bind_pattern`] — first-class [`Pattern`] values (`let`/`const`/`var`
//!     declarations, `catch`, `for` heads), binding leaves into an
//!     [`Environment`] or, in [`BindMode::Assign`], writing through the
//!     `ec.env` chain.
//!   * [`bind_expr_target`] — nested targets the parser encodes as ordinary
//!     [`Expr`] object/array literals (`ObjectPatProp.value`, spread-rest
//!     leaves) or `target = default` pairs.
//!
//! ES ordering rules honored here: the property/element value is fetched
//! first, then a default is evaluated *only* when that value is `undefined`;
//! rest patterns snapshot the remainder densely (array) or as a plain object
//! of the leftover enumerable own keys.

use crate::ast::{ArrayItem, AssignOp, AssignTarget, MemberProp, ObjectPatProp, ObjectPropKind, Pattern, PatternItem, PropKey, VarKind};
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{ObjectData, Prop, PropFlags, PropKey as HeapKey, JSObject};
use crate::runtime::eval::eval_expr;
use crate::runtime::{Environment, ExecCtx, SlotKind, VarSlot};
use crate::value::{Atom, JSValue};
use std::rc::Rc;

/// How pattern leaves take their value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindMode {
    /// `let` / `const` declaration into the supplied env.
    Declare(SlotKind),
    /// `var` into the enclosing var scope.
    Var,
    /// formal parameter.
    Param,
    /// `[a, b] = e` / `({a} = e)`: assign through the env chain.
    Assign,
}

impl BindMode {
    fn slot_kind(self) -> SlotKind {
        match self {
            BindMode::Declare(k) => k,
            BindMode::Var => SlotKind::Var,
            BindMode::Param => SlotKind::Param,
            BindMode::Assign => SlotKind::Var,
        }
    }
    fn is_assign(self) -> bool {
        self == BindMode::Assign
    }
}

/// Resolve a literal/pattern key to a property-key value.
pub fn obj_key_value(cx: &mut Context, ec: &mut ExecCtx, k: &PropKey) -> JsResult<JSValue> {
    match k {
        PropKey::Ident(a) => Ok(JSValue::Str(a.0.clone())),
        PropKey::Str(s) => Ok(JSValue::Str(s.clone())),
        PropKey::Num(n) => cx.to_string_value(JSValue::Number(*n)),
        PropKey::Computed(e) => eval_expr(cx, ec, e),
        PropKey::Private(a) => Ok(JSValue::Str(Rc::from(format!("#{a}").as_str()))),
    }
}

/// Nearest var scope at or above `env`.
pub fn var_scope(env: &Rc<Environment>) -> Rc<Environment> {
    let mut cur = env.clone();
    loop {
        if cur.is_var_scope {
            return cur;
        }
        match &cur.parent {
            Some(p) => cur = p.clone(),
            None => return cur,
        }
    }
}

// ——— first-class patterns ———

/// Bind `value` through `pat`. Declaration modes write into `env`; assign
/// mode writes through `ec.env`.
pub fn bind_pattern(cx: &mut Context, ec: &mut ExecCtx, pat: &Pattern, value: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match pat {
        Pattern::Ident(a) => set_leaf(cx, ec, a, value, env, mode),
        Pattern::Array { items, rest } => {
            if let Some(elems) = dense_elems(cx, value) {
                for (i, item) in items.iter().enumerate() {
                    let v = elems.get(i).cloned().unwrap_or(JSValue::Undefined);
                    bind_item(cx, ec, item, v, env, mode)?;
                }
                if let Some(rp) = rest {
                    let tail = elems.get(items.len()..).unwrap_or(&[]).to_vec();
                    bind_pattern(cx, ec, rp, cx.new_array_of(tail), env, mode)?;
                }
                return Ok(());
            }
            let it = cx.get_iterator(value)?;
            for item in items.iter() {
                let v = match cx.iter_step(it) {
                    Ok(Some(v)) => v,
                    Ok(None) => JSValue::Undefined,
                    Err(e) => return Err(e),
                };
                bind_item(cx, ec, item, v, env, mode)?;
            }
            if let Some(rp) = rest {
                let mut tail = Vec::new();
                loop {
                    match cx.iter_step(it) {
                        Ok(Some(v)) => tail.push(v),
                        Ok(None) => break,
                        Err(e) => return Err(e),
                    }
                }
                bind_pattern(cx, ec, rp, cx.new_array_of(tail), env, mode)?;
            }
            Ok(())
        }
        Pattern::Object { props, rest } => {
            let src = cx.to_object(value)?;
            let mut used: Vec<HeapKey> = Vec::new();
            for pp in props {
                bind_obj_prop(cx, ec, pp, JSValue::Object(src), &mut used, env, mode)?;
            }
            if let Some(rp) = rest {
                bind_pattern(cx, ec, rp, leftover(cx, src, &used), env, mode)?;
            }
            Ok(())
        }
    }
}

fn bind_item(cx: &mut Context, ec: &mut ExecCtx, item: &PatternItem, v: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match item {
        PatternItem::Hole => Ok(()),
        PatternItem::Pat(p) => bind_pattern(cx, ec, p, v, env, mode),
        PatternItem::Default { target, default } => {
            let v = if v.is_undefined() { eval_expr(cx, ec, default)? } else { v };
            bind_pattern(cx, ec, target, v, env, mode)
        }
    }
}

/// One `{ k: target = default }` property: key → get → default → bind.
fn bind_obj_prop(cx: &mut Context, ec: &mut ExecCtx, pp: &ObjectPatProp, obj: JSValue, used: &mut Vec<HeapKey>, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    let key = obj_key_value(cx, ec, &pp.key)?;
    let hk = cx.to_property_key(key.clone())?;
    used.retain(|u| *u != hk);
    used.push(hk);
    let v = cx.get(obj, key)?;
    let v = match &pp.default {
        Some(d) if v.is_undefined() => eval_expr(cx, ec, d)?,
        _ => v,
    };
    match &pp.value {
        // `{ k: <target expr> }` — the target expr may itself be a nested
        // object/array literal or `x = d`.
        Some(inner) => bind_expr_target(cx, ec, inner, v, env, mode),
        None => match &pp.key {
            PropKey::Ident(a) => set_leaf(cx, ec, a, v, env, mode),
            PropKey::Private(a) => Err(JsError::type_err(format!("private field '{}' cannot be destructured", a.as_str()))),
            _ => Err(JsError::type_err("invalid destructuring key")),
        },
    }
}

/// Plain object of `src`'s enumerable own keys minus `used` (rest pattern).
pub fn leftover(cx: &mut Context, src: JSObject, used: &[HeapKey]) -> JSValue {
    let out = cx.new_plain();
    let oo = out.as_object().unwrap();
    let src_keys = cx.own_keys(src);
    for k in src_keys {
        let hk = match &k {
            JSValue::Str(s) => match crate::object::canonical_index(s) {
                Some(i) => HeapKey::Index(i),
                None => HeapKey::Atom(cx.intern_rc(s.clone())),
            },
            JSValue::Object(sym) => HeapKey::Symbol(*sym),
            _ => continue,
        };
        if used.iter().any(|u| *u == hk) {
            continue;
        }
        let v = cx.get(JSValue::Object(src), k).unwrap_or(JSValue::Undefined);
        cx.define(oo, hk, Prop::data(v, PropFlags::DEFAULT));
    }
    out
}

fn set_leaf(cx: &mut Context, ec: &mut ExecCtx, a: &Atom, v: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    if mode.is_assign() {
        return ec.env.set(cx, a, v, ec.in_strict);
    }
    env.define(a, VarSlot { value: v, kind: mode.slot_kind(), initialized: true });
    Ok(())
}

// ——— expression-shaped targets (nested patterns) ———

/// Bind a target the parser represented as an [`Expr`]: `Ident`,
/// `target = default`, or an object/array literal (possibly nested, with
/// rest). [`AssignTarget::Pattern`] delegates to [`bind_pattern`].
pub fn bind_expr_target(cx: &mut Context, ec: &mut ExecCtx, t: &AssignTarget, value: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match t {
        AssignTarget::Ident(a, _) => set_leaf(cx, ec, a, value, env, mode),
        AssignTarget::Pattern(p, _) => bind_pattern(cx, ec, p, value, env, mode),
        AssignTarget::Member { obj, prop, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            let key = member_key(cx, ec, prop)?;
            cx.set(base, key, value, ec.in_strict)
        }
    }
}

/// Bind an expression-encoded pattern (`{k: <expr>}` values, array items).
pub fn bind_expr_pat(cx: &mut Context, ec: &mut ExecCtx, e: &crate::ast::Expr, value: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match e {
        crate::ast::Expr::Ident(a, _) => set_leaf(cx, ec, a, value, env, mode),
        crate::ast::Expr::Assign { target, op, value: d, .. } => {
            if *op != AssignOp::Set {
                return Err(JsError::syntax("invalid destructuring default", crate::ast::Loc::UNKNOWN));
            }
            let v = if value.is_undefined() { eval_expr(cx, ec, d)? } else { value };
            bind_expr_target(cx, ec, target, v, env, mode)
        }
        crate::ast::Expr::Array { items, .. } => {
            let elems = dense_elems(cx, value);
            let mut it: Option<JSObject> = None;
            if elems.is_none() {
                it = Some(cx.get_iterator(value)?);
            }
            let mut consumed: usize = 0;
            let mut rest: Option<&crate::ast::Expr> = None;
            for item in items.iter() {
                let v = match (&elems, &mut it) {
                    (Some(e), _) => {
                        let v = e.get(consumed).cloned().unwrap_or(JSValue::Undefined);
                        consumed += 1;
                        v
                    }
                    (_, Some(o)) => match cx.iter_step(*o) {
                        Ok(Some(v)) => {
                            consumed += 1;
                            v
                        }
                        Ok(None) => JSValue::Undefined,
                        Err(er) => return Err(er),
                    },
                    _ => JSValue::Undefined,
                };
                match item {
                    ArrayItem::Hole => {}
                    ArrayItem::Expr(inner) => bind_expr_pat(cx, ec, inner, v, env, mode)?,
                    ArrayItem::Spread(inner) => rest = Some(inner),
                }
            }
            if let Some(r) = rest {
                let tail: Vec<JSValue> = match (&elems, &mut it) {
                    (Some(e), _) => e.get(consumed..).unwrap_or(&[]).to_vec(),
                    (_, Some(o)) => {
                        let mut t2 = Vec::new();
                        loop {
                            match cx.iter_step(*o) {
                                Ok(Some(v)) => t2.push(v),
                                Ok(None) => break,
                                Err(er) => return Err(er),
                            }
                        }
                        t2
                    }
                    _ => Vec::new(),
                };
                bind_expr_pat(cx, ec, r, cx.new_array_of(tail), env, mode)?;
            }
            Ok(())
        }
        crate::ast::Expr::Object { props, .. } => {
            let src = cx.to_object(value)?;
            let mut used: Vec<HeapKey> = Vec::new();
            let mut spread: Option<&crate::ast::Expr> = None;
            for p in props {
                match &p.kind {
                    ObjectPropKind::Shorthand(a) => {
                        let key = JSValue::Str(a.0.clone());
                        let hk = cx.to_property_key(key.clone())?;
                        used.retain(|u| *u != hk);
                        used.push(hk);
                        let v = cx.get(JSValue::Object(src), key)?;
                        set_leaf(cx, ec, a, v, env, mode)?;
                    }
                    ObjectPropKind::Value(inner) => {
                        let key = obj_key_value(cx, ec, &p.key)?;
                        let hk = cx.to_property_key(key.clone())?;
                        used.retain(|u| *u != hk);
                        used.push(hk);
                        let v = cx.get(JSValue::Object(src), key)?;
                        bind_expr_pat(cx, ec, inner, v, env, mode)?;
                    }
                    ObjectPropKind::Spread(inner) => spread = Some(inner),
                    _ => return Err(JsError::syntax("invalid object destructuring member", crate::ast::Loc::UNKNOWN)),
                }
            }
            if let Some(r) = spread {
                bind_expr_pat(cx, ec, r, leftover(cx, src, &used), env, mode)?;
            }
            Ok(())
        }
        _ => Err(JsError::syntax("invalid destructuring target", crate::ast::Loc::UNKNOWN)),
    }
}

// ——— member helpers shared with the evaluator ———

/// Property-key value for a member access.
pub fn member_key(cx: &mut Context, ec: &mut ExecCtx, prop: &MemberProp) -> JsResult<JSValue> {
    match prop {
        MemberProp::Ident(a) => Ok(JSValue::Str(a.0.clone())),
        MemberProp::Expr(e) => eval_expr(cx, ec, e),
        MemberProp::Private(a) => Ok(JSValue::Str(Rc::from(format!("#{a}").as_str()))),
    }
}

/// Dense element snapshot when `v` is a native Array.
pub fn dense_elems(cx: &mut Context, v: JSValue) -> Option<Vec<JSValue>> {
    let o = v.as_object()?;
    match cx.heap.get(o) {
        Some(ObjectData::Array { .. }) => Some(cx.array_elems(o)),
        _ => None,
    }
}

/// Rest array of `args[from..]`.
pub fn rest_array(cx: &mut Context, args: &[JSValue], from: usize) -> JSValue {
    cx.new_array_of(args.get(from..).unwrap_or(&[]).to_vec())
}

/// Does this loop/for head introduce lexical bindings (per-iteration fresh
/// scope needed for `let`/`const` heads)?
pub fn is_lexical_head(target: &AssignTarget, kind: Option<VarKind>) -> bool {
    match (target, kind) {
        (AssignTarget::Ident(_), Some(VarKind::Let)) => true,
        (AssignTarget::Pattern(_), Some(VarKind::Let)) | (AssignTarget::Pattern(_), Some(VarKind::Const)) => true,
        _ => false,
    }
}

/// Fresh child of `base` carrying only the updated lexical head binding
/// (`for (let i ..)` per-iteration semantics); `base` keeps its old value.
pub fn clone_lexical(cx: &mut Context, base: &Rc<Environment>, name: &Atom, value: JSValue, kind: SlotKind) -> Rc<Environment> {
    let fresh = Environment::new(Some(base.parent.clone().unwrap_or_else(|| base.clone())), false);
    let _ = cx;
    fresh.define(name, VarSlot { value, kind, initialized: true });
    fresh
}

/// Bind a `for`/`catch` head target. Returns `(env, per_iteration_clone)`:
/// `per_iteration_clone` is true when the body env must be cloned fresh per
/// iteration (`for (let x of ..)`); the caller does the clone+define loop
/// with [`clone_lexical`] for ident heads or re-binds patterns per iteration.
pub fn bind_head(cx: &mut Context, ec: &mut ExecCtx, target: &AssignTarget, value: JSValue, lexical: Option<SlotKind>) -> JsResult<(Rc<Environment>, bool)> {
    match target {
        AssignTarget::Ident(a, _) => match lexical {
            Some(k) => {
                let env = Environment::new(Some(ec.env.clone()), false);
                env.define(a, VarSlot { value, kind: k, initialized: true });
                Ok((env, true))
            }
            None => {
                if !ec.env.set_existing(a, value.clone()) {
                    ec.env.set(cx, a, value, ec.in_strict)?;
                }
                Ok((ec.env.clone(), false))
            }
        },
        AssignTarget::Pattern(p, _) => match lexical {
            Some(k) => {
                let env = Environment::new(Some(ec.env.clone()), false);
                bind_pattern(cx, ec, p, value, &env, BindMode::Declare(k))?;
                Ok((env, matches!(lexical, Some(SlotKind::Let))))
            }
            None => {
                bind_pattern(cx, ec, p, value, &var_scope(&ec.env), BindMode::Assign)?;
                Ok((ec.env.clone(), false))
            }
        },
        AssignTarget::Member { obj, prop, .. } => {
            let base = eval_expr(cx, ec, obj)?;
            let key = member_key(cx, ec, prop)?;
            cx.set(base, key, value, ec.in_strict)?;
            Ok((ec.env.clone(), false))
        }
    }
}

/// Define a hidden data property (class methods / `home` back-pointer).
pub fn define_hidden(cx: &mut Context, o: JSObject, name: &str, v: JSValue) {
    let k = HeapKey::Atom(cx.intern(name));
    cx.define(o, k, Prop::data(v, PropFlags::HIDDEN));
}
