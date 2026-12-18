//! Destructuring: binding and assignment of patterns.
//!
//! Two entry families, mirroring how the parser writes targets:
//!   * [`bind_pattern`] — first-class [`Pattern`] values (`let`/`const`/`var`
//!     declarators, `catch`, loop heads). Leaves bind into the supplied
//!     [`Environment`], or — in [`BindMode::Assign`] — write through the
//!     `ec.env` chain.
//!   * [`bind_expr_pat`] — targets the parser encodes as ordinary [`Expr`]
//!     literals: `ObjectPatProp.value` (`{k: other}`, `{k: {…}}`, `{k: x = d}`)
//!     and array items inside expression-shaped patterns.
//!
//! ES ordering rules honored here: the property/element value is fetched
//! first, and a default is evaluated *only* when that value is `undefined`;
//! rest patterns snapshot the remainder densely (array) or as a plain object
//! of the leftover enumerable own keys.

use crate::ast::{
    ArrayItem, AssignOp, AssignTarget, Expr, MemberProp, ObjectPatProp, ObjectPropKind,
    Pattern, PatternItem, PropKey,
};
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{ObjectData, Prop, PropFlags, PropKey as HeapKey, JSObject};
use crate::runtime::{Environment, ExecCtx, SlotKind, VarSlot};
use crate::value::{JsStr,Atom, JSValue};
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

/// Evaluate `e` (forwarder keeps this module's dependency on the evaluator
/// explicit and one-directional at the call sites below).
#[inline]
fn ev(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    crate::runtime::eval::eval_expr(cx, ec, e)
}

/// Resolve a literal/pattern key to a property-key value.
pub fn obj_key_value(cx: &mut Context, ec: &mut ExecCtx, k: &PropKey) -> JsResult<JSValue> {
    match k {
        PropKey::Ident(a) => Ok(JSValue::Str(JsStr::new(a.0.clone()))),
        PropKey::Str(s) => Ok(JSValue::Str(JsStr::new(s.clone()))),
        PropKey::Num(n) => cx.to_string_value(JSValue::Number(*n)),
        PropKey::Computed(e) => Ok(canonical_key(ev(cx, ec, e)?)),
        PropKey::Private(a) => Ok(JSValue::Str(JsStr::new(Rc::from(format!("#{}", a.as_str()).as_str())))),
    }
}

/// Nearest var scope at or above `env` (itself when it is one).
pub fn var_scope(env: &Rc<Environment>) -> Rc<Environment> {
    let mut cur = env.clone();
    loop {
        if cur.is_var_scope {
            return cur;
        }
        match cur.parent.clone() {
            Some(p) => cur = p,
            None => return cur,
        }
    }
}

// ——— first-class patterns ———

/// Bind `value` through `pat`.
pub fn bind_pattern(cx: &mut Context, ec: &mut ExecCtx, pat: &Pattern, value: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match pat {
        // a MemberExpression target: a property write (assign mode only —
        // declaring `[o.p]` is not a pattern at all)
        Pattern::Target(e) => bind_expr_pat(cx, ec, e, value, env, mode),
        Pattern::Ident(a) => set_leaf(cx, ec, a, value, env, mode),
        Pattern::Array { items, rest } => {
            if let Some(elems) = dense_elems(cx, &value) {
                for (i, item) in items.iter().enumerate() {
                    let v = elems.get(i).cloned().unwrap_or(JSValue::Undefined);
                    bind_item(cx, ec, item, v, env, mode)?;
                }
                if let Some(rp) = rest {
                    let tail = elems.get(items.len()..).unwrap_or(&[]).to_vec();
                    let arr = cx.new_array_of(tail);
                    bind_pattern(cx, ec, rp, arr, env, mode)?;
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
                let arr = cx.new_array_of(tail);
                bind_pattern(cx, ec, rp, arr, env, mode)?;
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
                let rest_obj = leftover(cx, src, &used)?;
                bind_pattern(cx, ec, rp, rest_obj, env, mode)?;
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
            let dflt = v.is_undefined();
            let v = if dflt { ev(cx, ec, default)? } else { v };
            // NamedEvaluation (spec 10.2.1.3): `[x = function(){}]` names
            // the anonymous initializer from its SingleNameBinding target —
            // only when the default actually ran (the object was freshly
            // created in that position)
            if dflt {
                if let Pattern::Ident(a) = target {
                    crate::runtime::eval::name_init(cx, default, &v, a.as_str());
                }
            }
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
    let got = cx.get(obj, key)?;
    let used_default = got.is_undefined() && pp.default.is_some();
    let v = match &pp.default {
        Some(d) if got.is_undefined() => ev(cx, ec, d)?,
        _ => got,
    };
    // NamedEvaluation (spec 10.2.1.3): a default that *runs* and yields a
    // fresh anonymous function names it after its SingleNameBinding — the
    // target identifier (`{k: x = fn}` → "x") or, for shorthand
    // `{x = fn}`, the key itself
    if used_default {
        if let Some(d) = &pp.default {
            match &pp.value {
                Some(Expr::Ident(a, _)) => crate::runtime::eval::name_init(cx, d, &v, a.as_str()),
                Some(_) => {}
                None => {
                    if let PropKey::Ident(a) = &pp.key {
                        crate::runtime::eval::name_init(cx, d, &v, a.as_str());
                    }
                }
            }
        }
    }
    match &pp.value {
        Some(inner) => bind_expr_pat(cx, ec, inner, v, env, mode),
        None => match &pp.key {
            PropKey::Ident(a) => set_leaf(cx, ec, a, v, env, mode),
            PropKey::Private(a) => Err(JsError::type_err(format!("Cannot destructure private field #{}", a.as_str()))),
            _ => Err(JsError::type_err("invalid destructuring key")),
        },
    }
}

/// Plain object of `src`'s enumerable own keys minus `used` (object rest).
pub fn leftover(cx: &mut Context, src: JSObject, used: &[HeapKey]) -> JsResult<JSValue> {
    let out = cx.new_plain();
    let oo = out.as_object().unwrap();
    for k in cx.own_keys_trap(src, true)? {
        let hk = match &k {
            JSValue::Str(s) => match crate::object::canonical_index(s) {
                Some(i) => HeapKey::Index(i),
                None => HeapKey::Atom(cx.intern_rc(s.rc().clone())),
            },
            JSValue::Symbol(sym) | JSValue::Object(sym) => HeapKey::Symbol(*sym),
            _ => continue,
        };
        if used.iter().any(|u| *u == hk) {
            continue;
        }
        let v = match cx.get(JSValue::Object(src), k) {
            Ok(v) => v,
            Err(_) => continue,
        };
        cx.define(oo, hk, Prop::data(v, PropFlags::DEFAULT));
    }
    Ok(out)
}

fn set_leaf(cx: &mut Context, ec: &mut ExecCtx, a: &Atom, v: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    if mode.is_assign() {
        return ec.env.set(cx, a, v, ec.in_strict);
    }
    env.declare(cx, a, v, mode.slot_kind());
    Ok(())
}

/// var-scoped global binding as a real global-object property (spec
/// 18.2.1.3/19.2.1.3 CreateGlobalVarBinding / CreateGlobalFunctionBinding:
/// writable+enumerable, NOT configurable). Only for global root envs with
/// var/fn kinds — let/const stay declarative (never reflected on the
/// global object).
/// `var x;` hoist at the global root: create the non-configurable binding
/// only when the name is absent; an existing property keeps its value.
pub(crate) fn declare_global_var(cx: &mut Context, a: &Atom) {
    let g = cx.realm().global;
    let key = HeapKey::Atom(a.clone());
    if cx.heap.own_prop(g, &key).is_none() {
        cx.define_value(g, key, JSValue::Undefined, PropFlags { writable: true, enumerable: true, configurable: false });
    }
}

/// True when any environment between `env` (inclusive) and the var scope is
/// a `with` scope: a var initializer then PutValues through the live chain.
pub fn chain_has_with(env: &Rc<Environment>) -> bool {
    let mut cur = env;
    loop {
        if cur.with_obj.is_some() {
            return true;
        }
        if cur.is_var_scope {
            return false;
        }
        match cur.parent.as_ref() {
            Some(p) => cur = p,
            None => return false,
        }
    }
}

pub(crate) fn bind_global_var(cx: &mut Context, a: &Atom, v: JSValue) {
    let g = cx.realm().global;
    let key = HeapKey::Atom(a.clone());
    match cx.heap.own_prop(g, &key) {
        // existing property (var re-declaration, or name pre-created by a
        // sloppy assignment): update the value, leave flags alone
        Some(Prop::Data { .. }) | Some(Prop::Accessor { .. }) => {
            let _ = cx.set(JSValue::Object(g), JSValue::from(a.as_str()), v, false);
        }
        None => {
            cx.define_value(g, key, v, PropFlags { writable: true, enumerable: true, configurable: false });
        }
    }
}

// ——— expression-encoded targets ———

/// Bind a target the parser wrote as an [`Expr`]: `Ident`, `t = default`, or
/// an object/array literal (nested, with holes, spread-rest, defaults).
pub fn bind_expr_pat(cx: &mut Context, ec: &mut ExecCtx, e: &Expr, value: JSValue, env: &Rc<Environment>, mode: BindMode) -> JsResult<()> {
    match e {
        Expr::Ident(a, _) => set_leaf(cx, ec, a, value, env, mode),
        // bare MemberExpression target (`{ k: o.p } = x`): property write
        Expr::Member { obj, prop, .. } => {
            if !mode.is_assign() {
                return Err(JsError::syntax("invalid destructuring target", crate::ast::Loc::UNKNOWN));
            }
            let base = ev(cx, ec, obj)?;
            if let MemberProp::Private(a) = prop {
                // `({a: this.#f} = o)` — a private-field write, brand-checked
                return crate::runtime::eval::private_set_chain_pub(cx, ec, base, a, value);
            }
            let key = member_key(cx, ec, prop)?;
            cx.set(base, key, value, ec.in_strict)
        }
        Expr::Assign { target, op, value: d, .. } => {
            if *op != AssignOp::Set {
                return Err(JsError::syntax("Invalid destructuring default", crate::ast::Loc::UNKNOWN));
            }
            let v = if value.is_undefined() { ev(cx, ec, d)? } else { value };
            match &**target {
                AssignTarget::Pattern(p, _) => bind_pattern(cx, ec, p, v, env, mode),
                AssignTarget::Ident(a, _) => set_leaf(cx, ec, a, v, env, mode),
                AssignTarget::Member { obj, prop, .. } => {
                    let base = ev(cx, ec, obj)?;
                    if let MemberProp::Private(a) = prop {
                        return crate::runtime::eval::private_set_chain_pub(cx, ec, base, a, v);
                    }
                    let key = member_key(cx, ec, prop)?;
                    cx.set(base, key, v, ec.in_strict)
                }
            }
        }
        Expr::Array { items, .. } => {
            let elems = dense_elems(cx, &value);
            let mut it: Option<JSObject> = None;
            if elems.is_none() {
                it = Some(cx.get_iterator(value.clone())?);
            }
            let mut consumed: usize = 0;
            let mut rest: Option<&Expr> = None;
            for item in items.iter() {
                let v = match (&elems, &mut it) {
                    (Some(e), _) => {
                        let v = e.get(consumed).cloned().unwrap_or(JSValue::Undefined);
                        consumed += 1;
                        v
                    }
                    (_, Some(o)) => {
                        let v = match cx.iter_step(*o) {
                            Ok(Some(v)) => v,
                            Ok(None) => JSValue::Undefined,
                            Err(er) => return Err(er),
                        };
                        consumed += 1;
                        v
                    }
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
                        let mut t = Vec::new();
                        loop {
                            match cx.iter_step(*o) {
                                Ok(Some(v)) => t.push(v),
                                Ok(None) => break,
                                Err(er) => return Err(er),
                            }
                        }
                        t
                    }
                    _ => Vec::new(),
                };
                let arr = cx.new_array_of(tail);
                bind_expr_pat(cx, ec, r, arr, env, mode)?;
            }
            Ok(())
        }
        Expr::Object { props, .. } => {
            let src = cx.to_object(value)?;
            let mut used: Vec<HeapKey> = Vec::new();
            let mut spread: Option<&Expr> = None;
            for p in props {
                match &p.kind {
                    ObjectPropKind::Shorthand(a) => {
                        let key = JSValue::Str(JsStr::new(a.0.clone()));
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
                    _ => return Err(JsError::syntax("Invalid destructuring member", crate::ast::Loc::UNKNOWN)),
                }
            }
            if let Some(r) = spread {
                let rest_obj = leftover(cx, src, &used)?;
                bind_expr_pat(cx, ec, r, rest_obj, env, mode)?;
            }
            Ok(())
        }
        _ => Err(JsError::syntax("Invalid destructuring target", crate::ast::Loc::UNKNOWN)),
    }
}

// ——— shared helpers ———

/// Property-key value for a member access (`obj.k`, `obj[e]`, `obj.#p`).
/// Fast property-key resolution for the hot member paths: an identifier key
/// becomes an `Atom` and a numeric literal becomes a canonical `Index`
/// directly, skipping the per-access `Number`→string round-trip and the
/// double canonicalization in `to_property_key` (profile: `member_key` +
/// `canonical_key` were the hottest frames in obj/member reads). `None`
/// means "fall back to the general `member_key` path" (computed keys whose
/// value is a symbol, bool, nullish, or an object with observable
/// `toString`/`Symbol.toPrimitive` side effects).
pub enum MemberKey {
    /// canonical, side-effect-free key
    Resolved(HeapKey),
    /// computed key value needing general `Context::to_property_key`
    Raw(JSValue),
}

pub fn member_key_fast(cx: &mut Context, ec: &mut ExecCtx, prop: &MemberProp) -> JsResult<MemberKey> {
    match prop {
        MemberProp::Ident(a) => Ok(MemberKey::Resolved(HeapKey::Atom(a.clone()))),
        MemberProp::Expr(e) => match &**e {
            // Number literal: canonicalize numerically (no string built for
            // the common in-range integer index)
            crate::ast::Expr::Number(n, _) => {
                if *n == 0.0 {
                    return Ok(MemberKey::Resolved(HeapKey::Index(0)));
                }
                if n.fract() == 0.0 && *n > 0.0 && *n < 4294967295.0 {
                    return Ok(MemberKey::Resolved(HeapKey::Index(*n as u32)));
                }
                let s = crate::number::to_js_string(*n);
                Ok(MemberKey::Resolved(match crate::object::canonical_index(&s) {
                    Some(i) => HeapKey::Index(i),
                    None => HeapKey::Atom(crate::value::Atom(Rc::from(s.as_str()))),
                }))
            }
            // string literal: canonical (ToPropertyKey of a String is itself)
            crate::ast::Expr::Str(s, _) => Ok(MemberKey::Resolved(match crate::object::canonical_index(s) {
                Some(i) => HeapKey::Index(i),
                None => HeapKey::Atom(crate::value::Atom(s.clone())),
            })),
            _ => {
                let v = canonical_key(ev(cx, ec, e)?);
                // number key with an in-range canonical integer index: map
                // numerically (no string build) — the hot `tab[i]` where the
                // index is a loop variable, not a literal
                match v {
                    JSValue::Number(n) => {
                        if n == 0.0 {
                            return Ok(MemberKey::Resolved(HeapKey::Index(0)));
                        }
                        if n.fract() == 0.0 && n > 0.0 && n < 4294967295.0 {
                            return Ok(MemberKey::Resolved(HeapKey::Index(n as u32)));
                        }
                        Ok(MemberKey::Raw(v))
                    }
                    other => Ok(MemberKey::Raw(other)),
                }
            }
        },
        MemberProp::Private(a) => Ok(MemberKey::Raw(JSValue::Str(JsStr::new(Rc::from(
            format!("#{}", a.as_str()).as_str(),
        ))))),
    }
}

pub fn member_key(cx: &mut Context, ec: &mut ExecCtx, prop: &MemberProp) -> JsResult<JSValue> {
    let k = match prop {
        MemberProp::Ident(a) => JSValue::Str(JsStr::new(a.0.clone())),
        MemberProp::Expr(e) => ev(cx, ec, e)?,
        MemberProp::Private(a) => JSValue::Str(JsStr::new(Rc::from(format!("#{}", a.as_str()).as_str()))),
    };
    Ok(canonical_key(k))
}

/// Property keys must reach `Context` as strings or symbols; runtime
/// `Number`/`Bool`/nullish keys stringify to their canonical form
/// (`arr[0]`, `true in o`), while strings/symbols pass through untouched.
pub fn canonical_key(v: JSValue) -> JSValue {
    match v {
        JSValue::Number(x) => JSValue::Str(JsStr::new(Rc::from(crate::number::to_js_string(x).as_str()))),
        JSValue::Bool(b) => JSValue::from(if b { "true" } else { "false" }),
        JSValue::Null => JSValue::from("null"),
        JSValue::Undefined => JSValue::from("undefined"),
        other => other,
    }
}

/// Dense element snapshot when `v` is a native Array.
pub fn dense_elems(cx: &Context, v: &JSValue) -> Option<Vec<JSValue>> {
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
