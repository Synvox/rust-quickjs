//! `Function`: constructor (parses a body through `crate::parser`),
//! `Function.prototype` methods (`call`/`apply`/`bind`/`toString`).
//!
//! `Function.prototype` itself stays an ordinary object in this port: invoking
//! it directly is a TypeError ("not a function"), which is what the shared
//! contract asks for.

use crate::builtins::{attach_ctor, def_method};
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::runtime::{Environment, SlotKind, VarSlot};
use crate::value::JsStr;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.function_proto;
    let ctor = cx.new_native_ctor("Function", 1, function_ctor, JSValue::Undefined, None);
    // callable without `new`: `Function("return 1")()` constructs just like
    // `new Function(...)` (spec 20.2.1.1)
    cx.mark_callable(ctor.as_object().unwrap());
    // Point the ctor's `prototype` at the realm's shared `%Function.prototype%`
    // (not `new_native_ctor`'s fresh object) so `f instanceof Function` and the
    // `%Function.prototype%` methods resolve through one canonical proto.
    cx.define_value(ctor.as_object().unwrap(), pk("prototype"), JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });

    cx.define_value(proto, pk("constructor"), ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    // spec 20.2.3.1: `%Function.prototype%.name` is the empty string
    // (real functions carry their own `name`, so this is the fallback)
    cx.define_value(proto, pk("name"), JSValue::from(""), PropFlags { writable: false, enumerable: false, configurable: true });
    // spec 20.2.3.5.1: `%Function.prototype%.length` is the data property 0
    // (configurable) — the fallback after a function's own `length` is
    // deleted (`delete decodeURI.length; decodeURI.length === 0`)
    cx.define_value(proto, pk("length"), JSValue::int(0), PropFlags { writable: false, enumerable: false, configurable: true });
    def_method(cx, proto, "toString", 0, to_string);
    def_method(cx, proto, "call", 1, call);
    def_method(cx, proto, "apply", 2, apply);
    def_method(cx, proto, "bind", 1, bind);

    attach_ctor(cx, realm, "Function", ctor);
}

fn pk(s: &str) -> PropKey {
    PropKey::Atom(Atom::from(s))
}

fn arg(args: &[JSValue], i: usize) -> JSValue {
    args.get(i).cloned().unwrap_or(JSValue::Undefined)
}

fn native_to_string(cx: &mut Context, f: JSObject) -> JsResult<JSValue> {
    let name = match cx.get(JSValue::Object(f), JSValue::from("name"))? {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => String::new(),
    };
    Ok(JSValue::from(format!("function {name}() {{ [native code] }}").as_str()))
}

// ——— Function.prototype.toString ———

fn to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = match this.as_object() {
        Some(o) if cx.is_callable(o) => o,
        _ => return Err(JsError::type_err("Function.prototype.toString requires that 'this' be a Function")),
    };
    // Function()-created functions carry their source in a hidden slot.
    if let Prop::Data { value: JSValue::Str(src), .. } = cx.heap.own_prop(o, &PropKey::Atom(Atom::from("$src"))).cloned().unwrap_or(Prop::data(JSValue::Undefined, PropFlags::READ_ONLY)) {
        return Ok(JSValue::Str(src));
    }
    // parsed JS functions return the exact source slice of their definition
    if let Some(src) = cx.fn_source(o) {
        return Ok(JSValue::Str(JsStr::new(src)));
    }
    native_to_string(cx, o)
}

// ——— Function.prototype.call / apply ———

/// `call`/`apply` receive the target as the *receiver* `this`
/// (`f.call(thisArg, …)`); args[0] is the thisArg, never the callee.
fn call_target(cx: &Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if cx.is_callable(o) => Ok(o),
        _ => Err(JsError::type_err(format!("{} is not a function", cx.typeof_value(this)))),
    }
}

fn call(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = call_target(cx, this)?;
    let this_arg = arg(args, 0);
    // `f.call()` with no arguments at all: the empty rest slice
    let rest: &[JSValue] = if args.is_empty() { &[] } else { &args[1..] };
    cx.call(JSValue::Object(target), this_arg, rest)
}

fn apply(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = call_target(cx, this)?;
    let this_arg = arg(args, 0);
    let list = arg(args, 1);
    if list.is_nullish() {
        return cx.call(JSValue::Object(target), this_arg, &[]);
    }
    let collected = collect_args(cx, list)?;
    cx.call(JSValue::Object(target), this_arg, &collected)
}

/// `apply` argument list: dense array fast path, else iteration.
fn collect_args(cx: &mut Context, list: JSValue) -> JsResult<Vec<JSValue>> {
    if let Some(lo) = list.as_object() {
        if let Some(ObjectData::Array { data, .. }) = cx.heap.get(lo) {
            let n = (data.length as usize).min(data.elems.len());
            return Ok(data.elems[..n].to_vec());
        }
    }
    let mut out = Vec::new();
    let it = cx.get_iterator(list.clone())?;
    while let Some(v) = cx.iter_step(it)? {
        out.push(v);
    }
    Ok(out)
}

// ——— Function.prototype.bind ———

fn bind(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // `f.bind(thisArg, ...)`: the target function is the receiver `this`.
    let to = this.as_object().ok_or_else(|| JsError::type_err("Bind must be called on a function"))?;
    if !cx.is_callable(to) {
        return Err(JsError::type_err("Bind must be called on a function"));
    }
    let this_arg = arg(args, 0);
    let bound_args: Vec<JSValue> = if args.is_empty() { Vec::new() } else { args[1..].to_vec() };

    let target_name = match cx.get(this.clone(), JSValue::from("name"))? {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => String::new(),
    };
    let name = format!("bound {target_name}");
    let name_a = cx.intern(&name);
    let length = target_len(cx, to).saturating_sub(bound_args.len());
    // spec 10.2.1: a bound function has NO own `prototype` and its
    // [[Prototype]] is %Function.prototype%; construction falls back to
    // the TARGET's prototype (see construct's Bound arm), node + ng pin
    let fproto = cx.realm().function_proto;
    let f = cx.heap.alloc(ObjectData::Function {
        shape: Shape::new(ObjKind::Function, Atom::from("Function")),
        proto: Some(fproto),
        props: PropMap::new(),
        func: FnData {
            flavor: FnFlavor::Bound { target: to, this: this_arg, args: bound_args },
            env: None,
            proto_obj: None,
            home: None,
            length,
            name: Some(name_a.clone()),
            class_ctor: false,
            fields: Rc::new(Vec::new()),
            arrow_this: None,
            arrow_nt: None,
            src: None,
        },
    });
    cx.define_value(f, pk("name"), JSValue::from(name.as_str()), PropFlags { writable: false, enumerable: false, configurable: true });
    cx.define_value(f, pk("length"), JSValue::int(length as i32), PropFlags { writable: false, enumerable: false, configurable: true });
    Ok(JSValue::Object(f))
}

fn target_len(cx: &mut Context, f: JSObject) -> usize {
    match cx.heap.get(f) {
        Some(ObjectData::Function { func, .. }) => func.length,
        _ => 0,
    }
}

// ——— Function constructor ———

/// `Function(p1, ..., body)`: the trailing argument is the body, everything
/// before it is a parameter name. The generated source is handed to
/// `crate::parser`; anything the parser can't turn into a plain function
/// declaration (generators, arrows, `await`, syntax errors) is rejected.
fn function_ctor(cx: &mut Context, _this_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // new.target before arg coercions run user valueOfs
    let nt = cx.ctor_new_target.clone();
    let mut params: Vec<String> = Vec::new();
    for a in args.iter().take(args.len().saturating_sub(1)) {
        params.push(cx.to_string(a.clone())?.trim().to_string());
    }
    let body = match args.last() {
        Some(a) => cx.to_string(a.clone())?.to_string(),
        None => String::new(),
    };
    let src = format!("function anonymous({}) {{\n{}\n}}", params.join(", "), body);
    // Anything the parser rejects is the *body's* fault: surface it as a real
    // SyntaxError at the boundary, not a TypeError.
    // `Function` bodies are always sloppy-mode scripts, whatever the caller's
    // mode is (a strict-mode caller may still build `Function("a,a", …)`);
    // `"use strict"` in the body itself still opts in.
    let caller_strict = cx.strict;
    cx.strict = false;
    let parsed = crate::parser::parse_script(cx, &src);
    cx.strict = caller_strict;
    let program = parsed.map_err(|e| match e {
        // recursion/OOM guards keep their own identity; everything else is a body syntax error
        JsError::StackOverflow | JsError::OutOfMemory => e,
        JsError::Syntax(msg, loc) => JsError::syntax(msg, loc),
        other => match other.kind_message() {
            Some((_, msg)) => JsError::syntax(msg, crate::ast::Loc::UNKNOWN),
            None => JsError::syntax(format!("invalid function body: {other}"), crate::ast::Loc::UNKNOWN),
        },
    })?;
    let def = match program.stmts.as_slice() {
        [crate::ast::Stmt::FunctionDef(def)] => def.clone(),
        _ => return Err(JsError::syntax("Function ctor: body did not parse to a single function", crate::ast::Loc::UNKNOWN)),
    };
    if def.is_async || def.is_generator || def.is_arrow {
        return Err(JsError::syntax("Function ctor: async/generator/arrow", crate::ast::Loc::UNKNOWN));
    }
    let body_ast = FnBody {
        needs_arguments: def.needs_arguments,
        in_field: false,
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: false,
        is_async: false,
        is_generator: false,
        is_expr_body: false,
        is_strict: def.is_strict,
        span: (0, 0),
    };
    let env = Environment::new(None, true);
    for p in &def.params {
        if let crate::ast::ParamPattern::Ident(a) = &p.pattern {
            env.define(a, VarSlot { value: JSValue::Undefined, kind: SlotKind::Param, initialized: true });
        }
    }
    let anon = cx.intern("anonymous");
    let fv = cx.new_function_js(body_ast, Some(env), Some(anon), None);
    let fo = fv.as_object().unwrap();
    // OrdinaryCreateFromConstructor: a subclass instance is a function whose
    // [[Prototype]] is new.target's prototype (when an object)
    if let JSValue::Object(_) = nt {
        if let Some(p) = cx.get(nt.clone(), JSValue::from("prototype"))?.as_object() {
            cx.set_prototype_of(fo, Some(p))?;
        }
    }
    cx.define_value(fo, pk("$src"), JSValue::from(Rc::<str>::from(src.as_str())), PropFlags::HIDDEN);
    Ok(fv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Context {
        Context::new()
    }

    fn same(a: &JSValue, b: &JSValue) -> bool {
        a.same_value(b)
    }

    fn ident(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Object(x), JSValue::Object(y)) => x == y,
            _ => false,
        }
    }

    fn native(cx: &mut Context, name: &str, f: crate::context::NativeFn) -> JSValue {
        cx.new_native_fn(name, 2, f, JSValue::Undefined)
    }

    fn proto_method(cx: &mut Context, m: &str) -> JSValue {
        cx.get(JSValue::Object(cx.realm().function_proto), JSValue::from(m)).unwrap()
    }

    #[test]
    fn call_and_apply() {
        let mut cx = cx();
        let add = native(&mut cx, "add", |cx, _this, args, _f| {
            let a = cx.to_number(args.first().cloned().unwrap_or(JSValue::from(0.0)))?;
            let b = cx.to_number(args.get(1).cloned().unwrap_or(JSValue::from(0.0)))?;
            Ok(JSValue::from(a + b))
        });
        let call = proto_method(&mut cx, "call");
        assert!(same(
            &cx.call(call.clone(), add.clone(), &[JSValue::Null, JSValue::from(1.0), JSValue::from(2.0)]).unwrap(),
            &JSValue::from(3.0)
        ));
        let apply = proto_method(&mut cx, "apply");
        assert!(same(
            &cx.call(apply.clone(), add.clone(), &[JSValue::Null, JSValue::Null]).unwrap(),
            &JSValue::from(0.0)
        ));
        let list = cx.new_array_of(vec![JSValue::from(4.0), JSValue::from(5.0)]);
        assert!(same(
            &cx.call(apply.clone(), add.clone(), &[JSValue::Null, list]).unwrap(),
            &JSValue::from(9.0)
        ));
        // non-callable target is a TypeError
        let bad = cx.new_plain();
        assert!(matches!(cx.call(call.clone(), bad.clone(), &[JSValue::Null]), Err(JsError::Type(_))));
        assert!(matches!(cx.call(apply, bad, &[JSValue::Null]), Err(JsError::Type(_))));
    }

    #[test]
    fn call_this_binding() {
        let mut cx = cx();
        let this_get = native(&mut cx, "that", |_cx, this, _a, _f| Ok(this));
        let call = proto_method(&mut cx, "call");
        let o = cx.new_plain();
        assert!(ident(&cx.call(call.clone(), this_get.clone(), &[o.clone()]).unwrap(), &o));
        // primitive thisArg passes through untouched
        assert!(same(&cx.call(call, this_get, &[JSValue::from("T")]).unwrap(), &JSValue::from("T")));
    }

    #[test]
    fn bind_target_this_args() {
        let mut cx = cx();
        let collect = native(&mut cx, "collect", |cx, _this, args, _f| Ok(cx.new_array_of(args.to_vec())));
        let bind = proto_method(&mut cx, "bind");
        let bound = cx.call(bind.clone(), collect.clone(), &[JSValue::from("T"), JSValue::from("x")]).unwrap();
        assert!(same(&cx.get(bound.clone(), JSValue::from("name")).unwrap(), &JSValue::from("bound collect")));
        // length = target.length - bound args
        assert!(same(&cx.get(bound.clone(), JSValue::from("length")).unwrap(), &JSValue::int(1)));
        let out = cx.call(bound.clone(), bound.clone(), &[JSValue::from("y")]).unwrap();
        let eo = cx.array_elems(out.as_object().unwrap());
        assert!(same(&eo[0], &JSValue::from("x")));
        assert!(same(&eo[1], &JSValue::from("y")));
        // proto chain: bound fn is callable, still inherits Function.prototype
        assert!(cx.is_callable(bound.as_object().unwrap()));
        assert!(ident(
            &cx.get(bound.clone(), JSValue::from("toString")).unwrap(),
            &proto_method(&mut cx, "toString")
        ));
        // bind of a non-callable throws
        let bad = cx.new_plain();
        assert!(matches!(cx.call(bind, bad, &[JSValue::Null]), Err(JsError::Type(_))));
    }

    #[test]
    fn bind_preserves_this() {
        let mut cx = cx();
        let this_get = native(&mut cx, "that", |_cx, this, _a, _f| Ok(this));
        let bind = proto_method(&mut cx, "bind");
        let recv = cx.new_plain();
        let bound = cx.call(bind.clone(), this_get, &[recv.clone()]).unwrap();
        assert!(ident(&cx.call(bound.clone(), JSValue::Undefined, &[]).unwrap(), &recv));
        // bound arguments accumulate across successive calls
        let collect = native(&mut cx, "collect", |cx, _this, args, _f| Ok(cx.new_array_of(args.to_vec())));
        let b2 = cx.call(bind.clone(), collect.clone(), &[JSValue::Null, JSValue::from("a"), JSValue::from("b")]).unwrap();
        let o2 = cx.call(b2.clone(), b2.clone(), &[JSValue::from("c")]).unwrap();
        let eo = cx.array_elems(o2.as_object().unwrap());
        assert!(same(&eo[0], &JSValue::from("a")));
        assert!(same(&eo[1], &JSValue::from("b")));
        assert!(same(&eo[2], &JSValue::from("c")));
    }

    #[test]
    fn bind_ctor_instance_inherits_target_prototype() {
        let mut cx = cx();
        let bind = proto_method(&mut cx, "bind");
        // spec 10.2.1: a bound function has NO own `prototype` and its
        // [[Prototype]] is %Function.prototype% (node + ng pin)
        let ctor = cx.get(cx.global_value(), JSValue::from("Object")).unwrap();
        let bound = cx.call(bind.clone(), ctor.clone(), &[JSValue::Null]).unwrap();
        assert!(matches!(
            cx.get(bound.clone(), JSValue::from("prototype")).unwrap(),
            JSValue::Undefined
        ));
        assert!(ident(
            &cx.get(JSValue::Object(cx.realm().function_proto), JSValue::Undefined).unwrap_or(JSValue::Object(cx.realm().function_proto)),
            &JSValue::Object(cx.realm().function_proto)
        ));
        assert_eq!(cx.heap.proto_of(bound.as_object().unwrap()), Some(Some(cx.realm().function_proto)));
        // construction still inherits the TARGET's prototype (spec 10.2.2
        // OrdinaryCreateFromConstructor's fallback when newTarget exposes
        // none) — `new BoundObject()` is an `Object`
        let inst = cx.construct(bound.clone(), &[], None).unwrap();
        let cproto = cx.get(JSValue::Object(ctor.as_object().unwrap()), JSValue::from("prototype")).unwrap();
        assert!(ident(&cproto, &JSValue::Object(cx.heap.proto_of(inst.as_object().unwrap()).unwrap().unwrap())));
        // a plain native function (no prototype) binds to no prototype too
        let f = native(&mut cx, "plain", |_cx, _this, _a, _f| Ok(JSValue::Undefined));
        let nb = cx.call(bind, f, &[JSValue::Null]).unwrap();
        assert!(matches!(cx.get(nb, JSValue::from("prototype")).unwrap(), JSValue::Undefined));
    }

    #[test]
    fn to_string_native_form_and_errors() {
        let mut cx = cx();
        let f = native(&mut cx, "greet", |_cx, _this, _a, _f| Ok(JSValue::Undefined));
        let to_string = proto_method(&mut cx, "toString");
        let s = cx.call(to_string.clone(), f.clone(), &[]).unwrap();
        assert_eq!(s.as_str().unwrap(), "function greet() { [native code] }");
        // toString of a non-function is a TypeError
        let bad = cx.new_plain();
        assert!(matches!(cx.call(to_string.clone(), bad, &[]), Err(JsError::Type(_))));
        assert!(matches!(cx.call(to_string, JSValue::Null, &[]), Err(JsError::Type(_))));
    }

    #[test]
    fn function_ctor_typecheck_paths() {
        let mut cx = cx();
        let ctor = cx.get(cx.global_value(), JSValue::from("Function")).unwrap();
        assert!(same(&cx.get(ctor.clone(), JSValue::from("name")).unwrap(), &JSValue::from("Function")));
        // spec: `Function` is callable without `new` — it constructs like `new Function`
        let f = cx.call(ctor.clone(), ctor.clone(), &[JSValue::from("return 1;")]).unwrap();
        assert!(cx.is_callable(f.as_object().unwrap()));
        assert!(same(&cx.call(f.clone(), JSValue::Undefined, &[]).unwrap(), &JSValue::from(1.0)));
        // no arguments at all → a callable zero-param function returning undefined
        let none = cx.call(ctor.clone(), ctor.clone(), &[]).unwrap();
        assert!(cx.is_callable(none.as_object().unwrap()));
        assert!(same(&cx.call(none.clone(), JSValue::Undefined, &[]).unwrap(), &JSValue::Undefined));
        // a bad body is a SyntaxError, not a TypeError
        assert!(matches!(cx.call(ctor.clone(), ctor, &[JSValue::from("}")]), Err(JsError::Syntax(_, _))));
    }

    #[test]
    fn proto_shape() {
        let mut cx = cx();
        for m in ["call", "apply", "bind", "toString"] {
            assert!(cx.has(JSValue::Object(cx.realm().function_proto), JSValue::from(m)).unwrap(), "{m} missing");
        }
        let ctor = cx.get(cx.global_value(), JSValue::from("Function")).unwrap();
        assert!(ident(
            &cx.get(JSValue::Object(cx.realm().function_proto), JSValue::from("constructor")).unwrap(),
            &ctor
        ));
    }
}
