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
use crate::value::{Atom, JSValue};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.function_proto;
    let ctor = cx.new_native_ctor("Function", 1, function_ctor, JSValue::Undefined, None);
    let ctor_obj = ctor.as_object().unwrap();

    cx.define_value(proto, pk(cx, "constructor"), ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    def_method(cx, proto, "toString", 0, to_string);
    def_method(cx, proto, "call", 1, call);
    def_method(cx, proto, "apply", 2, apply);
    def_method(cx, proto, "bind", 1, bind);

    attach_ctor(cx, realm, "Function", ctor);
}

fn pk(cx: &mut Context, s: &str) -> PropKey {
    PropKey::Atom(cx.intern(s))
}

fn arg(args: &[JSValue], i: usize) -> JSValue {
    args.get(i).cloned().unwrap_or(JSValue::Undefined)
}

fn native_to_string(cx: &mut Context, f: JSObject) -> JsResult<JSValue> {
    let name = match cx.get(JSValue::Object(f), JSValue::from("name"))? {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => String::new(),
    };
    Ok(JSValue::from(format!("function {name}() {{ [native code] }}")))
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
    native_to_string(cx, o)
}

// ——— Function.prototype.call / apply ———

fn call(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = arg(args, 0);
    if !target.is_object() || !cx.is_callable(target.as_object().unwrap()) {
        return Err(JsError::type_err(format!("{} is not a function", cx.typeof_value(target))));
    }
    let this_arg = arg(args, 1);
    cx.call(target, this_arg, &args[2..])
}

fn apply(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = arg(args, 0);
    if !target.is_object() || !cx.is_callable(target.as_object().unwrap()) {
        return Err(JsError::type_err(format!("{} is not a function", cx.typeof_value(target))));
    }
    let this_arg = arg(args, 1);
    let list = arg(args, 2);
    if list.is_nullish() {
        return cx.call(target, this_arg, &[]);
    }
    let collected = collect_args(cx, list)?;
    cx.call(target, this_arg, &collected)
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
    let bound_args: Vec<JSValue> = args[1..].to_vec();

    let target_name = match cx.get(this.clone(), JSValue::from("name"))? {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => String::new(),
    };
    let name = format!("bound {target_name}");
    let name_a = cx.intern(&name);
    let length = target_len(cx, to).saturating_sub(bound_args.len());
    // bound functions expose a `prototype` only when the target does
    let has_prototype = cx.get(this.clone(), JSValue::from("prototype"))?.is_object();
    let proto_obj = if has_prototype { Some(cx.new_plain()) } else { None };

    let fproto = cx.realm().function_proto;
    let f = cx.heap.alloc(ObjectData::Function {
        shape: Shape::new(ObjKind::Function, Atom::from("Function")),
        proto: Some(fproto),
        props: PropMap::new(),
        func: FnData {
            flavor: FnFlavor::Bound { target: to, this: this_arg, args: bound_args },
            env: None,
            proto_obj: proto_obj.map(|p| p.as_object().unwrap()),
            home: None,
            length,
            name: Some(name_a.clone()),
            class_ctor: false,
            fields: Rc::new(Vec::new()),
            arrow_this: None,
        },
    });
    cx.define_value(f, pk(cx, "name"), JSValue::from(name.as_str()), PropFlags { writable: false, enumerable: false, configurable: true });
    cx.define_value(f, pk(cx, "length"), JSValue::int(length as i32), PropFlags { writable: false, enumerable: false, configurable: true });
    if let Some(po) = proto_obj {
        let poo = po.as_object().unwrap();
        cx.define_value(f, pk(cx, "prototype"), JSValue::Object(poo), PropFlags { writable: true, enumerable: false, configurable: false });
        cx.define_value(poo, pk(cx, "constructor"), JSValue::Object(f), PropFlags { writable: true, enumerable: false, configurable: true });
    }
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
    let mut params: Vec<String> = Vec::new();
    for a in args.iter().take(args.len().saturating_sub(1)) {
        params.push(cx.to_string(a.clone())?.trim().to_string());
    }
    let body = match args.last() {
        Some(a) => cx.to_string(a.clone())?.to_string(),
        None => String::new(),
    };
    let src = format!("function anonymous({}) {{\n{}\n}}", params.join(", "), body);
    let program = crate::parser::parse_script(cx, &src).map_err(|e| JsError::type_err(format!("Function ctor unsupported: {e}")))?;
    if program.strict {
        // bodies that opt into strict mode are still fine; only the shape
        // checks below matter.
    }
    let def = match program.stmts.as_slice() {
        [crate::ast::Stmt::FunctionDef(def)] => def.clone(),
        _ => return Err(JsError::type_err("Function ctor unsupported: body did not parse to a single function")),
    };
    if def.is_async || def.is_generator || def.is_arrow {
        return Err(JsError::type_err("Function ctor unsupported: async/generator/arrow"));
    }
    let body_ast = FnBody {
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: false,
        is_async: false,
        is_generator: false,
        is_expr_body: false,
    };
    let env = Environment::new(None, true);
    for p in &def.params {
        if let crate::ast::ParamPattern::Ident(a) = &p.pattern {
            env.define(a, VarSlot { value: JSValue::Undefined, kind: SlotKind::Param, initialized: true });
        }
    }
    let fv = cx.new_function_js(body_ast, Some(env), Some(cx.intern("anonymous")), None);
    let fo = fv.as_object().unwrap();
    cx.define_value(fo, pk(cx, "$src"), JSValue::from(Rc::<str>::from(src.as_str())), PropFlags::HIDDEN);
    Ok(fv)
}
