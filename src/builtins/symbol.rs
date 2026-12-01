//! Symbol namespace + Symbol.prototype installers.

use crate::context::{Context, Realm};
use crate::error::JsResult;
use crate::object::*;
use crate::value::JSValue;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    // Symbol(...) callable: symbols are NOT constructible. The callable IS
    // the namespace — well-knowns and Symbol.for live on it.
    let symbol_call = cx.new_native_fn("Symbol", 0, symbol_call_native, JSValue::Undefined);
    let ns = symbol_call.as_object().unwrap();
    // symbols are NOT constructible: `new Symbol()` must TypeError
    cx.mark_no_ctor(ns);
    let wks = &realm.wks;
    for (name, v) in [
        ("iterator", &wks.iterator),
        ("asyncIterator", &wks.async_iterator),
        ("hasInstance", &wks.has_instance),
        ("toPrimitive", &wks.to_primitive),
        ("toStringTag", &wks.to_string_tag),
        ("species", &wks.species),
        ("unscopables", &wks.unscopables),
        ("match", &wks.match_),
        ("matchAll", &wks.match_all),
        ("replace", &wks.replace),
        ("search", &wks.search),
        ("split", &wks.split),
        ("isConcatSpreadable", &wks.is_concat_spreadable),
        ("asyncDispose", &wks.async_dispose),
        ("dispose", &wks.dispose),
    ] {
        let k = PropKey::Atom(cx.intern(name));
        cx.define_value(ns, k, v.clone(), PropFlags::READ_ONLY);
    }
    // Symbol.for / Symbol.keyFor
    let for_fn = cx.new_native_fn("for", 1, symbol_for_native, JSValue::Undefined);
    let keyfor_fn = cx.new_native_fn("keyFor", 1, symbol_keyfor_native, JSValue::Undefined);
    let k_for = cx.intern("for");
    cx.define_value(ns, PropKey::Atom(k_for), for_fn, PropFlags::HIDDEN);
    let k_keyfor = cx.intern("keyFor");
    cx.define_value(ns, PropKey::Atom(k_keyfor), keyfor_fn, PropFlags::HIDDEN);
    // Symbol[Symbol.hasInstance]: symbols are never instances of Symbol.
    let si_false = cx.new_native_fn("[Symbol.hasInstance]", 1, |_cx, _this, _args, _f| Ok(JSValue::FALSE), JSValue::Undefined);
    if let (JSValue::Object(so), Some(hi)) = (symbol_call.clone(), realm.wks.has_instance.as_symbol()) {
        cx.define_value(so, PropKey::Symbol(hi), si_false, PropFlags::READ_ONLY);
    }
    // attach the namespace object as the global `Symbol`
    let gk = PropKey::Atom(cx.intern("Symbol"));
    cx.define_value(realm.global, gk, symbol_call.clone(), PropFlags::HIDDEN);
    // Symbol.prototype (non-writable, non-enumerable, non-configurable —
    // spec 20.2.3): primitive-base member access (`Symbol().test262`) and
    // `Object.setPrototypeOf(Number.prototype, …)` chains need it visible
    let pk_proto = cx.intern("prototype");
    cx.define_value(ns, PropKey::Atom(pk_proto), JSValue::Object(realm.symbol_proto), PropFlags { writable: false, enumerable: false, configurable: false });
    if let JSValue::Object(co) = symbol_call {
        realm.ctors.insert("Symbol", co);
    }

    // Symbol.prototype methods
    let proto = realm.symbol_proto;
    // description getter
    let desc_get = cx.new_native_fn("description", 0, description_get_native, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("description"));
    cx.define_accessor(proto, k, desc_get, JSValue::Undefined, PropFlags::ACCESSOR);
    crate::builtins::def_method(cx, proto, "toString", 0, symbol_to_string_native);
    crate::builtins::def_method(cx, proto, "valueOf", 0, symbol_valueof_native);
    // Symbol.prototype@@toPrimitive returns the symbol itself
    let tp = cx.new_native_fn("[Symbol.toPrimitive]", 0, symbol_to_primitive_native, JSValue::Undefined);
    let wtp = realm.wks.to_primitive.clone();
    let tp_key = symbol_propkey(cx, &wtp);
    cx.define_accessor(proto, tp_key, tp, JSValue::Undefined, PropFlags::ACCESSOR);
}

fn symbol_propkey(cx: &mut Context, sym: &JSValue) -> PropKey {
    match sym.as_symbol() {
        Some(o) => PropKey::Symbol(o),
        None => PropKey::Atom(cx.intern("<non-symbol>")),
    }
}

/// Symbol(desc?) — callable, never via new.
fn symbol_call_native(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let desc = match args.first() {
        Some(v) if !v.is_undefined() => Some(cx.to_string(v.clone())?),
        _ => None,
    };
    Ok(cx.new_symbol(desc.as_deref()))
}

fn symbol_for_native(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let key = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    Ok(cx.symbol_for(&key))
}

fn symbol_keyfor_native(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = args.first().cloned().unwrap_or(JSValue::Undefined);
    match cx.symbol_key_for(s) {
        Some(k) => Ok(JSValue::from(k)),
        None => Ok(JSValue::Undefined),
    }
}

fn description_get_native(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match cx.symbol_desc(this) {
        Some(d) => Ok(JSValue::from(d)),
        None => Ok(JSValue::Undefined),
    }
}

fn symbol_to_string_native(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // Symbol(obj) accepts primitives only; wrapper symbols are objects here.
    let desc = match &this {
        JSValue::Symbol(o) => cx.symbol_desc(JSValue::Symbol(*o)).map(|s| s.to_string()),
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::SymbolObj { desc: Some(d), .. }) => Some(d.to_string()),
            _ => None,
        },
        _ => None,
    };
    let s = match desc {
        Some(d) => format!("Symbol({d})"),
        None => "Symbol()".to_string(),
    };
    Ok(JSValue::from(std::rc::Rc::<str>::from(s.as_str())))
}

fn symbol_valueof_native(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match &this {
        JSValue::Symbol(_) => Ok(this.clone()),
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::SymbolObj { .. }) => {
                // un-wrap: return the same symbol identity
                Ok(this.clone())
            }
            _ => Err(crate::error::JsError::type_err("not a Symbol")),
        },
        _ => Err(crate::error::JsError::type_err("not a Symbol")),
    }
}

fn symbol_to_primitive_native(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}
