//! Builtins: realm construction + standard library installation.
//!
//! `create_realm` performs the cyclic prototype bootstrap in three phases:
//! 1. allocate every intrinsic proto with `proto: None`,
//! 2. patch prototype links,
//! 3. run per-class installers (each owns its own module file).

use crate::context::{Context, Realm, WellKnown};
use crate::object::*;
use crate::value::JSValue;

pub mod object;
pub mod function;
pub mod array;
pub mod string;
pub mod number;
pub mod boolean;
pub mod symbol;
pub mod error;
pub mod global;
pub mod collections;
pub mod json;
pub mod math;
pub mod regexp;
pub mod date;
pub mod promise;
pub mod reflect;
pub mod proxy;
pub mod stdlib;
pub mod typedarray;
pub mod iterator;
pub mod atomics;

/// Build the realm intrinsics. Called exactly once by `Context::new`.
pub fn create_realm(cx: &mut Context) -> Realm {
    // ---- phase 1: allocate protos unlinked ----
    let object_proto = cx.alloc_proto(ObjKind::Ordinary, "Object", None);
    let function_proto = cx.alloc_proto(ObjKind::Ordinary, "Function", None);
    let array_proto = cx.alloc_proto(ObjKind::Array, "Array", None);
    let string_proto = cx.alloc_proto(ObjKind::String, "String", None);
    let number_proto = cx.alloc_proto(ObjKind::Number, "Number", None);
    let boolean_proto = cx.alloc_proto(ObjKind::Boolean, "Boolean", None);
    let symbol_proto = cx.alloc_proto(ObjKind::Ordinary, "Symbol", None);
    let error_proto = cx.alloc_proto(ObjKind::Error, "Error", None);
    let date_proto = cx.alloc_proto(ObjKind::Date, "Date", None);
    let regexp_proto = cx.alloc_proto(ObjKind::RegExp, "RegExp", None);
    let map_proto = cx.alloc_proto(ObjKind::Map, "Map", None);
    let set_proto = cx.alloc_proto(ObjKind::Set, "Set", None);
    let weak_map_proto = cx.alloc_proto(ObjKind::WeakMap, "WeakMap", None);
    let weak_set_proto = cx.alloc_proto(ObjKind::WeakSet, "WeakSet", None);
    let promise_proto = cx.alloc_proto(ObjKind::Promise, "Promise", None);
    let array_buffer_proto = cx.alloc_proto(ObjKind::ArrayBuffer, "ArrayBuffer", None);
    let data_view_proto = cx.alloc_proto(ObjKind::DataView, "DataView", None);
    let typed_array_proto = cx.alloc_proto(ObjKind::Ordinary, "%TypedArray%.prototype", None);
    let iterator_proto = cx.alloc_proto(ObjKind::Ordinary, "Iterator", None);
    let iterator_helper_proto = cx.alloc_proto(ObjKind::Ordinary, "Iterator Helper", None);
    let array_iterator_proto = cx.alloc_proto(ObjKind::Ordinary, "Array Iterator", Some(iterator_proto));
    let map_iterator_proto = cx.alloc_proto(ObjKind::Ordinary, "Map Iterator", Some(iterator_proto));
    let set_iterator_proto = cx.alloc_proto(ObjKind::Ordinary, "Set Iterator", Some(iterator_proto));
    let wrap_iterator_proto = cx.alloc_proto(ObjKind::Ordinary, "Iterator Wrap", Some(iterator_proto));
    let generator_proto = cx.alloc_proto(ObjKind::Ordinary, "%GeneratorFunction.prototype%", None);
    let async_generator_proto = cx.alloc_proto(ObjKind::Ordinary, "%AsyncGeneratorFunction.prototype%", None);

    // ---- phase 2: link ----
    link_proto(cx, function_proto, Some(object_proto));
    for p in [
        array_proto,
        string_proto,
        number_proto,
        boolean_proto,
        symbol_proto,
        error_proto,
        date_proto,
        regexp_proto,
        map_proto,
        set_proto,
        weak_map_proto,
        weak_set_proto,
        promise_proto,
        array_buffer_proto,
        typed_array_proto,
        iterator_proto,
    ] {
        link_proto(cx, p, Some(object_proto));
    }
    link_proto(cx, data_view_proto, Some(typed_array_proto));
    link_proto(cx, generator_proto, Some(function_proto));
    link_proto(cx, async_generator_proto, Some(function_proto));

    // ---- well-known symbols ----
    let wks = WellKnown {
        iterator: cx.new_symbol(Some("Symbol.iterator")),
        async_iterator: cx.new_symbol(Some("Symbol.asyncIterator")),
        has_instance: cx.new_symbol(Some("Symbol.hasInstance")),
        to_primitive: cx.new_symbol(Some("Symbol.toPrimitive")),
        to_string_tag: cx.new_symbol(Some("Symbol.toStringTag")),
        species: cx.new_symbol(Some("Symbol.species")),
        unscopables: cx.new_symbol(Some("Symbol.unscopables")),
        match_: cx.new_symbol(Some("Symbol.match")),
        match_all: cx.new_symbol(Some("Symbol.matchAll")),
        replace: cx.new_symbol(Some("Symbol.replace")),
        search: cx.new_symbol(Some("Symbol.search")),
        split: cx.new_symbol(Some("Symbol.split")),
        is_concat_spreadable: cx.new_symbol(Some("Symbol.isConcatSpreadable")),
        async_dispose: cx.new_symbol(Some("Symbol.asyncDispose")),
        dispose: cx.new_symbol(Some("Symbol.dispose")),
    };

    let global = cx.alloc_proto(ObjKind::Global, "globalThis", Some(object_proto));

    let mut realm = Realm {
        global,
        object_proto,
        function_proto,
        array_proto,
        string_proto,
        number_proto,
        boolean_proto,
        symbol_proto,
        error_protos: std::collections::HashMap::new(),
        date_proto,
        regexp_proto,
        map_proto,
        set_proto,
        weak_map_proto,
        weak_set_proto,
        promise_proto,
        array_buffer_proto,
        data_view_proto,
        typed_array_proto,
        iterator_proto,
        iterator_helper_proto,
        array_iterator_proto,
        map_iterator_proto,
        set_iterator_proto,
        wrap_iterator_proto,
        generator_proto,
        async_generator_proto,
        // the resource-stack protos are allocated by `stdlib::install_stack`
        // (they need `realm.wks`, which only exists after this literal), and
        // the installer writes them back into the local `realm` before it is
        // installed.
        disposable_stack_proto: object_proto,
        async_disposable_stack_proto: object_proto,
        wks,
        ctors: std::collections::HashMap::new(),
    };

    // ---- phase 3: install stdlib (order matters: Object first) ----
    // Installers may read cx.realm() (wks/protos/global) while mutating the
    // local realm; attach the clone so those reads see real handles, then the
    // fully-mutated realm is returned and installed by Context::new.
    cx.realm = realm.clone();
    error::install(cx, &mut realm);
    object::install(cx, &mut realm);
    function::install(cx, &mut realm);
    array::install(cx, &mut realm);
    string::install(cx, &mut realm);
    number::install(cx, &mut realm);
    boolean::install(cx, &mut realm);
    symbol::install(cx, &mut realm);
    collections::install(cx, &mut realm);
    json::install(cx, &mut realm);
    math::install(cx, &mut realm);
    regexp::install(cx, &mut realm);
    date::install(cx, &mut realm);
    promise::install(cx, &mut realm);
    typedarray::install(cx, &mut realm);
    atomics::install(cx, &mut realm);
    iterator::install(cx, &mut realm);
    reflect::install(cx, &mut realm);
    proxy::install(cx, &mut realm);
    stdlib::install(cx, &mut realm);
    global::install(cx, &mut realm);

    realm
}

fn link_proto(cx: &mut Context, o: JSObject, p: Option<JSObject>) {
    if let Some(ObjectData::Ordinary { proto, .. }) = cx.heap.get_mut(o) {
        *proto = p;
    }
}

/// Define a hidden method on `obj`.
pub fn def_method(cx: &mut Context, obj: JSObject, name: &str, length: usize, call: crate::context::NativeFn) {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern(name));
    cx.define_value(obj, k, f, PropFlags { writable: true, enumerable: false, configurable: true });
}

/// Define a getter (+ optional setter) on `obj`. Spec built-in prototype
/// accessors are `enumerable: false, configurable: true` (String.prototype
/// .length, TypedArray/ArrayBuffer/DataView accessors, Function.prototype
/// .name, Error.prototype .name/.message) — an enumerable getter here leaks
/// through `for-in` over every instance.
pub fn def_getter(cx: &mut Context, obj: JSObject, name: &str, get: crate::context::NativeFn, set: Option<crate::context::NativeFn>) {
    let g = cx.new_native_fn(&format!("get {name}"), 0, get, JSValue::Undefined);
    let s = match set {
        Some(f) => cx.new_native_fn(&format!("set {name}"), 1, f, JSValue::Undefined),
        None => JSValue::Undefined,
    };
    let k = PropKey::Atom(cx.intern(name));
    cx.define_accessor(obj, k, g, s, PropFlags { writable: false, enumerable: false, configurable: true });
}

/// Put a constructor on the global and register it.
pub fn attach_ctor(cx: &mut Context, realm: &mut Realm, name: &'static str, ctor: JSValue) {
    if let JSValue::Object(o) = ctor {
        realm.ctors.insert(name, o);
        // genuine constructor: `new X()` and Reflect.construct(x,[],x) must work
        cx.mark_ctor(o);
    }
    let k = PropKey::Atom(cx.intern(name));
    cx.define_value(realm.global, k, ctor, PropFlags::HIDDEN);
}
