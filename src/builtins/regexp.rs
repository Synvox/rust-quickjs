//! RegExp constructor + prototype over the engine in `crate::regexp`.

use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::regexp::{self, LreFlags, MatchInfo, RegExpData};
use crate::value::{Atom, JSValue, JsStr};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let ctor = cx.new_native_ctor("RegExp", 2, regexp_ctor, JSValue::Undefined, Some((ObjKind::RegExp, "RegExp")));
    // callable without `new` (spec 22.2.1): `RegExp("a")` === `new RegExp("a")`
    cx.mark_callable(ctor.as_object().unwrap());
    let proto = realm.regexp_proto;

    // relink: the ctor's auto-generated orphan prototype is replaced by the
    // realm's `RegExp.prototype` (where accessors + @@match live)
    let ctor_o = ctor.as_object().unwrap();
    let proto_key = PropKey::Atom(cx.intern("prototype"));
    if let Some(Prop::Data { value: JSValue::Object(auto), .. }) = cx.heap.own_prop(ctor_o, &proto_key) {
        let auto = *auto;
        cx.heap.free(auto);
    }
    cx.define_value(ctor_o, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    let ck = cx.intern("constructor");
    cx.define_value(proto, PropKey::Atom(ck), ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    def_acc(cx, proto, "source", acc_source);
    def_acc(cx, proto, "flags", acc_flags);
    def_acc(cx, proto, "global", acc_flag_global);
    def_acc(cx, proto, "ignoreCase", acc_flag_ignore_case);
    def_acc(cx, proto, "multiline", acc_flag_multiline);
    def_acc(cx, proto, "sticky", acc_flag_sticky);
    def_acc(cx, proto, "unicode", acc_flag_unicode);
    def_acc(cx, proto, "unicodeSets", acc_flag_unicode_sets);
    def_acc(cx, proto, "dotAll", acc_flag_dot_all);
    def_acc(cx, proto, "hasIndices", acc_flag_has_indices);

    // RegExp.escape (ES2025 Annex B): escape every SyntaxCharacter and every
    // ASCII digit. The map is stateless per codepoint, so a rope and its
    // flattened equivalent escape identically.
    crate::builtins::def_method(cx, ctor_o, "escape", 1, regexp_escape);

    crate::builtins::def_method(cx, proto, "exec", 1, regexp_exec);
    crate::builtins::def_method(cx, proto, "test", 1, regexp_test);
    crate::builtins::def_method(cx, proto, "toString", 0, regexp_to_string);
    crate::builtins::def_method(cx, proto, "compile", 2, regexp_compile);

    let wks: [(&JSValue, &str, u32, crate::context::NativeFn); 5] = [
        (&realm.wks.match_, "[Symbol.match]", 1, regexp_match_method),
        (&realm.wks.match_all, "[Symbol.matchAll]", 1, regexp_match_all_method),
        (&realm.wks.replace, "[Symbol.replace]", 2, regexp_replace_method),
        (&realm.wks.search, "[Symbol.search]", 1, regexp_search_method),
        (&realm.wks.split, "[Symbol.split]", 2, regexp_split_method),
    ];
    for (sv, nm, ln, f) in wks {
        if let Some(so) = sv.as_symbol() {
            let nf = cx.new_native_fn(nm, ln as usize, f, JSValue::Undefined);
            cx.define_value(proto, PropKey::Symbol(so), nf, PropFlags::HIDDEN);
        }
    }

    // @@species getter → the receiver constructor (spec 22.2.5): plain
    // `RegExp[Symbol.species]` is RegExp; a subclass inherits the getter and
    // its receiver IS the subclass
    if let Some(co) = ctor.as_object() {
        let sp = cx.new_native_fn("get [Symbol.species]", 0, |_cx, this, _a, _f| Ok(this), JSValue::Undefined);
        let spk = PropKey::symbol(realm.wks.species.as_symbol().unwrap());
        cx.define_accessor(co, spk, sp, JSValue::Undefined, PropFlags { writable: false, enumerable: false, configurable: true });
    }

    crate::builtins::attach_ctor(cx, realm, "RegExp", ctor);
}

type Getter = fn(&mut Context, JSValue, &[JSValue], JSObject) -> JsResult<JSValue>;

fn def_acc(cx: &mut Context, proto: JSObject, name: &str, get: Getter) {
    let key = cx.intern(name);
    let gname = format!("get {name}");
    let g = cx.new_native_fn(&gname, 0, get, JSValue::Undefined);
    // spec 22.2.7: RegExp.prototype accessors are non-enumerable, configurable
    cx.define_accessor(proto, PropKey::Atom(key), g, JSValue::Undefined, PropFlags { writable: false, enumerable: false, configurable: true });
}

fn as_regexp(cx: &mut Context, this: &JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) => match cx.heap.get(o) {
            Some(ObjectData::RegExp { .. }) => Ok(o),
            _ => Err(JsError::type_err("not a RegExp")),
        },
        None => Err(JsError::type_err("not a RegExp")),
    }
}

/// spec `RegExpHasFlag(R, flag)`: ToBoolean(Get(R, flag)) — legal on any
/// object (ng-pinned: a fake receiver answers through its own properties)
fn has_flag(cx: &mut Context, this: &JSValue, flag: &str) -> JsResult<bool> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an Object"))?;
    let v = cx.get_obj(o, JSValue::from(flag))?;
    Ok(Context::to_boolean(v))
}

/// spec `RegExpGetGlobalFlag`/`RegExpGetUnicodeFlag`: property reads, not
/// internal-slot reads — a subclass/fake receiver drives the semantics
/// UTF-16 slice -> engine string
fn use_string(v: &[u16]) -> JsStr {
    JsStr::new(Rc::<str>::from(String::from_utf16_lossy(v).as_str()) as Rc<str>)
}

/// engine string from an owned Rc<str>
fn strv(s: Rc<str>) -> JSValue {
    JSValue::Str(JsStr::new(s))
}

fn utf16_sub(s: &[u16], a: usize, b: usize) -> String {
    let a = a.min(s.len());
    let b = b.max(a).min(s.len());
    String::from_utf16_lossy(&s[a..b])
}

/// `Get(obj,"length")` -> ToLength (ng `js_get_length*` for exec results)
fn array_like_len(cx: &mut Context, v: JSValue) -> JsResult<usize> {
    let lv = cx.get(v, JSValue::from("length"))?;
    cx.to_len(lv)
}

/// spec `AdvanceStringIndex(S, index, unicode)`
fn advance_index(utf: &[u16], index: usize, unicode: bool) -> usize {
    if !unicode || index + 1 >= utf.len() {
        return index + 1;
    }
    let c = utf[index];
    if (0xD800..0xDC00).contains(&c) && (0xDC00..0xE000).contains(&utf[index + 1]) {
        index + 2
    } else {
        index + 1
    }
}

fn flags_of(cx: &mut Context, this: &JSValue) -> JsResult<Rc<str>> {
    let o = as_regexp(cx, &this)?;
    match cx.heap.get(o) {
        Some(ObjectData::RegExp { flags, .. }) => Ok(flags.clone()),
        _ => Err(JsError::type_err("not a RegExp")),
    }
}

/// `get flags` (ng `js_regexp_get_flags`): Get each flag property in spec
/// order (`d`,`g`,`i`,`m`,`s`,`u`,`v`,`y`), ToBool, concat — a NATIVE
/// regexp answers through the INTERNAL getters above, a FAKE receiver
/// through its own properties (flags/coercion-*.js pin the Get chain).
fn acc_flags_generic(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let mut out = String::new();
    let mut push_flag = |cx: &mut Context, name: &str, ch: char| -> JsResult<()> {
        let v = cx.get(this.clone(), JSValue::from(name))?;
        if Context::to_boolean(v) {
            out.push(ch);
        }
        Ok(())
    };
    push_flag(cx, "hasIndices", 'd')?;
    push_flag(cx, "global", 'g')?;
    push_flag(cx, "ignoreCase", 'i')?;
    push_flag(cx, "multiline", 'm')?;
    push_flag(cx, "dotAll", 's')?;
    push_flag(cx, "unicode", 'u')?;
    push_flag(cx, "unicodeSets", 'v')?;
    push_flag(cx, "sticky", 'y')?;
    Ok(JSValue::Str(JsStr::from(out)))
}

/// `get source` (ng `js_regexp_get_source`): the native pattern, `/(...)/`
/// style slashes escaped OUTSIDE character classes; the bare prototype (and
/// an empty pattern) reports "(?:)"; anything without a pattern reads its
/// own `source` property ("(?:)" when undefined).
fn acc_source(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an Object"))?;
    // ng checks the class prototype FIRST (before the slot read) — the
    // proto has no [[RegExpMatcher]] and `Get("source")` here would
    // re-enter this getter
    if this.same_value(&JSValue::Object(cx.realm().regexp_proto)) {
        return Ok(JSValue::from("(?:)"));
    }
    let native = match cx.heap.get(o) {
        Some(ObjectData::RegExp { source, .. }) => Some(source.clone()),
        _ => None,
    };
    if let Some(native) = native {
        if native.is_empty() {
            return Ok(JSValue::from("(?:)"));
        }
        let chars: Vec<char> = native.chars().collect();
        let mut out = String::with_capacity(native.len() + 4);
        let mut in_class = false;
        let mut i = 0usize;
        while i < chars.len() {
            let mut c = chars[i];
            let mut pair: Option<char> = None;
            match c {
                '\\' => {
                    if i + 1 < chars.len() {
                        pair = Some(chars[i + 1]);
                        i += 1;
                    }
                }
                ']' => in_class = false,
                '[' => {
                    if !in_class {
                        if i + 1 < chars.len() && chars[i + 1] == ']' {
                            pair = Some(']');
                            i += 1;
                        }
                        in_class = true;
                    }
                }
                '\n' => {
                    c = '\\';
                    pair = Some('n');
                }
                '\r' => {
                    c = '\\';
                    pair = Some('r');
                }
                '/' => {
                    if !in_class {
                        c = '\\';
                        pair = Some('/');
                    }
                }
                _ => {}
            }
            out.push(c);
            if let Some(p2) = pair {
                out.push(p2);
            }
            i += 1;
        }
        return Ok(JSValue::Str(JsStr::from(out)));
    }
    // ng: anything WITHOUT [[RegExpMatcher]] (other than the bare proto)
    // TypeErrors — the generic `source`-property read is not ng behavior
    Err(JsError::type_err("RegExp object expected"))
}

fn acc_flags(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    // ng `js_regexp_get_flags`: Get every flag property in canonical order
    // (`dgimsuvy`), ToBool, concat. A native regexp answers each through
    // its inherited internal getter; a shadowing accessor (or fake
    // receiver) is observed here — there is no bytecode fast path
    acc_flags_generic(cx, this, args, f)
}

/// ng `js_regexp_get_flag`: native regexp → bytecode flag bit; the bare
/// RegExp.prototype → `undefined`; anything else → TypeError (the getters
/// are NOT generic receivers)
fn internal_flag(cx: &mut Context, this: &JSValue, f: fn(&LreFlags) -> bool) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an Object"))?;
    match cx.heap.get(o) {
        Some(ObjectData::RegExp { flags, .. }) => Ok(JSValue::Bool(f(&LreFlags::parse(flags)))),
        _ => {
            if this.same_value(&JSValue::Object(cx.realm().regexp_proto)) {
                Ok(JSValue::Undefined)
            } else {
                Err(JsError::type_err("not a RegExp"))
            }
        }
    }
}
fn acc_flag_global(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.global)
}
fn acc_flag_ignore_case(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.ignore_case)
}
fn acc_flag_multiline(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.multiline)
}
fn acc_flag_sticky(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.sticky)
}
fn acc_flag_unicode(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.unicode)
}
fn acc_flag_unicode_sets(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.unicode_sets)
}
fn acc_flag_dot_all(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.dot_all)
}
fn acc_flag_has_indices(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    internal_flag(cx, &this, |x| x.has_indices)
}

fn regexp_ctor(cx: &mut Context, this: JSObject, args: &[JSValue], _new_target: JSObject) -> JsResult<JSValue> {
    let pat_v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let flags_v = args.get(1).cloned().unwrap_or(JSValue::Undefined);

    // spec new RegExp(pattern, flags): IsRegExp(pattern) reads `@@match`
    // (ng js_is_regexp) on EVERY object; a regexp source is copied
    // verbatim, a duck-regexp reads `source`/`flags` properties (undefined
    // source → "(?:)")
    let (src, flags): (Rc<str>, Rc<str>) = if let Some(ro) = pat_v.as_object() {
        let is_regexp = {
            let mm = cx.get(pat_v.clone(), cx.realm().wks.match_.clone())?;
            mm.is_object() && cx.is_callable(mm.as_object().unwrap())
        };
        if is_regexp {
            if let Some(ObjectData::RegExp { source, flags, .. }) = cx.heap.get(ro) {
                let s = source.clone();
                let f = if flags_v.is_undefined() { flags.clone() } else { let f = cx.to_string(flags_v)?; validate_flags(&f)?; f };
                (s, f)
            } else {
                let sv = cx.get(pat_v.clone(), JSValue::from("source"))?;
                let s = if sv.is_undefined() { Rc::from("(?:)") } else { cx.to_string(sv)? };
                let f = if flags_v.is_undefined() {
                    let pf = cx.get(pat_v.clone(), JSValue::from("flags"))?;
                    cx.to_string(pf)?
                } else {
                    let f = cx.to_string(flags_v)?;
                    validate_flags(&f)?;
                    f
                };
                (s, f)
            }
        } else {
            (cx.to_string(pat_v)?, str_of_flags(cx, flags_v)?)
        }
    } else {
        (str_of_pat(cx, pat_v)?, str_of_flags(cx, flags_v)?)
    };

    let re = match regexp::compile(&src, LreFlags::parse(&flags)) {
        Ok(re) => Some(Rc::new(re)),
        Err(e) => return Err(JsError::syntax(&e.message, crate::ast::Loc::UNKNOWN)),
    };

    let default_proto = cx.realm().regexp_proto;
    let rx_atom = cx.intern("RegExp");
    let (proto, props) = match cx.heap.get_mut(this) {
        Some(ObjectData::Ordinary { proto, props, .. }) => (*proto, std::mem::take(props)),
        _ => (None, PropMap::new()),
    };
    let proto = proto.unwrap_or(default_proto);
    if let Some(od) = cx.heap.get_mut(this) {
        *od = ObjectData::RegExp {
            shape: Shape::new(ObjKind::RegExp, rx_atom),
            proto: Some(proto),
            props,
            source: src,
            flags,
            re: re,
        };
    }
    let lk = cx.intern("lastIndex");
    cx.define_value(this, PropKey::Atom(lk), JSValue::number(0.0), PropFlags { writable: true, enumerable: false, configurable: false });
    Ok(JSValue::Object(this))
}

fn str_of_pat(cx: &mut Context, v: JSValue) -> JsResult<Rc<str>> {
    if v.is_undefined() {
        Ok(Rc::from("(?:)"))
    } else {
        cx.to_string(v)
    }
}

/// flag-string validation (spec new RegExp / literal): only dgimsuvy,
/// each at most once; u+v together is a SyntaxError
fn validate_flags(f: &str) -> JsResult<()> {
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
            _ => return Err(JsError::syntax(&format!("invalid regular expression flags: {c}"), crate::ast::Loc::UNKNOWN)),
        };
        if seen & bit != 0 {
            return Err(JsError::syntax("invalid regular expression flags: duplicate", crate::ast::Loc::UNKNOWN));
        }
        seen |= bit;
    }
    if seen & (1 << 5) != 0 && seen & (1 << 6) != 0 {
        return Err(JsError::syntax("invalid regular expression flags: u and v", crate::ast::Loc::UNKNOWN));
    }
    Ok(())
}

fn str_of_flags(cx: &mut Context, v: JSValue) -> JsResult<Rc<str>> {
    if v.is_undefined() {
        Ok(Rc::from(""))
    } else {
        let f = cx.to_string(v)?;
        validate_flags(&f)?;
        Ok(f)
    }
}

fn last_index(cx: &mut Context, o: JSObject) -> JsResult<usize> {
    let k = cx.intern("lastIndex");
    let v = cx.get_obj(o, JSValue::Str(JsStr::new(k.0.clone()))).ok();
    let n = match v {
        Some(v) => cx.to_number(v)?,
        None => 0.0,
    };
    let i = crate::number::to_integer(n);
    if n.is_nan() || i <= 0.0 {
        Ok(0)
    } else if i >= 9007199254740991.0 {
        Ok(9007199254740991)
    } else {
        Ok(i as usize)
    }
}

/// `Set(rx, "lastIndex", v, true)` — spec's [[Set]] for the lastIndex
/// updates in RegExpBuiltinExec / the method loops is ALWAYS strict: a
/// non-writable `lastIndex` is an observable TypeError, independent of the
/// caller's code (node/ng agree; `builtin-success-y-set-lastindex-err.js`).
fn set_last_index(cx: &mut Context, o: JSObject, v: usize) -> JsResult<()> {
    let k = cx.intern("lastIndex");
    cx.set_obj(o, JSValue::Str(JsStr::new(k.0.clone())), JSValue::number(v as f64), true)
}

/// The same write where the receiver is a fresh species clone (split /
/// matchAll matcher) or the write is an emulation detail the spec leaves
/// unspecified — failures stay silent there.
fn set_last_index_quiet(cx: &mut Context, o: JSObject, v: usize) {
    let _ = set_last_index(cx, o, v);
}

/// Run the engine on (pattern owner `o`, receiver string). Zero-length
/// sticky/global matches advance lastIndex by 1 per spec.
fn exec_one(cx: &mut Context, o: JSObject, input: &str) -> JsResult<JSValue> {
    // ng js_regexp_builtin_exec order: ToString(input) already done by the
    // caller → Get(R,"lastIndex")+ToLength (a valueOf may RECOMPILE the
    // receiver here, js_regexp_compile mutates it in place) → the program
    // and flags are fetched AFTER the coercion, so the fresh bytecode runs
    let utf: Vec<u16> = input.encode_utf16().collect();
    let li = last_index(cx, o)?;
    let (re, flags) = match cx.heap.get(o) {
        Some(ObjectData::RegExp { re: Some(re), flags, .. }) => (re.clone(), LreFlags::parse(flags)),
        Some(ObjectData::RegExp { .. }) => return Err(JsError::type_err("invalid RegExp")),
        _ => return Err(JsError::type_err("RegExp object expected")),
    };
    let start = if flags.global || flags.sticky { li } else { 0 };
    if start > utf.len() {
        if flags.global || flags.sticky {
            set_last_index(cx, o, 0);
        }
        return Ok(JSValue::Null);
    }
    match re.execute(&utf, start) {
        Some(mi) => {
            let end = mi.caps.first().and_then(|c| *c).map(|c| c.end).unwrap_or(start);
            if flags.global || flags.sticky {
                // BuiltinExec sets lastIndex to the match END only; the
                // +1 bump for a zero-length match belongs to the calling
                // loops (Symbol.match / matchAll / replace), not here —
                // node: /a*/g stuck at 0 forever; `"bab".match(/a*/g)`
                // advances in the match loop
                set_last_index(cx, o, end)?;
            }
            Ok(build_match_array(cx, &mi, &re, &utf, input, flags.has_indices))
        }
        None => {
            if flags.global || flags.sticky {
                set_last_index(cx, o, 0)?;
            }
            Ok(JSValue::Null)
        }
    }
}

fn build_match_array(cx: &mut Context, mi: &MatchInfo, re: &Rc<RegExpData>, utf: &[u16], input: &str, has_indices: bool) -> JSValue {
    let elems: Vec<JSValue> = mi
        .caps
        .iter()
        .map(|c| match c {
            Some(cap) => {
                let s = String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]);
                JSValue::from(Rc::<str>::from(s.as_str()))
            }
            None => JSValue::Undefined,
        })
        .collect();
    let arr = cx.new_array_of(elems);
    if let Some(ao) = arr.as_object() {
        // ng/js_regexp_builtin_exec property layout (all CreateDataProperty,
        // enumerable): numeric captures, then index, input, groups, indices
        let start = mi.caps.first().and_then(|c| *c).map(|c| c.start).unwrap_or(0);
        let ik = cx.intern("index");
        cx.define_value(ao, PropKey::Atom(ik), JSValue::number(start as f64), PropFlags::DEFAULT);
        let inpk = cx.intern("input");
        cx.define_value(ao, PropKey::Atom(inpk), JSValue::from(Rc::<str>::from(input)), PropFlags::DEFAULT);
        // named groups sub-object when any group is named
        let mut named: Vec<(usize, String)> = Vec::new();
        for gi in 1..mi.caps.len() {
            if let Some(name) = re.group_name(gi) {
                named.push((gi, name.to_string()));
            }
        }
        // `groups`: ALWAYS own (undefined when unnamed; a null-prototype
        // object when named — ng NewObjectProto(JS_NULL))
        let mut go = JSValue::Undefined;
        if !named.is_empty() {
            let gv = cx.new_object(None);
            if let Some(g) = gv.as_object() {
                for &(gi, ref name) in named.iter() {
                    let val = match mi.caps.get(gi) {
                        Some(Some(cap)) => {
                            let s = String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]);
                            JSValue::from(Rc::<str>::from(s.as_str()))
                        }
                        _ => JSValue::Undefined,
                    };
                    let nk = cx.intern(name);
                    cx.define_value(g, PropKey::Atom(nk), val, PropFlags::DEFAULT);
                }
            }
            go = gv;
        }
        let gk = cx.intern("groups");
        cx.define_value(ao, PropKey::Atom(gk), go, PropFlags::DEFAULT);
        // `d` flag: ng emits `indices` — [start,end] array per capture,
        // `undefined` for unmatched groups; `indices.groups` (proto-null)
        // mirrors the named captures where the matched alternative WINS
        // (a later undefined never clobbers)
        if has_indices {
            fn span_of(cx: &mut Context, mi: &MatchInfo, gi: usize) -> JSValue {
                match mi.caps.get(gi).copied().flatten() {
                    Some(cap) => cx.new_array_of(vec![JSValue::number(cap.start as f64), JSValue::number(cap.end as f64)]),
                    None => JSValue::Undefined,
                }
            }
            let idx_elems: Vec<JSValue> = (0..mi.caps.len()).map(|gi| span_of(cx, mi, gi)).collect();
            let idxarr = cx.new_array_of(idx_elems);
            let io = idxarr.as_object().unwrap();
            let ik = cx.intern("indices");
            cx.define_value(ao, PropKey::Atom(ik), idxarr, PropFlags::DEFAULT);
            if !named.is_empty() {
                // null prototype like ng (JS_NewObjectProto, JS_NULL)
                let ig = cx.new_object(None);
                let igo = ig.as_object().unwrap();
                for &(gi, ref name) in named.iter() {
                    let nk = cx.intern(name);
                    let v = span_of(cx, mi, gi);
                    // matched-wins: never overwrite an existing entry with
                    // undefined via redefinition (ng checks HasProperty)
                    if v.is_undefined() && cx.heap.own_prop(igo, &PropKey::Atom(nk.clone())).is_some() {
                        continue;
                    }
                    cx.define_value(igo, PropKey::Atom(nk), v, PropFlags::DEFAULT);
                }
                let igk = cx.intern("groups");
                cx.define_value(io, PropKey::Atom(igk), ig, PropFlags::DEFAULT);
            } else {
                // ng ALWAYS defines `indices.groups` (undefined when the
                // regexp has no names) — own property, enumerable
                let igk = cx.intern("groups");
                cx.define_value(io, PropKey::Atom(igk), JSValue::Undefined, PropFlags::DEFAULT);
            }
        }
    }
    arr
}

fn regexp_exec(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    // ToString first (ng converts argv[0] before the lastIndex read)
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    exec_one(cx, o, &input)
}

fn regexp_test(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    // spec 22.2.6.15: RegExpExec (native builtin OR the receiver's own
    // `exec`), truthiness of the result
    let r = regexp_exec_generic(cx, &this, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::Bool(!r.is_null()))
}

/// `RegExpExec(R, S)` (spec 22.2.6.11.1, ng `JS_RegExpExec`): a callable
/// `exec` property runs against the receiver (any object works); otherwise
/// the native builtin executes.
fn regexp_exec_generic(cx: &mut Context, r: &JSValue, s: JSValue) -> JsResult<JSValue> {
    let ro = r.as_object().ok_or_else(|| JsError::type_err("not an Object"))?;
    let m = cx.get_obj(ro, JSValue::from("exec"))?;
    if let Some(mo) = m.as_object() {
        if cx.is_callable(mo) {
            let ret = cx.call(m, JSValue::Object(ro), &[s])?;
            if !ret.is_object() && !ret.is_null() {
                return Err(JsError::type_err("RegExp exec method must return an object or null"));
            }
            return Ok(ret);
        }
    }
    // no callable `exec`: the native builtin (exec_one re-checks the
    // compiled program AFTER the lastIndex coercion)
    let sin = cx.to_string(s)?;
    exec_one(cx, ro, &sin)
}

fn regexp_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let (src_s, flags) = match cx.heap.get(o) {
        Some(ObjectData::RegExp { source, flags, .. }) => (source.clone(), flags.clone()),
        _ => return Err(JsError::type_err("not a RegExp")),
    };
    let full = format!("/{src_s}/{flags}");
    Ok(JSValue::Str(JsStr::new(Rc::from(full.as_str()))))
}

/// `RegExp.escape(S)` (ES2025): `ToString` the argument, then prefix a
/// backslash to every RegExp SyntaxCharacter and every ASCII digit. Every
/// other codepoint is copied verbatim. The decision depends only on the
/// single codepoint, so identical character sequences always escape to
/// identical output regardless of how the input string was assembled.
fn regexp_escape(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut out = String::with_capacity(s.len() * 2);
    for c in s.chars() {
        if matches!(c,
            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
            | '0'..='9')
        {
            out.push('\\');
        }
        out.push(c);
    }
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

fn this_nothing(cx: &Context) -> JSObject {
    cx.realm.global
}

// ——— well-known symbol methods (simplified semantics; documented gaps) ———

/// spec 22.2.6.7 `RegExp.prototype [ @@match ] ( S )`, ng-faithful:
/// ToString(S) → ToString(Get(R,"flags")) → global? single RegExpExec :
/// collect-loop; all lastIndex traffic through the receiver ([[Get]]/[[Set]]).
fn regexp_match_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let fv = cx.get(this.clone(), JSValue::from("flags"))?;
    let flags = cx.to_string(fv)?;
    let utf: Vec<u16> = s.encode_utf16().collect();
    let global = flags.contains('g');
    if !global {
        return regexp_exec_generic(cx, &this, strv(s));
    }
    let full_unicode = flags.contains('u') || flags.contains('v');
    set_last_index(cx, this.as_object().unwrap(), 0)?;
    let mut out: Vec<JSValue> = Vec::new();
    loop {
        let z = regexp_exec_generic(cx, &this, strv(s.clone()))?;
        if z.is_null() {
            break;
        }
        let matched = { let mv=cx.get(z.clone(), JSValue::number(0.0))?; cx.to_string(mv)? };
        let empty = matched.is_empty();
        out.push(strv(matched));
        if empty {
            let li = { let lv=cx.get(this.clone(), JSValue::from("lastIndex"))?; cx.to_len(lv)? };
            let nx = advance_index(&utf, li, full_unicode);
            cx.set(this.clone(), JSValue::from("lastIndex"), JSValue::number(nx as f64), true)?;
        }
    }
    if out.is_empty() {
        return Ok(JSValue::Null);
    }
    Ok(cx.new_array_of(out))
}

/// @@matchAll (ng `js_regexp_Symbol_matchAll`): species matcher `new C(R,
/// ToString(flags))`, lastIndex copied onto it, then a live iterator whose
/// `next` runs RegExpExec through the MATCHER (generic exec — duck matchers
/// work; the global flag taken from the ORIGINAL receiver's flags string)
fn regexp_match_all_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let c = species_ctor(cx, &this)?;
    let fv = cx.get(this.clone(), JSValue::from("flags"))?;
    let flags = cx.to_string(fv)?;
    let matcher = cx.construct(c.clone(), &[this.clone(), strv(flags.clone())], Some(c.clone()))?;
    let mo = matcher.as_object().ok_or_else(|| JsError::type_err("species must build an object"))?;
    let li = { let lv=cx.get(this.clone(), JSValue::from("lastIndex"))?; cx.to_len(lv)? };
    cx.set(JSValue::Object(mo), JSValue::from("lastIndex"), JSValue::number(li as f64), true)?;
    let global = flags.contains('g');
    let full_unicode = flags.contains('u') || flags.contains('v');
    new_regexp_string_iter(cx, matcher, s, global, full_unicode)
}

/// spec `RegExpStringIterator(R, S, global, fullUnicode)` (ng
/// JS_CLASS_REGEXP_STRING_ITERATOR): hidden state, `next` = one
/// RegExpExec; empty match → AdvanceStringIndex on lastIndex; non-global
/// completes after one match; exhausted → lastIndex reset, {done:true}.
pub fn new_regexp_string_iter(cx: &mut Context, matcher: JSValue, s: Rc<str>, global: bool, full_unicode: bool) -> JsResult<JSValue> {
    let it_shape = cx.intern("RegExp String Iterator");
    let rip = cx.realm().iterator_proto;
    let proto = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, it_shape),
        proto: Some(rip),
        props: PropMap::new(),
    });
    let it = cx.new_object(Some(proto));
    let io = it.as_object().unwrap();
    let flags_word = (global as u32) | ((full_unicode as u32) << 1);
    let k_rsi = cx.intern("$rsi");
    let k_re = cx.intern("$re");
    let k_str = cx.intern("$str");
    cx.define_value(io, PropKey::Atom(k_rsi), JSValue::number(flags_word as f64), PropFlags::HIDDEN);
    cx.define_value(io, PropKey::Atom(k_re), matcher, PropFlags::HIDDEN);
    cx.define_value(io, PropKey::Atom(k_str), JSValue::Str(JsStr::new(s)), PropFlags::HIDDEN);
    crate::builtins::def_method(cx, io, "next", 0, regexp_string_iter_next);
    Ok(it)
}

fn regexp_string_iter_next(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let guard = || JsError::type_err("RegExp String Iterator.prototype.next called on incompatible receiver");
    let io = this.as_object().ok_or_else(guard)?;
    let k_re = PropKey::Atom(Atom::from("$re"));
    let k_str = PropKey::Atom(Atom::from("$str"));
    let k_st = PropKey::Atom(Atom::from("$rsi"));
    let (rx, sw) = match (cx.heap.own_prop(io, &k_re), cx.heap.own_prop(io, &k_str)) {
        (Some(Prop::Data { value: r, .. }), Some(Prop::Data { value: JSValue::Str(s), .. })) => (r.clone(), s.clone()),
        _ => return Err(guard()),
    };
    let fw = match cx.heap.own_prop(io, &k_st) {
        Some(Prop::Data { value: JSValue::Number(n), .. }) => *n as u32,
        _ => return Err(guard()),
    };
    let global = (fw & 1) != 0;
    let full_unicode = (fw & 2) != 0;
    let utf: Vec<u16> = sw.utf16();
    // done state: {value:undefined,done:true} forever (ng it->done)
    if (fw & 4) != 0 {
        return Ok(iter_result(cx, JSValue::Undefined, true));
    }
    let z = regexp_exec_generic(cx, &rx, JSValue::Str(sw.clone()))?;
    if z.is_null() {
        // ng: done=true on a null match (no lastIndex reset here)
        cx.define_value(io, k_st, JSValue::number((fw | 4) as f64), PropFlags::HIDDEN);
        return Ok(iter_result(cx, JSValue::Undefined, true));
    }
    if global {
        let matched = { let mv=cx.get(z.clone(), JSValue::number(0.0))?; cx.to_string(mv)? };
        if matched.is_empty() {
            let li = { let lv=cx.get(rx.clone(), JSValue::from("lastIndex"))?; cx.to_len(lv)? };
            let nx = advance_index(&utf, li, full_unicode);
            cx.set(rx.clone(), JSValue::from("lastIndex"), JSValue::number(nx as f64), true)?;
        }
    } else {
        // non-global: yields one match, then stays done
        cx.define_value(io, k_st, JSValue::number((fw | 4) as f64), PropFlags::HIDDEN);
    }
    Ok(iter_result(cx, z, false))
}

fn iter_result(cx: &mut Context, value: JSValue, done: bool) -> JSValue {
    let o = cx.new_plain();
    let oo = o.as_object().unwrap();
    let kv = cx.intern("value");
    let kd = cx.intern("done");
    cx.define_value(oo, PropKey::Atom(kv), value, PropFlags::DEFAULT);
    cx.define_value(oo, PropKey::Atom(kd), JSValue::Bool(done), PropFlags::DEFAULT);
    o
}

/// @@replace(str, replaceValue): engine-driven; replacement string honors
/// $1 $& $` $' $$; function replacers get (match, ...groups, offset, input).
/// User code can swap the pattern mid-loop (a `lastIndex` `valueOf` may
/// `compile` the receiver, bug1643-style), so the compiled program and the
/// flags are read fresh from the object on every step, never cached.
/// spec 22.2.6.13 `@@replace` (ng two-phase): ToString everything, exec
/// loop COLLECTS the match results (generic through the receiver), then a
/// substitution pass reads `0`/`index`/`length`/`groups` off each result
/// and renders the replacement (string `$`-subs or a function call).
fn regexp_replace_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let rf = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let utf: Vec<u16> = s.encode_utf16().collect();
    let functional = rf.as_object().map(|o| cx.is_callable(o)).unwrap_or(false);
    let rep_str = if functional { Rc::from("") } else { cx.to_string(rf.clone())? };

    let fv = cx.get(this.clone(), JSValue::from("flags"))?;
    let flags = cx.to_string(fv)?;
    let global = flags.contains('g');
    let full_unicode = flags.contains('u') || flags.contains('v');
    if global {
        cx.set(this.clone(), JSValue::from("lastIndex"), JSValue::number(0.0), true)?;
    }
    // ng fast path: empty string replacement + global + STANDARD regexp
    // (constructor === RegExp && exec is the builtin — the constructor read
    // is observable: a getter that recompiles lands on fresh bytecode)
    if !functional && rep_str.is_empty() && global {
        let ctor = cx.get(this.clone(), JSValue::from("constructor"))?;
        let rc = cx.realm().ctors.get("RegExp").copied();
        let standard = rc.map(|c| ctor.same_value(&JSValue::Object(c))).unwrap_or(false);
        if standard {
            let ex = cx.get(this.clone(), JSValue::from("exec"))?;
            let native_exec = ex.as_object().map(|eo| cx.is_native_fn(eo)).unwrap_or(false);
            if native_exec {
                let mut out: Vec<u16> = Vec::new();
                loop {
                    let z = exec_one(cx, this.as_object().unwrap(), &s)?;
                    if z.is_null() {
                        break;
                    }
                    let mv = cx.get(z.clone(), JSValue::number(0.0))?;
                    let matched = cx.to_string(mv)?;
                    let pos_v = cx.get(z.clone(), JSValue::from("index"))?;
                    let position = cx.to_len(pos_v)?.min(utf.len());
                    if matched.is_empty() {
                        let li = cx.get(this.clone(), JSValue::from("lastIndex"))?;
                        let li = cx.to_len(li)?;
                        let nx = advance_index(&utf, li, full_unicode);
                        cx.set(this.clone(), JSValue::from("lastIndex"), JSValue::number(nx as f64), true)?;
                    }
                    let _ = position;
                }
                out.extend_from_slice(&utf);
                return Ok(JSValue::Str(JsStr::from(String::from_utf16_lossy(&out))));
            }
        }
    }
    // phase 1: collect results (non-global stops after the first)
    let mut results: Vec<JSValue> = Vec::new();
    loop {
        let z = regexp_exec_generic(cx, &this, strv(s.clone()))?;
        if z.is_null() {
            break;
        }
        results.push(z.clone());
        if !global {
            break;
        }
        let matched = { let mv=cx.get(z.clone(), JSValue::number(0.0))?; cx.to_string(mv)? };
        if matched.is_empty() {
            let li = { let lv=cx.get(this.clone(), JSValue::from("lastIndex"))?; cx.to_len(lv)? };
            let nx = advance_index(&utf, li, full_unicode);
            cx.set(this.clone(), JSValue::from("lastIndex"), JSValue::number(nx as f64), true)?;
        }
    }
    // phase 2: substitute over the collected results
    let mut out: Vec<u16> = Vec::new();
    let mut next_pos = 0usize;
    for z in results.iter() {
        let ncap = array_like_len(cx, z.clone())?;
        let matched = { let mv=cx.get(z.clone(), JSValue::number(0.0))?; cx.to_string(mv)? };
        let mutf: Vec<u16> = matched.encode_utf16().collect();
        let pos_v = cx.get(z.clone(), JSValue::from("index"))?;
        let mut position = cx.to_len(pos_v)?;
        position = position.min(utf.len());
        if position < next_pos {
            continue; // a custom matcher going backward substitutes nothing
        }
        // capture array (spec `captures`): indexes 1..n, undefined→undefined,
        // else ToString; trailing position/input/groups appended for funcs
        let mut caps: Vec<JSValue> = Vec::new();
        for i in 1..ncap {
            let c = cx.get(z.clone(), JSValue::number(i as f64))?;
            caps.push(if c.is_undefined() { c } else { strv(cx.to_string(c)?) });
        }
        let named = cx.get(z.clone(), JSValue::from("groups"))?;
        if functional {
            let mut argv: Vec<JSValue> = Vec::new();
            argv.push(strv(matched.clone()));
            argv.extend(caps.iter().cloned());
            argv.push(JSValue::number(position as f64));
            argv.push(strv(s.clone()));
            if !named.is_undefined() {
                argv.push(named.clone());
            }
            let r = cx.call(rf.clone(), JSValue::Undefined, &argv)?;
            let rstr = cx.to_string(r)?;
            out.extend_from_slice(&utf[next_pos.min(utf.len())..position.min(utf.len())]);
            out.extend(rstr.encode_utf16());
        } else {
            let sub = get_substitution(cx, &matched, &s, position, &caps, &named, &rep_str)?;
            out.extend_from_slice(&utf[next_pos.min(utf.len())..position.min(utf.len())]);
            out.extend(sub.encode_utf16());
        }
        next_pos = position + mutf.len();
    }
    out.extend_from_slice(&utf[next_pos.min(utf.len())..]);
    Ok(JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(&out).into_boxed_str()) as Rc<str>)))
}

/// spec 22.2.6.11.1 GetSubstitution over the collected result (`$&`, `` $` ``,
/// `$'`, `$n`, `$<name>`; anything else is literal). ng-faithful ordering:
/// the two-digit capture number wins when `1 <= k1 < nCaptures`.
fn get_substitution(cx: &mut Context, matched: &str, str_s: &str, position: usize, captures: &[JSValue], named: &JSValue, rep: &str) -> JsResult<String> {
    // ng: namedCaptures, when not undefined, is ToObject'd up front —
    // null throws even when the replacement holds no `$<name>`
    let named = if named.is_undefined() { named.clone() } else { JSValue::Object(cx.to_object(named.clone())?) };
    let named = &named;
    let sutf: Vec<u16> = str_s.encode_utf16().collect();
    let rutf: Vec<u16> = rep.encode_utf16().collect();
    let mut out: Vec<u16> = Vec::new();
    let mut i = 0usize;
    while i < rutf.len() {
        if rutf[i] != ('$' as u16) {
            // bulk-copy up to the next '$' (or the end)
            let start = i;
            while i < rutf.len() && rutf[i] != ('$' as u16) {
                i += 1;
            }
            out.extend_from_slice(&rutf[start..i]);
            if i >= rutf.len() {
                break;
            }
        }
        // rutf[i] == '$'
        if i + 1 >= rutf.len() {
            out.push('$' as u16);
            i += 1;
            continue;
        }
        let c1 = rutf[i + 1];
        match c1 {
            _ if c1 == ('$' as u16) => {
                out.push('$' as u16);
                i += 2;
            }
            _ if c1 == ('&' as u16) => {
                out.extend(matched.encode_utf16());
                i += 2;
            }
            _ if c1 == ('`' as u16) => {
                out.extend_from_slice(&sutf[..position.min(sutf.len())]);
                i += 2;
            }
            _ if c1 == (39u16) => {
                let mutf: Vec<u16> = matched.encode_utf16().collect();
                let st = (position + mutf.len()).min(sutf.len());
                out.extend_from_slice(&sutf[st..]);
                i += 2;
            }
            _ if (c1 >= b'0' as u16 && c1 <= b'9' as u16) => {
                let mut k = (c1 - b'0' as u16) as usize;
                let mut j = i + 2;
                if j < rutf.len() {
                    let c2 = rutf[j];
                    if c2 >= b'0' as u16 && c2 <= b'9' as u16 {
                        let k1 = k * 10 + (c2 - b'0' as u16) as usize;
                        if k1 >= 1 && k1 <= captures.len() {
                            k = k1;
                            j += 1;
                        }
                    }
                }
                if k >= 1 && k <= captures.len() {
                    let cv = &captures[k - 1];
                    if !cv.is_undefined() {
                        let cs = cx.to_string(cv.clone())?;
                        out.extend(cs.encode_utf16());
                    }
                } else {
                    out.extend_from_slice(&rutf[i..j]);
                }
                i = j;
            }
            _ if c1 == ('<' as u16) && !named.is_undefined() => {
                if let Some(ge) = rutf[i + 2..].iter().position(|&x| x == ('>' as u16)) {
                    let name: String = String::from_utf16_lossy(&rutf[i + 2..i + 2 + ge]);
                    let named_o = cx.to_object(named.clone())?;
                    let cap = cx.get_obj(named_o, JSValue::from(name.as_str()))?;
                    if !cap.is_undefined() {
                        let cs = cx.to_string(cap)?;
                        out.extend(cs.encode_utf16());
                    }
                    i = i + 2 + ge + 1;
                } else {
                    out.push('$' as u16);
                    i += 1;
                }
            }
            _ => {
                out.push('$' as u16);
                i += 1;
            }
        }
    }
    Ok(String::from_utf16_lossy(&out))
}

/// `SpeciesConstructor` (quickjs `JS_SpeciesConstructor`): `constructor` →
/// `@@species`; nullish → the constructor itself; non-callable → TypeError.
/// The observable `constructor` read happens even when the species value is
/// then discarded (the match methods only need the ordering).
/// spec SpeciesConstructor(rx, %RegExp%) verbatim: `undefined` constructor
/// → default; a non-object constructor → TypeError; `null`/`undefined`
/// @@species → default; a non-constructor species → TypeError
fn species_ctor(cx: &mut Context, this: &JSValue) -> JsResult<JSValue> {
    let default_ctor = |cx: &mut Context| -> JsResult<JSValue> {
        let rc = cx.realm().ctors.get("RegExp").copied();
        match rc {
            Some(o) => Ok(JSValue::Object(o)),
            None => Err(JsError::type_err("not a constructor")),
        }
    };
    let ctor = cx.get(this.clone(), JSValue::from("constructor"))?;
    if ctor.is_undefined() {
        return default_ctor(cx);
    }
    if !ctor.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let sp = cx.get(ctor.clone(), cx.realm().wks.species.clone())?;
    if sp.is_undefined() || sp.is_null() {
        return default_ctor(cx);
    }
    if sp.as_object().map(|o| cx.is_callable(o)).unwrap_or(false) {
        Ok(sp)
    } else {
        Err(JsError::type_err("not a constructor"))
    }
}

/// `RegExp.prototype.compile(pattern, flags)` (Annex B, quickjs
/// `js_regexp_compile`): recompile in place, reset `lastIndex` through the
/// **property setter**, return the receiver. A regexp pattern copies its
/// source/flags (explicit flags are a TypeError); otherwise `pattern` and
/// `flags` are stringified and compiled.
fn regexp_compile(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let pat_v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let flags_v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let (src, flags): (Rc<str>, Rc<str>) = if let Some(ro) = pat_v.as_object() {
        if let Some(ObjectData::RegExp { source, flags, .. }) = cx.heap.get(ro) {
            if !flags_v.is_undefined() {
                return Err(JsError::type_err("flags must be undefined"));
            }
            (source.clone(), flags.clone())
        } else {
            (cx.to_string(pat_v)?, str_of_flags(cx, flags_v)?)
        }
    } else {
        (str_of_pat(cx, pat_v)?, str_of_flags(cx, flags_v)?)
    };
    let re = match regexp::compile(&src, LreFlags::parse(&flags)) {
        Ok(re) => Rc::new(re),
        Err(e) => return Err(JsError::syntax(&e.message, crate::ast::Loc::UNKNOWN)),
    };
    if let Some(ObjectData::RegExp { source, flags: fl, re: rx, .. }) = cx.heap.get_mut(o) {
        *source = src;
        *fl = flags;
        *rx = Some(re);
    }
    let lk = cx.intern("lastIndex");
    cx.set_obj(o, JSValue::Str(JsStr::new(lk.0.clone())), JSValue::number(0.0), false)?;
    Ok(this)
}

fn build_replacement(cx: &mut Context, re: &Rc<RegExpData>, mi: &MatchInfo, utf: &[u16], input: &str, rf: JSValue) -> JsResult<String> {
    if let Some(fo) = rf.as_object() {
        if cx.is_callable(fo) {
            let mut argv: Vec<JSValue> = Vec::new();
            for c in mi.caps.iter() {
                argv.push(match c {
                    Some(cap) => {
                        let s = String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]);
                        JSValue::Str(JsStr::new(Rc::from(s.as_str())))
                    }
                    None => JSValue::Undefined,
                });
            }
            argv.push(JSValue::number(mi.caps[0].map(|c| c.start).unwrap_or(0) as f64));
            argv.push(JSValue::Str(JsStr::new(Rc::from(input))));
            // named groups object (spec: extra arg when named groups exist)
            let mut named = false;
            for gi in 1..mi.caps.len() {
                if re.group_name(gi).is_some() {
                    named = true;
                    break;
                }
            }
            if named {
                let go = cx.new_plain();
                if let Some(g) = go.as_object() {
                    for gi in 1..mi.caps.len() {
                        if let Some(name) = re.group_name(gi) {
                            let val = match mi.caps.get(gi) {
                                Some(Some(cap)) => {
                                    let s = String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]);
                                    JSValue::Str(JsStr::new(Rc::from(s.as_str())))
                                }
                                _ => JSValue::Undefined,
                            };
                            let nk = cx.intern(name);
                            cx.define_value(g, PropKey::Atom(nk), val, PropFlags::DEFAULT);
                        }
                    }
                }
                argv.push(go);
            }
            let r = cx.call(rf, JSValue::Undefined, &argv)?;
            return Ok(cx.to_string(r)?.to_string());
        }
    }
    let rs = cx.to_string(rf)?;
    // $-substitution over replacement string (UTF-16 aware on code points)
    let mut out = String::new();
    let chars: Vec<char> = rs.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c != '$' {
            out.push(c);
            i += 1;
            continue;
        }
        // a `$` at the very end (or before a non-substitution char) is a
        // literal `$` (spec GetSubstitution: IdentityCharacterReplacement)
        let Some(&next) = chars.get(i + 1) else {
            out.push('$');
            i += 1;
            continue;
        };
        match next {
            '$' => {
                out.push('$');
                i += 2;
            }
            '&' => {
                let (ms, me) = mi.caps[0].map(|c| (c.start, c.end)).unwrap_or((0, 0));
                out.push_str(&String::from_utf16_lossy(&utf[ms.min(utf.len())..me.min(utf.len())]));
                i += 2;
            }
            '`' => {
                let ms = mi.caps[0].map(|c| c.start).unwrap_or(0);
                out.push_str(&String::from_utf16_lossy(&utf[..ms.min(utf.len())]));
                i += 2;
            }
            '\'' => {
                let me = mi.caps[0].map(|c| c.end).unwrap_or(0);
                out.push_str(&String::from_utf16_lossy(&utf[me.min(utf.len())..]));
                i += 2;
            }
            '0'..='9' => {
                // two-digit group numbers if valid, else one
                let mut idxs: Vec<usize> = Vec::new();
                let d0 = next as u8 - b'0';
                if let Some(&c2) = chars.get(i + 2) {
                    if c2.is_ascii_digit() {
                        let n2 = (d0 as usize) * 10 + (c2 as u8 - b'0') as usize;
                        if n2 > 0 && n2 < re.capture_count() {
                            idxs.push(n2);
                        }
                    }
                }
                if idxs.is_empty() {
                    let n1 = d0 as usize;
                    if n1 > 0 && n1 < re.capture_count() {
                        idxs.push(n1);
                    } else {
                        // literal $d
                        out.push('$');
                        out.push(next);
                        i += 2;
                        continue;
                    }
                }
                let gi = idxs[0];
                match mi.caps.get(gi) {
                    Some(Some(cap)) => out.push_str(&String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())])),
                    _ => out.push_str(""),
                }
                i += if gi >= 10 { 3 } else { 2 };
            }
            '<' => {
                // $<name>
                let mut j = i + 2;
                let mut name = String::new();
                while j < chars.len() && chars[j] != '>' {
                    name.push(chars[j]);
                    j += 1;
                }
                if j < chars.len() {
                    if let Some(gi) = re.group_index(&name) {
                        match mi.caps.get(gi) {
                            Some(Some(cap)) => out.push_str(&String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())])),
                            _ => {}
                        }
                        i = j + 1;
                        continue;
                    }
                    out.push('$');
                    out.push('<');
                    i += 2;
                } else {
                    out.push('$');
                    i += 1;
                }
            }
            _ => {
                out.push('$');
                i += 1;
            }
        }
    }
    Ok(out)
}

/// spec 22.2.6.12 `@@search`: save lastIndex, force +0 when it differs,
/// one generic RegExpExec, RESTORE the saved value (strict Set), report
/// Get(result,"index") verbatim (ng `js_regexp_Symbol_search`).
fn regexp_search_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let prev = cx.get(this.clone(), JSValue::from("lastIndex"))?;
    if !prev.same_value(&JSValue::number(0.0)) {
        cx.set(this.clone(), JSValue::from("lastIndex"), JSValue::number(0.0), true)?;
    }
    let z = regexp_exec_generic(cx, &this, strv(s))?;
    let cur = cx.get(this.clone(), JSValue::from("lastIndex"))?;
    if cur.same_value(&prev) {
        // unchanged: leave it (ng frees `prev`)
    } else {
        cx.set(this.clone(), JSValue::from("lastIndex"), prev.clone(), true)?;
    }
    if z.is_null() {
        return Ok(JSValue::number(-1.0));
    }
    cx.get(z.clone(), JSValue::from("index"))
}

/// @@split(str, limit) — ng `js_regexp_Symbol_split`: species splitter
/// `new C(rx, flags+'y')` (sticky is FORCED for the loop, so the matcher
/// is anchored at the q we Set), generic-exec scan, captures interleaved,
/// limit via ToUint32.
fn regexp_split_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if !this.is_object() {
        return Err(JsError::type_err("not an Object"));
    }
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let c = species_ctor(cx, &this)?;
    let fv = cx.get(this.clone(), JSValue::from("flags"))?;
    let flags = cx.to_string(fv)?;
    let flags_y: Rc<str> = if flags.contains('y') { flags.clone() } else { Rc::from(format!("{}y", flags)) };
    let splitter = cx.construct(c.clone(), &[this.clone(), strv(flags_y.clone())], Some(c.clone()))?;
    let so = splitter.as_object().ok_or_else(|| JsError::type_err("species must build an object"))?;
    let unicode_matching = flags_y.contains('u') || flags_y.contains('v');
    let lim = match args.get(1) {
        Some(v) if !v.is_undefined() => { let n = cx.to_number(v.clone())?; crate::number::to_uint32(n) }
        _ => u32::MAX,
    };
    if lim == 0 {
        return Ok(cx.new_array_of(Vec::new()));
    }
    let utf: Vec<u16> = s.encode_utf16().collect();
    let mut out: Vec<JSValue> = Vec::new();
    let size = utf.len();
    if size == 0 {
        let z = regexp_exec_generic(cx, &splitter, strv(s.clone()))?;
        if z.is_null() {
            out.push(strv(s.clone()));
        }
        return Ok(cx.new_array_of(out));
    }
    let mut p = 0usize;
    let mut q = 0usize;
    while q < size {
        cx.set(JSValue::Object(so), JSValue::from("lastIndex"), JSValue::number(q as f64), true)?;
        let z = regexp_exec_generic(cx, &splitter, strv(s.clone()))?;
        if z.is_null() {
            q = advance_index(&utf, q, unicode_matching);
        } else {
            let ev = cx.get(JSValue::Object(so), JSValue::from("lastIndex"))?;
            let mut e = cx.to_len(ev)?;
            if e > size {
                e = size;
            }
            if e == p {
                q = advance_index(&utf, q, unicode_matching);
            } else {
                out.push(JSValue::Str(JsStr::from(utf16_sub(&utf, p, q))));
                if out.len() as u32 == lim {
                    break;
                }
                p = e;
                let ncap = array_like_len(cx, z.clone())?;
                for i in 1..ncap {
                    let sub = cx.get(z.clone(), JSValue::number(i as f64))?;
                    let sub = if sub.is_undefined() { sub } else { strv(cx.to_string(sub)?) };
                    out.push(sub);
                    if out.len() as u32 == lim {
                        break;
                    }
                }
                q = p;
            }
        }
        if (out.len() as u32) >= lim {
            break;
        }
    }
    if (out.len() as u32) < lim {
        let tail = if p > size { size } else { p };
        out.push(JSValue::Str(JsStr::from(utf16_sub(&utf, tail, size))));
    }
    Ok(cx.new_array_of(out))
}
