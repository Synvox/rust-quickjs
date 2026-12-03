//! RegExp constructor + prototype over the engine in `crate::regexp`.

use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::regexp::{self, LreFlags, MatchInfo, RegExpData};
use crate::value::{JSValue, JsStr};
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

    // RegExp.escape (ES2025 Annex B): escape every SyntaxCharacter and every
    // ASCII digit. The map is stateless per codepoint, so a rope and its
    // flattened equivalent escape identically.
    crate::builtins::def_method(cx, ctor_o, "escape", 1, regexp_escape);

    crate::builtins::def_method(cx, proto, "exec", 1, regexp_exec);
    crate::builtins::def_method(cx, proto, "test", 1, regexp_test);
    crate::builtins::def_method(cx, proto, "toString", 0, regexp_to_string);
    crate::builtins::def_method(cx, proto, "compile", 2, regexp_compile);

    let wks: [(&JSValue, crate::context::NativeFn); 5] = [
        (&realm.wks.match_, regexp_match_method),
        (&realm.wks.match_all, regexp_match_all_method),
        (&realm.wks.replace, regexp_replace_method),
        (&realm.wks.search, regexp_search_method),
        (&realm.wks.split, regexp_split_method),
    ];
    for (sv, f) in wks {
        if let Some(so) = sv.as_symbol() {
            let nf = cx.new_native_fn("[regexp-method]", 1, f, JSValue::Undefined);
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
    let g = cx.new_native_fn(name, 0, get, JSValue::Undefined);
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

fn flags_of(cx: &mut Context, this: &JSValue) -> JsResult<Rc<str>> {
    let o = as_regexp(cx, &this)?;
    match cx.heap.get(o) {
        Some(ObjectData::RegExp { flags, .. }) => Ok(flags.clone()),
        _ => Err(JsError::type_err("not a RegExp")),
    }
}

fn acc_source(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    match cx.heap.get(o) {
        Some(ObjectData::RegExp { source, .. }) => Ok(JSValue::Str(JsStr::new(source.clone()))),
        _ => Err(JsError::type_err("not a RegExp")),
    }
}

fn acc_flags(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Str(JsStr::new(flags_of(cx, &this)?)))
}

macro_rules! flag_getter {
    ($name:ident, $field:ident) => {
        fn $name(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            let f = flags_of(cx, &this)?;
            Ok(JSValue::Bool(LreFlags::parse(&f).$field))
        }
    };
}
flag_getter!(acc_flag_global, global);
flag_getter!(acc_flag_ignore_case, ignore_case);
flag_getter!(acc_flag_multiline, multiline);
flag_getter!(acc_flag_sticky, sticky);
flag_getter!(acc_flag_unicode, unicode);
flag_getter!(acc_flag_unicode_sets, unicode_sets);
flag_getter!(acc_flag_dot_all, dot_all);

fn regexp_ctor(cx: &mut Context, this: JSObject, args: &[JSValue], _new_target: JSObject) -> JsResult<JSValue> {
    let pat_v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let flags_v = args.get(1).cloned().unwrap_or(JSValue::Undefined);

    let (src, flags): (Rc<str>, Rc<str>) = if let Some(ro) = pat_v.as_object() {
        if let Some(ObjectData::RegExp { source, flags, .. }) = cx.heap.get(ro) {
            let s = source.clone();
            let f = if flags_v.is_undefined() { flags.clone() } else { cx.to_string(flags_v)? };
            (s, f)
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

fn str_of_flags(cx: &mut Context, v: JSValue) -> JsResult<Rc<str>> {
    if v.is_undefined() {
        Ok(Rc::from(""))
    } else {
        cx.to_string(v)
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
    if !i.is_finite() || i < 0.0 {
        Ok(0)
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
fn exec_one(cx: &mut Context, o: JSObject, re: &Rc<RegExpData>, flags: &LreFlags, input: &str) -> JsResult<JSValue> {
    let utf: Vec<u16> = input.encode_utf16().collect();
    let start = if flags.global || flags.sticky { last_index(cx, o)? } else { 0 };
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
            Ok(build_match_array(cx, &mi, re, &utf, input))
        }
        None => {
            if flags.global || flags.sticky {
                set_last_index(cx, o, 0)?;
            }
            Ok(JSValue::Null)
        }
    }
}

fn build_match_array(cx: &mut Context, mi: &MatchInfo, re: &Rc<RegExpData>, utf: &[u16], input: &str) -> JSValue {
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
        let start = mi.caps.first().and_then(|c| *c).map(|c| c.start).unwrap_or(0);
        let ik = cx.intern("index");
        cx.define_value(ao, PropKey::Atom(ik), JSValue::number(start as f64), PropFlags::HIDDEN);
        let inpk = cx.intern("input");
        cx.define_value(ao, PropKey::Atom(inpk), JSValue::from(Rc::<str>::from(input)), PropFlags::HIDDEN);
        // named groups sub-object when any group is named
        let mut named: Vec<(usize, String)> = Vec::new();
        for gi in 1..mi.caps.len() {
            if let Some(name) = re.group_name(gi) {
                named.push((gi, name.to_string()));
            }
        }
        if !named.is_empty() {
            let go = cx.new_plain();
            if let Some(g) = go.as_object() {
                for (gi, name) in named {
                    let val = match mi.caps.get(gi) {
                        Some(Some(cap)) => {
                            let s = String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]);
                            JSValue::from(Rc::<str>::from(s.as_str()))
                        }
                        _ => JSValue::Undefined,
                    };
                    let nk = cx.intern(&name);
                    cx.define_value(g, PropKey::Atom(nk), val, PropFlags::DEFAULT);
                }
            }
            let gk = cx.intern("groups");
            cx.define_value(ao, PropKey::Atom(gk), go, PropFlags::HIDDEN);
        }
    }
    arr
}

fn regexp_exec(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let (re, flags_s) = match cx.heap.get(o) {
        Some(ObjectData::RegExp { re, flags, .. }) => (re.clone(), flags.clone()),
        _ => return Err(JsError::type_err("not a RegExp")),
    };
    let re = match re {
        Some(re) => re,
        None => return Err(JsError::type_err("invalid RegExp")),
    };
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    exec_one(cx, o, &re, &LreFlags::parse(&flags_s), &input)
}

fn regexp_test(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let r = regexp_exec(cx, this, args, f)?;
    Ok(JSValue::Bool(!r.is_null()))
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

fn regexp_match_method(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let (re, flags_s) = match cx.heap.get(o) {
        Some(ObjectData::RegExp { re, flags, .. }) => (re.clone(), flags.clone()),
        _ => return Err(JsError::type_err("not a RegExp")),
    };
    let re = match re {
        Some(re) => re,
        None => return Err(JsError::type_err("invalid RegExp")),
    };
    let flags = LreFlags::parse(&flags_s);
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    if !flags.global && !flags.sticky {
        return exec_one(cx, o, &re, &flags, &input);
    }
    let out = cx.new_array_of(Vec::new());
    let utf: Vec<u16> = input.encode_utf16().collect();
    loop {
        let li = last_index(cx, o)?;
        if li > utf.len() {
            set_last_index(cx, o, 0)?;
            break;
        }
        let m = exec_one(cx, o, &re, &flags, &input)?;
        if m.is_null() {
            break;
        }
        let full = cx.get(m.clone(), JSValue::from("0")).unwrap_or(JSValue::Undefined);
        if let Some(ao) = out.as_object() {
            let len = cx.array_len(ao);
            let _ = cx.set_obj(ao, JSValue::number(len as f64), full, false);
        }
        // RegExpMatch loop: on a zero-length match AdvanceStringIndex the
        // receiver's lastIndex (exec itself only reaches the match end)
        let li2 = last_index(cx, o)?;
        if li2 == li {
            let bump = if flags.unicode {
                let c = utf.get(li).copied().unwrap_or(0);
                if (0xD800..0xDC00).contains(&c) && utf.get(li + 1).is_some() { li + 2 } else { li + 1 }
            } else {
                li + 1
            };
            set_last_index(cx, o, bump)?;
        }
    }
    Ok(out)
}

/// @@matchAll: live RegExpStringIterator (spec 22.2.6.8). Requires /g.
fn regexp_match_all_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let flags_s = flags_of(cx, &this)?;
    let flags = LreFlags::parse(&flags_s);
    if !flags.global {
        return Err(JsError::type_err("RegExp[Symbol.matchAll] requires the global flag"));
    }
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let o = as_regexp(cx, &this)?;
    // spec: the iterator starts at regexp.lastIndex (after the entry check)
    crate::builtins::string::match_all_regexp(cx, o, &JSValue::Str(JsStr::new(input)))
}

/// @@replace(str, replaceValue): engine-driven; replacement string honors
/// $1 $& $` $' $$; function replacers get (match, ...groups, offset, input).
/// User code can swap the pattern mid-loop (a `lastIndex` `valueOf` may
/// `compile` the receiver, bug1643-style), so the compiled program and the
/// flags are read fresh from the object on every step, never cached.
fn regexp_replace_method(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let rf = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let utf: Vec<u16> = input.encode_utf16().collect();

    let step_flags = |cx: &mut Context| -> JsResult<LreFlags> {
        let fs = flags_of(cx, &this)?;
        Ok(LreFlags::parse(&fs))
    };
    let step_re = |cx: &mut Context| -> JsResult<Rc<RegExpData>> {
        match cx.heap.get(o) {
            Some(ObjectData::RegExp { re: Some(re), .. }) => Ok(re.clone()),
            _ => Err(JsError::type_err("invalid RegExp")),
        }
    };

    let mut out = String::new();
    let mut last = 0usize;
    let flags0 = step_flags(cx)?;
    if flags0.global {
        set_last_index(cx, o, 0)?;
    }
    // quickjs's empty-replacement fast path first asks `constructor`
    // whether the receiver is a standard regexp — a user getter that plants
    // an instrumented `lastIndex` (a recompile through its `valueOf`,
    // regexp-delete-lastindex-recompile.js) is observable right here.
    if flags0.global {
        if matches!(&rf, JSValue::Str(s) if s.is_empty()) {
            cx.get(this.clone(), JSValue::from("constructor"))?;
        }
    }
    let mut pos = 0usize;
    loop {
        // JS_RegExpExec per iteration: the `exec` lookup, then the
        // `lastIndex` coercion (side effects land between the two).
        cx.get(this.clone(), JSValue::from("exec"))?;
        let flags = step_flags(cx)?;
        let at = if flags.global || flags.sticky { last_index(cx, o)? } else { pos };
        // the program is fetched AFTER the coercion: a `lastIndex` valueOf
        // may recompile the receiver (`compile`) in this window
        let re = step_re(cx)?;
        if at > utf.len() {
            if flags.global || flags.sticky {
                set_last_index(cx, o, 0)?;
            }
            break;
        }
        let matched = re.execute(&utf, at);
        let Some(mi) = matched else {
            // RegExpBuiltinExec resets lastIndex on a failed match
            if flags.global || flags.sticky {
                set_last_index(cx, o, 0)?;
            }
            break;
        };
        let (ms, me) = mi.caps[0].map(|c| (c.start, c.end)).unwrap_or((at, at));
        pos = if me == ms { ms + 1 } else { me };
        if flags.global || flags.sticky {
            set_last_index(cx, o, pos)?;
        }
        out.push_str(&String::from_utf16_lossy(&utf[last.min(utf.len())..ms.min(utf.len())]));
        let rep = build_replacement(cx, &re, &mi, &utf, &input, rf.clone())?;
        out.push_str(&rep);
        last = me;
        if !(flags.global || flags.sticky) {
            break;
        }
        if me == ms && pos > utf.len() {
            break;
        }
    }
    out.push_str(&String::from_utf16_lossy(&utf[last.min(utf.len())..]));
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

/// `SpeciesConstructor` (quickjs `JS_SpeciesConstructor`): `constructor` →
/// `@@species`; nullish → the constructor itself; non-callable → TypeError.
/// The observable `constructor` read happens even when the species value is
/// then discarded (the match methods only need the ordering).
fn species_ctor(cx: &mut Context, this: &JSValue) -> JsResult<JSValue> {
    let ctor = cx.get(this.clone(), JSValue::from("constructor"))?;
    if !ctor.is_object() {
        return Ok(ctor);
    }
    let sp = cx.get(ctor.clone(), cx.realm().wks.species.clone())?;
    if sp.is_nullish() {
        return Ok(ctor);
    }
    if sp.as_object().map(|o| cx.is_callable(o)).unwrap_or(false) {
        Ok(sp)
    } else {
        Err(JsError::type_err("not a function"))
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
        let next = *chars.get(i + 1).unwrap();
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

fn regexp_search_method(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let saved = last_index(cx, o)?;
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    // RegExpSearch (spec 22.2.6.2.1): when the saved lastIndex differs
    // from +0, `Set(rx, "lastIndex", 0, true)` first (strict — node throws
    // on a frozen non-zero lastIndex even for a plain search)
    let moved = (saved as f64) != 0.0;
    if moved {
        set_last_index(cx, o, 0)?;
    }
    let m = regexp_exec(cx, this, &[JSValue::Str(JsStr::new(Rc::from(&*input)))], f)?;
    // ... and restore the saved value with another strict Set
    if moved {
        set_last_index(cx, o, saved)?;
    }
    if m.is_null() {
        return Ok(JSValue::number(-1.0));
    }
    let idx = cx.get(m.clone(), JSValue::from("index")).unwrap_or(JSValue::number(-1.0));
    Ok(JSValue::number(cx.to_number(idx)?))
}

/// @@split(str, limit): engine-driven split with capture groups interleaved
/// per spec; zero-length matches advance the search position.
fn regexp_split_method(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = as_regexp(cx, &this)?;
    let (re, flags_s) = match cx.heap.get(o) {
        Some(ObjectData::RegExp { re, flags, .. }) => (re.clone(), flags.clone()),
        _ => return Err(JsError::type_err("not a RegExp")),
    };
    let re = match re {
        Some(re) => re,
        None => return Err(JsError::type_err("invalid RegExp")),
    };
    let input = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let limit = match args.get(1) {
        Some(v) if !v.is_undefined() => {
            let n = cx.to_number(v.clone())?;
            if n.is_nan() {
                usize::MAX
            } else {
                crate::number::to_integer(n).max(0.0) as usize
            }
        }
        _ => usize::MAX,
    };
    let utf: Vec<u16> = input.encode_utf16().collect();
    let out = cx.new_array_of(Vec::new());
    let mut elems: Vec<JSValue> = Vec::new();
    let mut last = 0usize;
    let mut pos = 0usize;
    while elems.len() < limit {
        if pos > utf.len() {
            break;
        }
        // always non-sticky semantics for split: search from pos
        let matched = re.execute(&utf, pos);
        let Some(mi) = matched else { break };
        let (ms, me) = mi.caps[0].map(|c| (c.start, c.end)).unwrap_or((pos, pos));
        if ms == utf.len() && ms == pos && ms == me {
            break; // trailing zero-length
        }
        if ms == me {
            // zero-length at pos: emit text since last, advance pos by 1
            if ms != last || elems.is_empty() {
                elems.push(JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(&utf[last.min(utf.len())..ms.min(utf.len())]).as_str()))));
            }
            last = ms;
            pos = ms + 1;
            continue;
        }
        elems.push(JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(&utf[last.min(utf.len())..ms.min(utf.len())]).as_str()))));
        for c in mi.caps.iter().skip(1) {
            if elems.len() >= limit {
                break;
            }
            elems.push(match c {
                Some(cap) => JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(&utf[cap.start.min(utf.len())..cap.end.min(utf.len())]).as_str()))),
                None => JSValue::Undefined,
            });
        }
        last = me;
        pos = me;
    }
    if elems.len() < limit {
        elems.push(JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(&utf[last.min(utf.len())..]).as_str()))));
    }
    if let Some(ao) = out.as_object() {
        for (i, e) in elems.into_iter().enumerate() {
            let _ = cx.set_obj(ao, JSValue::number(i as f64), e, false);
        }
    }
    Ok(out)
}
