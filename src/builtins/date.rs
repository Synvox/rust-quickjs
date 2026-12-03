//! Date builtins (ES §21.4): constructor, `now`/`parse`/`UTC` statics, the
//! UTC calendar getters/setters and the string formatters.
//!
//! The time value lives in `ObjectData::Date.time` (epoch milliseconds, NaN
//! for the invalid date). Calendar math mirrors quickjs: exact-integer
//! proleptic-Gregorian day counts (`days_from_year` / `year_from_days`),
//! and `set_date_fields` keeps the MakeDay/MakeTime/MakeDate evaluation
//! order the spec pins down. String parsing ports both upstream grammars:
//! the ISO Date Time String format and the legacy V8-compatible form
//! (month abbreviations, AM/PM, timezone abbreviations and numeric offsets).
//!
//! Documented gaps: no IANA zone database in this engine, so
//! `getTimezoneOffset()` is 0 and the local accessors agree with their `UTC`
//! twins; `Date()` called as a plain function throws (native constructors are
//! `new`-only in this spine); times outside the ±8.64e15 clip range are NaN.

use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{JsStr,Atom, JSValue};
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_TIME: f64 = 8.64e15;
const MONTH_DAYS: [i64; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const MONTH_NAMES: &str = "JanFebMarAprMayJunJulAugSepOctNovDec";
const DAY_NAMES: &str = "SunMonTueWedThuFriSat";

// Magic packed into each native's `$data` slot and decoded by the two
// dispatchers — the upstream function-table trick.
const G_TIME: u32 = 0x800; // getTime / valueOf
const G_YEAR: u32 = 0x900; // getYear
const G_TZ: u32 = 0xA00; // getTimezoneOffset
const TO_ISO: u32 = 0xD00; // toISOString
const TO_JSON: u32 = 0xE00; // toJSON
const S_TIME: u32 = 0xF00; // setTime
const S_YEAR: u32 = 0x1000; // setYear

/// getter magic: field index (0..7) + local flag
const fn g(field: u32, local: bool) -> u32 {
    (field << 4) | (local as u32)
}
/// setter magic: first field, end field, local flag
const fn s(first: u32, end: u32, local: bool) -> u32 {
    (first << 8) | (end << 4) | (local as u32)
}
/// string-format magic: format (0..3) + part (1=date 2=time 3=both)
const fn fmt(format: u32, part: u32) -> u32 {
    (format << 4) | part
}

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.date_proto;
    let ctor = cx.new_native_ctor("Date", 7, date_ctor, JSValue::Undefined, Some((ObjKind::Date, "Date.prototype")));
    // callable without `new`: returns the current-date STRING (spec 21.4.1.1)
    cx.mark_callable(ctor.as_object().unwrap());
    let co = ctor.as_object().unwrap();
    // new_native_ctor allocated a fresh proto: swap in the realm's own.
    let k_proto = atom(cx, "prototype");
    let k_ctor = atom(cx, "constructor");
    cx.define_value(co, k_proto, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(proto, k_ctor, ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    // statics
    crate::builtins::def_method(cx, co, "now", 0, date_now_m);
    crate::builtins::def_method(cx, co, "parse", 1, date_parse_m);
    crate::builtins::def_method(cx, co, "UTC", 7, date_utc_m);

    // instance getters + special accessors (name, length, magic)
    let methods: [(&str, usize, u32); 22] = [
        ("getTime", 0, G_TIME),
        ("valueOf", 0, G_TIME),
        ("getFullYear", 0, g(0, true)),
        ("getUTCFullYear", 0, g(0, false)),
        ("getMonth", 0, g(1, true)),
        ("getUTCMonth", 0, g(1, false)),
        ("getDate", 0, g(2, true)),
        ("getUTCDate", 0, g(2, false)),
        ("getHours", 0, g(3, true)),
        ("getUTCHours", 0, g(3, false)),
        ("getMinutes", 0, g(4, true)),
        ("getUTCMinutes", 0, g(4, false)),
        ("getSeconds", 0, g(5, true)),
        ("getUTCSeconds", 0, g(5, false)),
        ("getMilliseconds", 0, g(6, true)),
        ("getUTCMilliseconds", 0, g(6, false)),
        ("getDay", 0, g(7, true)),
        ("getUTCDay", 0, g(7, false)),
        ("getYear", 0, G_YEAR),
        ("getTimezoneOffset", 0, G_TZ),
        ("toISOString", 0, TO_ISO),
        ("toJSON", 1, TO_JSON),
    ];
    for (name, len, magic) in methods {
        let k = atom(cx, name);
        let m = cx.new_native_fn(name, len, date_dispatch, JSValue::number(magic as f64));
        cx.define_value(proto, k, m, PropFlags { writable: true, enumerable: false, configurable: true });
    }

    let setters: [(&str, usize, u32); 16] = [
        ("setTime", 1, S_TIME),
        ("setMilliseconds", 1, s(6, 7, true)),
        ("setUTCMilliseconds", 1, s(6, 7, false)),
        ("setSeconds", 2, s(5, 7, true)),
        ("setUTCSeconds", 2, s(5, 7, false)),
        ("setMinutes", 3, s(4, 7, true)),
        ("setUTCMinutes", 3, s(4, 7, false)),
        ("setHours", 4, s(3, 7, true)),
        ("setUTCHours", 4, s(3, 7, false)),
        ("setDate", 1, s(2, 3, true)),
        ("setUTCDate", 1, s(2, 3, false)),
        ("setMonth", 2, s(1, 3, true)),
        ("setUTCMonth", 2, s(1, 3, false)),
        ("setFullYear", 3, s(0, 3, true)),
        ("setUTCFullYear", 3, s(0, 3, false)),
        ("setYear", 1, S_YEAR),
    ];
    for (name, len, magic) in setters {
        let k = atom(cx, name);
        let m = cx.new_native_fn(name, len, set_date_native, JSValue::number(magic as f64));
        cx.define_value(proto, k, m, PropFlags { writable: true, enumerable: false, configurable: true });
    }

    // string formatters
    for (name, magic) in [
        ("toString", fmt(1, 3)),
        ("toUTCString", fmt(0, 3)),
        ("toGMTString", fmt(0, 3)),
        ("toDateString", fmt(1, 1)),
        ("toTimeString", fmt(1, 2)),
        ("toLocaleString", fmt(3, 3)),
        ("toLocaleDateString", fmt(3, 1)),
        ("toLocaleTimeString", fmt(3, 2)),
    ] {
        let k = atom(cx, name);
        let m = cx.new_native_fn(name, 0, date_string_native, JSValue::number(magic as f64));
        cx.define_value(proto, k, m, PropFlags { writable: true, enumerable: false, configurable: true });
    }

    // Date.prototype@@toPrimitive: number/integer → number,
    // string/default → string, anything else TypeError. Registered as a
    // METHOD: an accessor would run the native at *lookup* time and hand
    // back the formatted string instead of the callable.
    let tp = cx.new_native_fn("[Symbol.toPrimitive]", 1, date_to_primitive, JSValue::Undefined);
    let tpk = PropKey::symbol(cx.realm().wks.to_primitive.as_symbol().unwrap());
    cx.define_value(proto, tpk, tp, PropFlags { writable: true, enumerable: false, configurable: true });

    crate::builtins::attach_ctor(cx, realm, "Date", ctor);
}

fn atom(cx: &mut Context, s: &str) -> PropKey {
    PropKey::Atom(cx.intern(s))
}

// ——— epoch calendar math (exact integers) ———

fn floor_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        a / b
    } else {
        -(((-a) + b - 1) / b)
    }
}

/// Days from the epoch to the first day of year `y`.
fn days_from_year(y: i64) -> i64 {
    365 * (y - 1970) + floor_div(y - 1969, 4) - floor_div(y - 1901, 100) + floor_div(y - 1601, 400)
}

fn days_in_year(y: i64) -> i64 {
    365 + (y % 4 == 0) as i64 - (y % 100 == 0) as i64 + (y % 400 == 0) as i64
}

/// Year containing `days` days after the epoch (negative days walk back);
/// on return `*days` is the day-of-year offset (0-based).
fn year_from_days(days: &mut i64) -> i64 {
    let mut y = floor_div(*days * 10000, 3652425) + 1970;
    loop {
        let d1 = *days - days_from_year(y);
        if d1 < 0 {
            y -= 1;
            continue;
        }
        let nd = days_in_year(y);
        if d1 < nd {
            *days = d1;
            break;
        }
        y += 1;
    }
    y
}

fn time_clip(t: f64) -> f64 {
    if (-MAX_TIME..=MAX_TIME).contains(&t) {
        t.trunc() + 0.0 // normalizes -0 to +0
    } else {
        f64::NAN
    }
}

/// MakeDay + MakeTime + MakeDate (§21.4.1.14..16) in the order the spec
/// fixes. `fields` = [year, month, day, hour, minute, second, ms]. The
/// engine has no zone database, so the local adjustment is zero.
fn set_date_fields(fields: &[f64; 7]) -> f64 {
    let ym = fields[0] + (fields[1] / 12.0).floor();
    let mut mn = fields[1] % 12.0;
    if mn < 0.0 {
        mn += 12.0;
    }
    if ym < -271821.0 || ym > 275760.0 {
        return f64::NAN;
    }
    let yi = ym as i64;
    let mi = mn as i64;
    let mut days = days_from_year(yi);
    for i in 0..mi {
        days += MONTH_DAYS[i as usize];
        if i == 1 {
            days += days_in_year(yi) - 365;
        }
    }
    let day = days as f64 + fields[2] - 1.0;

    let mins = fields[4] * 60000.0;
    let secs = fields[5] * 1000.0;
    let mut time = fields[3] * 3600000.0;
    time += mins;
    time += secs;
    time += fields[6];

    let dpart = day * 86400000.0;
    let tv = dpart + time;
    if !tv.is_finite() {
        return f64::NAN;
    }
    time_clip(tv)
}

/// Decompose a time value into [year, month0, day, hour, min, sec, ms, wday,
/// tz_minutes]; `None` when the time value is NaN.
fn date_fields(t: f64) -> Option<[f64; 9]> {
    if t.is_nan() {
        return None;
    }
    let d = t.floor();
    let h = d.rem_euclid(86400000.0);
    let days = ((d - h) / 86400000.0) as i64;
    let ms = h % 1000.0;
    let mut h = ((h - ms) / 1000.0) as i64;
    let sec = h % 60;
    h /= 60;
    let min = h % 60;
    h /= 60;
    let wd = (days + 4).rem_euclid(7);
    let mut rem = days;
    let y = year_from_days(&mut rem);
    let mut mon = 0usize;
    while mon < 11 {
        let mut md = MONTH_DAYS[mon];
        if mon == 1 {
            md += days_in_year(y) - 365;
        }
        if rem < md {
            break;
        }
        rem -= md;
        mon += 1;
    }
    Some([
        y as f64,
        mon as f64,
        (rem + 1) as f64,
        h as f64,
        min as f64,
        sec as f64,
        ms,
        wd as f64,
        0.0,
    ])
}

// ——— receivers ———

fn as_date(cx: &Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) => match cx.heap.get(o) {
            Some(ObjectData::Date { .. }) => Ok(o),
            _ => Err(JsError::type_err("not a Date object")),
        },
        None => Err(JsError::type_err("not a Date object")),
    }
}

fn this_time(cx: &Context, this: JSValue) -> JsResult<f64> {
    let o = as_date(cx, this)?;
    match cx.heap.get(o) {
        Some(ObjectData::Date { time, .. }) => Ok(*time),
        _ => Err(JsError::type_err("not a Date object")),
    }
}

fn set_this_time(cx: &mut Context, this: JSValue, t: f64) -> JsResult<f64> {
    let o = as_date(cx, this)?;
    if let Some(ObjectData::Date { time, .. }) = cx.heap.get_mut(o) {
        *time = t;
    }
    Ok(t)
}

// ——— constructor / statics ———

fn date_now_ms() -> f64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_millis() as f64,
        Err(e) => -(e.duration().as_millis() as f64),
    }
}

fn date_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let proto = cx.heap.proto_of(new_target_obj).flatten();
    let t = date_make(cx, args)?;
    let o = cx.heap.alloc(ObjectData::Date {
        shape: Shape::new(ObjKind::Date, Atom::from("Date")),
        proto,
        props: PropMap::new(),
        time: t,
    });
    Ok(JSValue::Object(o))
}

/// Constructor argument forms: none → now, one → date-string or ToNumber,
/// many → calendar fields (years 0..99 map into 1900..1999).
fn date_make(cx: &mut Context, args: &[JSValue]) -> JsResult<f64> {
    match args.len() {
        0 => Ok(date_now_ms()),
        1 => {
            let a = args[0].clone();
            if let Some(o) = a.as_object() {
                if matches!(cx.heap.get(o), Some(ObjectData::Date { .. })) {
                    return Ok(time_clip(this_time(cx, a)?));
                }
            }
            let p = cx.to_primitive(a, crate::runtime::PreferredType::Default)?;
            if p.is_str() {
                return Ok(time_clip(parse_date_string(&cx.to_string(p)?)));
            }
            let n = cx.to_number(p)?;
            Ok(time_clip(n))
        }
        n => {
            let mut fields = [0.0f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            let n = n.min(7);
            for i in 0..n {
                let a = cx.to_number(args[i].clone())?;
                if !a.is_finite() {
                    return Ok(f64::NAN);
                }
                let mut v = a.trunc();
                if i == 0 && (0.0..100.0).contains(&v) {
                    v += 1900.0;
                }
                fields[i] = v;
            }
            Ok(set_date_fields(&fields))
        }
    }
}

fn date_now_m(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::number(date_now_ms()))
}

fn date_parse_m(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::number(parse_date_string(&s)))
}

fn date_utc_m(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if args.is_empty() {
        return Ok(JSValue::NAN);
    }
    let mut fields = [0.0f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let n = args.len().min(7);
    for i in 0..n {
        let a = cx.to_number(args[i].clone())?;
        if !a.is_finite() {
            return Ok(JSValue::NAN);
        }
        let mut v = a.trunc();
        if i == 0 && (0.0..100.0).contains(&v) {
            v += 1900.0;
        }
        fields[i] = v;
    }
    Ok(JSValue::number(set_date_fields(&fields)))
}

// ——— instance getters (single dispatcher, magic-decoded) ———

fn date_dispatch(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let magic = match cx.fn_data(f) {
        JSValue::Number(n) => n as u32,
        _ => 0,
    };
    let t = this_time(cx, this)?;
    match magic {
        G_TIME => return Ok(JSValue::number(t)),
        G_TZ => return Ok(if t.is_nan() { JSValue::NAN } else { JSValue::number(0.0) }), // no zone db: UTC
        TO_ISO => return date_string(t, 2, 3),
        TO_JSON => {
            // non-finite time value serializes as null (§21.4.4.2)
            return if !t.is_finite() { Ok(JSValue::NULL) } else { date_string(t, 2, 3) };
        }
        G_YEAR => {
            return Ok(match date_fields(t) {
                Some(mut fl) => {
                    fl[0] -= 1900.0;
                    JSValue::number(fl[0])
                }
                None => JSValue::NAN,
            });
        }
        _ => {}
    }
    let field = (magic >> 4) & 0xF;
    Ok(match date_fields(t) {
        Some(fl) => JSValue::number(fl[field as usize]),
        None => JSValue::NAN,
    })
}

// ——— instance setters ———

fn set_date_native(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let magic = match cx.fn_data(f) {
        JSValue::Number(n) => n as u32,
        _ => 0,
    };
    let t = this_time(cx, this.clone())?;
    if magic == S_TIME {
        let v = cx.to_number(args.first().cloned().unwrap_or(JSValue::Undefined))?;
        return Ok(JSValue::number(set_this_time(cx, this, time_clip(v))?));
    }

    let (first, end, year_style) = if magic == S_YEAR {
        (0usize, 1usize, true)
    } else {
        (((magic >> 8) & 0xF) as usize, ((magic >> 4) & 0xF) as usize, false)
    };

    // argument coercion is observable and runs even on an invalid receiver
    let mut ok = true;
    // `given` covers every setter span (setUTCHours takes four: h,m,s,ms;
    // the full y..ms span is seven) — a fixed slot count
    let n = args.len().min(end - first).min(8);
    let mut given = [0.0f64; 8];
    for i in 0..n {
        let a = cx.to_number(args[i].clone())?;
        if !a.is_finite() {
            ok = false;
        }
        let mut v = a.trunc();
        if year_style && (0.0..100.0).contains(&v) {
            v += 1900.0;
        }
        given[i] = v;
    }
    if t.is_nan() {
        return Ok(JSValue::NAN); // invalid date stays invalid
    }
    // a non-finite argument makes the new time value NaN
    if !ok {
        return Ok(JSValue::number(set_this_time(cx, this, f64::NAN)?));
    }
    let mut fl = date_fields(t).unwrap_or([0.0; 9]);
    for i in 0..n {
        fl[first + i] = given[i];
    }
    let nt = set_date_fields(&[fl[0], fl[1], fl[2], fl[3], fl[4], fl[5], fl[6]]);
    Ok(JSValue::number(set_this_time(cx, this, nt)?))
}

// ——— strings ———

/// Formats: 0 = toUTCString ("Tue, 02 Jan 2018 23:04:46 GMT"),
/// 1 = toString ("Tue Jan 02 2018 23:04:46 GMT+0000"),
/// 2 = toISOString ("2018-01-02T23:04:46.000Z"),
/// 3 = toLocaleString ("01/02/2018, 11:04:46 PM").
fn date_string(t: f64, format: usize, part: usize) -> JsResult<JSValue> {
    let fl = match date_fields(t) {
        Some(fl) => fl,
        None => {
            // the ISO form has no "Invalid Date": it throws
            return if format == 2 {
                Err(crate::error::JsError::Range("Date value is NaN".into()))
            } else {
                Ok(JSValue::from("Invalid Date"))
            }
        }
    };
    let y = fl[0] as i64;
    let mon = fl[1] as usize;
    let d = fl[2] as i64;
    let h = fl[3] as i64;
    let m = fl[4] as i64;
    let sec = fl[5] as i64;
    let ms = fl[6] as i64;
    let wd = fl[7] as usize;
    let mon_name = &MONTH_NAMES[mon * 3..mon * 3 + 3];
    let day_name = &DAY_NAMES[wd * 3..wd * 3 + 3];
    // 4 digits, one extra for the sign when negative
    let year_s = if y < 0 { format!("{y:05}") } else { format!("{y:04}") };
    let mut out = String::new();
    let both = part == 3;
    if part & 1 != 0 {
        match format {
            0 => out.push_str(&format!("{day_name}, {d:02} {mon_name} {year_s} ")),
            1 => {
                out.push_str(&format!("{day_name} {mon_name} {d:02} {year_s}"));
                if both {
                    out.push(' ');
                }
            }
            2 => {
                let year = if (0..=9999).contains(&y) {
                    format!("{y:04}")
                } else {
                    format!("{y:+07}")
                };
                out.push_str(&format!("{year}-{:02}-{d:02}T", mon + 1));
            }
            _ => {
                out.push_str(&format!("{:02}/{d:02}/{year_s}", mon + 1));
                if both {
                    out.push_str(", ");
                }
            }
        }
    }
    if part & 2 != 0 {
        match format {
            0 => out.push_str(&format!("{h:02}:{m:02}:{sec:02} GMT")),
            1 => out.push_str(&format!("{h:02}:{m:02}:{sec:02} GMT+0000")),
            2 => out.push_str(&format!("{h:02}:{m:02}:{sec:02}.{ms:03}Z")),
            _ => out.push_str(&format!(
                "{:02}:{m:02}:{sec:02} {}",
                (h + 11) % 12 + 1,
                if h < 12 { "AM" } else { "PM" }
            )),
        }
    }
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

fn date_string_native(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let magic = match cx.fn_data(f) {
        JSValue::Number(n) => n as u32,
        _ => 0,
    };
    let t = this_time(cx, this)?;
    date_string(t, ((magic >> 4) & 0xF) as usize, (magic & 0xF) as usize)
}

fn date_to_primitive(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let hint_s = match args.first() {
        None | Some(JSValue::Undefined) => "default".to_string(),
        Some(v) => cx.to_string(v.clone())?.to_string(),
    };
    let number_hint = match hint_s.as_str() {
        "number" | "integer" => true,
        "string" | "default" => false,
        _ => return Err(JsError::type_err("invalid hint")),
    };
    // ordinary ToPrimitive (no @@toPrimitive re-dispatch — this is it)
    let order: [&str; 2] = if number_hint { ["valueOf", "toString"] } else { ["toString", "valueOf"] };
    for name in order {
        let m = cx.get(JSValue::Object(o), JSValue::from(name))?;
        if let Some(mo) = m.as_object() {
            if cx.is_callable(mo) {
                let r = cx.call(m, JSValue::Object(o), &[])?;
                if !r.is_object() {
                    return Ok(r);
                }
            }
        }
    }
    Err(JsError::type_err("Cannot convert object to primitive value"))
}

// ——— date string parsing ———

/// Normalize for the legacy grammars (V8 behaviour): Unicode spaces become a
/// plain space except the line separators; U+2212 minus becomes '-'; every
/// other non-ASCII code point becomes 'x' so it cannot match anything.
fn normalize_date_chars(s: &str) -> Vec<char> {
    s.chars()
        .map(|c| {
            if c != '\u{2028}' && c != '\u{2029}' && is_unicode_space(c) {
                ' '
            } else if (c as u32) > 255 {
                if c == '\u{2212}' {
                    '-'
                } else {
                    'x'
                }
            } else {
                c
            }
        })
        .collect()
}

fn is_unicode_space(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}' | '\u{0020}' | '\u{00A0}' | '\u{1680}' | '\u{2000}'..='\u{200A}'
            | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}' | '\u{FEFF}'
    )
}

const TZ_ABBR: [(&str, i64); 18] = [
    ("GMT", 0),
    ("UTC", 0),
    ("UT", 0),
    ("Z", 0),
    ("EDT", -4 * 60),
    ("EST", -5 * 60),
    ("CDT", -5 * 60),
    ("CST", -6 * 60),
    ("MDT", -6 * 60),
    ("MST", -7 * 60),
    ("PDT", -7 * 60),
    ("PST", -8 * 60),
    ("WET", 0),
    ("WEST", 60),
    ("CET", 60),
    ("CEST", 120),
    ("EET", 120),
    ("EEST", 180),
];

/// [year, month0, day, hour, minute, second, ms, wday, tz_minutes]
type Fields9 = [i64; 9];

fn skip_char(s: &[char], p: &mut usize, c: char) -> bool {
    if s.get(*p) == Some(&c) {
        *p += 1;
        true
    } else {
        false
    }
}

fn skip_spaces(s: &[char], p: &mut usize) -> char {
    while s.get(*p) == Some(&' ') {
        *p += 1;
    }
    s.get(*p).copied().unwrap_or('\0')
}

fn skip_separators(s: &[char], p: &mut usize) -> char {
    while matches!(s.get(*p), Some('-') | Some('/') | Some('.') | Some(',')) {
        *p += 1;
    }
    s.get(*p).copied().unwrap_or('\0')
}

/// Skip a word, stopping on any char of `stop`.
fn skip_until(s: &[char], p: &mut usize, stop: &str) {
    while let Some(&c) = s.get(*p) {
        if c == '\0' || stop.contains(c) {
            break;
        }
        *p += 1;
    }
}

fn match_ci(s: &[char], p: &mut usize, w: &str) -> bool {
    let wb: Vec<char> = w.chars().collect();
    if *p + wb.len() > s.len() {
        return false;
    }
    for (i, &c) in wb.iter().enumerate() {
        if s[*p + i].to_ascii_uppercase() != c.to_ascii_uppercase() {
            return false;
        }
    }
    *p += wb.len();
    true
}

/// digits, `min`..`max` width (max 0 → unbounded), capped at 9 digits of
/// accumulated value like the upstream parser.
fn get_digits(s: &[char], p: &mut usize, val: &mut i64, min: usize, max: usize) -> bool {
    let start = *p;
    let mut v: i64 = 0;
    while let Some(&c) = s.get(*p) {
        if !c.is_ascii_digit() {
            break;
        }
        if v >= 100_000_000 {
            return false;
        }
        v = v * 10 + (c as i64 - '0' as i64);
        *p += 1;
        if max != 0 && *p - start == max {
            break;
        }
    }
    if *p - start < min {
        return false;
    }
    *val = v;
    true
}

/// Optional `.fff` / `,fff` fractional seconds truncated to milliseconds;
/// the separator is consumed only when digits follow it.
fn get_milliseconds(s: &[char], p: &mut usize, val: &mut i64) {
    if !matches!(s.get(*p), Some('.') | Some(',')) {
        return;
    }
    let mut q = *p + 1;
    let start = q;
    let mut mul = 100i64;
    let mut ms = 0i64;
    while let Some(&c) = s.get(q) {
        if !c.is_ascii_digit() {
            break;
        }
        ms += (c as i64 - '0' as i64) * mul;
        mul /= 10;
        q += 1;
        if q - start == 9 {
            break;
        }
    }
    if q > start {
        *val = ms;
        *p = q;
    }
}

/// `Z` or `[+-]HH[:]mm` (`strict`: exactly 2 or 4 digits, no separator).
fn get_tzoffset(s: &[char], p: &mut usize, tz: &mut i64, strict: bool) -> bool {
    let mut q = *p;
    let sgn = match s.get(q) {
        Some(&c) => c,
        None => return false,
    };
    if sgn == 'Z' {
        *p = q + 1;
        *tz = 0;
        return true;
    }
    if sgn != '+' && sgn != '-' {
        return false;
    }
    q += 1;
    let nstart = q;
    let mut hh: i64 = 0;
    if !get_digits(s, &mut q, &mut hh, 1, 0) {
        return false;
    }
    let mut n = q - nstart;
    if strict && n != 2 && n != 4 {
        return false;
    }
    while n > 4 {
        n -= 2;
        hh /= 100;
    }
    let mut mm: i64 = 0;
    if n > 2 {
        mm = hh % 100;
        hh /= 100;
    } else if skip_char(s, &mut q, ':') && !get_digits(s, &mut q, &mut mm, 2, 2) {
        return false;
    }
    if hh > 23 || mm > 59 {
        return false;
    }
    let mut off = hh * 60 + mm;
    if sgn != '+' {
        off = -off;
    }
    *tz = off;
    *p = q;
    true
}

fn get_month(s: &[char], p: &mut usize, val: &mut i64) -> bool {
    for n in 0..12 {
        if match_ci(s, p, &MONTH_NAMES[n * 3..n * 3 + 3]) {
            *val = n as i64 + 1;
            return true;
        }
    }
    false
}

fn get_tzabbr(s: &[char], p: &mut usize, off: &mut i64) -> bool {
    for (name, o) in TZ_ABBR {
        if match_ci(s, p, name) {
            *off = o;
            return true;
        }
    }
    false
}

/// ISO Date Time String: `YYYY[-MM[-DD]][THH:mm[:ss[.sss]]][Z|±HH[:]mm]`
/// plus the ±YYYYYY expanded-year form.
fn parse_iso(s: &[char], fl: &mut Fields9, is_local: &mut bool) -> bool {
    for i in 0..9 {
        fl[i] = (i == 2) as i64; // day defaults to 1
    }
    *is_local = false;
    let mut p = 0usize;
    let sgn = match s.first() {
        Some(&c) => c,
        None => return false,
    };
    if sgn == '-' || sgn == '+' {
        p += 1;
        if !get_digits(s, &mut p, &mut fl[0], 6, 6) {
            return false;
        }
        if sgn == '-' {
            if fl[0] == 0 {
                return false; // -000000 is rejected
            }
            fl[0] = -fl[0];
        }
    } else if !get_digits(s, &mut p, &mut fl[0], 4, 4) {
        return false;
    }
    if skip_char(s, &mut p, '-') {
        if !get_digits(s, &mut p, &mut fl[1], 2, 2) || fl[1] < 1 {
            return false;
        }
        fl[1] -= 1;
        if skip_char(s, &mut p, '-') && (!get_digits(s, &mut p, &mut fl[2], 2, 2) || fl[2] < 1) {
            return false;
        }
    }
    if skip_char(s, &mut p, 'T') {
        *is_local = true;
        if !get_digits(s, &mut p, &mut fl[3], 2, 2)
            || !skip_char(s, &mut p, ':')
            || !get_digits(s, &mut p, &mut fl[4], 2, 2)
        {
            fl[3] = 100; // reject unconditionally in the range check
            return true;
        }
        if skip_char(s, &mut p, ':') {
            if !get_digits(s, &mut p, &mut fl[5], 2, 2) {
                return false;
            }
            get_milliseconds(s, &mut p, &mut fl[6]);
        }
    }
    if s.get(p).copied().unwrap_or('\0') != '\0' {
        *is_local = false;
        if !get_tzoffset(s, &mut p, &mut fl[8], true) {
            return false;
        }
    }
    p == s.len()
}

/// Legacy grammar: the shapes `toString` output and V8 accept (mixed digit /
/// month-name orders, AM/PM, bare tz abbreviations, parenthesized zones).
fn parse_other(s: &[char], fl: &mut Fields9, is_local: &mut bool) -> bool {
    // fields default to the beginning of 2001
    fl[0] = 2001;
    fl[1] = 1;
    fl[2] = 1;
    for i in 3..9 {
        fl[i] = 0;
    }
    *is_local = true;
    let mut p = 0usize;
    let mut num: [i64; 3] = [0; 3];
    let mut num_index = 0usize;
    let mut val: i64 = 0;
    let (mut has_year, mut has_mon, mut has_time) = (false, false, false);

    while skip_spaces(s, &mut p) != '\0' {
        let p_start = p;
        let c = s[p];
        if c == '+' || c == '-' {
            if has_time && get_tzoffset(s, &mut p, &mut fl[8], false) {
                *is_local = false;
            } else {
                p += 1;
                if get_digits(s, &mut p, &mut val, 1, 0) {
                    if c == '-' {
                        if val == 0 {
                            return false;
                        }
                        val = -val;
                    }
                    fl[0] = val;
                    has_year = true;
                }
            }
        } else if get_digits(s, &mut p, &mut val, 1, 0) {
            if skip_char(s, &mut p, ':') {
                // time part
                fl[3] = val;
                if !get_digits(s, &mut p, &mut fl[4], 1, 2) {
                    return false;
                }
                if skip_char(s, &mut p, ':') {
                    if !get_digits(s, &mut p, &mut fl[5], 1, 2) {
                        return false;
                    }
                    get_milliseconds(s, &mut p, &mut fl[6]);
                } else {
                    let nx = s.get(p).copied().unwrap_or('\0');
                    if nx != '\0' && nx != ' ' {
                        return false;
                    }
                }
                has_time = true;
            } else {
                if p - p_start > 2 {
                    fl[0] = val;
                    has_year = true;
                } else if !(1..=31).contains(&val) {
                    fl[0] = two_digit_year(val);
                    has_year = true;
                } else {
                    if num_index == 3 {
                        return false;
                    }
                    num[num_index] = val;
                    num_index += 1;
                }
            }
        } else if get_month(s, &mut p, &mut fl[1]) {
            has_mon = true;
            skip_until(s, &mut p, "0123456789 -/(");
        } else if has_time && match_ci(s, &mut p, "PM") {
            // hours greater than 12 fall out of the range check downstream;
            // 00:00 PM silently reads as 12:00
            if fl[3] != 12 {
                fl[3] += 12;
            }
        } else if has_time && match_ci(s, &mut p, "AM") {
            if fl[3] > 12 {
                return false;
            }
            if fl[3] == 12 {
                fl[3] -= 12;
            }
        } else if get_tzabbr(s, &mut p, &mut fl[8]) {
            *is_local = false;
        } else if c == '(' {
            // skip a parenthesized phrase (zone name)
            let mut level = 0i32;
            while let Some(&ch) = s.get(p) {
                if ch == '\0' {
                    break;
                }
                p += 1;
                level += (ch == '(') as i32;
                level -= (ch == ')') as i32;
                if level == 0 {
                    break;
                }
            }
            if level > 0 {
                return false;
            }
        } else if c == ')' {
            return false;
        } else {
            if (has_year as usize) + (has_mon as usize) + (has_time as usize) + num_index != 0 {
                return false;
            }
            skip_until(s, &mut p, " -/(");
        }
        skip_separators(s, &mut p);
    }

    if num_index + has_year as usize + has_mon as usize > 3 {
        return false;
    }
    match num_index {
        0 => {
            if !has_year {
                return false;
            }
        }
        1 => {
            if has_mon {
                fl[2] = num[0];
            } else {
                fl[1] = num[0];
            }
        }
        2 => {
            if has_year {
                fl[1] = num[0];
                fl[2] = num[1];
            } else if has_mon {
                fl[0] = two_digit_year(num[1]);
                fl[2] = num[0];
            } else {
                fl[1] = num[0];
                fl[2] = num[1];
            }
        }
        3 => {
            fl[0] = two_digit_year(num[2]);
            fl[1] = num[0];
            fl[2] = num[1];
        }
        _ => return false,
    }
    if fl[1] < 1 || fl[2] < 1 {
        return false;
    }
    fl[1] -= 1;
    true
}

/// 2-digit year window: 0..=49 → 2000..2049, 50..=99 → 1950..1999.
fn two_digit_year(v: i64) -> i64 {
    if v < 100 {
        if v < 50 {
            2000 + v
        } else {
            1900 + v
        }
    } else {
        v
    }
}

/// `Date.parse` / `new Date(string)`: NaN when the text matches neither
/// grammar or carries out-of-range fields.
fn parse_date_string(s: &str) -> f64 {
    let buf = normalize_date_chars(s);
    let mut fl: Fields9 = [0; 9];
    let mut is_local = false;
    let ok = parse_iso(&buf, &mut fl, &mut is_local) || parse_other(&buf, &mut fl, &mut is_local);
    if !ok {
        return f64::NAN;
    }
    let field_max = [0i64, 11, 31, 24, 59, 59];
    let mut valid = true;
    for i in 1..6 {
        if fl[i] > field_max[i] {
            valid = false;
        }
    }
    // 24:00:00.000 is the only legal 24-hour reading
    if fl[3] == 24 && (fl[4] | fl[5] | fl[6]) != 0 {
        valid = false;
    }
    if !valid {
        return f64::NAN;
    }
    let mut f7 = [0.0f64; 7];
    for i in 0..7 {
        f7[i] = fl[i] as f64;
    }
    set_date_fields(&f7) - fl[8] as f64 * 60000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk() -> Context {
        Context::new()
    }

    fn num_of(v: JSValue) -> f64 {
        match v {
            JSValue::Number(n) => n,
            other => panic!("expected number, got {other:?}"),
        }
    }

    fn str_of(v: JSValue) -> String {
        v.as_str().unwrap().to_string()
    }

    /// Call a Date static: `Date.now` / `Date.parse` / `Date.UTC`.
    fn stat(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let d = cx.get(cx.global_value(), JSValue::from("Date"))?;
        let f = cx.get(d.clone(), JSValue::from(name))?;
        cx.call(f, d, args)
    }

    /// Construct: `new Date(...)`.
    fn ctor(cx: &mut Context, args: &[JSValue]) -> JsResult<JSValue> {
        let c = cx.get(cx.global_value(), JSValue::from("Date"))?;
        cx.construct(c.clone(), args, Some(c))
    }

    /// Call an instance method.
    fn call(cx: &mut Context, d: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(d.clone(), JSValue::from(name))?;
        cx.call(f, d, args)
    }

    fn get(cx: &mut Context, d: JSValue, name: &str) -> JSValue {
        call(cx, d, name, &[]).unwrap()
    }

    fn try_get(cx: &mut Context, d: JSValue, name: &str) -> JsResult<JSValue> {
        call(cx, d, name, &[])
    }

    fn time(cx: &mut Context, d: JSValue) -> f64 {
        num_of(get(cx, d.clone(), "getTime"))
    }

    fn str(cx: &mut Context, d: JSValue, name: &str) -> String {
        str_of(get(cx, d, name))
    }

    fn utc(cx: &mut Context, args: &[f64]) -> f64 {
        let a: Vec<JSValue> = args.iter().map(|n| JSValue::number(*n)).collect();
        num_of(stat(cx, "UTC", &a).unwrap())
    }

    fn parsed(cx: &mut Context, s: &str) -> f64 {
        num_of(stat(cx, "parse", &[JSValue::from(s)]).unwrap())
    }

    fn iso(cx: &mut Context, s: &str) -> JSValue {
        ctor(cx, &[JSValue::from(s)]).unwrap()
    }

    const ISO: &str = "2023-11-14T22:13:20.456Z";
    const ISO_MS: f64 = 1700000000456.0;

    // ——— constructor ———

    #[test]
    fn ctor_no_args_is_current_time() {
        let mut cx = mk();
        let before = date_now_ms();
        let d = ctor(&mut cx, &[]).unwrap();
        let t = time(&mut cx, d);
        let after = date_now_ms();
        assert!(t >= before - 5000.0 && t <= after + 5000.0, "{t} outside [{before},{after}]");
    }

    #[test]
    fn ctor_single_ms() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(1700000000000.0)]).unwrap();
        assert_eq!(time(&mut cx, d), 1700000000000.0);
    }

    #[test]
    fn ctor_nan_is_invalid_date() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        assert!(time(&mut cx, d.clone()).is_nan());
        assert_eq!(str(&mut cx, d, "toString"), "Invalid Date");
    }

    #[test]
    fn ctor_clips_out_of_range() {
        let mut cx = mk();
        let big = 8.64e15 + 1.0;
        let d = ctor(&mut cx, &[JSValue::number(big)]).unwrap();
        assert!(time(&mut cx, d).is_nan());
        let d2 = ctor(&mut cx, &[JSValue::number(-big)]).unwrap();
        assert!(time(&mut cx, d2).is_nan());
    }

    #[test]
    fn ctor_iso_string() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(time(&mut cx, d), ISO_MS);
    }

    #[test]
    fn ctor_date_only_is_utc_midnight() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::from("2000-01-01")]).unwrap();
        assert_eq!(time(&mut cx, d), 946684800000.0);
    }

    #[test]
    fn ctor_invalid_string_is_nan() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::from("not a date")]).unwrap();
        assert!(time(&mut cx, d.clone()).is_nan());
        assert_eq!(str(&mut cx, d.clone(), "toString"), "Invalid Date");
        assert_eq!(str(&mut cx, d, "toUTCString"), "Invalid Date");
    }

    #[test]
    fn ctor_fields_form_maps_2digit_year() {
        let mut cx = mk();
        // new Date(70, 0, 1): year 70 -> 1970, local == UTC (offset 0) -> epoch
        let d = ctor(&mut cx, &[JSValue::number(70.0), JSValue::number(0.0), JSValue::number(1.0)]).unwrap();
        assert_eq!(time(&mut cx, d.clone()), 0.0);
        assert_eq!(num_of(get(&mut cx, d, "getFullYear")), 1970.0);
    }

    #[test]
    fn ctor_copies_another_date() {
        let mut cx = mk();
        let a = iso(&mut cx, ISO);
        let b = ctor(&mut cx, &[a]).unwrap();
        assert_eq!(time(&mut cx, b), ISO_MS);
    }

    #[test]
    fn ctor_plain_call_returns_string() {
        // spec 21.4.1.1: `Date()` called without `new` returns the
        // current date as a string, not an instance
        let mut cx = mk();
        let c = cx.get(cx.global_value(), JSValue::from("Date")).unwrap();
        let r = cx.call(c, JSValue::Undefined, &[]).unwrap();
        assert!(matches!(r, JSValue::Str(_)));
    }

    // ——— statics ———

    #[test]
    fn now_tracks_wall_clock() {
        let mut cx = mk();
        let t = num_of(stat(&mut cx, "now", &[]).unwrap());
        let wall = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as f64;
        assert!((t - wall).abs() < 5000.0);
    }

    #[test]
    fn parse_matches_ctor() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, ISO), ISO_MS);
        assert!(parsed(&mut cx, "").is_nan());
    }

    #[test]
    fn utc_christmas() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[2020.0, 11.0, 25.0]), 1608854400000.0);
    }

    #[test]
    fn utc_epoch_and_full_args() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[1970.0]), 0.0);
        assert_eq!(utc(&mut cx, &[2017.0, 9.0, 22.0, 18.0, 10.0, 11.0, 91.0]), 1508695811091.0);
    }

    #[test]
    fn utc_no_args_is_nan() {
        let mut cx = mk();
        assert!(num_of(stat(&mut cx, "UTC", &[]).unwrap()).is_nan());
    }

    #[test]
    fn utc_nan_propagates() {
        let mut cx = mk();
        assert!(num_of(stat(&mut cx, "UTC", &[JSValue::NAN]).unwrap()).is_nan());
        assert!(utc(&mut cx, &[2017.0, f64::NAN]).is_nan());
        assert!(utc(&mut cx, &[2017.0, 9.0, f64::NAN]).is_nan());
    }

    #[test]
    fn utc_two_digit_year_is_1900() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[0.0]), utc(&mut cx, &[1900.0]));
        assert_eq!(utc(&mut cx, &[50.0]), utc(&mut cx, &[1950.0]));
        assert_eq!(utc(&mut cx, &[99.0]), utc(&mut cx, &[1999.0]));
    }

    // ——— getters ———

    #[test]
    fn getters_all_fields() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getFullYear")), 2023.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getMonth")), 10.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getDate")), 14.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getHours")), 22.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getMinutes")), 13.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getSeconds")), 20.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getMilliseconds")), 456.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getDay")), 2.0); // Tuesday
        assert_eq!(num_of(get(&mut cx, d, "valueOf")), ISO_MS);
    }

    #[test]
    fn utc_twin_getters() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), 2023.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMonth")), 10.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCDay")), 2.0);
        assert_eq!(num_of(get(&mut cx, d, "getUTCHours")), 22.0);
    }

    #[test]
    fn get_year_is_minus_1900() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(num_of(get(&mut cx, d, "getYear")), 123.0);
    }

    #[test]
    fn getters_on_invalid_date_are_nan() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        for name in ["getFullYear", "getMonth", "getDate", "getHours", "getDay", "getTime", "getYear"] {
            assert!(get(&mut cx, d.clone(), name).as_number().map_or(true, |n| n.is_nan()), "{name}");
        }
        assert!(try_get(&mut cx, d, "getTimezoneOffset").map(num_of).unwrap().is_nan());
    }

    #[test]
    fn just_before_epoch() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(-1.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), 1969.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMonth")), 11.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getDate")), 31.0);
        assert_eq!(num_of(get(&mut cx, d, "getUTCDay")), 3.0); // Wednesday
    }

    #[test]
    fn timezone_offset_zero() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getTimezoneOffset")), 0.0);
        // local accessors agree with their UTC twins
        assert_eq!(num_of(get(&mut cx, d.clone(), "getHours")), num_of(get(&mut cx, d.clone(), "getUTCHours")));
        assert_eq!(num_of(get(&mut cx, d.clone(), "getFullYear")), num_of(get(&mut cx, d, "getUTCFullYear")));
    }

    #[test]
    fn known_weekdays() {
        let mut cx = mk();
        let a = iso(&mut cx, "2000-01-01T00:00:00Z");
        let b = iso(&mut cx, "2020-02-29T00:00:00Z");
        let c = iso(&mut cx, "2021-03-05T00:00:00Z");
        assert_eq!(num_of(get(&mut cx, a, "getUTCDay")), 6.0); // Sat
        assert_eq!(num_of(get(&mut cx, b, "getUTCDay")), 6.0); // Sat
        assert_eq!(num_of(get(&mut cx, c, "getUTCDay")), 5.0); // Fri
    }

    // ——— leap years / calendar math ———

    #[test]
    fn leap_day_2024() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2024.0, 1.0, 29.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), 2024.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMonth")), 1.0);
        assert_eq!(num_of(get(&mut cx, d, "getDate")), 29.0);
    }

    #[test]
    fn year_2000_is_leap() {
        let mut cx = mk();
        let days = (utc(&mut cx, &[2001.0, 0.0, 1.0]) - utc(&mut cx, &[2000.0, 0.0, 1.0])) / 86400000.0;
        assert_eq!(days, 366.0);
    }

    #[test]
    fn centuries_1900_and_2100_are_common() {
        let mut cx = mk();
        assert_eq!((utc(&mut cx, &[1901.0, 0.0, 1.0]) - utc(&mut cx, &[1900.0, 0.0, 1.0])) / 86400000.0, 365.0);
        assert_eq!((utc(&mut cx, &[2101.0, 0.0, 1.0]) - utc(&mut cx, &[2100.0, 0.0, 1.0])) / 86400000.0, 365.0);
    }

    #[test]
    fn feb_30_rolls_into_march() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[2023.0, 1.0, 30.0]), utc(&mut cx, &[2023.0, 2.0, 2.0]));
        assert_eq!(utc(&mut cx, &[2024.0, 1.0, 30.0]), utc(&mut cx, &[2024.0, 2.0, 1.0]));
    }

    #[test]
    fn negative_month_and_day_roll_back() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[2023.0, -1.0, 1.0]), utc(&mut cx, &[2022.0, 11.0, 1.0]));
        assert_eq!(utc(&mut cx, &[2023.0, 2.0, 0.0]), utc(&mut cx, &[2023.0, 1.0, 28.0]));
        assert_eq!(utc(&mut cx, &[2024.0, 2.0, 0.0]), utc(&mut cx, &[2024.0, 1.0, 29.0]));
    }

    #[test]
    fn second_minute_hour_overflow() {
        let mut cx = mk();
        assert_eq!(utc(&mut cx, &[2023.0, 0.0, 1.0, 0.0, 0.0, 61.0]), utc(&mut cx, &[2023.0, 0.0, 1.0, 0.0, 1.0, 1.0]));
        assert_eq!(utc(&mut cx, &[2023.0, 0.0, 1.0, 25.0]), utc(&mut cx, &[2023.0, 0.0, 2.0, 1.0]));
    }

    #[test]
    fn ms_granularity() {
        let mut cx = mk();
        // Date.UTC(1970, 0, 1) IS the epoch (day is 1-based): 0, not one day
        assert_eq!(utc(&mut cx, &[1970.0, 0.0, 1.0]), 0.0);
        assert_eq!(utc(&mut cx, &[1970.0, 0.0, 1.0, 0.0, 0.0, 1.0]), 1000.0);
        assert_eq!(parsed(&mut cx, "1970-01-01T00:00:00.010Z"), 10.0);
    }

    // ——— setters ———

    #[test]
    fn setter_time() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[]).unwrap();
        let r = call(&mut cx, d.clone(), "setTime", &[JSValue::number(1000.0)]).unwrap();
        assert_eq!(num_of(r), 1000.0);
        assert_eq!(time(&mut cx, d), 1000.0);
    }

    #[test]
    fn setter_rescues_invalid() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        assert!(time(&mut cx, d.clone()).is_nan());
        call(&mut cx, d.clone(), "setTime", &[JSValue::number(0.0)]).unwrap();
        assert_eq!(time(&mut cx, d.clone()), 0.0);
        assert_eq!(str(&mut cx, d, "toISOString"), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn setter_nonfinite_arg_invalidates() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(0.0)]).unwrap();
        assert!(call(&mut cx, d.clone(), "setHours", &[JSValue::NAN]).map(num_of).unwrap().is_nan());
        assert!(time(&mut cx, d).is_nan());
    }

    #[test]
    fn setter_stays_invalid_when_receiver_nan() {
        // spec: getters/setters on an invalid date return NaN *after* argument
        // coercion, and the receiver stays NaN.
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        assert!(call(&mut cx, d.clone(), "setHours", &[JSValue::number(1.0)]).map(num_of).unwrap().is_nan());
        assert!(call(&mut cx, d.clone(), "setFullYear", &[JSValue::number(2020.0)]).map(num_of).unwrap().is_nan());
        assert!(time(&mut cx, d).is_nan());
    }

    #[test]
    fn setter_utc_month_rolls_year() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2023.0, 0.0, 15.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setUTCMonth", &[JSValue::number(12.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), 2024.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMonth")), 0.0);
        assert_eq!(num_of(get(&mut cx, d, "getDate")), 15.0);
    }

    #[test]
    fn setter_multi_args() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2020.0, 0.0, 1.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setUTCHours", &[
            JSValue::number(5.0),
            JSValue::number(30.0),
            JSValue::number(45.0),
            JSValue::number(500.0),
        ])
        .unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCHours")), 5.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMinutes")), 30.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCSeconds")), 45.0);
        assert_eq!(num_of(get(&mut cx, d, "getUTCMilliseconds")), 500.0);
    }

    #[test]
    fn setter_full_year_two_digit_maps_1900() {
        // MakeFullYear's 0..99 window applies to the Date constructor,
        // Date.UTC and setYear — NOT to setFullYear/setUTCFullYear, which
        // take the year as-is (ECMA-262 MakeFullYear; quickjs-ng
        // set_date_field does no windowing). 70 stays 70.
        let mut cx = mk();
        let t = utc(&mut cx, &[2023.0, 5.0, 15.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setFullYear", &[JSValue::number(70.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d, "getFullYear")), 70.0);
    }

    #[test]
    fn setter_year_below_100_vs_full_year() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2023.0, 5.0, 15.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setYear", &[JSValue::number(99.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getFullYear")), 1999.0);
        // setFullYear does NOT do the 1900 window: 99 stays 99
        call(&mut cx, d.clone(), "setFullYear", &[JSValue::number(99.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d, "getFullYear")), 99.0);
    }

    #[test]
    fn setter_date_rolls_month() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2023.0, 1.0, 28.0]); // Feb 2023, not leap
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setUTCDate", &[JSValue::number(29.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCMonth")), 2.0);
        assert_eq!(num_of(get(&mut cx, d, "getDate")), 1.0);
    }

    #[test]
    fn setter_seconds_and_ms() {
        let mut cx = mk();
        let t = utc(&mut cx, &[2024.0, 0.0, 1.0]);
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        call(&mut cx, d.clone(), "setUTCSeconds", &[JSValue::number(30.0), JSValue::number(123.0)]).unwrap();
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCSeconds")), 30.0);
        assert_eq!(num_of(get(&mut cx, d, "getUTCMilliseconds")), 123.0);
    }

    // ——— formatters ———

    #[test]
    fn to_iso_roundtrips_epoch() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(1700000000000.0)]).unwrap();
        assert_eq!(str(&mut cx, d.clone(), "toISOString"), "2023-11-14T22:13:20.000Z");
        assert_eq!(parsed(&mut cx, "2023-11-14T22:13:20.000Z"), 1700000000000.0);
    }

    #[test]
    fn to_iso_millis_and_zero_padding() {
        let mut cx = mk();
        let a = iso(&mut cx, ISO);
        let e = ctor(&mut cx, &[JSValue::number(0.0)]).unwrap();
        assert_eq!(str(&mut cx, a, "toISOString"), "2023-11-14T22:13:20.456Z");
        assert_eq!(str(&mut cx, e, "toISOString"), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn to_iso_nan_throws_range() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        assert!(matches!(
            try_get(&mut cx, d, "toISOString"),
            Err(JsError::Range(_)) | Err(JsError::Throw(_))
        ));
    }

    #[test]
    fn string_formatters() {
        let mut cx = mk();
        let d = iso(&mut cx, "2018-01-02T23:04:46.000Z");
        assert_eq!(str(&mut cx, d.clone(), "toString"), "Tue Jan 02 2018 23:04:46 GMT+0000");
        assert_eq!(str(&mut cx, d.clone(), "toUTCString"), "Tue, 02 Jan 2018 23:04:46 GMT");
        assert_eq!(str(&mut cx, d.clone(), "toGMTString"), "Tue, 02 Jan 2018 23:04:46 GMT");
        assert_eq!(str(&mut cx, d.clone(), "toDateString"), "Tue Jan 02 2018");
        assert_eq!(str(&mut cx, d.clone(), "toTimeString"), "23:04:46 GMT+0000");
        assert_eq!(str(&mut cx, d.clone(), "toLocaleString"), "01/02/2018, 11:04:46 PM");
        assert_eq!(str(&mut cx, d.clone(), "toLocaleDateString"), "01/02/2018");
        assert_eq!(str(&mut cx, d, "toLocaleTimeString"), "11:04:46 PM");
    }

    #[test]
    fn invalid_date_all_formatters() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        for name in ["toString", "toUTCString", "toDateString", "toTimeString", "toLocaleString", "toLocaleDateString", "toLocaleTimeString"] {
            assert_eq!(str(&mut cx, d.clone(), name), "Invalid Date", "{name}");
        }
    }

    #[test]
    fn locale_meridiem_boundaries() {
        let mut cx = mk();
        let t_noon = utc(&mut cx, &[2024.0, 3.0, 7.0, 12.0]);
        let noon = ctor(&mut cx, &[JSValue::number(t_noon)]).unwrap();
        assert!(str(&mut cx, noon, "toLocaleString").ends_with("12:00:00 PM"));
        let t_mid = utc(&mut cx, &[2024.0, 3.0, 7.0, 0.0]);
        let midnight = ctor(&mut cx, &[JSValue::number(t_mid)]).unwrap();
        assert!(str(&mut cx, midnight, "toLocaleString").ends_with("12:00:00 AM"));
        let t_one = utc(&mut cx, &[2024.0, 3.0, 7.0, 1.0]);
        let one_am = ctor(&mut cx, &[JSValue::number(t_one)]).unwrap();
        assert!(str(&mut cx, one_am, "toLocaleString").ends_with("01:00:00 AM"));
    }

    #[test]
    fn negative_year_formatting() {
        let mut cx = mk();
        let d = iso(&mut cx, "-005000-01-01T00:00:00.000Z");
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), -5000.0);
        assert_eq!(str(&mut cx, d, "toISOString"), "-005000-01-01T00:00:00.000Z");
    }

    #[test]
    fn far_future_boundary() {
        let mut cx = mk();
        let d = iso(&mut cx, "9999-12-31T23:59:59.999Z");
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCFullYear")), 9999.0);
        assert_eq!(num_of(get(&mut cx, d.clone(), "getUTCDay")), 5.0); // Friday
        assert_eq!(str(&mut cx, d, "toISOString"), "9999-12-31T23:59:59.999Z");
    }

    // ——— toJSON / JSON interop ———

    #[test]
    fn to_json_returns_iso() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(str_of(call(&mut cx, d, "toJSON", &[]).unwrap()), "2023-11-14T22:13:20.456Z");
    }

    #[test]
    fn to_json_invalid_is_null() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::NAN]).unwrap();
        assert!(matches!(call(&mut cx, d, "toJSON", &[]), Ok(JSValue::Null)));
    }

    #[test]
    fn json_stringify_date_via_tojson() {
        // JSON itself is NOT callable (TypeError in V8 too) — stringify is
        // the method on the namespace.
        let mut cx = mk();
        let json = cx.get(cx.global_value(), JSValue::from("JSON")).unwrap();
        let stringify = cx.get(json.clone(), JSValue::from("stringify")).unwrap();
        let d = iso(&mut cx, ISO);
        let out = cx.call(stringify, json.clone(), &[d]).unwrap();
        assert_eq!(str_of(out), "\"2023-11-14T22:13:20.456Z\"");
    }

    #[test]
    fn json_stringify_embedded_date() {
        let mut cx = mk();
        let json = cx.get(cx.global_value(), JSValue::from("JSON")).unwrap();
        let stringify = cx.get(json.clone(), JSValue::from("stringify")).unwrap();
        let d = iso(&mut cx, ISO);
        let o = cx.new_plain().as_object().unwrap();
        let k = PropKey::Atom(cx.intern("at"));
        cx.define_value(o, k, d, PropFlags::DEFAULT);
        let out = cx.call(stringify, json.clone(), &[JSValue::Object(o)]).unwrap();
        assert_eq!(str_of(out), r#"{"at":"2023-11-14T22:13:20.456Z"}"#);
    }

    // ——— string parsing ———

    #[test]
    fn parse_iso_date_only_forms() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "1970"), 0.0);
        assert_eq!(parsed(&mut cx, "2000"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "2000-01"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "2000-01-01"), 946684800000.0);
    }

    #[test]
    fn parse_iso_time_forms() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00Z"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00Z"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00.1Z"), 946684800100.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00.10Z"), 946684800100.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00.100Z"), 946684800100.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00+00:00"), 946684800000.0);
    }

    #[test]
    fn parse_fraction_truncates() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "2020-01-01T01:01:01.1234Z"), parsed(&mut cx, "2020-01-01T01:01:01.123Z"));
        assert_eq!(parsed(&mut cx, "2020-01-01T01:01:01.9999Z"), parsed(&mut cx, "2020-01-01T01:01:01.999Z"));
    }

    #[test]
    fn parse_offset_shifts_instant() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00+01:00"), 946684800000.0 - 3600000.0);
        assert_eq!(parsed(&mut cx, "2000-01-01T00:00:00-01:00"), 946684800000.0 + 3600000.0);
        assert_eq!(parsed(&mut cx, "Jan 1 2000 00:00:00 GMT+0200"), 946684800000.0 - 7200000.0);
    }

    #[test]
    fn parse_24_hour_boundary() {
        let mut cx = mk();
        // the spec allows 24:00:00.000 as end-of-day
        assert_eq!(parsed(&mut cx, "2020-01-01T24:00:00.000Z"), utc(&mut cx, &[2020.0, 0.0, 2.0]));
        assert!(parsed(&mut cx, "2020-01-01T24:00:01.000Z").is_nan());
        assert!(parsed(&mut cx, "2020-01-01T24:01:00Z").is_nan());
        assert!(parsed(&mut cx, "2020-01-01T25:00:00Z").is_nan());
        assert!(parsed(&mut cx, "2020-01-01T00:60:00Z").is_nan());
    }

    #[test]
    fn parse_rejects_malformed_iso_and_range() {
        let mut cx = mk();
        // "2000-1" is NOT malformed: a bare year followed by a number parses
        // loose as year+month (quickjs-ng string_parse_date num[] tail;
        // V8 agrees) → 2000-01-01. Keep it out of the NaN list; assert the
        // acceptance separately.
        for s in ["", "13", "31", "999999", "2000-01-01T", "2000-01-01T00Z", "-271821", "+275761"] {
            assert!(parsed(&mut cx, s).is_nan(), "{s} should be NaN");
        }
        assert_eq!(parsed(&mut cx, "2000-1"), 946684800000.0); // 2000-01-01 UTC
    }

    #[test]
    fn parse_expanded_year_clips() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "-271820"), -8639977881600000.0);
        assert_eq!(parsed(&mut cx, "+275760"), 8639977881600000.0);
        assert_eq!(parsed(&mut cx, "275760"), 8639977881600000.0);
    }

    #[test]
    fn parse_month_name_forms() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "Jan 1 2000"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "Sat Jan 1 2000"), 946684800000.0);
        assert_eq!(parsed(&mut cx, "December 25 2020"), 1608854400000.0);
        assert_eq!(parsed(&mut cx, "Apr 7 2024"), utc(&mut cx, &[2024.0, 3.0, 7.0]));
    }

    #[test]
    fn parse_am_pm() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "Apr 7 2024 1:00 PM"), utc(&mut cx, &[2024.0, 3.0, 7.0, 13.0]));
        assert_eq!(parsed(&mut cx, "Apr 7 2024 12:00 AM"), utc(&mut cx, &[2024.0, 3.0, 7.0, 0.0]));
        assert_eq!(parsed(&mut cx, "Apr 7 2024 12:00 PM"), utc(&mut cx, &[2024.0, 3.0, 7.0, 12.0]));
        assert_eq!(parsed(&mut cx, "Apr 7 2024 11:59 PM"), utc(&mut cx, &[2024.0, 3.0, 7.0, 23.0, 59.0]));
    }

    #[test]
    fn parse_abbreviated_zones() {
        let mut cx = mk();
        let base = utc(&mut cx, &[2018.0, 0.0, 2.0, 23.0, 4.0, 46.0]);
        assert_eq!(parsed(&mut cx, "Tue, 02 Jan 2018 23:04:46 GMT"), base);
        assert_eq!(parsed(&mut cx, "Tue, 02 Jan 2018 23:04:46 UTC"), base);
        assert_eq!(parsed(&mut cx, "Tue Jan 02 2018 23:04:46 GMT+0000"), base);
        // EDT is UTC-4: the wall time is 4h ahead of the UTC instant
        assert_eq!(parsed(&mut cx, "Tue Jan 02 2018 23:04:46 EDT"), base + 4.0 * 3600000.0);
    }

    #[test]
    fn parse_ignores_parenthesized_zone_and_narrow_nbsp() {
        let mut cx = mk();
        let base = utc(&mut cx, &[2024.0, 3.0, 7.0, 13.0]);
        assert_eq!(parsed(&mut cx, "Apr 7 2024 1:00\u{202f}PM GMT"), base);
        assert_eq!(parsed(&mut cx, "Apr 7 2024 1:00 PM (CET)"), utc(&mut cx, &[2024.0, 3.0, 7.0, 13.0]));
    }

    #[test]
    fn parse_rejects_odd_separators() {
        let mut cx = mk();
        // some whitespace-lookalikes are spaces for the parser, others are not
        for c in ['\u{0085}', '\u{180e}', '\u{200b}', '\u{2028}', '\u{2029}'] {
            let s = format!("Apr 7 2024 1:00{c}PM GMT");
            assert!(parsed(&mut cx, &s).is_nan(), "U+{:04X} must be rejected", c as u32);
        }
    }

    #[test]
    fn parse_corpus_roundtrip() {
        let mut cx = mk();
        for iso_str in ["1970-01-01T00:00:00.000Z", "2000-02-29T12:34:56.789Z", "1900-06-15T00:00:00.000Z", "2023-11-14T22:13:20.456Z"] {
            let d = iso(&mut cx, iso_str);
            let t = time(&mut cx, d.clone());
            let s = str(&mut cx, d.clone(), "toUTCString");
            // toUTCString has SECOND precision (spec + V8): the ms are lost
            // on the round trip, so compare against t floored to seconds.
            assert_eq!(parsed(&mut cx, &s), (t / 1000.0).floor() * 1000.0);
            assert_eq!(str(&mut cx, d, "toISOString"), iso_str);
        }
    }

    #[test]
    fn parse_returns_primitive_for_nonstring() {
        let mut cx = mk();
        assert_eq!(parsed(&mut cx, "2000"), 946684800000.0);
        assert!(num_of(stat(&mut cx, "parse", &[JSValue::NULL]).unwrap()).is_nan());
    }

    // ——— wiring ———

    #[test]
    fn ctor_registered_and_constructible() {
        let cx = mk();
        let d = cx.realm().ctors.get("Date").copied();
        assert!(d.is_some());
        assert!(cx.is_ctor(d.unwrap()));
    }

    #[test]
    fn instances_are_date() {
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(0.0)]).unwrap();
        let dobj = d.as_object().unwrap();
        let proto = cx.heap.proto_of(dobj).flatten();
        let date_proto = cx.realm().date_proto;
        assert_eq!(proto, Some(date_proto));
        let c = cx.get(cx.global_value(), JSValue::from("Date")).unwrap();
        assert!(!cx.instance_of(JSValue::number(1.0), c).unwrap());
    }

    #[test]
    fn object_tostring_tag_is_date() {
        // `Object.toString` is Function.prototype.toString (inherited by the
        // Object *function*) — calling it with a Date receiver is a TypeError
        // in V8 too. The tag test wants Object.prototype.toString.call(d).
        let mut cx = mk();
        let d = ctor(&mut cx, &[JSValue::number(0.0)]).unwrap();
        let obj = cx.get(cx.global_value(), JSValue::from("Object")).unwrap();
        let proto = cx.get(obj, JSValue::from("prototype")).unwrap();
        let ts = cx.get(proto, JSValue::from("toString")).unwrap();
        assert_eq!(cx.call(ts, d, &[]).unwrap().as_str(), Some("[object Date]"));
    }

    #[test]
    fn to_primitive_hints() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        let sym = cx.realm().wks.to_primitive.clone();
        let f = cx.get(d.clone(), sym).unwrap();
        let fo = f.as_object().unwrap();
        // number/integer hints read the time value
        assert_eq!(num_of(cx.call_obj(fo, d.clone(), &[JSValue::from("number")]).unwrap()), ISO_MS);
        // string/default hints format
        assert_eq!(str_of(cx.call_obj(fo, d.clone(), &[JSValue::from("default")]).unwrap()), "Tue Nov 14 2023 22:13:20 GMT+0000");
        assert_eq!(str_of(cx.call_obj(fo, d, &[JSValue::from("string")]).unwrap()), "Tue Nov 14 2023 22:13:20 GMT+0000");
    }

    #[test]
    fn valueof_equals_gettime() {
        let mut cx = mk();
        let d = iso(&mut cx, ISO);
        assert_eq!(num_of(get(&mut cx, d.clone(), "valueOf")), time(&mut cx, d.clone()));
        assert_eq!(num_of(get(&mut cx, d, "getTime")), ISO_MS);
    }

    #[test]
    fn epoch_millis_roundtrip() {
        let mut cx = mk();
        let t = 1700000000000.0;
        let d = ctor(&mut cx, &[JSValue::number(t)]).unwrap();
        let e = iso(&mut cx, "2023-11-14T22:13:20.000Z");
        assert_eq!(str(&mut cx, d, "toISOString"), "2023-11-14T22:13:20.000Z");
        assert_eq!(time(&mut cx, e), t);
    }
}
