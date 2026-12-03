//! Tagged JS values.
//!
//! `JSValue` clones are refcount bumps (`Rc`), never payload copies.
//! Strings are `Rc<str>`; *property names* intern through the context.
//! CYCLE NOTE: user code creates reference cycles (prototype back-edges,
//! closures); they leak until a cycle collector lands. Keep handles short.

use crate::object::JSObject;
use std::ops::Deref;
use std::rc::Rc;

/// Interned string handle. `Copy`-cheap (Rc bump), compares by pointer fast path.
#[derive(Clone, Debug)]
pub struct Atom(pub Rc<str>);

impl Atom {
    /// direct accessor (Deref also gives &str)
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for Atom {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        &self.0
    }
}

impl PartialEq for Atom {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}
impl Eq for Atom {}

// Hash exactly like `str` so HashSet<Atom> can be queried with &str
// (see `impl Borrow<str>`).
impl std::hash::Hash for Atom {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (*self.0).hash(state);
    }
}

impl std::borrow::Borrow<str> for Atom {
    #[inline]
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Atom {
    fn from(s: &str) -> Self {
        Atom(Rc::from(s))
    }
}

impl From<Rc<str>> for Atom {
    fn from(s: Rc<str>) -> Self {
        Atom(s)
    }
}

/// String primitive payload: the text plus metadata computed ONCE at
/// construction. `ascii` and UTF-16 `units` let `length`, `slice`,
/// `indexOf`, etc. skip the O(n) re-scan (the 64 KB `is_ascii` scan per
/// call dominated `string_slice*` in the profile).
///
/// A `JsStr` may be a WINDOW (`off`/`len` over a shared `Rc<str>`):
/// `slice`/`substring`/`substr`/`charAt` of an ASCII string hand back a
/// header that pins the parent buffer instead of copying it (ng does the
/// same; `string_slice3` — a 64 KiB `slice(1)` — is O(len) copies for a
/// copying engine). Windows are ASCII-only by construction: byte offsets
/// equal UTF-16 unit offsets there, so every accessor stays O(1)-sound.
#[derive(Clone)]
pub struct JsStr {
    s: Rc<str>,
    off: u32,
    len: u32,
    ascii: bool,
    units: u32,
}

impl JsStr {
    #[inline]
    pub fn new(s: Rc<str>) -> JsStr {
        let ascii = s.is_ascii();
        let len = s.len();
        let units: u64 =
            if ascii { len as u64 } else { s.chars().map(|c| c.len_utf16() as u64).sum() };
        JsStr { s, off: 0, len: len as u32, ascii, units: units.min(u32::MAX as u64) as u32 }
    }

    /// Caller asserts the text is ASCII (byte bounds == unit bounds).
    #[inline]
    pub fn from_ascii(s: Rc<str>) -> JsStr {
        let len = s.len();
        JsStr { s, off: 0, len: len as u32, ascii: true, units: len as u32 }
    }

    /// ASCII sub-window of `self` (byte == unit bounds, caller-checked):
    /// shares the parent buffer, O(1).
    #[inline]
    pub fn ascii_sub(&self, unit_start: usize, unit_end: usize) -> JsStr {
        debug_assert!(self.ascii);
        let off = self.off as usize + unit_start;
        let len = unit_end.saturating_sub(unit_start);
        debug_assert!(off + len <= self.s.len());
        JsStr { s: self.s.clone(), off: off as u32, len: len as u32, ascii: true, units: len as u32 }
    }

    #[inline]
    pub fn is_ascii(&self) -> bool {
        self.ascii
    }

    /// length in UTF-16 code units (JS `String#length`)
    #[inline]
    pub fn ulen(&self) -> usize {
        self.units as usize
    }

    /// direct accessor (Deref also gives &str)
    #[inline]
    pub fn as_str(&self) -> &str {
        let o = self.off as usize;
        &self.s[o..o + self.len as usize]
    }

    /// Exact-content `Rc<str>`: shares the buffer when `self` spans it
    /// whole, otherwise materializes the window. Used by interning and any
    /// consumer that must not see parent bytes.
    #[inline]
    pub fn rc(&self) -> Rc<str> {
        if self.off == 0 && self.len as usize == self.s.len() {
            self.s.clone()
        } else {
            Rc::from(self.as_str())
        }
    }

    /// UTF-16 code units (ASCII takes the byte-widening fast path).
    #[inline]
    pub fn utf16(&self) -> Vec<u16> {
        let t = self.as_str();
        if self.ascii {
            return t.bytes().map(|b| b as u16).collect();
        }
        t.encode_utf16().collect()
    }
}

impl std::ops::Deref for JsStr {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for JsStr {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl PartialEq for JsStr {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        // identical window first (O(1)), then length, then bytes
        if Rc::ptr_eq(&self.s, &other.s) && self.off == other.off && self.len == other.len {
            return true;
        }
        self.len == other.len && self.as_str() == other.as_str()
    }
}
impl Eq for JsStr {}

impl std::hash::Hash for JsStr {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, st: &mut H) {
        self.as_str().hash(st);
    }
}

impl std::fmt::Display for JsStr {
    #[inline]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}

impl std::fmt::Debug for JsStr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}

impl From<&str> for JsStr {
    fn from(s: &str) -> Self {
        JsStr::new(Rc::from(s))
    }
}
impl From<String> for JsStr {
    fn from(s: String) -> Self {
        JsStr::new(Rc::from(s))
    }
}
impl From<Rc<str>> for JsStr {
    fn from(s: Rc<str>) -> Self {
        JsStr::new(s)
    }
}
impl From<JsStr> for Rc<str> {
    fn from(s: JsStr) -> Self {
        s.s
    }
}
impl From<&JsStr> for Rc<str> {
    fn from(s: &JsStr) -> Self {
        s.s.clone()
    }
}
impl From<JsStr> for Atom {
    fn from(s: JsStr) -> Self {
        Atom(s.s)
    }
}
impl From<&JsStr> for Atom {
    fn from(s: &JsStr) -> Self {
        Atom(s.s.clone())
    }
}

impl From<&Rc<str>> for JsStr {
    fn from(s: &Rc<str>) -> Self {
        JsStr::new(s.clone())
    }
}

/// A JavaScript value.
#[derive(Clone, Debug)]
pub enum JSValue {
    Undefined,
    Null,
    Bool(bool),
    /// IEEE-754 double: integers, -0.0, NaN, infinities.
    Number(f64),
    /// String primitive.
    Str(JsStr),
    /// Symbol primitive (symbols are heap objects, refcounted).
    Symbol(JSObject),
    /// Any heap object: ordinary, function, array, error, wrapper, exotic.
    Object(JSObject),
}

impl JSValue {
    pub const UNDEFINED: JSValue = JSValue::Undefined;
    pub const NULL: JSValue = JSValue::Null;
    pub const NAN: JSValue = JSValue::Number(f64::NAN);
    pub const TRUE: JSValue = JSValue::Bool(true);
    pub const FALSE: JSValue = JSValue::Bool(false);

    #[inline]
    pub fn number(n: f64) -> JSValue {
        JSValue::Number(n)
    }

    #[inline]
    pub fn int(i: i32) -> JSValue {
        JSValue::Number(i as f64)
    }

    #[inline]
    pub fn uint(i: u32) -> JSValue {
        JSValue::Number(i as f64)
    }

    #[inline]
    pub fn is_undefined(&self) -> bool {
        matches!(self, JSValue::Undefined)
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, JSValue::Null)
    }

    #[inline]
    pub fn is_nullish(&self) -> bool {
        matches!(self, JSValue::Undefined | JSValue::Null)
    }

    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(self, JSValue::Bool(_))
    }

    #[inline]
    pub fn is_number(&self) -> bool {
        matches!(self, JSValue::Number(_))
    }

    #[inline]
    pub fn is_nan(&self) -> bool {
        matches!(self, JSValue::Number(n) if n.is_nan())
    }

    #[inline]
    pub fn is_str(&self) -> bool {
        matches!(self, JSValue::Str(_))
    }

    #[inline]
    pub fn is_symbol(&self) -> bool {
        matches!(self, JSValue::Symbol(_))
    }

    #[inline]
    pub fn is_object(&self) -> bool {
        matches!(self, JSValue::Object(_))
    }

    #[inline]
    pub fn as_number(&self) -> Option<f64> {
        match *self {
            JSValue::Number(n) => Some(n),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            JSValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JSValue::Str(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    pub fn as_rc_str(&self) -> Option<JsStr> {
        match self {
            JSValue::Str(s) => Some(s.clone()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<JSObject> {
        match *self {
            JSValue::Object(o) => Some(o),
            _ => None,
        }
    }

    #[inline]
    pub fn as_symbol(&self) -> Option<JSObject> {
        match *self {
            JSValue::Symbol(s) => Some(s),
            _ => None,
        }
    }

    /// `===` between two primitives (caller handles object unwrapping).
    pub fn strict_eq_prim(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Undefined, JSValue::Undefined) => true,
            (JSValue::Null, JSValue::Null) => true,
            (JSValue::Bool(p), JSValue::Bool(q)) => p == q,
            (JSValue::Number(x), JSValue::Number(y)) => *x == *y,
            (JSValue::Str(x), JSValue::Str(y)) => x == y,
            (JSValue::Symbol(s), JSValue::Symbol(t)) => s == t,
            (JSValue::Object(s), JSValue::Object(t)) => s == t,
            _ => false,
        }
    }

    /// SameValueZero (collections, includes).
    pub fn same_value_zero(&self, other: &JSValue) -> bool {
        match (self, other) {
            (JSValue::Number(x), JSValue::Number(y)) => *x == *y || (x.is_nan() && y.is_nan()),
            _ => Self::strict_eq_prim(self, other),
        }
    }

    /// SameValue (Object.is).
    pub fn same_value(&self, other: &JSValue) -> bool {
        match (self, other) {
            (JSValue::Number(x), JSValue::Number(y)) => {
                (*x == *y && (*x != 0.0 || x.is_sign_negative() == y.is_sign_negative()))
                    || (x.is_nan() && y.is_nan())
            }
            _ => Self::strict_eq_prim(self, other),
        }
    }
}

impl From<bool> for JSValue {
    fn from(b: bool) -> Self {
        JSValue::Bool(b)
    }
}
impl From<f64> for JSValue {
    fn from(n: f64) -> Self {
        JSValue::Number(n)
    }
}
impl From<i32> for JSValue {
    fn from(n: i32) -> Self {
        JSValue::Number(n as f64)
    }
}
impl From<u32> for JSValue {
    fn from(n: u32) -> Self {
        JSValue::Number(n as f64)
    }
}
impl From<usize> for JSValue {
    fn from(n: usize) -> Self {
        JSValue::Number(n as f64)
    }
}
impl From<()> for JSValue {
    fn from(_: ()) -> Self {
        JSValue::Undefined
    }
}
impl From<Rc<str>> for JSValue {
    fn from(s: Rc<str>) -> Self {
        JSValue::Str(JsStr::new(s))
    }
}
impl From<&str> for JSValue {
    fn from(s: &str) -> Self {
        JSValue::Str(JsStr::new(Rc::from(s)))
    }
}
impl From<JSObject> for JSValue {
    fn from(o: JSObject) -> Self {
        JSValue::Object(o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atom_eq_and_hash() {
        let a = Atom::from("length");
        let b = Atom::from("length");
        assert_eq!(a, b);
        assert_ne!(Atom::from("length"), Atom::from("name"));
    }

    #[test]
    fn nan_semantics() {
        assert!(JSValue::NAN.same_value(&JSValue::NAN));
        assert!(!JSValue::number(0.0).same_value(&JSValue::number(-0.0)));
        assert!(JSValue::number(0.0).same_value_zero(&JSValue::number(-0.0)));
    }
}
