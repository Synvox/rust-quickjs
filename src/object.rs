//! Arena-based object heap. `JSObject` is a `Copy` generational handle into the
//! context arena — avoids RefCell reentrancy panics (JS getters re-enter the
//! evaluator while the engine holds the arena: with an index, callers copy the
//! small data they need out *before* calling back into JS).
//!
//! Arena NEVER reuses an index without bumping its generation, so stale handles
//! are detected, not aliased.

use crate::value::{Atom, JSValue};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

/// Fast non-cryptographic hasher (fxhash) for the engine's internal maps.
/// The std default SipHash costs ~3ns/short-key lookup — the hottest cost
/// in property access (profiled). Keys here never leave the process, so
/// collision DoS is not a threat.
#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}
const FXSEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(FXSEED);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_ne_bytes(c.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            self.add(u64::from_ne_bytes(buf));
        }
        self.add(bytes.len() as u64);
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
/// the hot property-index map type
pub type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Hash-key for Map/Set indexes: JS SameValueZero over primitives
/// (NaN equals NaN, ±0 collapse), identity over objects and symbols
/// (a symbol's identity IS its wrapper `JSObject`).
#[derive(Clone, Debug)]
pub struct CollKey {
    tag: u8,
    /// Number: bit pattern; Object/Symbol: heap handle; Str: ptr; other: 0
    bits: u64,
    /// string content only (Str keys; empty otherwise)
    s: Option<Rc<str>>,
}

impl CollKey {
    #[inline]
    pub fn from(v: &JSValue) -> CollKey {
        match v {
            JSValue::Undefined => CollKey { tag: 0, bits: 0, s: None },
            JSValue::Null => CollKey { tag: 1, bits: 0, s: None },
            JSValue::Bool(b) => CollKey { tag: 2, bits: *b as u64, s: None },
            JSValue::Number(n) => {
                // SameValueZero: NaN is one key, +0 and −0 are the same key
                let n = if n.is_nan() { f64::NAN } else { n + 0.0 };
                CollKey { tag: 3, bits: n.to_bits(), s: None }
            }
            JSValue::Str(s) => CollKey { tag: 4, bits: 0, s: Some(s.rc().clone()) },
            JSValue::Symbol(o) | JSValue::Object(o) => {
                CollKey { tag: if matches!(v, JSValue::Symbol(_)) { 5 } else { 6 }, bits: (o.idx as u64) << 32 | o.gen as u64, s: None }
            }
        }
    }
}

impl PartialEq for CollKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.tag != other.tag || self.bits != other.bits {
            return false;
        }
        // strings that share a pointer are equal; distinct pointers still
        // need a content compare (interning is not identity-guaranteed)
        match (&self.s, &other.s) {
            (Some(a), Some(b)) => Rc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
            _ => true,
        }
    }
}
impl Eq for CollKey {}

impl std::hash::Hash for CollKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, st: &mut H) {
        st.write_u8(self.tag);
        st.write_u64(self.bits);
        // string keys hash by content: two distinct Rc allocations of the
        // same text MUST land in the same bucket
        if let Some(s) = &self.s {
            s.hash(st);
        }
    }
}

/// Copyable object handle: slot index + generation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct JSObject {
    pub idx: u32,
    pub gen: u32,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PropKey {
    Atom(Atom),
    /// canonical array index (stored numerically, sorted first in key order)
    Index(u32),
    /// symbol identity
    Symbol(JSObject),
}

impl PropKey {
    #[inline]
    pub fn from_atom(a: Atom) -> PropKey {
        if let Some(i) = canonical_index(a.as_str()) {
            PropKey::Index(i)
        } else {
            PropKey::Atom(a)
        }
    }

    #[inline]
    pub fn index(i: u32) -> PropKey {
        PropKey::Index(i)
    }

    #[inline]
    pub fn symbol(o: JSObject) -> PropKey {
        PropKey::Symbol(o)
    }

    /// Text of this key for error messages / atom fallbacks.
    pub fn display(&self) -> std::borrow::Cow<'_, str> {
        match self {
            PropKey::Atom(a) => a.as_str().into(),
            PropKey::Index(i) => std::borrow::Cow::Owned(i.to_string()),
            PropKey::Symbol(_) => "Symbol()".into(),
        }
    }
}

/// canonical numeric index of a key string (ES ToPropertyKey numeric fast path).
pub fn canonical_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b[0] == b'0' {
        return if b.len() == 1 { Some(0) } else { None };
    }
    if !b[0].is_ascii_digit() {
        return None;
    }
    let mut n: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        n = n * 10 + (c - b'0') as u64;
    }
    if n < 0xFFFF_FFFF {
        Some(n as u32)
    } else {
        None
    }
}

/// Property flags (ES [[Writable]], [[Enumerable]], [[Configurable]]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropFlags {
    pub writable: bool,
    pub enumerable: bool,
    pub configurable: bool,
}

impl PropFlags {
    pub const DEFAULT: PropFlags = PropFlags { writable: true, enumerable: true, configurable: true };
    pub const READ_ONLY: PropFlags = PropFlags { writable: false, enumerable: false, configurable: false };
    pub const HIDDEN: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };
    pub const ACCESSOR: PropFlags = PropFlags { writable: false, enumerable: true, configurable: true };
    /// builtins' `constructor` on prototypes: writable, hidden, configurable.
    pub const HIDDEN_CONSTRUCTOR_FOR_PROTO: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };
}

/// A property slot.
#[derive(Clone, Debug)]
pub enum Prop {
    Data { value: JSValue, flags: PropFlags },
    Accessor { get: JSValue, set: JSValue, flags: PropFlags },
}

impl Prop {
    #[inline]
    pub fn data(value: JSValue, flags: PropFlags) -> Prop {
        Prop::Data { value, flags }
    }

    #[inline]
    pub fn accessor(get: JSValue, set: JSValue, flags: PropFlags) -> Prop {
        Prop::Accessor { get, set, flags }
    }

    #[inline]
    pub fn flags(&self) -> PropFlags {
        match self {
            Prop::Data { flags, .. } | Prop::Accessor { flags, .. } => *flags,
        }
    }
}

/// Insertion-ordered property map.
#[derive(Clone, Default, Debug)]
pub struct PropMap {
    /// tombstone arena: a removed key leaves `None` in place so live slot
    /// indices stay stable while deletes are cheap — the old per-delete
    /// compaction made `delete obj[i]` in a loop O(n^2). Dead slots are
    /// NEVER recycled into new keys (that would replay them at their old
    /// position and break ES insertion order: delete `x`, re-add `x` must
    /// enumerate AFTER `y`); the whole arena is rebuilt amortized-O(1)
    /// once tombstones outnumber live entries (`compact`)
    entries: Vec<Option<(PropKey, Prop)>>,
    index: FxMap<PropKey, usize>,
    /// live entry count (`entries.len()` includes tombstones)
    live: usize,
    /// number of integer-index keys present; `set`/`remove` keep it exact,
    /// so `== 0` proves the map holds no numeric key without probing — lets
    /// dense-array writes skip the [[Set]] proto walk when the whole chain
    /// is index-free (`Array.prototype[5] = x` re-enables the walk)
    idx_keys: usize,
    /// 4-entry lookup cache. The content hash over the name bytes was the
    /// hottest frame in every loop profile (`obj.a`, global reads); an
    /// interned-Atom key pointer-compares instead — four `Cell`s, no
    /// hashing, no borrow flags (a smaller cache thrashes on
    /// `obj.a;obj.b;obj.c;obj.d` loops). `pin` keeps each cached key's
    /// `Rc` alive so a stored address can never alias a freed allocation;
    /// `NULL` means "empty". Caches hits AND misses (`usize::MAX` slot);
    /// replacement is round-robin. `set` on a NEW key and `remove` clear
    /// it (indices shift / a cached miss may flip); an overwrite of a
    /// cached key stays valid (same slot, fresh value).
    /// a `remove` clears only the cache slots that pin THIS key's pointer
    /// (other cached keys still name live, stable slots)
    cache_ptrs: [std::cell::Cell<*const u8>; 4],
    cache_slots: [std::cell::Cell<usize>; 4],
    pins: std::cell::RefCell<[Option<Atom>; 4]>,
    rr: std::cell::Cell<usize>,
    /// private-name slots (spec [[PrivateElements]]): keyed by per-class-
    /// evaluation symbol, kept OUT of `entries`/`index` so they are
    /// invisible to [[Get]]/[[Set]]/[[HasProperty]]/ownKeys and every
    /// reflection API — `#x` is reachable only through the `priv_*` ops
    privs: Vec<(PropKey, Prop)>,
}

/// Weak-map key liveness probe for the GC: a key counts as live only if
/// its slot is allocated AND marked (reachable from the roots).
fn is_symbol_or_object_live(v: JSValue, h: &Heap) -> bool {
    match v {
        JSValue::Object(o) | JSValue::Symbol(o) => !matches!(h.get(o), None | Some(ObjectData::Dead)) && h.marked(o),
        _ => false,
    }
}

impl PropMap {
    pub fn new() -> PropMap {
        PropMap::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    #[inline]
    pub fn has(&self, k: &PropKey) -> bool {
        self.index.contains_key(k)
    }

    pub fn get(&self, k: &PropKey) -> Option<&Prop> {
        if let PropKey::Atom(a) = k {
            let p = Rc::as_ptr(&a.0) as *const u8;
            for (i, c) in self.cache_ptrs.iter().enumerate() {
                if c.get() == p {
                    let i = self.cache_slots[i].get();
                    // `entries` is immutable behind &self; the address only
                    // ever names the pinned allocation (identical content)
                    return if i == usize::MAX { None } else { self.entries[i].as_ref().map(|e| &e.1) };
                }
            }
            let hit = self.index.get(k).copied();
            let i = self.rr.get();
            self.rr.set((i + 1) & 3);
            self.cache_ptrs[i].set(p);
            self.cache_slots[i].set(hit.unwrap_or(usize::MAX));
            self.pins.borrow_mut()[i] = Some(a.clone());
            return hit.and_then(|i| self.entries[i].as_ref().map(|e| &e.1));
        }
        self.index.get(k).and_then(|&i| self.entries[i].as_ref().map(|e| &e.1))
    }

    pub fn get_mut(&mut self, k: &PropKey) -> Option<&mut Prop> {
        if let PropKey::Atom(a) = k {
            let p = Rc::as_ptr(&a.0) as *const u8;
            for (i, c) in self.cache_ptrs.iter().enumerate() {
                if c.get() == p {
                    let i = self.cache_slots[i].get();
                    return if i == usize::MAX { None } else { self.entries[i].as_mut().map(|e| &mut e.1) };
                }
            }
        }
        let i = *self.index.get(k)?;
        self.entries[i].as_mut().map(|e| &mut e.1)
    }

    /// integer-index keys currently in the map
    #[inline]
    pub fn idx_keys(&self) -> usize {
        self.idx_keys
    }

    pub fn set(&mut self, k: PropKey, p: Prop) {
        match self.index.get(&k).copied() {
            Some(i) => {
                if let Some(e) = self.entries[i].as_mut() {
                    e.1 = p;
                }
            }
            None => {
                if matches!(k, PropKey::Index(_)) {
                    self.idx_keys += 1;
                }
                self.entries.push(Some((k.clone(), p)));
                let slot = self.entries.len() - 1;
                self.live += 1;
                self.index.insert(k, slot);
                // a cached MISS on this key must not survive; a cached HIT
                // names a still-valid slot (push/reuse never shift entries)
                if self.cache_slots.iter().any(|c| c.get() == usize::MAX) {
                    self.invalidate();
                }
            }
        }
    }

    fn invalidate(&self) {
        for c in &self.cache_ptrs {
            c.set(std::ptr::null());
        }
        for c in &self.cache_slots {
            c.set(usize::MAX);
        }
        *self.pins.borrow_mut() = [None, None, None, None];
    }

    pub fn remove(&mut self, k: &PropKey) -> Option<Prop> {
        let i = self.index.remove(k)?;
        if matches!(k, PropKey::Index(_)) {
            self.idx_keys -= 1;
        }
        // tombstone: slot stays put, index keeps its numbering — O(1), no
        // cache-wide invalidate. Only cache entries pinning THIS key go
        // stale (a cached other-key still names its own live slot)
        if let PropKey::Atom(a) = k {
            let p = Rc::as_ptr(&a.0) as *const u8;
            for (j, c) in self.cache_ptrs.iter().enumerate() {
                if c.get() == p {
                    c.set(std::ptr::null());
                    self.cache_slots[j].set(usize::MAX);
                    self.pins.borrow_mut()[j] = None;
                }
            }
        }
        let e = self.entries[i].take();
        self.live -= 1;
        // amortized rebuild: a delete loop pays O(1) amortized, the arena
        // is bounded by 2x live entries, and a re-added key always lands
        // at the tail (ES insertion order)
        let dead = self.entries.len() - self.live;
        if dead > 32 && dead > self.live {
            self.compact();
        }
        e.map(|(_, p)| p)
    }

    /// rebuild the arena in insertion order, dropping tombstones; cached
    /// slots shift so the pointer cache is flushed (rare: amortized)
    fn compact(&mut self) {
        self.invalidate();
        let mut live_e: Vec<(PropKey, Prop)> = Vec::with_capacity(self.live);
        for e in self.entries.drain(..).flatten() {
            live_e.push(e);
        }
        self.index.clear();
        for (i, (k, _)) in live_e.iter().enumerate() {
            self.index.insert(k.clone(), i);
        }
        self.entries = live_e.into_iter().map(Some).collect();
    }

    /// ES own-property order: integer indices ascending, then strings, then symbols
    /// per insertion order.
    pub fn ordered_keys(&self) -> Vec<PropKey> {
        let mut ints: Vec<(u32, usize)> = Vec::new();
        let mut strs: Vec<usize> = Vec::new();
        let mut syms: Vec<usize> = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            let Some((k, _)) = e else { continue };
            match k {
                PropKey::Index(n) => ints.push((*n, i)),
                PropKey::Atom(_) => strs.push(i),
                PropKey::Symbol(_) => syms.push(i),
            }
        }
        ints.sort_unstable_by_key(|(n, _)| *n);
        let mut out = Vec::with_capacity(self.live);
        out.extend(ints.into_iter().map(|(_, i)| self.entries[i].as_ref().unwrap().0.clone()));
        out.extend(strs.into_iter().map(|i| self.entries[i].as_ref().unwrap().0.clone()));
        out.extend(syms.into_iter().map(|i| self.entries[i].as_ref().unwrap().0.clone()));
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = (PropKey, &Prop)> {
        self.entries.iter().flatten().map(|(k, p)| (k.clone(), p))
    }

    /// push every object/symbol this map references (keys + values)
    pub fn gc_push(&self, out: &mut Vec<JSObject>) {
        for (k, p) in self.entries.iter().flatten() {
            if let PropKey::Symbol(o) = k {
                out.push(*o);
            }
            match p {
                Prop::Data { value, .. } => value.gc_push(out),
                Prop::Accessor { get, set, .. } => {
                    get.gc_push(out);
                    set.gc_push(out);
                }
            }
        }
        for (k, p) in self.privs.iter() {
            if let PropKey::Symbol(o) = k {
                out.push(*o);
            }
            match p {
                Prop::Data { value, .. } => value.gc_push(out),
                Prop::Accessor { get, set, .. } => {
                    get.gc_push(out);
                    set.gc_push(out);
                }
            }
        }
    }

    /// the private slot for a minted private-name symbol, if present
    pub fn priv_get(&self, k: &PropKey) -> Option<&Prop> {
        self.privs.iter().find(|(pk, _)| pk == k).map(|(_, p)| p)
    }

    /// brand-add / re-define a private slot (spec PrivateFieldAdd /
    /// PrivateMethodOrAccessorAdd): last writer wins
    pub fn priv_add(&mut self, k: PropKey, p: Prop) {
        match self.privs.iter_mut().find(|(pk, _)| pk == &k) {
            Some(slot) => slot.1 = p,
            None => self.privs.push((k, p)),
        }
    }
}

// ——— object data shapes ———

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ObjKind {
    Ordinary,
    Global,
    Array,
    Function,
    Error,
    Boolean,
    Number,
    String,
    Symbol,
    Date,
    RegExp,
    Map,
    Set,
    WeakMap,
    WeakSet,
    ArrayBuffer,
    TypedArray,
    DataView,
    Promise,
    Proxy,
    Namespace,
    Arguments,
}

/// Compiled JS function body (AST-walked).
#[derive(Clone, Debug)]
pub struct FnBody {
    pub params: Vec<crate::ast::FormalParam>,
    pub body: crate::ast::Block,
    pub is_arrow: bool,
    pub is_async: bool,
    pub is_generator: bool,
    pub is_expr_body: bool,
    /// strictness computed at PARSE time (`"use strict"` prologue of this
    /// function or of the enclosing script/module — the parser carries it
    /// through `saved_strict`); invocation must use THIS, not `cx.strict`
    /// (spec 10.2.1.3: strictness is lexical)
    pub is_strict: bool,
    /// byte span of this function's definition in its source; `(0, 0)` for
    /// synthesized bodies (class constructors, `Function()` ctor wrappers).
    pub span: (u32, u32),
    /// conservative parse-time scan of the body: it never mentions
    /// `arguments` (nor `eval`, whose text could). Non-arrow calls then skip
    /// materializing the per-call `arguments` array (~11% of total CPU in
    /// the `func_call` profile). Over-true is safe; under-true would break
    /// code, and the whole-body Debug render cannot miss a mention.
    pub needs_arguments: bool,
    /// captured at DEFINITION time (ng arrows copy the parent fd): TRUE for
    /// arrows defined inside a field initializer / static block — direct eval
    /// called from the invoked body then seeds `arguments`/`super()` closed
    pub in_field: bool,
}

/// Function payload flavors.
#[derive(Clone)]
pub enum FnFlavor {
    Js(Rc<FnBody>),
    Native {
        call: crate::context::NativeFn,
        name: Atom,
        length: usize,
    },
    /// native constructor; `construct` creates and returns the new object.
    NativeCtor {
        construct: crate::context::NativeCtor,
        name: Atom,
        length: usize,
    },
    Bound { target: JSObject, this: JSValue, args: Vec<JSValue> },
}

impl std::fmt::Debug for FnFlavor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FnFlavor::Js(_) => write!(f, "Js"),
            FnFlavor::Native { name, .. } => write!(f, "Native({})", name.as_str()),
            FnFlavor::NativeCtor { name, .. } => write!(f, "NativeCtor({})", name.as_str()),
            FnFlavor::Bound { .. } => write!(f, "Bound"),
        }
    }
}

/// A JS function payload.
#[derive(Clone, Debug)]
pub struct FnData {
    pub flavor: FnFlavor,
    pub env: Option<Rc<crate::runtime::Environment>>,
    pub proto_obj: Option<JSObject>,
    pub home: Option<JSObject>,
    pub length: usize,
    pub name: Option<Atom>,
    pub class_ctor: bool,
    pub fields: Rc<Vec<crate::ast::ClassField>>,
    /// captured `this` at creation for arrow functions
    pub arrow_this: Option<JSValue>,
    /// `new.target` captured at creation for arrow functions (inherited)
    pub arrow_nt: Option<JSValue>,
    /// exact source text span, captured at creation from the defining script
    /// (`None` for native and synthesized functions).
    pub src: Option<Rc<FnSpan>>,
}

impl FnData {
    /// NOTE: `env` is walked by the Context-level collector (Rc graph).
    pub fn gc_push(&self, out: &mut Vec<JSObject>) {
        if let Some(p) = self.proto_obj {
            out.push(p);
        }
        if let Some(h) = self.home {
            out.push(h);
        }
        if let Some(v) = &self.arrow_this {
            v.gc_push(out);
        }
        if let Some(v) = &self.arrow_nt {
            v.gc_push(out);
        }
        if let FnFlavor::Bound { target, this, args } = &self.flavor {
            out.push(*target);
            this.gc_push(out);
            for a in args {
                a.gc_push(out);
            }
        }
    }
}

/// A function's definition site inside its source text: `src` owns (or
/// shares) the full text of the script; `span` is the byte range of the
/// whole function definition. `file` is the script's name for stack rows.
#[derive(Clone, Debug)]
pub struct FnSpan {
    pub src: Rc<str>,
    pub file: Rc<str>,
    pub span: (u32, u32),
}

/// Array payload. `elems` is the dense buffer of materialized slots;
/// `length` is the logical length and may exceed `elems.len()` (indices in
/// `[elems.len(), length)` are holes). `holes` is a sorted list of deleted
/// indices inside the buffer — those slots hold an `undefined` placeholder
/// but are *absent* (`in` is false, no own descriptor, spread skips them).
#[derive(Clone, Debug)]
pub struct ArrayData {
    pub elems: Vec<JSValue>,
    pub length: u32,
    /// sorted ascending; every entry is `< elems.len()`
    pub holes: Vec<u32>,
}

impl ArrayData {
    pub fn gc_push(&self, out: &mut Vec<JSObject>) {
        for e in self.elems.iter() {
            e.gc_push(out);
        }
    }
}

/// Cap on how many virtual holes a single operation may materialize into
/// `elems` before it refuses (RangeError) instead of thrashing memory.
pub const MAX_SPARSE_PAD: usize = 1 << 20;

impl ArrayData {
    /// Index `i` is a hole: past the materialized buffer, or a deleted slot.
    #[inline]
    pub fn is_hole(&self, i: usize) -> bool {
        i >= self.elems.len() || self.holes.binary_search(&(i as u32)).is_ok()
    }

    /// Enumerated key range: `0..length` normally (a grown `Array(n)` tail
    /// still enumerates as materialized indices), but when `length` was
    /// bumped far past the buffer (virtual tail) enumeration stops at the
    /// buffer so key lists never iterate billions of holes.
    #[inline]
    pub fn enum_limit(&self) -> usize {
        let len = self.length as usize;
        if len.saturating_sub(self.elems.len()) > MAX_SPARSE_PAD {
            self.elems.len()
        } else {
            len
        }
    }

    /// Only a recorded (deleted) hole; the virtual tail of a length bump is
    /// not skipped by key enumeration.
    #[inline]
    pub fn recorded_hole(&self, i: usize) -> bool {
        self.holes.binary_search(&(i as u32)).is_ok()
    }

    /// Mark an in-buffer slot as a hole (placeholder stays `undefined`).
    pub fn mark_hole(&mut self, i: usize) {
        if i < self.elems.len() {
            match self.holes.binary_search(&(i as u32)) {
                Ok(_) => {}
                Err(p) => self.holes.insert(p, i as u32),
            }
        }
    }

    #[inline]
    pub fn clear_hole(&mut self, i: usize) {
        if let Ok(p) = self.holes.binary_search(&(i as u32)) {
            self.holes.remove(p);
        }
    }

    /// Drop hole marks in `[a, b)` (writes there make the slots real).
    pub fn clear_holes_between(&mut self, a: usize, b: usize) {
        if self.holes.is_empty() || a >= b {
            return;
        }
        self.holes.retain(|h| !((a as u32..b as u32).contains(h)));
    }

    /// Pad `elems` to `n` with `undefined`, marking the new slots as holes.
    /// `false` when the gap exceeds `MAX_SPARSE_PAD` (caller RangeErrors).
    pub fn pad_marked(&mut self, n: usize) -> bool {
        if n <= self.elems.len() {
            return true;
        }
        if n - self.elems.len() > MAX_SPARSE_PAD {
            return false;
        }
        let start = self.elems.len();
        self.elems.resize(n, JSValue::Undefined);
        self.holes.reserve(n - start);
        for i in start..n {
            self.holes.push(i as u32);
        }
        true
    }

    /// Pad `elems` to `n` with materialized `undefined` values (not holes).
    /// `false` when the gap exceeds `MAX_SPARSE_PAD`.
    pub fn pad_dense(&mut self, n: usize) -> bool {
        if n <= self.elems.len() {
            return true;
        }
        if n - self.elems.len() > MAX_SPARSE_PAD {
            return false;
        }
        self.elems.resize(n, JSValue::Undefined);
        true
    }
}

/// ArrayBuffer payload. `resizable` buffers keep a `max_byte_len` ceiling and
/// may shrink/grow via `ArrayBuffer.prototype.resize`; fixed buffers report
/// `resizable == false` with `max_byte_len == 0`.
#[derive(Clone, Debug)]
pub struct BufferData {
    pub bytes: Vec<u8>,
    pub detached: bool,
    pub resizable: bool,
    /// `0` when the buffer is fixed-length.
    pub max_byte_len: usize,
}

/// TypedArray view.
///
/// `length` is the *effective* length — what the spine answers for `length`
/// and what every bounds check uses — and is mutated in place whenever the
/// buffer resizes or detaches (`resize`/`detach` walk the hidden `$views`
/// registry). `declared` keeps the spec [[Length]] so a fixed-length view
/// recovers its length when a shrunken buffer grows back. `auto` marks a
/// length-tracking view created over a resizable buffer without an explicit
/// length: its effective length always follows the buffer.
#[derive(Clone, Debug)]
pub struct View {
    pub buffer: JSObject,
    pub byte_offset: usize,
    /// live element count (`DataView`: live byte length)
    pub length: usize,
    /// declared length, unchanged by resize/detach
    pub declared: usize,
    pub elem: ElementType,
    pub auto: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ElementType {
    Uint8,
    Int8,
    Uint8Clamped,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Float32,
    Float64,
}

impl ElementType {
    pub fn size(self) -> usize {
        match self {
            ElementType::Uint8 | ElementType::Int8 | ElementType::Uint8Clamped => 1,
            ElementType::Uint16 | ElementType::Int16 => 2,
            ElementType::Uint32 | ElementType::Int32 | ElementType::Float32 => 4,
            ElementType::Float64 => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ElementType::Uint8 => "Uint8Array",
            ElementType::Int8 => "Int8Array",
            ElementType::Uint8Clamped => "Uint8ClampedArray",
            ElementType::Uint16 => "Uint16Array",
            ElementType::Int16 => "Int16Array",
            ElementType::Uint32 => "Uint32Array",
            ElementType::Int32 => "Int32Array",
            ElementType::Float32 => "Float32Array",
            ElementType::Float64 => "Float64Array",
        }
    }
}

/// Promise payload.
#[derive(Clone, Debug)]
pub struct PromiseData {
    /// 0 pending, 1 fulfilled, 2 rejected
    pub state: u8,
    pub result: JSValue,
    pub reactions: Vec<Reaction>,
}

impl PromiseData {
    pub fn gc_push(&self, out: &mut Vec<JSObject>) {
        self.result.gc_push(out);
        for r in &self.reactions {
            r.gc_push(out);
        }
    }
}

impl Reaction {
    pub fn gc_push(&self, out: &mut Vec<JSObject>) {
        self.on_fulfilled.gc_push(out);
        self.on_rejected.gc_push(out);
        self.capability_promise.gc_push(out);
        self.resolve.gc_push(out);
        self.reject.gc_push(out);
    }
}

#[derive(Clone, Debug)]
pub struct Reaction {
    pub on_fulfilled: JSValue,
    pub on_rejected: JSValue,
    pub capability_promise: JSValue,
    pub resolve: JSValue,
    pub reject: JSValue,
}

/// Error payload.
#[derive(Clone, Debug)]
pub struct ErrorData {
    pub kind: &'static str,
    /// DOMException slots: name/message live here (instances own only
    /// `stack`; name/message/code are prototype accessors reading this).
    pub dom: Option<DomData>,
}

#[derive(Clone, Debug)]
pub struct DomData {
    pub name: std::rc::Rc<str>,
    pub message: std::rc::Rc<str>,
}

/// Proxy payload.
#[derive(Clone, Debug)]
pub struct ProxyData {
    pub target: JSObject,
    pub handler: JSObject,
}

/// The payload of every heap object.
#[derive(Clone, Debug)]
pub enum ObjectData {
    Ordinary { shape: Shape, proto: Option<JSObject>, props: PropMap },
    Array { shape: Shape, proto: Option<JSObject>, props: PropMap, data: ArrayData },
    Function { shape: Shape, proto: Option<JSObject>, props: PropMap, func: FnData },
    Error { shape: Shape, proto: Option<JSObject>, props: PropMap, err: ErrorData },
    /// wrapper object around a primitive (new String/Number/Boolean/Symbol)
    Wrapper { shape: Shape, proto: Option<JSObject>, props: PropMap, prim: JSValue },
    SymbolObj { desc: Option<Rc<str>>, proto: JSObject },
    Date { shape: Shape, proto: Option<JSObject>, props: PropMap, time: f64 },
    RegExp { shape: Shape, proto: Option<JSObject>, props: PropMap, source: Rc<str>, flags: Rc<str>, re: Option<Rc<crate::regexp::RegExpData>> },
    /// Map/Set payloads: insertion-ordered slot list with tombstones (spec
    /// record list: delete marks the slot empty, list length stays; the
    /// live index turns key probes into O(1)). `size` counts live entries.
    Map { shape: Shape, proto: Option<JSObject>, props: PropMap, entries: Vec<Option<(JSValue, JSValue)>>, index: FxMap<CollKey, usize>, size: usize },
    Set { shape: Shape, proto: Option<JSObject>, props: PropMap, entries: Vec<Option<JSValue>>, index: FxMap<CollKey, usize>, size: usize },
    /// Weak collections: entries live INLINE (`wmap`), `windex` maps
    /// weak-key identity (object/symbol handle) to its slot — get/set/
    /// has/delete are O(1) with zero heap round-trips per op. The old
    /// design stored a hidden `$entries` array of pair-objects through the
    /// props map: every `.set` allocated a pair array, walked props, and
    /// leaked both `$weak`/`$entries` into getOwnPropertyNames (ng: []).
    /// Slot order is unobservable (no iteration/size), deletes swap-remove.
    Weak {
        shape: Shape,
        proto: Option<JSObject>,
        props: PropMap,
        /// flavor: true = WeakMap, false = WeakSet (receiver check, ng parity)
        is_map: bool,
        wmap: Vec<(JSValue, JSValue)>,
        windex: FxMap<u64, usize>,
    },
    ArrayBuffer { shape: Shape, proto: Option<JSObject>, props: PropMap, data: BufferData },
    TypedArray { shape: Shape, proto: Option<JSObject>, props: PropMap, view: View },
    DataView { shape: Shape, proto: Option<JSObject>, props: PropMap, view: View },
    Promise { shape: Shape, proto: Option<JSObject>, props: PropMap, promise: PromiseData },
    Proxy {
        shape: Shape,
        target: JSObject,
        handler: JSObject,
        /// `Proxy.revocable` slot: once set, every internal method of the
        /// proxy throws `TypeError: proxy has been revoked` (spec 10.5.1)
        revoked: Rc<std::cell::Cell<bool>>,
    },
    /// tombstone of a freed slot
    Dead,
}

/// Identity + sealing of an object.
#[derive(Clone, Debug)]
pub struct Shape {
    pub kind: ObjKind,
    pub class: Atom,
    pub sealed: bool,
    pub frozen: bool,
}

impl Shape {
    pub fn new(kind: ObjKind, class: Atom) -> Shape {
        Shape { kind, class, sealed: false, frozen: false }
    }
}

/// The heap: slots + generations + GC mark bits.
#[derive(Debug, Default)]
pub struct Heap {
    slots: Vec<ObjectData>,
    gens: Vec<u32>,
    free: Vec<u32>,
    /// mark bits (parallel to `slots`): alloc sets true, sweep of an
    /// unmarked slot frees it and clears; a collect cycle resets all to
    /// false before re-marking from the roots
    marks: Vec<bool>,
    /// live (allocated, non-Dead) slot count
    pub live: usize,
}

impl Heap {
    pub fn alloc(&mut self, data: ObjectData) -> JSObject {
        self.live += 1;
        match self.free.pop() {
            Some(i) => {
                self.gens[i as usize] += 1;
                self.slots[i as usize] = data;
                self.marks[i as usize] = true;
                JSObject { idx: i, gen: self.gens[i as usize] }
            }
            None => {
                self.slots.push(data);
                self.gens.push(0);
                self.marks.push(true);
                JSObject { idx: (self.slots.len() - 1) as u32, gen: 0 }
            }
        }
    }

    #[inline]
    pub fn mark(&mut self, o: JSObject) {
        self.marks[o.idx as usize] = true;
    }

    #[inline]
    pub fn marked(&self, o: JSObject) -> bool {
        self.marks[o.idx as usize]
    }

    /// reset every mark bit before a mark cycle
    pub fn unmark_all(&mut self) {
        for m in self.marks.iter_mut() {
            *m = false;
        }
    }

    /// Drop Weak entries whose key object died. MUST run before sweep but
    /// after mark: keys not marked ⇒ the pair is garbage for this cycle.
    /// (Keys are never roots, so an unmarked key is dead for sure.)
    pub fn purge_weak(&mut self) {
        let alive: Vec<bool> = self.marks.clone();
        for slot in self.slots.iter_mut() {
            if let ObjectData::Weak { wmap, windex, .. } = slot {
                let mut keep: Vec<(JSValue, JSValue)> = Vec::with_capacity(wmap.len());
                let mut keep_index: Vec<(u64, usize)> = Vec::with_capacity(wmap.len());
                for pair in wmap.drain(..) {
                    let (k, _) = &pair;
                    let kb = match k {
                        JSValue::Object(o) | JSValue::Symbol(o) => {
                            if !alive[o.idx as usize] {
                                continue;
                            }
                            (o.idx as u64) << 32 | o.gen as u64
                        }
                        _ => 0,
                    };
                    keep_index.push((kb, keep.len()));
                    keep.push(pair);
                }
                wmap.extend(keep);
                windex.clear();
                windex.extend(keep_index);
            }
        }
    }

    /// total slots allocated (arena capacity probe)
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// slot handles of every LIVE slot (the sweep candidate list)
    pub fn live_handles(&self) -> Vec<JSObject> {
        (0..self.slots.len())
            .filter(|i| !matches!(self.slots[*i], ObjectData::Dead))
            .map(|i| JSObject { idx: i as u32, gen: self.gens[i] })
            .collect()
    }

    #[inline]
    pub fn get(&self, o: JSObject) -> Option<&ObjectData> {
        if (o.idx as usize) < self.slots.len() && self.gens[o.idx as usize] == o.gen {
            Some(&self.slots[o.idx as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, o: JSObject) -> Option<&mut ObjectData> {
        if (o.idx as usize) < self.slots.len() && self.gens[o.idx as usize] == o.gen {
            Some(&mut self.slots[o.idx as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn is_live(&self, o: JSObject) -> bool {
        matches!(self.get(o), Some(ObjectData::Dead) | Some(_)) && !matches!(self.get(o), Some(ObjectData::Dead))
    }

    pub fn free(&mut self, o: JSObject) {
        if let Some(s) = self.get_mut(o) {
            if matches!(s, ObjectData::Dead) {
                return;
            }
            *s = ObjectData::Dead;
            self.live -= 1;
            self.gens[o.idx as usize] += 1;
            self.marks[o.idx as usize] = false;
            self.free.push(o.idx);
        }
    }

    /// Push every object/symbol handle this slot references onto `out`
    /// (the GC worklist). Rc<Environment> references are walked by the
    /// caller (context lives outside the heap module).
    pub fn walk(&self, o: JSObject, out: &mut Vec<JSObject>) {
        let Some(d) = self.get(o) else { return };
        match d {
            ObjectData::Ordinary { proto, props, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
            }
            ObjectData::Array { proto, props, data, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                data.gc_push(out);
            }
            ObjectData::Function { proto, props, func, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                func.gc_push(out);
            }
            ObjectData::Error { proto, props, .. }
            | ObjectData::Date { proto, props, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
            }
            ObjectData::Wrapper { proto, props, prim, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                prim.gc_push(out);
            }
            ObjectData::SymbolObj { proto, .. } => out.push(*proto),
            ObjectData::RegExp { proto, props, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
            }
            ObjectData::Map { proto, props, entries, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                for e in entries.iter().flatten() {
                    e.0.gc_push(out);
                    e.1.gc_push(out);
                }
            }
            ObjectData::Set { proto, props, entries, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                for e in entries.iter().flatten() {
                    e.gc_push(out);
                }
            }
            ObjectData::Weak { proto, props, wmap, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                // weak semantics: keys stay weak (never marked); a value
                // lives exactly as long as its key is reachable elsewhere —
                // marked keys keep their pair value alive
                for (k, v) in wmap.iter() {
                    if is_symbol_or_object_live(k.clone(), self) {
                        v.gc_push(out);
                    }
                }
            }
            ObjectData::ArrayBuffer { proto, props, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
            }
            ObjectData::TypedArray { proto, props, view, .. } | ObjectData::DataView { proto, props, view, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                out.push(view.buffer);
            }
            ObjectData::Promise { proto, props, promise, .. } => {
                if let Some(p) = proto {
                    out.push(*p);
                }
                props.gc_push(out);
                promise.gc_push(out);
            }
            ObjectData::Proxy { target, handler, .. } => {
                out.push(*target);
                out.push(*handler);
            }
            ObjectData::Dead => {}
        }
    }

    /// Proto accessor shared by all kinds.
    /// Chain probe with a by-ref mapper: lets hot callers clone ONLY what
    /// they need (e.g. a data slot's value) instead of the whole `Prop`
    /// (profiled: a full `Prop::clone` ride-along on every global
    /// identifier read).
    pub fn find_own_map<T>(&self, start: JSObject, k: &PropKey, f: impl FnOnce(JSObject, &Prop) -> Option<T>) -> Option<T> {
        let mut cur = Some(start);
        while let Some(o) = cur {
            if let Some(p) = self.own_prop(o, k) {
                return f(o, p);
            }
            cur = self.proto_of(o).flatten();
        }
        None
    }

    pub fn proto_of(&self, o: JSObject) -> Option<Option<JSObject>> {
        match self.get(o)? {
            ObjectData::Ordinary { proto, .. }
            | ObjectData::Array { proto, .. }
            | ObjectData::Function { proto, .. }
            | ObjectData::Error { proto, .. }
            | ObjectData::Wrapper { proto, .. }
            | ObjectData::Date { proto, .. }
            | ObjectData::RegExp { proto, .. }
            | ObjectData::Map { proto, .. }
            | ObjectData::Set { proto, .. }
            | ObjectData::Weak { proto, .. }
            | ObjectData::ArrayBuffer { proto, .. }
            | ObjectData::TypedArray { proto, .. }
            | ObjectData::DataView { proto, .. }
            | ObjectData::Promise { proto, .. } => Some(*proto),
            ObjectData::Proxy { target, .. } => self.proto_of(*target),
            ObjectData::SymbolObj { .. } | ObjectData::Dead => Some(None),
        }
    }

    /// own-prop lookup without walking the chain.
    /// the object's own props map (any variant that carries one)
    pub fn props_of(&self, o: JSObject) -> Option<&PropMap> {
        match self.get(o)? {
            ObjectData::Ordinary { props, .. }
            | ObjectData::Array { props, .. }
            | ObjectData::Function { props, .. }
            | ObjectData::Error { props, .. }
            | ObjectData::Wrapper { props, .. }
            | ObjectData::Date { props, .. }
            | ObjectData::RegExp { props, .. }
            | ObjectData::TypedArray { props, .. }
            | ObjectData::Map { props, .. }
            | ObjectData::Set { props, .. }
            | ObjectData::ArrayBuffer { props, .. }
            | ObjectData::DataView { props, .. } => Some(props),
            _ => None,
        }
    }

    /// mutable props handle (private-slot installs)
    pub fn props_of_mut(&mut self, o: JSObject) -> Option<&mut PropMap> {
        match self.get_mut(o)? {
            ObjectData::Ordinary { props, .. }
            | ObjectData::Array { props, .. }
            | ObjectData::Function { props, .. }
            | ObjectData::Error { props, .. }
            | ObjectData::Wrapper { props, .. }
            | ObjectData::Date { props, .. }
            | ObjectData::RegExp { props, .. }
            | ObjectData::TypedArray { props, .. }
            | ObjectData::Map { props, .. }
            | ObjectData::Set { props, .. }
            | ObjectData::ArrayBuffer { props, .. }
            | ObjectData::DataView { props, .. } => Some(props),
            _ => None,
        }
    }

    pub fn own_prop(&self, o: JSObject, k: &PropKey) -> Option<&Prop> {
        match self.get(o)? {
            ObjectData::Ordinary { props, .. }
            | ObjectData::Array { props, .. }
            | ObjectData::Function { props, .. }
            | ObjectData::Error { props, .. }
            | ObjectData::Wrapper { props, .. }
            | ObjectData::Date { props, .. }
            | ObjectData::RegExp { props, .. }
            | ObjectData::Map { props, .. }
            | ObjectData::Set { props, .. }
            | ObjectData::Weak { props, .. }
            | ObjectData::ArrayBuffer { props, .. }
            | ObjectData::TypedArray { props, .. }
            | ObjectData::DataView { props, .. }
            | ObjectData::Promise { props, .. } => props.get(k),
            ObjectData::Proxy { target, .. } => self.own_prop(*target, k),
            ObjectData::SymbolObj { .. } | ObjectData::Dead => None,
        }
    }

    /// Mutable own-slot view. `set_obj_key`'s hot write path uses this to
    /// overwrite a writable data slot's value in place — no `Prop` clone,
    /// no re-index through `define` (the flag-preserving semantics are the
    /// same: only the value moves).
    pub fn own_prop_mut(&mut self, o: JSObject, k: &PropKey) -> Option<&mut Prop> {
        match self.get_mut(o)? {
            ObjectData::Ordinary { props, .. }
            | ObjectData::Array { props, .. }
            | ObjectData::Function { props, .. }
            | ObjectData::Error { props, .. }
            | ObjectData::Wrapper { props, .. }
            | ObjectData::Date { props, .. }
            | ObjectData::RegExp { props, .. }
            | ObjectData::Map { props, .. }
            | ObjectData::Set { props, .. }
            | ObjectData::Weak { props, .. }
            | ObjectData::ArrayBuffer { props, .. }
            | ObjectData::TypedArray { props, .. }
            | ObjectData::DataView { props, .. }
            | ObjectData::Promise { props, .. } => props.get_mut(k),
            _ => None,
        }
    }

    /// number of live slots (for leak diagnostics).
    pub fn live_count(&self) -> usize {
        self.slots.iter().filter(|s| !matches!(s, ObjectData::Dead)).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_index_edge() {
        assert_eq!(canonical_index("0"), Some(0));
        assert_eq!(canonical_index("4294967294"), Some(4294967294));
        assert_eq!(canonical_index("4294967295"), None);
        assert_eq!(canonical_index("01"), None);
        assert_eq!(canonical_index("-1"), None);
        assert_eq!(canonical_index("1.5"), None);
    }

    #[test]
    fn prop_order_ints_then_strings() {
        let mut m = PropMap::new();
        m.set(PropKey::Atom("b".into()), Prop::data(JSValue::TRUE, PropFlags::DEFAULT));
        m.set(PropKey::index(7), Prop::data(JSValue::TRUE, PropFlags::DEFAULT));
        m.set(PropKey::index(2), Prop::data(JSValue::TRUE, PropFlags::DEFAULT));
        m.set(PropKey::Atom("a".into()), Prop::data(JSValue::TRUE, PropFlags::DEFAULT));
        let keys = m.ordered_keys();
        assert_eq!(keys, vec![PropKey::index(2), PropKey::index(7), PropKey::Atom("b".into()), PropKey::Atom("a".into())]);
    }

    #[test]
    fn heap_generation_recycles() {
        let mut h = Heap::default();
        let live = || ObjectData::Ordinary { shape: Shape::new(ObjKind::Ordinary, Atom::from("Object")), proto: None, props: PropMap::new() };
        let a = h.alloc(live());
        assert_eq!(h.live, 1);
        h.free(a);
        assert_eq!(h.live, 0);
        let b = h.alloc(live());
        assert_eq!(a.idx, b.idx);
        assert_ne!(a.gen, b.gen);
        assert!(h.get(a).is_none());
        assert!(h.get(b).is_some());
        assert_eq!(h.live, 1);
    }
}
