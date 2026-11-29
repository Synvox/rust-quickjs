//! Property keys, slots, descriptors, insertion-ordered property map.

use crate::value::{Atom, SymbolId, JSValue};
use std::collections::HashMap;

/// A property key: interned string or symbol.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PropertyKey {
    Atom(Atom),
    Symbol(SymbolId),
}

/// Canonical numeric index of a key string (`"0".."4294967294"`, no leading zeros).
pub fn canonical_numeric_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b[0] == b'0' {
        return if b.len() == 1 { Some(0) } else { None };
    }
    if !(b[0].is_ascii_digit()) {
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

/// Property attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropFlags {
    pub writable: bool,
    pub enumerable: bool,
    pub configurable: bool,
}

impl PropFlags {
    pub const DEFAULT: PropFlags = PropFlags { writable: true, enumerable: true, configurable: true };
    /// non-writable, non-enumerable, non-configurable (`Function.prototype.name` lives here until mutated).
    pub const HIDDEN: PropFlags = PropFlags { writable: false, enumerable: false, configurable: false };
    /// accessor props ignore `writable`.
    pub const ACCESSOR: PropFlags = PropFlags { writable: false, enumerable: true, configurable: true };
}

/// A property slot: data or accessor pair.
#[derive(Clone, Debug)]
pub enum Prop {
    Data { value: JSValue, flags: PropFlags },
    Accessor { get: JSValue, set: JSValue, flags: PropFlags },
}

impl Prop {
    #[inline]
    pub fn data(value: JSValue, flags: PropFlags) -> Self {
        Prop::Data { value, flags }
    }

    #[inline]
    pub fn flags(&self) -> PropFlags {
        match self {
            Prop::Data { flags, .. } | Prop::Accessor { flags, .. } => *flags,
        }
    }

    #[inline]
    pub fn is_accessor(&self) -> bool {
        matches!(self, Prop::Accessor { .. })
    }
}

/// Insertion-ordered property map.
#[derive(Clone, Default, Debug)]
pub struct PropMap {
    entries: Vec<(PropertyKey, Prop)>,
    index: HashMap<PropertyKey, usize>,
}

impl PropMap {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, k: PropertyKey) -> Option<&Prop> {
        self.index.get(&k).map(|&i| &self.entries[i].1)
    }

    #[inline]
    pub fn has(&self, k: PropertyKey) -> bool {
        self.index.contains_key(&k)
    }

    /// Insert new key (preserves order) or overwrite in place.
    pub fn set(&mut self, k: PropertyKey, p: Prop) {
        match self.index.get(&k) {
            Some(&i) => self.entries[i].1 = p,
            None => {
                self.entries.push((k, p));
                self.index.insert(k, self.entries.len() - 1);
            }
        }
    }

    pub fn remove(&mut self, k: PropertyKey) -> Option<Prop> {
        let i = self.index.remove(&k)?;
        let (_, p) = self.entries.remove(i);
        for idx in self.index.values_mut() {
            if *idx > i {
                *idx -= 1;
            }
        }
        Some(p)
    }

    /// Keys in ES own-property order: canonical integers ascending, then the rest
    /// (strings, symbols) in insertion order. `resolve` maps atoms to their text.
    pub fn ordered_keys_with(&self, resolve: impl Fn(Atom) -> &str) -> Vec<PropertyKey> {
        let mut ints: Vec<(u32, usize)> = Vec::new();
        let mut rest: Vec<usize> = Vec::new();
        for (i, (k, _)) in self.entries.iter().enumerate() {
            match *k {
                PropertyKey::Atom(a) => match canonical_numeric_index(resolve(a)) {
                    Some(n) => ints.push((n, i)),
                    None => rest.push(i),
                },
                PropertyKey::Symbol(_) => rest.push(i),
            }
        }
        ints.sort_unstable_by_key(|(n, _)| *n);
        let mut out = Vec::with_capacity(self.entries.len());
        out.extend(ints.into_iter().map(|(_, i)| self.entries[i].0));
        out.extend(rest.into_iter().map(|i| self.entries[i].0));
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = (PropertyKey, &Prop)> {
        self.entries.iter().map(|(k, p)| (*k, p))
    }
}
