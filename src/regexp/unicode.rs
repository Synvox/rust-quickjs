//! Unicode queries for the regexp engine.
//!
//! Tables are generated once from the Unicode Character Database (categories,
//! scripts) plus the reference engine's exact canonicalization map, and are
//! checked in as static data so the engine has no build-time dependencies.
//!
//! Documented limits (simple two-level folding):
//! - Folding maps one code point to one code point. Expansive folds
//!   ('\u{FB00}' -> "ff", '\u{DF}' -> "ss") are not applied: 'ß' never
//!   matches "ss" case-insensitively.
//! - Non-unicode mode folds only Latin-1 pairs (as the reference engine does
//!   per its 16-bit buffer path); unicode mode folds via the full simple
//!   fold table.
//! - The context-sensitive final-sigma rule is not applied.

use std::sync::LazyLock;

/// ECMA-262 LineTerminator.
#[inline]
pub fn is_line_terminator(c: u32) -> bool {
    matches!(c, 0x0A | 0x0D | 0x2028 | 0x2029)
}

/// `\s`: ECMA-262 White_Space + BOM.
#[inline]
pub fn is_space(c: u32) -> bool {
    if c < 0x80 {
        return matches!(c, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20);
    }
    c == 0xA0 || c == 0x1680 || (0x2000..=0x200A).contains(&c) || c == 0x202F || c == 0x205F || c == 0x3000 || c == 0xFEFF
}

/// ASCII `\w`.
#[inline]
pub fn is_word_ascii(c: u32) -> bool {
    (c >= 0x30 && c <= 0x39)
        || (c >= 0x41 && c <= 0x5A)
        || (c >= 0x61 && c <= 0x7A)
        || c == 0x5F
}

/// Unicode `\w`: Word = Letter | Mark | Number | Pc | '_'.
#[inline]
pub fn is_word_unicode(c: u32) -> bool {
    if c < 0x80 {
        return is_word_ascii(c);
    }
    in_ranges(PROP_WORD_RANGES, c)
}

/// Latin-1 simple lowercase fold.
#[inline]
fn fold_latin1(c: u32) -> u32 {
    if (0x41..=0x5A).contains(&c) {
        c + 0x20
    } else if (0xC0..=0xDE).contains(&c) && c != 0xD7 {
        c + 0x20
    } else {
        c
    }
}

/// Canonical case-fold value. Unicode mode uses the reference engine's exact
/// canonicalization table (lowercase canonical); non-unicode mode uses the
/// Latin-1 table (uppercase canonical, exactly as the reference does).
#[inline]
pub fn canonicalize(c: u32, unicode: bool) -> u32 {
    if c < 0x100 {
        if unicode {
            return fold_latin1(c);
        }
        return canon_lookup(CANON_L1, c);
    }
    if !unicode {
        return c;
    }
    canon_lookup(CANON_U, c)
}

#[inline]
fn canon_lookup(t: &[(u32, u32)], c: u32) -> u32 {
    match t.binary_search_by(|&(f, _)| f.cmp(&c)) {
        Ok(i) => t[i].1,
        Err(_) => c,
    }
}

/// Case-fold a class: for every code point in the ranges whose canonical
/// form differs, merge in the partner(s). Unicode mode uses the exact
/// reference map (both directions); non-unicode Latin-1 pairing.
pub fn canon_fold_ranges(ranges: &mut Vec<(u32, u32)>, unicode: bool) {
    let mut extra: Vec<(u32, u32)> = Vec::new();
    if unicode {
        // both directions of the canonical map, intersected with the ranges
        let mut i = 0usize;
        for &(lo, hi) in ranges.iter() {
            // forward partners
            let mut k = match CANON_U.binary_search_by(|&(f, _)| f.cmp(&lo)) {
                Ok(k) => k,
                Err(k) => k,
            };
            while k < CANON_U.len() {
                let (f, t) = CANON_U[k];
                if f > hi {
                    break;
                }
                extra.push((t, t));
                k += 1;
            }
            // reverse partners: chars f whose canonical t lies inside range
            while i < CANON_U.len() && CANON_U[i].1 < lo {
                i += 1;
            }
            let mut j = i;
            while j < CANON_U.len() && CANON_U[j].1 <= hi {
                extra.push((CANON_U[j].0, CANON_U[j].0));
                j += 1;
            }
        }
        let _ = i;
    } else {
        for &(lo, hi) in ranges.iter() {
            let lo16 = lo.min(0xFF);
            let hi16 = hi.min(0xFF);
            if lo16 > hi16 {
                continue;
            }
            for c in lo16..=hi16 {
                let d = canon_lookup(CANON_L1, c);
                if d != c {
                    extra.push((d, d));
                }
                // reverse: which c canonicalize to this c?
                if let Some(pos) = CANON_L1.iter().find(|&&(_, t)| t == c) {
                    extra.push((pos.0, pos.0));
                }
            }
        }
    }
    ranges.extend(extra);
    merge_ranges(ranges);
}

/// Sort + merge touching/overlapping ranges.
pub fn merge_ranges(v: &mut Vec<(u32, u32)>) {
    if v.is_empty() {
        return;
    }
    v.sort_unstable();
    let mut w = 0usize;
    for i in 1..v.len() {
        let (l0, h0) = v[w];
        let (l, h) = v[i];
        if l <= h0.saturating_add(1) {
            v[w] = (l0, h0.max(h));
        } else {
            w += 1;
            v[w] = (l, h);
        }
    }
    v.truncate(w + 1);
}

/// Complement of a merged sorted range list within 0..=max.
pub fn complement(r: &[(u32, u32)], max: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut next = 0u32;
    for &(lo, hi) in r.iter() {
        if lo > next {
            out.push((next, lo - 1));
        }
        next = hi.saturating_add(1);
        if next > max {
            return out;
        }
    }
    if next <= max {
        out.push((next, max));
    }
    out
}

/// Binary-search a merged sorted range list.
#[inline]
pub fn in_ranges(ranges: &[(u32, u32)], c: u32) -> bool {
    let mut lo = 0usize;
    let mut hi = ranges.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if ranges[mid].0 <= c {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo > 0 && c <= ranges[lo - 1].1
}

/// Property tables for `\p{...}` / `\P{...}` / `\p{Script=...}`.
/// `None` => unsupported name (=> SyntaxError).
///
/// spec 22.2.1.5 (+ ng parity): property names match EXACTLY — no loose
/// case/space/underscore folding (`\p{ANY}`, `\p{gc=lu}`, bare script
/// names are all SyntaxErrors). `table_for` is the generated exact-name
/// table covering every canonical name, alias, and `Name=Value` form the
/// spec defines.
pub fn unicode_property(name: &str) -> Option<&'static [(u32, u32)]> {
    table_for(name)
}

/// `\w` in unicode mode = Alphabetic ∪ M ∪ Nd ∪ Pc (spec Table 65; `Word`
/// is NOT a property name users can write — ng parity).
pub fn word_ranges() -> &'static [(u32, u32)] {
    static W: LazyLock<&'static [(u32, u32)]> = LazyLock::new(|| {
        merge_all(&[table_for("Alphabetic").unwrap(), table_for("M").unwrap(), table_for("Nd").unwrap(), table_for("Pc").unwrap()])
    });
    *W
}

fn merge_all(list: &[&[(u32, u32)]]) -> &'static [(u32, u32)] {
    let mut all: Vec<(u32, u32)> = Vec::new();
    for t in list {
        all.extend_from_slice(t);
    }
    all.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (lo, hi) in all {
        match out.last_mut() {
            Some(last) if lo <= last.1.saturating_add(1) => {
                if hi > last.1 {
                    last.1 = hi;
                }
            }
            _ => out.push((lo, hi)),
        }
    }
    Box::leak(out.into_boxed_slice())
}

include!("unicode_tables.rs");
include!("property_tables.rs");

/// Unicode `v`-mode "double punctuators" (Binary_Property Punct).
#[inline]
pub fn is_double_punctuator(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        return matches!(cp,
            0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x26 | 0x27 | 0x28 | 0x29 | 0x2A
            | 0x2B | 0x2C | 0x2D | 0x2E | 0x2F | 0x3A | 0x3B | 0x3C | 0x3D | 0x3E
            | 0x3F | 0x40 | 0x5B | 0x5C | 0x5D | 0x5E | 0x60 | 0x7B | 0x7C | 0x7D
            | 0x7E);
    }
    in_ranges(PROP_P_RANGES, cp)
}
