//! Unicode character classes, case folding rules and property-escape data
//! for the regexp engine.
//!
//! Case folding mirrors the reference engine's `lre_canonicalize()`
//! (ECMAScript `Canonicalize`):
//! - unicode (`u`) mode: fold to lower case, except `U+0130` (identity)
//!   and the `SpecialCasing.txt` single-code-point exceptions (Kelvin
//!   sign `U+212A` -> `k`, angstrom -> `å`, capital sharp s -> `ß`, ...);
//!   characters whose full lowercase mapping is multi-character keep their
//!   identity (matching V8/QuickJS observable behavior);
//! - legacy (Annex B) mode: ASCII letters fold to **upper case**, and a
//!   non-ASCII character folds to its upper-case image only when that
//!   image is a single code point `>= 0x80`.
//!
//! Both pattern classes (compile time) and input characters (match time)
//! are canonicalized, exactly like the reference bytecode's `range_i` /
//! `char_i` opcodes (`cr_regexp_canonicalize` at compile, `canonicalize`
//! in the VM).
//!
//! Categories backed by `std` predicates (`L`, `Lu`, `Ll`, `N`, `Nd`,
//! `Word`, `Alpha`) are materialized as interval sets by lazy whole-space
//! scans. Categories without `std` support (`S`, `P`, `M*`, ...) use
//! hand-listed intervals covering ASCII plus the common Latin/general
//! blocks; members outside those tables are a documented approximation.

use std::sync::LazyLock;

#[inline(always)]
pub(crate) fn is_hi_surrogate(c: u32) -> bool {
    (0xD800..0xDC00).contains(&c)
}

#[inline(always)]
pub(crate) fn is_lo_surrogate(c: u32) -> bool {
    (0xDC00..0xE000).contains(&c)
}

#[inline(always)]
pub(crate) fn from_surrogate(hi: u32, lo: u32) -> u32 {
    0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
}

/// ECMAScript `Canonicalize(c)` in unicode mode.
#[inline]
pub(crate) fn canon_u(c: u32) -> u32 {
    match c {
        0x0041..=0x005A => c + 32, // A-Z -> a-z
        // SpecialCasing.txt single-code-point lowercase exceptions:
        0x0130 => 0x0130, // I with dot above: identity
        0x212A => 0x006B, // KELVIN SIGN -> k
        0x212B => 0x00E5, // ANGSTROM SIGN -> å
        0x1E9E => 0x00DF, // CAPITAL SHARP S -> ß
        _ => {
            if let Some(ch) = char::from_u32(c) {
                let mut it = ch.to_lowercase();
                match (it.next(), it.next()) {
                    (Some(l), None) => l as u32,
                    _ => c, // multi-char lowercase (e.g. U+0130): identity
                }
            } else {
                c
            }
        }
    }
}

/// Legacy (Annex B) canonicalization: upper-case biased.
#[inline]
pub(crate) fn canon_l(c: u32) -> u32 {
    if c < 128 {
        if (0x61..=0x7A).contains(&c) {
            c - 32
        } else {
            c
        }
    } else if let Some(ch) = char::from_u32(c) {
        let mut it = ch.to_uppercase();
        match (it.next(), it.next()) {
            (Some(u), None) if (u as u32) >= 128 => u as u32,
            _ => c,
        }
    } else {
        c
    }
}

#[inline]
pub(crate) fn canonicalize(c: u32, unicode: bool) -> u32 {
    if unicode {
        canon_u(c)
    } else {
        canon_l(c)
    }
}

/// Fold an interval set the way `cr_regexp_canonicalize()` does: every
/// case-foldable member is replaced by its canonical image, the rest is
/// kept. Result is normalized (sorted, disjoint, inclusive bounds).
pub(crate) fn fold_set(ranges: &[(u32, u32)], unicode: bool) -> Vec<(u32, u32)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let domain = fold_domain(unicode);
    let mut out: Vec<(u32, u32)> = Vec::new();
    // domain is sorted by source code point; walk it with a cursor.
    let mut di = domain.partition_point(|&(c, _)| c < ranges[0].0);
    for &(lo, hi) in ranges {
        while di < domain.len() && domain[di].0 < lo {
            di += 1;
        }
        let mut cur = lo;
        let mut d = di;
        while d < domain.len() && domain[d].0 <= hi {
            let (c, f) = domain[d];
            if cur <= c - 1 {
                out.push((cur, c - 1));
            }
            out.push((f, f));
            cur = c + 1;
            d += 1;
        }
        if cur <= hi {
            out.push((cur, hi));
        }
    }
    normalize(&out)
}

/// Images (targets) of the fold domain intersected with `ranges`, sorted.
pub(crate) fn fold_images(ranges: &[(u32, u32)], unicode: bool) -> Vec<u32> {
    let domain = fold_domain(unicode);
    let mut v: Vec<u32> = domain
        .iter()
        .filter(|(c, _)| contains(ranges, *c))
        .map(|&(_, f)| f)
        .collect();
    v.sort_unstable();
    v
}

/// Code points `c` with `canonicalize(c) != c`, as `(c, image)` pairs
/// sorted by `c`. Computed once per mode.
fn fold_domain(unicode: bool) -> &'static [(u32, u32)] {
    static U: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
        (0..=0x10FFFFu32)
            .filter_map(|c| {
                let f = canon_u(c);
                if f != c {
                    Some((c, f))
                } else {
                    None
                }
            })
            .collect()
    });
    static L: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
        let mut v: Vec<(u32, u32)> = (0x61u32..=0x7A).map(|c| (c, c - 32)).collect();
        v.extend((0x80u32..=0x10FFFF).filter_map(|c| {
            let f = canon_l(c);
            if f != c {
                Some((c, f))
            } else {
                None
            }
        }));
        v
    });
    if unicode {
        &U
    } else {
        &L
    }
}

/// Merge overlapping/touching intervals; sorts first.
pub(crate) fn normalize(ranges: &[(u32, u32)]) -> Vec<(u32, u32)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut v = ranges.to_vec();
    v.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(v.len());
    let mut cur = v[0];
    for &(lo, hi) in &v[1..] {
        let touches = cur.1 == u32::MAX || lo <= cur.1 + 1;
        if touches {
            if hi > cur.1 {
                cur.1 = hi;
            }
        } else {
            out.push(cur);
            cur = (lo, hi);
        }
    }
    out.push(cur);
    out
}

/// Union of two normalized interval lists.
pub(crate) fn union(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut v = a.to_vec();
    v.extend_from_slice(b);
    normalize(&v)
}

/// Intersection of two normalized interval lists.
pub(crate) fn intersect(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo <= hi {
            out.push((lo, hi));
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Difference `a \ b` of two normalized interval lists.
pub(crate) fn difference(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for &(alo, ahi) in a {
        let mut cur = alo;
        for &(blo, bhi) in b {
            if bhi < cur || blo > ahi {
                continue;
            }
            if blo > cur {
                out.push((cur, blo - 1));
            }
            if bhi >= ahi {
                cur = ahi + 1;
                break;
            }
            cur = bhi + 1;
        }
        if cur <= ahi {
            out.push((cur, ahi));
        }
    }
    normalize(&out)
}

/// Complement within U+0000..U+10FFFF.
pub(crate) fn complement(ranges: &[(u32, u32)]) -> Vec<(u32, u32)> {
    difference(&[(0, 0x10FFFF)], ranges)
}

/// Sorted-disjoint membership test.
#[inline]
pub(crate) fn contains(ranges: &[(u32, u32)], c: u32) -> bool {
    let i = ranges.partition_point(|&(lo, _)| lo <= c);
    i > 0 && ranges[i - 1].1 >= c
}

/// The ECMAScript `\s` character set (identical in legacy and unicode mode;
/// equals the reference `char_range_s` table).
pub(crate) static SPACE_SET: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    vec![
        (0x0009, 0x000D),
        (0x0020, 0x0020),
        (0x00A0, 0x00A0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
        (0xFEFF, 0xFEFF),
    ]
});

#[inline]
pub(crate) fn is_space(c: u32) -> bool {
    if c < 256 {
        matches!(c, 0x09..=0x0D | 0x20 | 0xA0)
    } else {
        contains(&SPACE_SET, c)
    }
}

/// `\w` / `\b` word test for code units < 256, matching the reference
/// byte-class table: `\t \n \v \f \r SPACE NBSP 0-9 A-Z _ a-z`.
#[inline(always)]
pub(crate) fn is_word_byte(c: u32) -> bool {
    matches!(c, 0x09..=0x0D | 0x20 | 0xA0 | 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}

/// Unicode-mode `\b` / `\w` neighbor test:
/// `[\p{Alphabetic}\p{Mn}\p{Nd}\p{Pc}\p{Join_Control}]`.
#[inline]
pub(crate) fn is_word_unicode(c: u32) -> bool {
    if c < 128 {
        return matches!(c, 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A);
    }
    // Connector punctuation / join controls, then alphabetic & decimal
    // digits via std predicates.
    if matches!(c,
        0x005F | 0x203F | 0x2040 | 0x2054 | 0xFE33 | 0xFE34 | 0xFE4D
        | 0xFE4F | 0xFF3F | 0x200C | 0x200D)
    {
        return true;
    }
    char::from_u32(c).is_some_and(|ch| ch.is_alphabetic() || ch.is_numeric())
}

/// Legacy `\w` intervals (reference `char_range_w`).
pub(crate) fn word_ranges_legacy() -> &'static [(u32, u32)] {
    static W: [(u32, u32); 4] =
        [(0x0030, 0x0039), (0x0041, 0x005A), (0x005F, 0x005F), (0x0061, 0x007A)];
    &W
}

/// Unicode `\w` as interval set (lazy scan of `is_word_unicode`).
pub(crate) fn word_ranges_unicode() -> &'static [(u32, u32)] {
    static W: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| scan(|c| is_word_unicode(c)));
    &W
}

/// Scan the whole code-point space into a normalized interval set.
fn scan(f: impl Fn(u32) -> bool) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut start: Option<u32> = None;
    let mut last = 0u32;
    for c in 0..=0x10FFFFu32 {
        if f(c) {
            if start.is_none() {
                start = Some(c);
            }
            last = c;
        } else if let Some(s) = start.take() {
            out.push((s, last));
        }
    }
    if let Some(s) = start {
        out.push((s, last));
    }
    out
}

// ---------------------------------------------------------------------------
// Identifier tables for group names (JS identifier syntax).
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn id_start_ascii(c: u32) -> bool {
    matches!(c, 0x24 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}

#[inline]
pub(crate) fn id_continue_ascii(c: u32) -> bool {
    matches!(c, 0x24 | 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}

#[inline]
pub(crate) fn id_start(c: u32) -> bool {
    if c < 128 {
        id_start_ascii(c)
    } else {
        char::from_u32(c).is_some_and(|ch| ch.is_alphabetic())
    }
}

#[inline]
pub(crate) fn id_continue(c: u32) -> bool {
    if c < 128 {
        id_continue_ascii(c)
    } else if matches!(c, 0x200C | 0x200D) {
        true // ZWNJ / ZWJ are accepted in identifiers
    } else if combining_mark(c) || c == 0x005F {
        true
    } else {
        char::from_u32(c).is_some_and(|ch| ch.is_alphanumeric())
    }
}

// ---------------------------------------------------------------------------
// Unicode property escapes (\p{...} / \P{...})
// ---------------------------------------------------------------------------

/// Supported categories for `\p{Name}` / `\P{Name}`.
///
/// Exact over the whole space when backed by `std` predicates (marked
/// `exact`): `Any`, `L`, `Lu`, `Ll`, `N`, `Nd`, `Word`, `Alpha`,
/// `White_Space`, `Space`, `Cc`, `Z` (exact set, listed).
/// Approximate (ASCII exact, common blocks listed, exotic planes
/// incomplete): `Lt`, `Lm`, `Lo`, `M`, `Mn`, `Mc`, `Me`, `Nl`, `No`,
/// `P`, `S`, `C`, `Cf`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PropertyID {
    Any,
    L,
    Lu,
    Ll,
    Lt,
    Lm,
    Lo,
    M,
    Mn,
    Mc,
    Me,
    N,
    Nd,
    Nl,
    No,
    P,
    S,
    Z,
    C,
    Cc,
    Cf,
    White_Space,
    Word,
    Alpha,
    Digit,
    Space,
}

fn list_set(list: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut v = list.to_vec();
    v.sort_unstable();
    normalize(&v)
}

static SET_ANY: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| vec![(0, 0x10FFFF)]);
static SET_L: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| scan(unicode_alpha));
static SET_LU: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| scan(|c| char::from_u32(c).is_some_and(|ch| ch.is_uppercase())));
static SET_LL: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| scan(|c| char::from_u32(c).is_some_and(|ch| ch.is_lowercase())));
static SET_LT: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(&LT_LIST));
static SET_LM: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(LM_LIST));
static SET_MN: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(MN_LIST));
static SET_MC: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(MC_LIST));
static SET_ME: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(ME_LIST));
static SET_NL: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(NL_LIST));
static SET_NO: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(NO_LIST));
static SET_P: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(P_LIST));
static SET_S: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(S_LIST));
static SET_Z: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(Z_LIST));
static SET_CC: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| vec![(0x0000, 0x001F), (0x007F, 0x007F)]);
static SET_CF: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| list_set(CF_LIST));
static SET_ND: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    let numeric = scan(|c| char::from_u32(c).is_some_and(|ch| ch.is_numeric()));
    let v = difference(&numeric, &SET_NL);
    difference(&v, &SET_NO)
});
static SET_M: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| union(&union(&SET_MN, &SET_MC), &SET_ME));
static SET_N: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| union(&union(&SET_ND, &SET_NL), &SET_NO));
static SET_LO: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    let mut v = SET_L.clone();
    for p in [&**SET_LU, &**SET_LL, &**SET_LT, &**SET_LM] {
        v = difference(&v, p);
    }
    v
});
static SET_C: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    // C = Cc + Cf + Cs + Co + Cn; approximate with Cc + Cf + the reserved
    // planes.
    let v = union(&SET_CC, &SET_CF);
    let v = union(&v, &[(0xD800, 0xDFFF), (0xE000, 0xF8FF), (0x20000, 0xEFFFF)]);
    union(&v, &[(0xFDD0, 0xFDEF), (0xFFF8, 0xFFFB), (0xFFFE, 0xFFFF)])
});
static SET_SPACE: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    normalize(&[
        (0x0009, 0x000D),
        (0x0020, 0x0020),
        (0x0085, 0x0085),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x3000, 0x3000),
    ])
});

/// Normalized set for a category (sorted, disjoint, inclusive).
pub(crate) fn prop_set(prop: PropertyID) -> &'static [(u32, u32)] {
    match prop {
        PropertyID::Any => &SET_ANY,
        PropertyID::L | PropertyID::Alpha => &SET_L,
        PropertyID::Lu => &SET_LU,
        PropertyID::Ll => &SET_LL,
        PropertyID::Lt => &SET_LT,
        PropertyID::Lm => &SET_LM,
        PropertyID::Lo => &SET_LO,
        PropertyID::Mn => &SET_MN,
        PropertyID::Mc => &SET_MC,
        PropertyID::Me => &SET_ME,
        PropertyID::M => &SET_M,
        PropertyID::Nd | PropertyID::Digit => &SET_ND,
        PropertyID::Nl => &SET_NL,
        PropertyID::No => &SET_NO,
        PropertyID::N => &SET_N,
        PropertyID::P => &SET_P,
        PropertyID::S => &SET_S,
        PropertyID::Z => &SET_Z,
        PropertyID::Cc => &SET_CC,
        PropertyID::Cf => &SET_CF,
        PropertyID::C => &SET_C,
        PropertyID::White_Space => &SPACE_SET,
        PropertyID::Word => word_ranges_unicode(),
        PropertyID::Space => &SET_SPACE,
    }
}

fn unicode_alpha(c: u32) -> bool {
    if c < 128 {
        (0x41..=0x5A).contains(&c) || (0x61..=0x7A).contains(&c)
    } else {
        char::from_u32(c).is_some_and(|ch| ch.is_alphabetic())
    }
}

/// Resolves a unicode property name (lowercased, `_`/`-` stripped) to a
/// `PropertyID`. Returns `None` for unknown properties.
pub fn lookup_property(name: &str) -> Option<PropertyID> {
    Some(match name {
        "any" => PropertyID::Any,
        "l" | "letter" => PropertyID::L,
        "lu" | "uppercaseletter" => PropertyID::Lu,
        "ll" | "lowercaseletter" => PropertyID::Ll,
        "lt" | "titlecaseletter" => PropertyID::Lt,
        "lm" | "modifierletter" => PropertyID::Lm,
        "lo" | "otherletter" => PropertyID::Lo,
        "m" | "mark" | "combiningmark" => PropertyID::M,
        "mn" | "nonspacingmark" => PropertyID::Mn,
        "mc" | "spacingcombiningmark" => PropertyID::Mc,
        "me" | "enclosingmark" => PropertyID::Me,
        "n" | "number" => PropertyID::N,
        "nd" | "decimalnumber" => PropertyID::Nd,
        "digit" => PropertyID::Digit,
        "nl" | "letternumber" => PropertyID::Nl,
        "no" | "othernumber" => PropertyID::No,
        "p" | "punctuation" => PropertyID::P,
        "s" | "symbol" => PropertyID::S,
        "z" | "separator" => PropertyID::Z,
        "c" | "other" => PropertyID::C,
        "cc" | "control" => PropertyID::Cc,
        "cf" | "format" => PropertyID::Cf,
        "whitespace" => PropertyID::White_Space,
        "word" => PropertyID::Word,
        "alpha" | "alphabetic" => PropertyID::Alpha,
        "space" => PropertyID::Space,
        _ => return None,
    })
}

// Hand-listed interval tables (inclusive bounds) for categories without
// std predicates. ASCII members are exact; blocks cover the common ranges.

const LT_LIST: [(u32, u32); 8] = [
    spl(0x01C5), spl(0x01C8), spl(0x01CB), spl(0x01F2),
    pair(0x1F88, 0x1F8F), spl(0x1FBC), spl(0x1FCC), spl(0x1FFC),
];
const fn spl(c: u32) -> (u32, u32) {
    (c, c)
}
const fn pair(a: u32, b: u32) -> (u32, u32) {
    (a, b)
}

const LM_LIST: &[(u32, u32)] = &[
    pair(0x02B0, 0x02C1), pair(0x02C6, 0x02D1), pair(0x02E0, 0x02E4), spl(0x02EC),
    spl(0x02EE), spl(0x0374), spl(0x037A), spl(0x0559), spl(0x0640),
    pair(0x06E5, 0x06E6), pair(0x07F4, 0x07F5), spl(0x07FA), spl(0x081A), spl(0x0824),
    spl(0x0828), spl(0x0E46), spl(0x0EC6), spl(0x10FC), spl(0x17D7), spl(0x1843),
    pair(0x1C78, 0x1C7D), pair(0x1D2C, 0x1D6A), spl(0x1D78), pair(0x1D9B, 0x1DBF),
    spl(0x2071), spl(0x207F), pair(0x2C7E, 0x2C7F), spl(0x2D6F), spl(0xA60B),
    pair(0xA717, 0xA71F), spl(0xA770), spl(0xA788), pair(0xA7F8, 0xA7FF), spl(0xA9CF),
    spl(0xFB1E), spl(0xFE55), spl(0xFF70),
];

const MN_LIST: &[(u32, u32)] = &[
    pair(0x0300, 0x036F), pair(0x0483, 0x0489), pair(0x0591, 0x05BD), spl(0x05BF),
    pair(0x05C1, 0x05C2), pair(0x05C4, 0x05C5), spl(0x05C7), pair(0x0610, 0x061A),
    pair(0x064B, 0x065F), spl(0x0670), pair(0x06D6, 0x06DC), pair(0x06DF, 0x06E4),
    pair(0x06E7, 0x06E8), pair(0x06EA, 0x06ED), spl(0x0711), pair(0x0730, 0x074A),
    pair(0x07A6, 0x07B0), pair(0x0900, 0x0902), spl(0x093A), spl(0x093C),
    pair(0x0941, 0x0948), spl(0x094D), pair(0x0951, 0x0957), spl(0x0E31),
    pair(0x0E34, 0x0E3A), pair(0x0E47, 0x0E4E), pair(0x1AB0, 0x1AFF),
    pair(0x1DC0, 0x1DFF), pair(0x20D0, 0x20F0), pair(0xFE00, 0xFE0F),
    pair(0xFE20, 0xFE2F),
];

const MC_LIST: &[(u32, u32)] = &[
    spl(0x0903), spl(0x093B), pair(0x093E, 0x0940), pair(0x0949, 0x094C),
    pair(0x094E, 0x094F), pair(0x0982, 0x0983), pair(0x09BE, 0x09C0),
    pair(0x09C7, 0x09C8), pair(0x09CB, 0x09CD), spl(0x09D7), spl(0x0A03),
    pair(0x0A3E, 0x0A40), spl(0x0A83), pair(0x0ABE, 0x0AC0), spl(0x0AC9),
    pair(0x0ACB, 0x0ACC), pair(0x0B02, 0x0B03), spl(0x0B3E), spl(0x0B40),
    pair(0x0B47, 0x0B48), pair(0x0B4B, 0x0B4C), spl(0x0B57), pair(0x0BBE, 0x0BBF),
    pair(0x0BC1, 0x0BC2), pair(0x0BC6, 0x0BC8), pair(0x0BCA, 0x0BCC), spl(0x0BD7),
    pair(0x0C01, 0x0C03), pair(0x0C41, 0x0C44), pair(0x0C82, 0x0C83), spl(0x0CBE),
    pair(0x0CC0, 0x0CC4), pair(0x0CC7, 0x0CC8), pair(0x0CCA, 0x0CCC),
    pair(0x0CD5, 0x0CD6), pair(0x0D02, 0x0D03), pair(0x0D3E, 0x0D40),
    pair(0x0D46, 0x0D48), pair(0x0D4A, 0x0D4C), spl(0x0D57), pair(0x0D82, 0x0D83),
    pair(0x0DCF, 0x0DD1), pair(0x0DD8, 0x0DDE), pair(0x0DF2, 0x0DF3), spl(0x0F7F),
    spl(0x1031), spl(0x103B), spl(0x1056), spl(0x1084), spl(0x17B6),
    pair(0x17BE, 0x17C5), pair(0x17C7, 0x17C8), pair(0x1923, 0x1926),
    pair(0x1929, 0x192B), pair(0x1930, 0x1931), pair(0x1933, 0x1938),
    pair(0x1BE7, 0x1BE7), pair(0x1BEA, 0x1BEF), pair(0x1BF2, 0x1BF3), spl(0xA823),
    spl(0xA827), spl(0xFB1E), pair(0x11302, 0x11303), pair(0x1133E, 0x11340),
];

const ME_LIST: &[(u32, u32)] = &[
    pair(0x0488, 0x0489), pair(0x20DD, 0x20E0), pair(0x20E2, 0x20E4),
    pair(0x1F3FB, 0x1F3FF), pair(0x1F7E0, 0x1F7EB),
];

const NL_LIST: &[(u32, u32)] = &[
    pair(0x16EE, 0x16F0), pair(0x2160, 0x2182), pair(0x2185, 0x2188), spl(0x3007),
    pair(0x3021, 0x3029), pair(0x3038, 0x303A), pair(0x10140, 0x10174),
    pair(0x1E950, 0x1E959),
];

const NO_LIST: &[(u32, u32)] = &[
    pair(0x00B2, 0x00B3), spl(0x00B9), pair(0x00BC, 0x00BE), pair(0x0660, 0x0669),
    pair(0x06F0, 0x06F9), pair(0x07C0, 0x07C9), pair(0x0966, 0x096F),
    pair(0x09E6, 0x09EF), pair(0x0A66, 0x0A6F), pair(0x0AE6, 0x0AEF),
    pair(0x0B66, 0x0B6F), pair(0x0BE6, 0x0BEF), pair(0x0C66, 0x0C6F),
    pair(0x0CE6, 0x0CEF), pair(0x0D66, 0x0D6F), pair(0x0E50, 0x0E59),
    pair(0x0ED0, 0x0ED9), pair(0x0F20, 0x0F29), pair(0x1040, 0x1049),
    pair(0x17E0, 0x17E9), pair(0x1810, 0x1819), pair(0x1946, 0x194F),
    pair(0x19D0, 0x19D9), pair(0x1A80, 0x1A89), pair(0x1B50, 0x1B59),
    pair(0x1BB0, 0x1BB9), pair(0x1C40, 0x1C49), pair(0x1C50, 0x1C59),
    pair(0xA620, 0xA629), pair(0xA830, 0xA835), pair(0xA8D0, 0xA8D9),
    pair(0xA900, 0xA909), pair(0xA9D0, 0xA9D9), pair(0xA9F0, 0xA9F9),
    pair(0xAA50, 0xAA59), pair(0xABF0, 0xABF9), pair(0xFF10, 0xFF19),
    pair(0x104A0, 0x104A9),
];

const P_LIST: &[(u32, u32)] = &[
    pair(0x0021, 0x0023), pair(0x0025, 0x002A), pair(0x002C, 0x002F),
    pair(0x003A, 0x0040), pair(0x005B, 0x005D), spl(0x005F), spl(0x007B),
    spl(0x007D), spl(0x007E), spl(0x00A1), spl(0x00A7), spl(0x00AB),
    pair(0x00B6, 0x00B7), spl(0x00BB), spl(0x037E), spl(0x0387), spl(0x03F6),
    pair(0x055A, 0x055F), pair(0x0589, 0x058A), spl(0x05BE), pair(0x05C0, 0x05C3),
    spl(0x05C6), pair(0x0609, 0x060A), pair(0x060C, 0x060D), spl(0x061B),
    pair(0x061E, 0x061F), pair(0x066A, 0x066D), spl(0x06D4), pair(0x0700, 0x070D),
    pair(0x07F7, 0x07F9), pair(0x0964, 0x0965), spl(0x0970), spl(0x0DF4),
    spl(0x0E4F), pair(0x0E5A, 0x0E5B), pair(0x0F04, 0x0F12), spl(0x10FB),
    pair(0x1360, 0x1368), pair(0x166D, 0x166E), pair(0x169B, 0x169C),
    pair(0x1735, 0x1736), pair(0x1800, 0x180A), pair(0x1944, 0x1945),
    pair(0x1A1E, 0x1A1F), pair(0x1B5A, 0x1B60), pair(0x1C3B, 0x1C3F),
    pair(0x2010, 0x2027), pair(0x2030, 0x205E), pair(0x207D, 0x207E),
    pair(0x208D, 0x208E), pair(0x2308, 0x230B), pair(0x2329, 0x232A),
    pair(0x2768, 0x2775), pair(0x27C5, 0x27C6), pair(0x2983, 0x2998),
    pair(0x2E00, 0x2E2E), pair(0x2E30, 0x2E4F), pair(0x3001, 0x3003),
    pair(0x3008, 0x3011), pair(0x3014, 0x301F), spl(0x3030), pair(0x303D, 0x303E),
    pair(0xFE10, 0xFE19), pair(0xFE30, 0xFE52), pair(0xFE54, 0xFE61), spl(0xFE68),
    pair(0xFF01, 0xFF03), pair(0xFF05, 0xFF0A), pair(0xFF0C, 0xFF0F),
    pair(0xFF1A, 0xFF1B), pair(0xFF1F, 0xFF20), pair(0xFF3B, 0xFF3E), spl(0xFF40),
    spl(0xFF5B), spl(0xFF5D), pair(0xFF5F, 0xFF65),
];

const S_LIST: &[(u32, u32)] = &[
    spl(0x0024), spl(0x002B), pair(0x003C, 0x003E), spl(0x005E), spl(0x0060),
    spl(0x007C), spl(0x007E), pair(0x00A2, 0x00A6), spl(0x00A8), spl(0x00A9),
    spl(0x00AC), pair(0x00AE, 0x00B1), spl(0x00B4), spl(0x00B8), spl(0x00D7),
    spl(0x00F7), pair(0x02C2, 0x02C5), pair(0x02D2, 0x02DF), pair(0x02E5, 0x02EB),
    pair(0x0374, 0x0375), spl(0x0482), pair(0x058D, 0x058F), pair(0x0606, 0x0608),
    spl(0x06DE), spl(0x06E9), pair(0x06FD, 0x06FE), spl(0x07F6),
    pair(0x09F2, 0x09F3), spl(0x09FA), spl(0x0B70), pair(0x0BF3, 0x0BFA),
    spl(0x0C7F), spl(0x0D79), spl(0x0E3F), pair(0x0F01, 0x0F03),
    pair(0x0F13, 0x0F17), pair(0x0F1A, 0x0F1F), spl(0x0F34), spl(0x0F36),
    spl(0x0F38), pair(0x0FBE, 0x0FCF), pair(0x109E, 0x109F), pair(0x1390, 0x1399),
    pair(0x17FB, 0x17FF), spl(0x1940), pair(0x19DE, 0x19FF), pair(0x1B61, 0x1B6A),
    pair(0x1B74, 0x1B7C), pair(0x20A0, 0x20C0), pair(0x2100, 0x218F),
    pair(0x2190, 0x2BFF), pair(0x2CE5, 0x2CEA), pair(0x2E80, 0x2E99),
    pair(0x2E9B, 0x2EF3), pair(0x2F00, 0x2FD5), pair(0x2FF0, 0x2FFB), spl(0x3004),
    pair(0x3012, 0x3013), spl(0x3020), pair(0x3036, 0x3037), pair(0x309B, 0x309C),
    pair(0x3190, 0x3191), pair(0x3196, 0x319F), pair(0x31C0, 0x31E3),
    pair(0x3200, 0x321E), pair(0x322A, 0x3247), pair(0x3250, 0x32FE),
    pair(0x3300, 0x4DBF), pair(0xA490, 0xA4C6), pair(0xA700, 0xA716), spl(0xA720),
    pair(0xA78B, 0xA7B0), spl(0xFDFC), spl(0xFF04), pair(0xFFE0, 0xFFE6),
    pair(0x1F000, 0x1F0FF), pair(0x1F100, 0x1F1AD), pair(0x1F300, 0x1F320),
    pair(0x1F32D, 0x1F335), pair(0x1F640, 0x1F64F), pair(0x1F680, 0x1F6FF),
];

const Z_LIST: &[(u32, u32)] = &[
    spl(0x0020), spl(0x00A0), spl(0x1680), pair(0x2000, 0x200A),
    pair(0x2028, 0x2029), spl(0x202F), spl(0x205F), spl(0x3000),
];

const CF_LIST: &[(u32, u32)] = &[
    spl(0x00AD), pair(0x0600, 0x0605), spl(0x061C), spl(0x06DD), spl(0x070F),
    spl(0x08E2), spl(0x180E), pair(0x200B, 0x200F), pair(0x202A, 0x202E),
    pair(0x2060, 0x2064), pair(0x2066, 0x206F), spl(0xFEFF), pair(0xFFF9, 0xFFFB),
];

fn combining_mark(c: u32) -> bool {
    contains(prop_set(PropertyID::Mn), c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kelvin_fold_unicode() {
        assert_eq!(canon_u(0x212A), 'k' as u32);
        assert_eq!(canonicalize(0x212A, true), 'k' as u32);
    }

    #[test]
    fn kelvin_fold_legacy_identity() {
        assert_eq!(canon_l(0x212A), 0x212A);
        assert_eq!(canonicalize(0x212A, false), 0x212A);
    }

    #[test]
    fn ascii_folds_both_ways() {
        assert_eq!(canonicalize('k' as u32, false), 'K' as u32);
        assert_eq!(canonicalize('K' as u32, false), 'K' as u32);
        assert_eq!(canonicalize('k' as u32, true), 'k' as u32);
        assert_eq!(canonicalize('K' as u32, true), 'k' as u32);
    }

    #[test]
    fn dotted_capital_identity_unicode() {
        assert_eq!(canon_u(0x0130), 0x0130);
    }

    #[test]
    fn surrogate_helpers() {
        assert!(is_hi_surrogate(0xD83D));
        assert!(is_lo_surrogate(0xDE00));
        assert_eq!(from_surrogate(0xD83D, 0xDE00), 0x1F600);
    }

    #[test]
    fn space_membership() {
        assert!(is_space('\n' as u32));
        assert!(is_space('\u{a0}' as u32));
        assert!(is_space('\u{feff}' as u32));
        assert!(!is_space('x' as u32));
    }

    #[test]
    fn fold_set_legacy_upper_bias() {
        assert_eq!(fold_set(&[(0x61, 0x7A)], false), vec![(0x41, 0x5A)]);
    }

    #[test]
    fn fold_set_unicode() {
        assert!(contains(&fold_set(&[(0x41, 0x5A)], true), 'k' as u32));
        assert!(contains(&fold_set(&[(0x212A, 0x212A)], true), 'k' as u32));
        // members outside the fold domain pass through unchanged
        assert!(contains(&fold_set(&[(0x0030, 0x0039)], true), '0' as u32));
    }

    #[test]
    fn fold_images_of_kelvin_unicode_includes_k() {
        let single = vec![(0x212Au32, 0x212Au32)];
        let imgs = fold_images(&single, true);
        assert!(imgs.contains(&('k' as u32)));
    }

    #[test]
    fn complement_and_normalize() {
        assert_eq!(complement(&[(0x30, 0x39)]), vec![(0, 0x2F), (0x3A, 0x10FFFF)]);
        assert_eq!(normalize(&[(5, 9), (1, 3), (10, 12)]), vec![(1, 3), (5, 12)]);
    }

    #[test]
    fn intersect_difference() {
        assert_eq!(intersect(&[(0, 10), (20, 30)], &[(5, 25)]), vec![(5, 10), (20, 25)]);
        assert_eq!(difference(&[(0, 10)], &[(3, 5)]), vec![(0, 2), (6, 10)]);
    }

    #[test]
    fn property_lookup_names() {
        assert_eq!(lookup_property("lu"), Some(PropertyID::Lu));
        assert_eq!(lookup_property("whitespace"), Some(PropertyID::White_Space));
        assert_eq!(lookup_property("any"), Some(PropertyID::Any));
        assert_eq!(lookup_property("foo"), None);
    }

    #[test]
    fn prop_set_membership() {
        assert!(contains(prop_set(PropertyID::Lu), 'A' as u32));
        assert!(!contains(prop_set(PropertyID::Lu), 'a' as u32));
        assert!(contains(prop_set(PropertyID::L), 'é' as u32));
        assert!(contains(prop_set(PropertyID::Nd), '0' as u32));
        assert!(contains(prop_set(PropertyID::Any), 0));
        assert!(contains(prop_set(PropertyID::White_Space), '\t' as u32));
        assert!(!contains(prop_set(PropertyID::White_Space), 'i' as u32));
        assert!(contains(prop_set(PropertyID::Word), '_' as u32));
        assert!(!contains(prop_set(PropertyID::L), '0' as u32));
        assert!(contains(prop_set(PropertyID::P), '!' as u32));
        assert!(contains(prop_set(PropertyID::S), '+' as u32));
        assert!(contains(prop_set(PropertyID::Z), ' ' as u32));
        assert!(!contains(prop_set(PropertyID::Z), '\n' as u32));
        assert!(contains(prop_set(PropertyID::Cc), '\n' as u32));
        assert!(contains(prop_set(PropertyID::N), '\u{00b2}' as u32));
        assert!(contains(prop_set(PropertyID::No), '\u{00b2}' as u32));
        assert!(contains(prop_set(PropertyID::Word), 'a' as u32));
        assert!(!contains(prop_set(PropertyID::Word), '!' as u32));
    }
}
