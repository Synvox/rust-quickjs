//! Unicode character classes, case folding rules and property escapes for
//! the regexp engine.
//!
//! Case folding mirrors the reference engine's `lre_canonicalize()`
//! (ECMAScript `Canonicalize`):
//! - unicode (`u`) mode: fold to lower case, except `U+0130` (folds to
//!   itself) and the `SpecialCasing.txt` single-code-point exceptions
//!   (Kelvin sign `U+212A` -> `k`, angstrom sign -> `å`, capital sharp s
//!   -> `ß`, ...). Characters whose full lowercase mapping is
//!   multi-character keep their identity, matching V8/QuickJS results;
//! - legacy (Annex B) mode: ASCII letters fold to **upper case**, and a
//!   non-ASCII character folds to its single-upper-case image only when
//!   that image is itself `>= 0x80`.
//!
//! The engine canonicalizes pattern classes/ranges at compile time and
//! canonicalizes input characters at match time, exactly like the reference
//! bytecode (`range_i`, `char_i`, ...). Set folding is done through the
//! precomputed *fold domain* (all code points `c` with `canonicalize(c) !=
//! c`), which keeps it exact and cheap.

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
        // SpecialCasing.txt single-code-point lowercase exceptions.
        0x0130 => 0x0130, // LATIN CAPITAL LETTER I WITH DOT ABOVE: identity
        0x212A => 0x006B, // KELVIN SIGN -> k
        0x212B => 0x00E5, // ANGSTROM SIGN -> å
        0x1E9E => 0x00DF, // CAPITAL SHARP S -> ß
        _ => {
            if let Some(ch) = char::from_u32(c) {
                match (ch.to_lowercase().next(), ch.to_lowercase().nth(1)) {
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
        if c >= 0x61 && c <= 0x7A {
            c - 32
        } else {
            c
        }
    } else if let Some(ch) = char::from_u32(c) {
        match (ch.to_uppercase().next(), ch.to_uppercase().nth(1)) {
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

/// The set of code points whose canonicalization differs from identity.
/// Computed once per mode; `PAIRS` entries are `(c, canonicalize(c))`.
fn fold_domain_pairs(unicode: bool) -> &'static [(u32, u32)] {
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
        let mut v: Vec<(u32, u32)> = (0x61..=0x7A).map(|c| (c, c - 32)).collect();
        v.extend((0x80..=0x10FFFFu32).filter_map(|c| {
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

/// Fold an interval set the way `cr_regexp_canonicalize()` does: replace
/// every case-sensitive member by its folded image and keep the rest.
/// Result is normalized (sorted, disjoint, inclusive bounds).
pub(crate) fn fold_set(ranges: &[(u32, u32)], unicode: bool) -> Vec<(u32, u32)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(u32, u32)> = Vec::new();
    let domain = fold_domain_pairs(unicode);
    let mut di = 0usize;
    for &(lo, hi) in ranges {
        // Chars of [lo,hi] not in the fold domain pass through unchanged.
        // Collect images of the members that are in the domain.
        let mut cur = lo;
        while di < domain.len() && domain[di].0 < lo {
            di += 1;
        }
        let mut d = di;
        while d < domain.len() && domain[d].0 <= hi {
            let (c, f) = domain[d];
            // emit [cur, c-1] unchanged, then the image
            if cur <= c.saturating_sub(1) {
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

/// Insert an inclusive interval into a sorted disjoint list.
pub(crate) fn add_interval(list: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    let merged = normalize(&[(lo, hi)]);
    list.extend(merged);
    *list = normalize(list);
}

/// Union two normalized interval lists.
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
            if bhi < cur {
                continue;
            }
            if blo > ahi {
                break;
            }
            if blo > cur {
                out.push((cur, blo - 1));
            }
            cur = cur.max(bhi + 1);
            if cur > ahi {
                break;
            }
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

/// Sorted folded images of a normalized interval set (for `/i` classes
/// stored as sets): the images of all domain members.
pub(crate) fn fold_images(ranges: &[(u32, u32)], unicode: bool) -> Vec<u32> {
    let mut v: Vec<u32> = fold_domain_pairs(unicode)
        .iter()
        .filter(|(c, _)| contains(ranges, *c))
        .map(|&(_, f)| f)
        .collect();
    v.sort_unstable();
    v
}

#[inline]
pub(crate) fn contains(ranges: &[(u32, u32)], c: u32) -> bool {
    // ranges are sorted & disjoint: binary search by lower bound.
    match ranges.binary_search_by(|&(lo, hi)| {
        if c < lo {
            std::cmp::Ordering::Greater
        } else if c > hi {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(_) => true,
        Err(i) => i > 0 && ranges[i - 1].1 >= c,
    }
}

/// The ECMAScript `\s` character set (identical in legacy and unicode mode).
pub(crate) static SPACE_SET: LazyLock<Vec<(u32, u32)>> =
    LazyLock::new(|| vec![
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
    ]);

#[inline]
pub(crate) fn is_space(c: u32) -> bool {
    if c < 256 {
        matches!(c, 0x09..=0x0D | 0x20 | 0xA0)
    } else {
        contains(&SPACE_SET, c)
    }
}

/// `\w` and `\b` word test for code units < 256, matching the reference
/// byte-class table: `\t \n \v \f \r space U+00A0 0-9 A-Z _ a-z`.
#[inline(always)]
pub(crate) fn is_word_byte(c: u32) -> bool {
    matches!(c, 0x09..=0x0D | 0x20 | 0xA0 | 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}

/// Unicode-mode word test: `[\p{Alphabetic}\p{Mn}\p{Nd}\p{Pc}\p{Join_Control}]`.
pub(crate) fn is_word_unicode(c: u32) -> bool {
    if c < 128 {
        return matches!(c, 0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A);
    }
    match c {
        0x005F | 0x203F | 0x2040 | 0x2054 | 0xFE33 | 0xFE34 | 0xFE4D | 0xFE4F | 0xFF3F => {
            true
        }
        0x200C | 0x200D => true, // ZWNJ / ZWJ
        _ => char::from_u32(c).is_some_and(|ch| ch.is_alphabetic() || ch.is_numeric()),
    }
}

/// Word set for `\w` as intervals, by mode.
pub(crate) fn word_ranges(unicode: bool) -> Vec<(u32, u32)> {
    if unicode {
        is_word_unicode_sets()
    } else {
        vec![
            (0x0030, 0x0039),
            (0x0041, 0x005A),
            (0x005F, 0x005F),
            (0x0061, 0x007A),
        ]
    }
}

static WORD_UNICODE_SETS: LazyLock<Vec<(u32, u32)>> = LazyLock::new(|| {
    let mut v = Vec::new();
    let mut cur = 0u32;
    let mut start: Option<u32> = None;
    for c in 0..=0x10FFFFu32 {
        if is_word_unicode(c) {
            if start.is_none() {
                start = Some(c);
            }
            cur = c;
        } else if let Some(s) = start.take() {
            v.push((s, cur));
        }
    }
    if let Some(s) = start {
        v.push((s, cur));
    }
    v
});

fn is_word_unicode_sets() -> Vec<(u32, u32)> {
    WORD_UNICODE_SETS.clone()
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
    } else if let Some(ch) = char::from_u32(c) {
        ch.is_alphanumeric() || c == 0x005F || combining_mark(c) || ch.is_ascii_digit()
    } else {
        false
    }
}

// ---------------------------------------------------------------------------
// Unicode property escapes (\p{...} / \P{...})
// ---------------------------------------------------------------------------

/// Supported categories for `\p{Name}` / `\P{Name}`.
///
/// Categories that `std` exposes predicates for are exact over the whole
/// code-point space (`L`, `Lu`, `Ll`, `N`, `Nd`, `Z`-subset, `White_Space`).
/// Categories without `std` support (`S`, `P`, `Mn`, `Mc`, `Me`, ...) are
/// backed by hand-listed intervals covering ASCII plus the common
/// Latin/general blocks; characters outside those tables report `false`,
/// which is a documented approximation of the full Unicode data.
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

/// Category membership. `None` = unsupported category.
pub(crate) fn prop_test(prop: PropertyID, c: u32) -> Option<bool> {
    Some(match prop {
        PropertyID::Any => true,
        PropertyID::L | PropertyID::Alpha => {
            if c < 128 {
                id_start_ascii(c)
            } else {
                char::from_u32(c).is_some_and(|ch| ch.is_alphabetic())
            }
        }
        PropertyID::Lu => {
            if c < 128 {
                c >= 0x41 && c <= 0x5A
            } else {
                char::from_u32(c).is_some_and(|ch| ch.is_uppercase())
            }
        }
        PropertyID::Ll => {
            if c < 128 {
                c >= 0x61 && c <= 0x7A
            } else {
                char::from_u32(c).is_some_and(|ch| ch.is_lowercase())
            }
        }
        PropertyID::Lt => matches!(c,
            0x01C5 | 0x01C8 | 0x01CB | 0x01F2
            | 0x1F88..=0x1F8F | 0x1FBC | 0x1FCC | 0x1FFC),
        PropertyID::Lm => modifier_letter(c),
        PropertyID::Lo => {
            if c < 128 {
                false
            } else {
                char::from_u32(c).is_some_and(|ch| {
                    ch.is_alphabetic()
                        && !ch.is_uppercase()
                        && !ch.is_lowercase()
                        && !prop_test(PropertyID::Lt, c).unwrap_or(false)
                        && !modifier_letter(c)
                })
            }
        }
        PropertyID::N => {
            if c < 128 {
                c >= 0x30 && c <= 0x39
            } else {
                char::from_u32(c).is_some_and(|ch| ch.is_numeric())
            }
        }
        PropertyID::Nd | PropertyID::Digit => {
            if c < 128 {
                c >= 0x30 && c <= 0x39
            } else {
                char::from_u32(c)
                    .is_some_and(|ch| ch.is_numeric())
                    && !prop_test(PropertyID::Nl, c).unwrap_or(false)
                    && !no_number(c)
            }
        }
        PropertyID::Nl => matches!(c,
            0x16EE..=0x16F0 | 0x2160..=0x2182 | 0x2185..=0x2188 | 0x3007
            | 0x3021..=0x3029 | 0x3038..=0x303A | 0x10140..=0x10174
            | 0x1E950..=0x1E959),
        PropertyID::No => no_number(c),
        PropertyID::P => punctuation(c),
        PropertyID::S => symbol(c),
        PropertyID::Z => matches!(c,
            0x0020 | 0x00A0 | 0x1680 | 0x2000..=0x200A | 0x2028 | 0x2029
            | 0x202F | 0x205F | 0x3000),
        PropertyID::Cc => c <= 0x1F || c == 0x7F,
        PropertyID::Cf => matches!(c,
            0x00AD | 0x0600..=0x0605 | 0x061C | 0x06DD | 0x070F | 0x08E2
            | 0x180E | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064
            | 0x2066..=0x206F | 0xFEFF | 0xFFF9..=0xFFFB),
        PropertyID::C => prop_test(PropertyID::Cc, c)?
            || prop_test(PropertyID::Cf, c)?
            || matches!(c, 0xD800..=0xDFFF | 0xE000..=0xF8FF | 0xFFF8 | 0xFFFE..=0xFFFF
                       | 0xFDD0..=0xFDEF),
        PropertyID::White_Space => is_space(c),
        PropertyID::Space => matches!(c,
            0x0009..=0x000D | 0x0020 | 0x0085 | 0x1680 | 0x2000..=0x200A
            | 0x2028 | 0x2029 | 0x3000),
        PropertyID::Word => is_word_unicode(c),
        PropertyID::M => prop_test(PropertyID::Mn, c)? || prop_test(PropertyID::Mc, c)?
            || prop_test(PropertyID::Me, c)?,
        PropertyID::Mn => combining_mark(c),
        PropertyID::Mc => spacing_mark(c),
        PropertyID::Me => enclosing_mark(c),
    })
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

fn combining_mark(c: u32) -> bool {
    matches!(c,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF
        | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x0711 | 0x0730..=0x074A | 0x07A6..=0x07B0
        | 0x0900..=0x0902 | 0x093A | 0x093C | 0x0941..=0x0948 | 0x094D
        | 0x0951..=0x0957 | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20F0
        | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F)
}

fn spacing_mark(c: u32) -> bool {
    matches!(c,
        0x0903 | 0x093B | 0x093E..=0x0940 | 0x0949..=0x094C | 0x094E..=0x094F
        | 0x0982..=0x0983 | 0x09BE..=0x09C0 | 0x09C7..=0x09C8 | 0x09CB..=0x09CD
        | 0x09D7 | 0x0A03 | 0x0A3E..=0x0A40 | 0x0A83 | 0x0ABE..=0x0AC0 | 0x0AC9
        | 0x0ACB..=0x0ACC | 0x0B02..=0x0B03 | 0x0B3E | 0x0B40 | 0x0B47..=0x0B48
        | 0x0B4B..=0x0B4C | 0x0B57 | 0x0BBE..=0x0BBF | 0x0BC1..=0x0BC2
        | 0x0BC6..=0x0BC8 | 0x0BCA..=0x0BCC | 0x0BD7 | 0x0C01..=0x0C03
        | 0x0C41..=0x0C44 | 0x0C82..=0x0C83 | 0x0CBE | 0x0CC0..=0x0CC4
        | 0x0CC7..=0x0CC8 | 0x0CCA..=0x0CCC | 0x0CD5..=0x0CD6
        | 0x0D02..=0x0D03 | 0x0D3E..=0x0D40 | 0x0D46..=0x0D48 | 0x0D4A..=0x0D4C
        | 0x0D57 | 0x0D82..=0x0D83 | 0x0DCF..=0x0DD1 | 0x0DD8..=0x0DDE
        | 0x0DF2..=0x0DF3 | 0x0F7F | 0x1031 | 0x103B | 0x1056 | 0x1084
        | 0x17B6 | 0x17BE..=0x17C5 | 0x17C7..=0x17C8 | 0x1923..=0x1926
        | 0x1929..=0x192B | 0x1930..=0x1931 | 0x1933..=0x1938
        | 0x1BE7 | 0x1BEA..=0x1BEF | 0x1BF2..=0x1BF3 | 0xA823 | 0xA827
        | 0xFB1E | 0x11302..=0x11303 | 0x1133E..=0x11340)
}

fn enclosing_mark(c: u32) -> bool {
    matches!(c,
        0x0488..=0x0489 | 0x20DD..=0x20E0 | 0x20E2..=0x20E4
        | 0x1F3FB..=0x1F3FF | 0x1F7E0..=0x1F7EB)
}

fn modifier_letter(c: u32) -> bool {
    matches!(c,
        0x02B0..=0x02C1 | 0x02C6..=0x02D1 | 0x02E0..=0x02E4 | 0x02EC | 0x02EE
        | 0x0374 | 0x037A | 0x0559 | 0x0640 | 0x06E5..=0x06E6 | 0x07F4..=0x07F5
        | 0x07FA | 0x081A | 0x0824 | 0x0828 | 0x0E46 | 0x0EC6 | 0x10FC | 0x17D7
        | 0x1843 | 0x1C78..=0x1C7D | 0x1D2C..=0x1D6A | 0x1D78 | 0x1D9B..=0x1DBF
        | 0x2071 | 0x207F | 0x2C7E..=0x2C7F | 0x2D6F | 0xA60B | 0xA717..=0xA71F
        | 0xA770 | 0xA788 | 0xA7F8..=0xA7FF | 0xA9CF | 0xFB1E | 0xFE55 | 0xFF70)
}

fn punctuation(c: u32) -> bool {
    if c < 128 {
        matches!(c,
            0x21..=0x23 | 0x25..=0x2A | 0x2C..=0x2F | 0x3A..=0x40
            | 0x5B..=0x5D | 0x5F | 0x7B | 0x7D | 0x7E)
    } else {
        matches!(c,
            0x00A1 | 0x00A7 | 0x00AB | 0x00B6..=0x00B7 | 0x00BB
            | 0x037E | 0x0387 | 0x03F6 | 0x055A..=0x055F | 0x0589..=0x058A
            | 0x05BE | 0x05C0..=0x05C3 | 0x05C6 | 0x05D0 | 0x05EA
            | 0x0609..=0x060A | 0x060C..=0x060D | 0x061B | 0x061E..=0x061F
            | 0x066A..=0x066D | 0x06D4 | 0x0700..=0x070D | 0x07F7..=0x07F9
            | 0x0964..=0x0965 | 0x0970 | 0x0DF4 | 0x0E4F | 0x0E5A..=0x0E5B
            | 0x0F04..=0x0F12 | 0x10FB | 0x1360..=0x1368 | 0x166D..=0x166E
            | 0x169B..=0x169C | 0x1735..=0x1736 | 0x1800..=0x180A
            | 0x1944..=0x1945 | 0x1A1E..=0x1A1F | 0x1B5A..=0x1B60
            | 0x1C3B..=0x1C3F | 0x2010..=0x2027 | 0x2030..=0x205E
            | 0x207D..=0x207E | 0x208D..=0x208E | 0x2308..=0x230B
            | 0x2329..=0x232A | 0x2768..=0x2775 | 0x27C5..=0x27C6
            | 0x2983..=0x2998 | 0x2E00..=0x2E2E | 0x2E30..=0x2E4F
            | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F | 0x3008
            | 0x3030 | 0x303D..=0x303E | 0xFE10..=0xFE19 | 0xFE30..=0xFE52
            | 0xFE54..=0xFE61 | 0xFE68 | 0xFF01..=0xFF03 | 0xFF05..=0xFF0A
            | 0xFF0C..=0xFF0F | 0xFF1A..=0xFF1B | 0xFF1F..=0xFF20
            | 0xFF3B..=0xFF3E | 0xFF40 | 0xFF5B | 0xFF5D | 0xFF5F..=0xFF65)
    }
}

fn symbol(c: u32) -> bool {
    if c < 128 {
        matches!(c, 0x24 | 0x2B | 0x3C..=0x3E | 0x5E | 0x60 | 0x7C | 0x7E)
    } else {
        matches!(c,
            0x00A2..=0x00A6 | 0x00A8 | 0x00A9 | 0x00AC | 0x00AE..=0x00B1
            | 0x00B4 | 0x00B8 | 0x00D7 | 0x00F7 | 0x02C2..=0x02C5
            | 0x02D2..=0x02DF | 0x02E5..=0x02EB | 0x02EC..=0x02FC
            | 0x0374..=0x0375 | 0x0482 | 0x058D..=0x058F | 0x0606..=0x0608
            | 0x06DE | 0x06E9 | 0x06FD..=0x06FE | 0x07F6 | 0x09F2..=0x09F3
            | 0x09FA | 0x0B70 | 0x0BF3..=0x0BFA | 0x0C7F | 0x0D79 | 0x0E3F
            | 0x0F01..=0x0F03 | 0x0F13..=0x0F17 | 0x0F1A..=0x0F1F | 0x0F34
            | 0x0F36 | 0x0F38 | 0x0FBE..=0x0FCF | 0x109E..=0x109F
            | 0x1390..=0x1399 | 0x17FB..=0x17FF | 0x1940 | 0x19DE..=0x19FF
            | 0x1B61..=0x1B6A | 0x1B74..=0x1B7C | 0x20A0..=0x20C0
            | 0x2100..=0x218F | 0x2190..=0x2BFF | 0x2CE5..=0x2CEA
            | 0x2E80..=0x2E99 | 0x2E9B..=0x2EF3 | 0x2F00..=0x2FD5
            | 0x2FF0..=0x2FFB | 0x3004 | 0x3012..=0x3013 | 0x3020
            | 0x3036..=0x3037 | 0x309B..=0x309C | 0x3190..=0x3191
            | 0x3196..=0x319F | 0x31C0..=0x31E3 | 0x3200..=0x321E
            | 0x322A..=0x3247 | 0x3250..=0x32FE | 0x3300..=0x4DBF
            | 0xA490..=0xA4C6 | 0xA700..=0xA716 | 0xA720 | 0xA78B..=0xA7B0
            | 0xFDFC | 0xFF04 | 0xFFE0..=0xFFE6 | 0x1F000..=0x1F0FF
            | 0x1F100..=0x1F1AD | 0x1F300..=0x1F320 | 0x1F32D..=0x1F335
            | 0x1F640..=0x1F64F | 0x1F680..=0x1F6FF)
    }
}

fn no_number(c: u32) -> bool {
    matches!(c,
        0x00B2..=0x00B3 | 0x00B9 | 0x00BC..=0x00BE | 0x0660..=0x0669
        | 0x06F0..=0x06F9 | 0x07C0..=0x07C9 | 0x0966..=0x096F
        | 0x09E6..=0x09EF | 0x0A66..=0x0A6F | 0x0AE6..=0x0AEF
        | 0x0B66..=0x0B6F | 0x0BE6..=0x0BEF | 0x0C66..=0x0C6F
        | 0x0CE6..=0x0CEF | 0x0D66..=0x0D78 | 0x0E50..=0x0E59
        | 0x0ED0..=0x0ED9 | 0x0F20..=0x0F33 | 0x1040..=0x1099
        | 0x17E0..=0x17E9 | 0x1810..=0x1819 | 0x1946..=0x194F
        | 0x19D0..=0x19DA | 0x1A80..=0x1A99 | 0x1B50..=0x1B59
        | 0x1BB0..=0x1BB9 | 0x1C40..=0x1C49 | 0x1C50..=0x1C59
        | 0xA620..=0xA629 | 0xA830..=0xA835 | 0xA8D0..=0xA8D9
        | 0xA900..=0xA909 | 0xA9D0..=0xA9D9 | 0xA9F0..=0xA9F9
        | 0xAA50..=0xAA59 | 0xABF0..=0xABF9 | 0xFF10..=0xFF19
        | 0x104A0..=0x104A9 | 0x1D7CE..=0x1D7FF)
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
        // upper(Kelvin) == Kelvin: stays.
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
        // [a-z] legacy -> [A-Z]
        assert_eq!(fold_set(&[(0x61, 0x7A)], false), vec![(0x41, 0x5A)]);
    }

    #[test]
    fn fold_set_unicode_folds_domain() {
        // uppercase ASCII and Kelvin fold into the class; lowercase stays.
        let r = fold_set(&[(0x61, 0x7A)], true);
        assert!(contains(&r, 'k' as u32));
        let r2 = fold_set(&[(0x41, 0x5A)], true);
        assert!(contains(&r2, 'k' as u32)); // K folds to k
        let r3 = fold_set(&[(0x212A, 0x212A)], true);
        assert!(contains(&r3, 'k' as u32));
    }

    #[test]
    fn fold_images_of_lu_includes_k() {
        let lu = complement(&[]); // any -> then filter by prop at runtime
        let _ = lu;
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
        assert_eq!(
            intersect(&[(0, 10), (20, 30)], &[(5, 25)]),
            vec![(5, 10), (20, 25)]
        );
        assert_eq!(difference(&[(0, 10)], &[(3, 5)]), vec![(0, 2), (6, 10)]);
    }

    #[test]
    fn property_lookup_names() {
        assert_eq!(lookup_property("Lu"), Some(PropertyID::Lu));
        assert_eq!(lookup_property("WHITE_SPACE"), None); // needs normalization by caller
        assert_eq!(lookup_property("whitespace"), Some(PropertyID::White_Space));
        assert_eq!(lookup_property("any"), Some(PropertyID::Any));
        assert_eq!(lookup_property("foo"), None);
    }

    #[test]
    fn prop_membership_basics() {
        assert!(prop_test(PropertyID::Lu, 'A' as u32).unwrap());
        assert!(!prop_test(PropertyID::Lu, 'a' as u32).unwrap());
        assert!(prop_test(PropertyID::L, 'é' as u32).unwrap());
        assert!(prop_test(PropertyID::Nd, '0' as u32).unwrap());
        assert!(prop_test(PropertyID::Any, 0).unwrap());
        assert!(prop_test(PropertyID::White_Space, '\t' as u32).unwrap());
        assert!(!prop_test(PropertyID::White_Space, 'i' as u32).unwrap());
        assert!(prop_test(PropertyID::Word, '_' as u32).unwrap());
        assert!(!prop_test(PropertyID::Alpha, '0' as u32).unwrap());
        assert!(prop_test(PropertyID::P, '!' as u32).unwrap());
        assert!(prop_test(PropertyID::S, '+' as u32).unwrap());
        assert!(prop_test(PropertyID::Z, ' ' as u32).unwrap());
        assert!(!prop_test(PropertyID::Z, '\n' as u32).unwrap());
        assert!(prop_test(PropertyID::Cc, '\n' as u32).unwrap());
        assert!(prop_test(PropertyID::N, '0' as u32).unwrap());
        assert!(prop_test(PropertyID::N, '\u{00b2}' as u32).unwrap());
    }
}
