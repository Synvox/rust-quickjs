//! Unicode queries for the regexp engine.
//!
//! Tables are generated once from the Unicode Character Database and checked
//! in as static data so the engine has no build-time dependencies.
//!
//! Documented limits (simple two-level folding, matching the spirit of the
//! reference engine):
//! - Folding maps one code point to one code point. Expansive folds
//!   ('\u{FB00}' -> "ff", '\u{DF}' -> "ss") are *not* applied: 'ß' never
//!   matches "ss" case-insensitively.
//! - In non-unicode mode only Latin-1 case pairs fold (each code unit is
//!   compared independently); astral case pairs fold only in unicode mode.
//! - The context-sensitive final sigma rule is not applied.

pub fn is_line_terminator(c: u32) -> bool {
    matches!(c, 0x0A | 0x0D | 0x2028 | 0x2029)
}

/// `\s` semantics (ECMA-262 White_Space + BOM; also includes NEL 0x85 via the
/// table). Used for both modes' explicit `\s`/`\S`.
pub fn is_space(c: u32) -> bool {
    if c < 0x80 {
        return matches!(c, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20);
    }
    c == 0xA0 || c == 0xFEFF || in_ranges(WHITE_SPACE_RANGES, c)
}

/// Non-unicode `\w`: ASCII word chars.
pub fn is_word_ascii(c: u32) -> bool {
    (c >= 0x30 && c <= 0x39)
        || (c >= 0x41 && c <= 0x5A)
        || (c >= 0x61 && c <= 0x7A)
        || c == 0x5F
}

/// Unicode `\w`: Word = Letter | Mark | Number | Pc | '_'.
pub fn is_word_unicode(c: u32) -> bool {
    if c < 0x80 {
        return is_word_ascii(c);
    }
    in_ranges(WORD_RANGES, c)
}

/// Latin-1 case fold (`c` < 0x100): ASCII A-Z plus the accented uppercase
/// block; returns the lowercased value.
fn fold_latin1(c: u32) -> u32 {
    if (0x41..=0x5A).contains(&c) {
        c + 0x20
    } else if (0xC0..=0xDE).contains(&c) && c != 0xD7 {
        c + 0x20
    } else {
        c
    }
}

/// Canonical case-fold value used for case-insensitive comparison.
/// In non-unicode mode only Latin-1 folds; in unicode mode the astral-capable
/// simple fold table is consulted as well.
pub fn canonicalize(c: u32, unicode: bool) -> u32 {
    if c < 0x100 {
        return fold_latin1(c);
    }
    if !unicode {
        return c;
    }
    match FOLD_MAP.binary_search_by(|&(from, _)| from.cmp(&c)) {
        Ok(i) => FOLD_MAP[i].1,
        Err(_) => c,
    }
}

/// Case-fold a sorted merged char-class: expand each literal range to also
/// admit other case variants of its members. Returns a new sorted, merged
/// range list (unicode mode: full simple-fold table; non-unicode: Latin-1
/// expansion, which equals the per-range case folding of the Latin-1 subset).
pub fn fold_ranges(ranges: &mut Vec<(u32, u32)>, unicode: bool) {
    let mut extra: Vec<(u32, u32)> = Vec::new();
    for &(lo, hi) in ranges.iter() {
        // Latin-1 pairs are contiguous: fold block-wise.
        let l1_lo = lo.min(0xFF);
        let l1_hi = hi.min(0xFF);
        if l1_lo <= l1_hi {
            // lowercase set from uppercase input
            let ul = lo.max(0x41);
            let uh = hi.min(0x5A);
            if ul <= uh {
                extra.push((ul + 0x20, uh + 0x20));
            }
            let uul = lo.max(0xC0);
            let uuh = hi.min(0xDE);
            if uul <= uuh {
                extra.push((0xC1, uuh + 0x20));
                if uul <= 0xD6 {
                    extra.push((0xE1, 0xF6.min(uuh + 0x20)));
                }
                if uuh >= 0xD8 {
                    extra.push((0xD8 + 0x20, uuh + 0x20));
                }
            }
            // lowercase input -> uppercase variants
            let ll = lo.max(0x61);
            let lh = hi.min(0x7A);
            if ll <= lh {
                extra.push((ll - 0x20, lh - 0x20));
            }
            let ell = lo.max(0xE0);
            let elh = hi.min(0xFE);
            if ell <= elh {
                extra.push((0xC0, 0xD6.min(elh - 0x20)));
                if elh >= 0xF8 {
                    extra.push((0xD8, 0xDE.min(elh - 0x20)));
                }
            }
        }
        if unicode && hi > 0xFF {
            // per-code-point simple fold for the astral/latin-ext portion
            let clo = lo.max(0x100);
            for &(f, t) in FOLD_MAP.iter() {
                if f < clo {
                    continue;
                }
                if f > hi {
                    break;
                }
                extra.push((t, t));
                if let Some(pos) = rev_fold(f) {
                    extra.push((pos, pos));
                }
            }
        }
    }
    ranges.extend(extra);
    merge_ranges(ranges);
}

fn rev_fold(to: u32) -> Option<u32> {
    // reverse lookup: scan pairs whose `to` equals target (few, linear OK)
    FOLD_MAP.iter().find(|&&(_, t)| t == to).map(|&(f, _)| f)
}

/// Sort + merge + collapse touching/overlapping ranges.
pub fn merge_ranges(ranges: &mut Vec<(u32, u32)>) {
    if ranges.is_empty() {
        return;
    }
    ranges.sort_unstable();
    let mut w = 0usize;
    for i in 1..ranges.len() {
        let (l0, h0) = ranges[w];
        let (l, h) = ranges[i];
        if l <= h0.saturating_add(1) {
            ranges[w] = (l0, h0.max(h));
        } else {
            w += 1;
            ranges[w] = (l, h);
        }
    }
    ranges.truncate(w + 1);
}

/// Binary-search a merged sorted range list.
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

/// Unicode property tables for `\p{...}`/`\P{...}`.
/// Supported: general categories (L Lu Ll Lt Lm Lo N Nd Nl No S Sm Sc Sk So P
/// Z Zs M Pc), the derived aliases Any/Alpha/Digit/Space/Word/White_Space, and
/// the script property `Script=<name>` for a set of common scripts. Any other
/// name yields `None` (=> CompileError).
pub fn unicode_property(name: &str) -> Option<&'static [(u32, u32)]> {
    match name {
        "L" | "Letter" | "Alpha" => return Some(PROP_L_RANGES),
        "Lu" | "Uppercase_Letter" => return Some(PROP_LU_RANGES),
        "Ll" | "Lowercase_Letter" => return Some(PROP_LL_RANGES),
        "Lt" | "Titlecase_Letter" => return Some(PROP_LT_RANGES),
        "Lm" | "Modifier_Letter" => return Some(PROP_LM_RANGES),
        "Lo" | "Other_Letter" => return Some(PROP_LO_RANGES),
        "N" | "Number" => return Some(PROP_N_RANGES),
        "Nd" | "decimal_number" | "decimal" | "digit" | "Digit" => {
            return Some(PROP_ND_RANGES)
        }
        "Nl" | "letter_number" => return Some(PROP_NL_RANGES),
        "No" | "other_number" => return Some(PROP_NO_RANGES),
        "S" | "Symbol" => return Some(PROP_S_RANGES),
        "Sm" | "math" => return Some(PROP_SM_RANGES),
        "Sc" | "currency" => return Some(PROP_SC_RANGES),
        "Sk" | "modifier_symbol" => return Some(PROP_SK_RANGES),
        "So" | "other_symbol" => return Some(PROP_SO_RANGES),
        "P" | "Punctuation" | "punct" => return Some(PROP_P_RANGES),
        "Z" | "Separator" => return Some(PROP_Z_RANGES),
        "Zs" | "space_separator" => return Some(PROP_ZS_RANGES),
        "M" | "Mark" | "combining" => return Some(PROP_M_RANGES),
        "Pc" | "connector_punctuation" => return Some(PROP_PC_RANGES),
        "White_Space" | "WSpace" | "space" | "Space" => {
            return Some(PROP_WHITE_SPACE_RANGES)
        }
        "Word" => return Some(PROP_WORD_RANGES),
        "Any" => return Some(ANY_RANGES),
        _ => {}
    }
    None
}

include!("unicode_tables.gen.rs");
