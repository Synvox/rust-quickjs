//! Unicode queries for the regexp engine.
//!
//! Tables are generated once from the Unicode Character Database / the
//! reference engine's canonicalization tables and checked in as static data,
//! so the engine has no build-time dependencies.
//!
//! Documented limits (simple two-level folding):
//! - Folding maps one code point to one code point. Expansive folds
//!   ('\u{FB00}' -> "ff", '\u{DF}' -> "ss") are not applied: 'ß' never
//!   matches "ss" case-insensitively.
//! - Non-unicode mode folds only Latin-1 pairs; unicode mode folds per the
//!   full simple-fold table (astral included).
//! - The context-sensitive final-sigma rule is not applied.

/// Line terminator set (ECMA-262 LineTerminator).
#[inline]
pub fn is_line_terminator(c: u32) -> bool {
    matches!(c, 0x0A | 0x0D | 0x2028 | 0x2029)
}

/// `\s`: ECMA-262 White_Space (+ NEL, + BOM).
#[inline]
pub fn is_space(c: u32) -> bool {
    if c < 0x80 {
        return matches!(c, 0x09 | 0x0A | 0x0B | 0x0C | 0x0D | 0x20);
    }
    c == 0xA0 || c == 0x1680 || in_ranges(WHITE_SPACE_EXTRA, c)
}

static WHITE_SPACE_EXTRA: [(u32, u32); 12] = [
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
    (0xFEFF, 0xFEFF),
    (0x0085, 0x0085),
    (0x00A0, 0x00A0),
    (0x180E, 0x180E),
    (0x200B, 0x200B),
    (0x200C, 0x200C),
    (0x200D, 0x200D),
];

/// ASCII `\w` (non-unicode mode: ASCII only).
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
    in_ranges(WORD_RANGES, c)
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

/// Canonical case-fold value (lre-compatible): unicode mode consults the
/// full simple-fold table; non-unicode mode only Latin-1.
#[inline]
pub fn canonicalize(c: u32, unicode: bool) -> u32 {
    if c < 0x100 {
        return fold_latin1(c);
    }
    if !unicode {
        return c;
    }
    match CANON_U.binary_search_by(|&(from, _)| from.cmp(&c)) {
        Ok(i) => CANON_U[i].1,
        Err(_) => c,
    }
}

/// Case-fold a merged sorted range list in place: for every canonicalization
/// table entry intersecting the range, add the folded member; then merge.
/// Non-unicode mode: Latin-1 case pairing only.
pub fn canon_fold_ranges(ranges: &mut Vec<(u32, u32)>, unicode: bool) {
    let mut extra: Vec<(u32, u32)> = Vec::new();
    for &(lo, hi) in ranges.iter() {
        if unicode {
            let mut i = match CANON_U.binary_search_by(|&(f, _)| f.cmp(&lo)) {
                Ok(i) => i,
                Err(i) => i,
            };
            while i < CANON_U.len() {
                let (f, t) = CANON_U[i];
                if f > hi {
                    break;
                }
                extra.push((t, t));
                if f > 0xFFFF || t > 0xFFFF {
                    // also add astral reverse partners so either spelling
                    // matches the other
                    extra.push((f.max(0), f));
                }
                i += 1;
            }
            // reverse fold: chars whose canonical form lies inside the range
            for &(f, t) in CANON_U.iter() {
                if t >= lo && t <= hi {
                    extra.push((f, f));
                }
            }
        } else {
            let ll = lo.max(0x41);
            let lh = hi.min(0x5A);
            if ll <= lh {
                extra.push((ll + 0x20, lh + 0x20));
            }
            let ull = lo.max(0xC0);
            let ulh = hi.min(0xDE);
            if ull <= ulh {
                extra.push((0xC1, ulh + 0x20));
            }
            let lll = lo.max(0x61);
            let llh = hi.min(0x7A);
            if lll <= llh {
                extra.push((lll - 0x20, llh - 0x20));
            }
            let ell = lo.max(0xE0);
            let elh = hi.min(0xFE);
            if ell <= elh {
                extra.push((0xC0, elh - 0x20));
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
        if l <= h0 + 1 {
            v[w] = (l0, h0.max(h));
        } else {
            w += 1;
            v[w] = (l, h);
        }
    }
    v.truncate(w + 1);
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
/// Returns `None` for unsupported names (=> CompileError).
pub fn unicode_property(name: &str) -> Option<&'static [(u32, u32)]> {
    // normalize: strip separating '_' and lowercase.
    let norm: String = name
        .chars()
        .filter(|c| *c != '_' && *c != ' ' && *c != '-')
        .flat_map(|c| c.to_lowercase())
        .collect();
    match norm.as_str() {
        "l" | "letter" | "alpha" => return Some(PROP_L_RANGES),
        "lu" | "uppercaseletter" => return Some(PROP_LU_RANGES),
        "ll" | "lowercaseletter" => return Some(PROP_LL_RANGES),
        "lt" | "titlecaseletter" => return Some(PROP_LT_RANGES),
        "lm" | "modifierletter" => return Some(PROP_LM_RANGES),
        "lo" | "otherletter" => return Some(PROP_LO_RANGES),
        "n" | "number" => return Some(PROP_N_RANGES),
        "nd" | "decimalnumber" | "decimal" | "digit" => return Some(PROP_ND_RANGES),
        "nl" | "letternumber" => return Some(PROP_NL_RANGES),
        "no" | "othernumber" => return Some(PROP_NO_RANGES),
        "s" | "symbol" => return Some(PROP_S_RANGES),
        "sm" | "mathsymbol" => return Some(PROP_SM_RANGES),
        "sc" | "currencysymbol" => return Some(PROP_SC_RANGES),
        "sk" | "modifiersymbol" => return Some(PROP_SK_RANGES),
        "so" | "othersymbol" => return Some(PROP_SO_RANGES),
        "p" | "punctuation" | "punct" => return Some(PROP_P_RANGES),
        "z" | "separator" => return Some(PROP_Z_RANGES),
        "zs" | "spaceseparator" => return Some(PROP_ZS_RANGES),
        "m" | "mark" | "combiningmark" => return Some(PROP_M_RANGES),
        "me" | "enclosingmark" => return Some(PROP_ME_RANGES),
        "mn" | "nonspacingmark" => return Some(PROP_MN_RANGES),
        "mc" | "spacingmark" => return Some(PROP_MC_RANGES),
        "pc" | "connectorpunctuation" => return Some(PROP_PC_RANGES),
        "pd" | "dashpunctuation" => return Some(PROP_PD_RANGES),
        "ps" | "openpunctuation" => return Some(PROP_PS_RANGES),
        "pe" | "closepunctuation" => return Some(PROP_PE_RANGES),
        "pi" | "initialpunctuation" => return Some(PROP_PI_RANGES),
        "pf" | "finalpunctuation" => return Some(PROP_PF_RANGES),
        "po" | "otherpunctuation" => return Some(PROP_PO_RANGES),
        "whitespace" | "wspace" | "space" => return Some(PROP_WHITE_SPACE_RANGES),
        "word" => return Some(PROP_WORD_RANGES),
        "any" => return Some(ANY_RANGES),
        _ => {}
    }
    script_property(&norm)
}

/// Unicode script property support (bare `Greek` or `Script=Greek`).
fn script_property(norm: &str) -> Option<&'static [(u32, u32)]> {
    let name = norm.strip_prefix("script=").or_else(|| norm.strip_prefix("sc=")).unwrap_or(norm);
    match name {
        "common" => Some(SCRIPT_COMMON_RANGES),
        "inherited" => Some(SCRIPT_INHERITED_RANGES),
        "latin" => Some(SCRIPT_LATIN_RANGES),
        "greek" => Some(SCRIPT_GREEK_RANGES),
        "cyrillic" => Some(SCRIPT_CYRILLIC_RANGES),
        "armenian" => Some(SCRIPT_ARMENIAN_RANGES),
        "georgian" => Some(SCRIPT_GEORGIAN_RANGES),
        "han" => Some(SCRIPT_HAN_RANGES),
        "hiragana" => Some(SCRIPT_HIRAGANA_RANGES),
        "katakana" => Some(SCRIPT_KATAKANA_RANGES),
        "hangul" => Some(SCRIPT_HANGUL_RANGES),
        "arabic" => Some(SCRIPT_ARABIC_RANGES),
        "hebrew" => Some(SCRIPT_HEBREW_RANGES),
        "thai" => Some(SCRIPT_THAI_RANGES),
        "devanagari" => Some(SCRIPT_DEVANAGARI_RANGES),
        "bengali" => Some(SCRIPT_BENGALI_RANGES),
        "tamil" => Some(SCRIPT_TAMIL_RANGES),
        "telugu" => Some(SCRIPT_TELUGU_RANGES),
        "kannada" => Some(SCRIPT_KANNADA_RANGES),
        "malayalam" => Some(SCRIPT_MALAYALAM_RANGES),
        "thai" => Some(SCRIPT_THAI_RANGES),
        "lao" => Some(SCRIPT_LAO_RANGES),
        "tibetan" => Some(SCRIPT_TIBETAN_RANGES),
        "myanmar" => Some(SCRIPT_MYANMAR_RANGES),
        "georgian" => Some(SCRIPT_GEORGIAN_RANGES),
        "hanguljamo" => Some(SCRIPT_HANGUL_RANGES),
        "ethiopic" => Some(SCRIPT_ETHIOPIC_RANGES),
        "cherokee" => Some(SCRIPT_CHEROKEE_RANGES),
        "syriac" => Some(SCRIPT_SYRIAC_RANGES),
        "arabic" => Some(SCRIPT_ARABIC_RANGES),
        _ => None,
    }
}

/// Split astral ranges into UTF-16 surrogate-unit ranges (non-unicode mode:
/// classes match per code unit, as the reference engine does with its
/// 16-bit buffers).
pub fn split_surrogates(ranges: &mut Vec<(u32, u32)>) {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &(lo, hi) in ranges.iter() {
        let lo_u = lo.min(0xFFFF);
        let hi_u = hi.min(0xFFFF);
        if lo_u <= hi_u {
            out.push((lo_u, hi_u));
        }
        if hi > 0xFFFF {
            let alo = if lo > 0xFFFF { hi_surrogate(lo) } else { 0xD800 };
            let ahi = hi_surrogate(hi);
            out.push((alo, ahi));
            out.push((0xDC00, 0xDC00 + ((hi - 0x10000) & 0x3FF)));
            if alo < ahi {
                // middle: full low surrogate range pairs with interior his
                out.push((0xDC00, 0xDBFF.min(0xDFFF)));
            }
        }
    }
    *ranges = out;
    merge_ranges(ranges);
}

#[inline]
fn hi_surrogate(cp: u32) -> u32 {
    0xD800 + ((cp - 0x10000) >> 10)
}

include!("unicode_tables.rs");
