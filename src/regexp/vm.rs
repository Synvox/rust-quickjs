//! Explicit-stack backtracking VM + lookaround runner.
//!
//! Execution is fully iterative: every choice point (alternation, counted
//! loop, lookaround) pushes a frame; on failure the topmost live frame is
//! resumed. A global step budget bounds pathological backtracking (ReDoS),
//! and quantified empty atoms carry an advance guard so loops cannot spin.

use super::flat::*;
use super::unicode::*;
use super::{Capture, MatchInfo};

/// Frame kinds on the backtrack stack.
const F_ALT: u8 = 0;
const F_LOOP: u8 = 1;
const F_LOOK: u8 = 2;
const F_GUARD: u8 = 3;
const F_NEG: u8 = 4;

#[derive(Clone, Copy)]
struct Frame {
    kind: u8,
    x: u32,
    y: u32,
    z: u32,
    pos: u32,
    alt_idx: u32,
}

#[derive(Clone, Copy)]
enum Ev {
    Alt,
    Look,
    Loop,
}

pub struct Runner<'a> {
    p: &'a Prog,
    s: &'a [u16],
    pos: usize,
    pc: usize,
    caps: Vec<i64>,
    undo: Vec<(u8, i64)>,
    fr: Vec<Frame>,
    st: Vec<Ev>,
    steps: u64,
}

impl<'a> Runner<'a> {
    pub fn new<'b>(p: &'b Prog, s: &'b [u16]) -> Runner<'b>
    where
        'a: 'b,
    {
        let total = 2 * p.capture_count + 2 * (p.reg_count as usize);
        Runner {
            p,
            s,
            pos: 0,
            pc: 0,
            caps: vec![UNSET64; total],
            undo: Vec::new(),
            fr: Vec::new(),
            st: Vec::new(),
            steps: 0,
        }
    }

    #[inline]
    fn at_end(&self) -> bool {
        self.pos >= self.s.len()
    }

    #[inline]
    fn peek_cp(&self) -> Option<u32> {
        let u = *self.s.get(self.pos)?;
        if self.p.unicode && (0xD800..0xDC00).contains(&u) {
            if let Some(&l) = self.s.get(self.pos + 1) {
                if (0xDC00..0xE000).contains(&l) {
                    return Some(0x10000 + (((u - 0xD800) as u32) << 10) + (l - 0xDC00) as u32);
                }
            }
        }
        Some(u as u32)
    }

    #[inline]
    fn prev_cp(&self) -> Option<u32> {
        if self.pos == 0 {
            return None;
        }
        let u = self.s[self.pos - 1];
        if self.p.unicode && (0xDC00..0xE000).contains(&u) && self.pos >= 2 {
            let h = self.s[self.pos - 2];
            if (0xD800..0xDC00).contains(&h) {
                return Some(0x10000 + (((h - 0xD800) as u32) << 10) + (u - 0xDC00) as u32);
            }
        }
        Some(u as u32)
    }

    #[inline]
    fn save(&mut self, slot: usize, v: i64) {
        self.undo.push((slot as u8, self.caps[slot]));
        self.caps[slot] = v;
    }

    #[inline]
    fn restore(&mut self) {
        while self.undo.len() > self.frame_mark() {
            let (slot, v) = self.undo.pop().unwrap();
            self.caps[slot as usize] = v;
        }
    }

    #[inline]
    fn frame_mark(&self) -> usize {
        self.fr.last().map(|f| f.z).unwrap_or(0)
    }

    /// Current resume target.
    fn resume_target(&mut self) -> Option<u32> {
        let f = self.fr.last_mut()?;
        match f.kind {
            F_ALT => Some(f.y),
            F_LOOP => {
                if self.caps[f.x as usize] > 0 {
                    self.pc_of_loop_take(f)
                } else {
                    // exhausted loop frame: drop, keep position.
                    self.fr.pop();
                    self.st.pop();
                    Some(self.pc_of(f.alt_idx))
                }
            }
            F_GUARD => Some(f.y),
            F_LOOK | F_NEG => None,
        }
    }

    #[inline]
    fn pc_of(&self, idx: u32) -> u32 {
        idx
    }

    fn pc_of_loop_take(&mut self, f: &mut Frame) -> Option<u32> {
        let cnt = &mut self.caps[f.x as usize];
        *cnt -= 1;
        Some(f.y)
    }

    /// Backtrack: resume last resumable frame or fail.
    fn backtrack(&mut self) -> bool {
        loop {
            if self.fr.is_empty() {
                return false;
            }
            let mut f = self.fr.pop().unwrap();
            self.st.pop();
            // undo capture writes made after the frame was created
            while self.undo.len() > f.z as usize {
                let (slot, v) = self.undo.pop().unwrap();
                self.caps[slot as usize] = v;
            }
            match f.kind {
                F_ALT => {
                    self.pos = f.pos as usize;
                    self.pc = f.y as usize;
                    return true;
                }
                F_LOOP => {
                    // alt was exhausted: resume its saved alternative target.
                    let cnt = self.caps[f.x as usize];
                    if cnt > 0 {
                        self.caps[f.x as usize] = cnt - 1;
                        self.pos = f.pos as usize;
                        self.pc = f.y as usize;
                        return true;
                    } else {
                        // exhausted: continue with the frame underneath
                        continue;
                    }
                }
                F_GUARD => {
                    if self.pos != f.pos as usize {
                        self.pc = f.y as usize;
                        return true;
                    }
                    continue;
                }
                F_LOOK => {
                    // body ended (positive): alt2 == pos => fail outer.
                    self.pos = f.pos as usize;
                    self.pc = f.alt_idx as usize; // the Look instruction: retry
                    continue;
                }
                F_NEG => {
                    // body ended (negative): body matched => outer fails.
                    self.pos = f.pos as usize;
                    continue;
                }
            }
        }
    }

    pub fn run(&mut self) -> Option<MatchInfo> {
        loop {
            self.steps += 1;
            if self.steps > STEP_BUDGET {
                return None;
            }
            let inst = self.p.code.get(self.pc)?;
            match inst.op {
                Op::Char => {
                    let c = inst.a;
                    match self.peek_cp() {
                        Some(cp) if cp == c => {
                            self.pc = inst.next;
                        }
                        Some(cp) if cp == canon(c, self.p.unicode) && inst.b != 0 => {
                            self.pc = inst.next;
                        }
                        _ => {
                            if !self.backtrack() {
                                return None;
                            }
                        }
                    }
                }
                Op::Unit => {
                    let u = inst.a;
                    match self.peek_cp() {
                        Some(cp) if cp == u => {
                            self.pc = inst.next;
                        }
                        Some(cp) if cp == canon(u, self.p.unicode) && inst.b != 0 => {
                            self.pc = inst.next;
                        }
                        _ => {
                            if !self.backtrack() {
                                return None;
                            }
                        }
                    }
                }
                Op::Range => {
                    let lo = inst.a as usize;
                    let rng = &self.p.chars[lo..lo + inst.b as usize];
                    let c = match self.peek_cp() {
                        Some(c) => c,
                        None => {
                            if !self.backtrack() {
                                return None;
                            }
                            continue;
                        }
                    };
                    let hit = if inst.b != 0 && inst.y != 0 {
                        // ci variant
                        in_ci_ranges(rng, c, self.p.unicode)
                    } else {
                        in_ranges(rng, c)
                    };
                    let m = if inst.y != 0 { !hit } else { hit };
                    if m {
                        self.pc = inst.next;
                    } else if !self.backtrack() {
                        return None;
                    }
                }
                Op::Dot => {
                    match self.peek_cp() {
                        Some(c) if !is_line_terminator(c) => self.pc = inst.next,
                        Some(_) => {
                            if !self.backtrack() {
                                return None;
                            }
                        }
                        None => {
                            if !self.backtrack() {
                                return None;
                            }
                        }
                    }
                }
                Op::Any => {
                    if self.at_end() {
                        if !self.backtrack() {
                            return None;
                        }
                    } else {
                        self.pc = inst.next;
                    }
                }
                Op::Space | Op::NotSpace | Op::Word | Op::NotWord => {
                    let c = match self.peek_cp() {
                        Some(c) => c,
                        None => {
                            if !self.backtrack() {
                                return None;
                            }
                            continue;
                        }
                    };
                    let hit = match inst.op {
                        Op::Space | Op::NotSpace => is_space(c),
                        _ => {
                            if self.p.unicode {
                                is_word_unicode(c)
                            } else {
                                is_word_ascii(c)
                            }
                        }
                    };
                    let neg = matches!(inst.op, Op::NotSpace | Op::NotWord);
                    if hit != neg {
                        self.pc = inst.next;
                    } else if !self.backtrack() {
                        return None;
                    }
                }
                Op::Bol => {
                    let m = inst.a != 0;
                    let ok = if self.pos == 0 {
                        true
                    } else if m {
                        is_line_terminator(self.prev_cp().unwrap_or(0))
                    } else {
                        false
                    };
                    if ok {
                        self.pc = inst.next;
                    } else if !self.backtrack() {
                        return None;
                    }
                }
                Op::Eol => {
                    let m = inst.a != 0;
                    let ok = if self.at_end() {
                        true
                    } else if m {
                        is_line_terminator(self.peek_cp().unwrap_or(0))
                    } else {
                        false
                    };
                    if ok {
                        self.pc = inst.next;
                    } else if !self.backtrack() {
                        return None;
                    }
                }
                Op::WordB => {
                    let neg = inst.a != 0;
                    let p = self.prev_cp().map(word_bit).unwrap_or(false);
                    let c = self.peek_cp().map(word_bit).unwrap_or(false);
                    if (p ^ c) != neg {
                        self.pc = inst.next;
                    } else if !self.backtrack() {
                        return None;
                    }
                }
                Op::Save => {
                    let n = inst.a as usize;
                    self.save(2 * n, self.pos as i64);
                    self.pc = inst.next;
                }
                Op::Clear => {
                    let n = inst.a as usize;
                    self.save(2 * n, UNSET64);
                    self.save(2 * n + 1, UNSET64);
                    self.pc = inst.next;
                }
                Op::Jump => {
                    self.pc = inst.x as usize;
                }
                Op::Alt => {
                    // first branch preferred, then `x`, then `next`.
                    self.st.push(Ev::Alt);
                    self.fr.push(Frame {
                        kind: F_ALT,
                        x: inst.x,
                        y: inst.next,
                        z: self.undo.len() as u32,
                        pos: self.pos as u32,
                        alt_idx: self.pc as u32,
                    });
                    self.pc = inst.a_or(inst.x);
                }
                Op::Loop => {
                    let slot = 2 * self.p.capture_count + inst.a as usize;
                    let cnt = self.caps[slot];
                    if cnt > inst.x as i64 {
                        self.caps[slot] = cnt - 1;
                        self.pc = inst.y;
                    } else {
                        if cnt > 0 {
                            // exhausted count: take alternative exit
                            self.caps[slot] = cnt;
                        }
                        self.st.push(Ev::Loop);
                        self.fr.push(Frame {
                            kind: F_LOOP,
                            x: slot as u32,
                            y: inst.next,
                            z: self.undo.len() as u32,
                            pos: self.pos as u32,
                            alt_idx: self.pc as u32,
                        });
                        // exit the loop
                        self.pc = inst.y;
                    }
                }
                Op::Look => {
                    self.st.push(Ev::Look);
                    self.fr.push(Frame {
                        kind: F_LOOK,
                        x: inst.a,
                        y: inst.x,
                        z: self.undo.len() as u32,
                        pos: self.pos as u32,
                        alt_idx: inst.y,
                    });
                    self.pc = inst.x;
                }
                Op::Backref => {
                    let n = inst.a as usize;
                    let st = self.caps[2 * n];
                    let en = self.caps[2 * n + 1];
                    if st == UNSET64 || en == UNSET64 {
                        if !self.backtrack() {
                            return None;
                        }
                        continue;
                    }
                    if !self.ref_match(st as usize, en as usize, inst.b != 0) {
                        if !self.backtrack() {
                            return None;
                        }
                    } else {
                        self.pc = inst.next;
                    }
                }
                Op::Match => {
                    return Some(self.finish());
                }
                Op::SetReg => {
                    let slot = 2 * self.p.capture_count + 2 * inst.a as usize;
                    self.save(slot, inst.x as i64);
                    self.pc = inst.next;
                }
            }
        }
    }

    fn ref_match(&self, st: usize, en: usize, ci: bool) -> bool {
        let mut i = st;
        let mut j = self.pos;
        while i < en {
            if j >= self.s.len() {
                return false;
            }
            let mut cp1 = self.s[i];
            let mut cp2 = self.s[j];
            if self.p.unicode && (0xD800..0xDC00).contains(&cp1) && i + 1 < en {
                let l = self.s[i + 1];
                if (0xDC00..0xE000).contains(&l) {
                    cp1 = 0x10000 + (((cp1 - 0xD800) as u32) << 10) + (l - 0xDC00) as u32;
                }
            }
            if self.p.unicode && (0xDC00..0xDC00).contains(&cp2) && j + 1 < self.s.len() {
                let l = self.s[j + 1];
                if (0xDC00..0xE000).contains(&l) {
                    cp2 = 0x10000 + (((cp2 - 0xD800) as u32) << 10) + (l - 0xDC00) as u32;
                }
            }
            if ci {
                cp1 = canon(cp1, self.p.unicode);
                cp2 = canon(cp2, self.p.unicode);
            }
            if cp1 != cp2 {
                return false;
            }
            if self.p.unicode && cp1 > 0xFFFF {
                i += 2;
                j += 2;
            } else {
                i += 1;
                j += 1;
            }
        }
        true
    }

    fn finish(&self) -> MatchInfo {
        let mut caps = Vec::with_capacity(self.p.capture_count);
        for i in 0..self.p.capture_count {
            let s = self.caps[2 * i];
            let e = self.caps[2 * i + 1];
            caps.push(if s == UNSET64 || e == UNSET64 {
                None
            } else {
                Some(Capture { start: s as usize, end: e as usize })
            });
        }
        MatchInfo { caps }
    }
}

const UNSET64: i64 = -1;

fn canon(c: u32, unicode: bool) -> u32 {
    canon_fold(c, unicode)
}

fn canon_fold(c: u32, unicode: bool) -> u32 {
    canonicalize(c, unicode)
}

fn in_ci_ranges(r: &[(u32, u32)], c: u32, unicode: bool) -> bool {
    let f = canonicalize(c, unicode);
    in_ranges(r, c) || in_ranges(r, f)
}

fn word_bit(c: u32) -> bool {
    (c >= 0x30 && c <= 0x39)
        || (c >= 0x41 && c <= 0x5A)
        || (c >= 0x61 && c <= 0x7A)
        || c == 0x5F
}
