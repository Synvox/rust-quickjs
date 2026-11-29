//! Regexp engine — being rebuilt by the regexp workstream; placeholder API
//! (compile always reports unsupported) keeps the crate linkable meanwhile.

use std::fmt;

#[derive(Clone, Debug)]
pub struct LreFlags {
    pub ignore_case: bool,
    pub global: bool,
    pub multiline: bool,
    pub sticky: bool,
    pub unicode: bool,
    pub unicode_sets: bool,
    pub dot_all: bool,
}

impl LreFlags {
    pub fn parse(flags: &str) -> LreFlags {
        LreFlags {
            ignore_case: flags.contains('i'),
            global: flags.contains('g'),
            multiline: flags.contains('m'),
            sticky: flags.contains('y'),
            unicode: flags.contains('u'),
            unicode_sets: flags.contains('v'),
            dot_all: flags.contains('s'),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompileError {
    pub message: String,
    pub offset_chars: usize,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "syntax error at offset {}: {}", self.offset_chars, self.message)
    }
}

impl std::error::Error for CompileError {}

#[derive(Clone, Copy, Debug)]
pub struct Capture {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug)]
pub struct MatchInfo {
    pub caps: Vec<Option<Capture>>,
}

#[derive(Clone, Debug)]
pub struct RegExpData;

impl RegExpData {
    pub fn compile(_pattern: &str, _flags: LreFlags) -> Result<RegExpData, CompileError> {
        Err(CompileError { message: "regexp engine loading".into(), offset_chars: 0 })
    }
    pub fn execute(&self, _input: &[u16], _start: usize) -> Option<MatchInfo> {
        None
    }
    pub fn capture_count(&self) -> usize {
        0
    }
    pub fn group_name(&self, _idx: usize) -> Option<&str> {
        None
    }
    pub fn group_index(&self, _name: &str) -> Option<usize> {
        None
    }
}

pub fn compile(pattern: &str, flags: LreFlags) -> Result<RegExpData, CompileError> {
    RegExpData::compile(pattern, flags)
}

pub fn utf16_of(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

pub fn str_of(v: &[u16]) -> String {
    String::from_utf16_lossy(v)
}
