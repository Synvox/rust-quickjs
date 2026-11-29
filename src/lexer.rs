//! Lexer. Real implementation by the lexer/parser workstream; see token.rs
//! for the token contract.

use crate::error::{JsError, JsResult};
use crate::token::{Keyword, Token, TokenKind};
use crate::ast::Loc;
use crate::value::Atom;

/// Tokenize a full source into tokens (contract used by the parser).
pub fn tokenize(_src: &str) -> JsResult<Vec<Token>> {
    // parser workstream replaces this
    Ok(vec![])
}

pub fn keyword_of(s: &str) -> Option<Keyword> {
    Keyword::from_ident(s)
}

#[allow(dead_code)]
fn _loc() -> Loc {
    Loc::UNKNOWN
}

#[allow(dead_code)]
fn _tk() -> TokenKind {
    TokenKind::EOF
}

#[allow(dead_code)]
fn _at(a: Atom) -> Atom {
    a
}

pub use crate::token::BinOpTok;
