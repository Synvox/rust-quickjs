//! Parser: source -> AST. Real implementation by the parser workstream.

use crate::ast::{Block, FunctionScope, Program, Stmt};
use crate::context::Context;
use crate::error::JsResult;
use std::rc::Rc;

/// Parse a whole script (sloppy mode) into a Program.
pub fn parse_script(_cx: &mut Context, _src: &str) -> JsResult<Program> {
    Ok(Program {
        stmts: Vec::<Stmt>::new(),
        scope: Rc::new(FunctionScope { vars: Vec::new(), is_strict: false, has_with: false, param_count: 0 }),
        strict: false,
        imports: Vec::new(),
        exports: Vec::new(),
    })
}

/// Parse a single block (used by eval()).
pub fn parse_block(_cx: &mut Context, _src: &str) -> JsResult<Block> {
    let _ = JsError_unused();
    Ok(Block { stmts: Vec::new(), loc: crate::ast::Loc::UNKNOWN })
}

#[allow(non_snake_case)]
fn JsError_unused() {}
