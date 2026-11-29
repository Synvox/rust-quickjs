//! A pure-Rust JavaScript engine, clean-room port of the QuickJS architecture.
//!
//! Layering (bottom-up):
//!   value        tagged JS values, atoms, symbols, conversions
//!   property     property keys, slots, descriptors, insertion-ordered map
//!   object       object model: ordinary + exotic objects, prototype chain ops
//!   error        thrown values, error object payload
//!   number       f64 <-> decimal per ECMAScript
//!   context      realm state: atom interner, intrinsics registry, microtask queue
//!   token/lexer  token stream
//!   ast/parser   program -> AST
//!   runtime      environments, invocation, iteration, tree-walking evaluator
//!   regexp       standalone regexp compiler + VM
//!   builtins     global object and standard library

pub mod ast;
pub mod builtins;
pub mod context;
pub mod error;
pub mod lexer;
pub mod number;
pub mod object;
pub mod parser;
pub mod property;
pub mod regexp;
pub mod runtime;
pub mod token;
pub mod value;

pub use context::Context;
pub use error::{JsError, JsResult};
pub use value::{Atom, JSValue};

/// Evaluate a script in a fresh realm. Convenience entry point.
pub fn eval_source(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    runtime::eval_script(cx, src, filename)
}
