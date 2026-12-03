//! Errors: thrown JS values, control-flow signals, engine result type.

use crate::runtime::Flow;
use crate::value::{JSValue, JsStr};
use std::fmt;

/// A thrown JS value (`throw <anything>`).
#[derive(Clone, Debug)]
pub struct Thrown(pub JSValue);

/// Engine error. JS-level throws are `Throw`; builtins may raise typed
/// variants which the CLI/eval boundary converts to real Error objects.
#[derive(Debug, Clone)]
pub enum JsError {
    /// control-flow signal internal to the evaluator
    Flow(Flow),
    /// `throw v`
    Throw(Thrown),
    /// raised as `new TypeError(msg)` at the boundary
    Type(String),
    Range(String),
    Reference(String, crate::ast::Loc),
    Syntax(String, crate::ast::Loc),
    /// stack-overflow guard
    StackOverflow,
    OutOfMemory,
}

pub type JsResult<T> = Result<T, JsError>;

impl JsError {
    #[inline]
    pub fn type_err(msg: impl Into<String>) -> JsError {
        JsError::Type(msg.into())
    }

    #[inline]
    pub fn range_err(msg: impl Into<String>) -> JsError {
        JsError::Range(msg.into())
    }

    #[inline]
    pub fn reference_err(msg: impl Into<String>) -> JsError {
        JsError::Reference(msg.into(), crate::ast::Loc::UNKNOWN)
    }

    /// `ReferenceError` pinned to the referencing token's position (the stack
    /// row for an undefined-global must carry that column).
    #[inline]
    pub fn reference_err_at(msg: impl Into<String>, loc: crate::ast::Loc) -> JsError {
        JsError::Reference(msg.into(), loc)
    }

    #[inline]
    pub fn syntax(msg: impl Into<String>, loc: crate::ast::Loc) -> JsError {
        JsError::Syntax(msg.into(), loc)
    }

    #[inline]
    pub fn throw(v: JSValue) -> JsError {
        JsError::Throw(Thrown(v))
    }

    /// Pin the referencing token's position onto a `ReferenceError` (typed
    /// engine errors raised deep in scope lookup gain their stack row from
    /// this at promotion time). Other kinds keep their own position.
    #[inline]
    pub fn with_loc(self, loc: crate::ast::Loc) -> JsError {
        match self {
            JsError::Reference(m, _) => JsError::Reference(m, loc),
            other => other,
        }
    }

    /// The value an uncaught error surfaces (typed kinds become strings here;
    /// `Context`-aware upgrade to error objects happens at `eval_program`).
    pub fn thrown_value(&self) -> JSValue {
        match self {
            JsError::Throw(t) => t.0.clone(),
            JsError::Type(m)
            | JsError::Range(m)
            | JsError::Reference(m, _)
            | JsError::Syntax(m, _) => JSValue::Str(JsStr::new(std::rc::Rc::from(m.as_str()))),
            JsError::StackOverflow => JSValue::Str(JsStr::new(std::rc::Rc::from("Maximum call stack size exceeded"))),
            JsError::OutOfMemory => JSValue::Str(JsStr::new(std::rc::Rc::from("out of memory"))),
            JsError::Flow(_) => JSValue::Undefined,
        }
    }

    /// The position pinned to a typed engine error: the offending token of a
    /// `SyntaxError`, the referencing site of a `ReferenceError`. `None` when
    /// the site is unknown (`Loc::UNKNOWN`).
    #[inline]
    pub fn loc(&self) -> Option<crate::ast::Loc> {
        match self {
            JsError::Syntax(_, l) | JsError::Reference(_, l) if l.line != 0 || l.col != 0 => Some(*l),
            _ => None,
        }
    }

    /// (kind, message) for CLI formatting / error-object upgrade.
    pub fn kind_message(&self) -> Option<(&'static str, String)> {
        match self {
            JsError::Type(m) => Some(("TypeError", m.clone())),
            JsError::Range(m) => Some(("RangeError", m.clone())),
            JsError::Reference(m, _) => Some(("ReferenceError", m.clone())),
            JsError::Syntax(m, _) => Some(("SyntaxError", m.clone())),
            JsError::StackOverflow => Some(("RangeError", "Maximum call stack size exceeded".to_string())),
            JsError::OutOfMemory => Some(("InternalError", "out of memory".to_string())),
            _ => None,
        }
    }
}

impl fmt::Display for JsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsError::Syntax(m, loc) => write!(f, "SyntaxError: {m} ({}:{})", loc.line, loc.col),
            JsError::Type(m) => write!(f, "TypeError: {m}"),
            JsError::Range(m) => write!(f, "RangeError: {m}"),
            JsError::Reference(m, _) => write!(f, "ReferenceError: {m}"),
            JsError::StackOverflow => write!(f, "RangeError: Maximum call stack size exceeded"),
            JsError::OutOfMemory => write!(f, "InternalError: out of memory"),
            JsError::Throw(t) => match &t.0 {
                JSValue::Str(s) => write!(f, "Uncaught {s}"),
                v => {
                    let s = format!("{:?}", v);
                    write!(f, "Uncaught {s}")
                }
            },
            JsError::Flow(flow) => write!(f, "uncontrolled flow: {flow:?}"),
        }
    }
}

impl From<Thrown> for JsError {
    fn from(t: Thrown) -> Self {
        JsError::Throw(t)
    }
}

impl From<JSValue> for JsError {
    fn from(v: JSValue) -> Self {
        JsError::Throw(Thrown(v))
    }
}
