//! Tree-walking evaluator (filled by the evaluator workstream).

use crate::ast::{Expr, Stmt};
use crate::context::Context;
use crate::error::JsResult;
use crate::object::{FnBody, JSObject};
use crate::runtime::{Environment, ExecCtx};
use crate::value::JSValue;
use std::rc::Rc;

pub fn eval_stmt(_cx: &mut Context, _ec: &mut ExecCtx, _st: &Stmt) -> JsResult<JSValue> {
    Ok(JSValue::Undefined)
}

pub fn eval_expr(_cx: &mut Context, _ec: &mut ExecCtx, _e: &Expr) -> JsResult<JSValue> {
    Ok(JSValue::Undefined)
}

pub fn eval_function(
    _cx: &mut Context,
    _func: JSObject,
    _this: JSValue,
    _args: &[JSValue],
    _env: Option<Rc<Environment>>,
    _body: &Rc<FnBody>,
) -> JsResult<JSValue> {
    Ok(JSValue::Undefined)
}
