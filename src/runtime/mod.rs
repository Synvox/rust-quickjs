//! Interpreter runtime: environments, preferred-type hint, control-flow signals,
//! and the tree-walking evaluator entry points.

use crate::ast::{AssignTarget, Expr, Program, Stmt, VarKind};
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{FnBody, JSObject};
use crate::value::{Atom, JSValue};
use std::cell::RefCell;
use std::rc::Rc;

/// ToPrimitive hint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PreferredType {
    Default,
    Number,
    String,
}

impl PreferredType {
    pub fn as_str(self) -> &'static str {
        match self {
            PreferredType::Default => "default",
            PreferredType::Number => "number",
            PreferredType::String => "string",
        }
    }
}

/// Control-flow signals. The evaluator smuggles these through `Err`; every
/// statement boundary that can absorb them (loops, try, function) catches.
#[derive(Debug, Clone)]
pub enum Flow {
    Break(Option<Atom>),
    Continue(Option<Atom>),
    Return(JSValue),
    /// `throw v` — carried as Flow so loop cleanup (finally) participates.
    Throw(JSValue),
}

impl Flow {
    /// Wrap a thrown JS value.
    pub fn throw(v: JSValue) -> Flow {
        Flow::Throw(v)
    }
}

/// Runtime variable binding.
#[derive(Debug, Clone)]
pub struct VarSlot {
    pub value: JSValue,
    pub kind: SlotKind,
    pub initialized: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    Var,
    Let,
    Const,
    Param,
    Catch,
    /// hoisted function declaration
    FnDecl,
}

/// Lexical environment node (chain).
#[derive(Debug)]
pub struct Environment {
    vars: RefCell<Vec<(Atom, VarSlot)>>,
    pub parent: Option<Rc<Environment>>,
    pub with_obj: Option<JSObject>,
    /// marks the function/global var scope: `var` and hoisted fns land here
    pub is_var_scope: bool,
}

impl Environment {
    pub fn new(parent: Option<Rc<Environment>>, is_var_scope: bool) -> Rc<Environment> {
        Rc::new(Environment { vars: RefCell::new(Vec::new()), parent, with_obj: None, is_var_scope })
    }

    pub fn with_scope(parent: Option<Rc<Environment>>, obj: JSObject) -> Rc<Environment> {
        Rc::new(Environment { vars: RefCell::new(Vec::new()), parent, with_obj: Some(obj), is_var_scope: false })
    }

    /// Define (or re-declare per var/function merge rules).
    pub fn define(&self, name: &Atom, slot: VarSlot) {
        let mut vars = self.vars.borrow_mut();
        if let Some((_, s)) = vars.iter_mut().find(|(n, _)| n == name) {
            // `var` re-declare is a no-op if a let/const already shadowed;
            // function over var replaces value only at hoist stage.
            if s.kind == SlotKind::Const {
                return;
            }
            if slot.kind == SlotKind::Var && s.kind == SlotKind::Let {
                return;
            }
            *s = slot;
            return;
        }
        vars.push((name.clone(), slot));
    }

    pub fn get(&self, cx: &mut Context, name: &Atom) -> JsResult<JSValue> {
        if let Some((_, slot)) = self.vars.borrow().iter().find(|(n, _)| n == name) {
            if !slot.initialized {
                return Err(JsError::Reference(format!("Cannot access '{}' before initialization", name.as_str())));
            }
            return Ok(slot.value.clone());
        }
        if let Some(with) = self.with_obj {
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str()))? {
                return cx.get(JSValue::Object(with), JSValue::from(name.as_str()));
            }
        }
        match &self.parent {
            Some(p) => p.get(cx, name),
            None => {
                // root: global object is the outermost scope
                let g = cx.realm().global;
                let k = JSValue::from(name.as_str());
                if cx.has(JSValue::Object(g), k.clone())? {
                    cx.get(JSValue::Object(g), k)
                } else {
                    Err(JsError::Reference(format!("'{}' is not defined", name.as_str())))
                }
            }
        }
    }

    pub fn has(&self, cx: &mut Context, name: &Atom) -> bool {
        if self.vars.borrow().iter().any(|(n, _)| n == name) {
            return true;
        }
        if let Some(with) = self.with_obj {
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str())).unwrap_or(false) {
                return true;
            }
        }
        match &self.parent {
            Some(p) => p.has(cx, name),
            None => cx.has(JSValue::Object(cx.realm().global), JSValue::from(name.as_str())).unwrap_or(false),
        }
    }

    pub fn set(&self, cx: &mut Context, name: &Atom, v: JSValue, strict: bool) -> JsResult<()> {
        if let Some((_, slot)) = self.vars.borrow_mut().iter_mut().find(|(n, _)| n == name) {
            if !slot.initialized {
                return Err(JsError::Reference(format!("Cannot access '{}' before initialization", name.as_str())));
            }
            if slot.kind == SlotKind::Const {
                return Err(JsError::Reference("Assignment to constant variable.".to_string()));
            }
            slot.value = v;
            return Ok(());
        }
        if let Some(with) = self.with_obj {
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str()))? {
                return cx.set(JSValue::Object(with), JSValue::from(name.as_str()), v, strict);
            }
        }
        match &self.parent {
            Some(p) => p.set(cx, name, v, strict),
            None => {
                if strict {
                    Err(JsError::Reference(format!("'{}' is not defined", name.as_str())))
                } else {
                    let g = cx.realm().global;
                    cx.set(JSValue::Object(g), JSValue::from(name.as_str()), v, false)
                }
            }
        }
    }

    /// Set without creating a global (for `var` binding into existing scope).
    pub fn set_existing(&self, name: &Atom, v: JSValue) -> bool {
        if let Some((_, slot)) = self.vars.borrow_mut().iter_mut().find(|(n, _)| n == name) {
            if !slot.initialized {
                return false;
            }
            slot.value = v;
            return true;
        }
        match &self.parent {
            Some(p) => p.set_existing(name, v),
            None => false,
        }
    }
}

/// Per-invocation execution context.
#[derive(Clone)]
pub struct ExecCtx {
    pub env: Rc<Environment>,
    pub this: JSValue,
    pub new_target: JSValue,
    pub cur_func: Option<JSObject>,
    pub in_strict: bool,
    pub is_generator: bool,
    pub is_async: bool,
    /// active labeled loops (innermost last)
    pub labels: Vec<Option<Atom>>,
}

impl ExecCtx {
    pub fn new(env: Rc<Environment>, this: JSValue) -> ExecCtx {
        ExecCtx { env, this, new_target: JSValue::Undefined, cur_func: None, in_strict: false, is_generator: false, is_async: false, labels: Vec::new() }
    }
}

/// Evaluate a script: parse, hoist, run top-level statements.
pub fn eval_script(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    cx.filename = Rc::from(filename);
    let program = crate::parser::parse_script(cx, src)?;
    eval_program(cx, &program)
}

/// Run an already-parsed program in the global environment.
pub fn eval_program(cx: &mut Context, program: &Program) -> JsResult<JSValue> {
    let env = Environment::new(None, true);
    hoist_var_scope(cx, &program.stmts, &env);
    let mut ec = ExecCtx::new(env, JSValue::Object(cx.realm().global));
    ec.in_strict = program.strict || cx.strict;
    let mut result = JSValue::Undefined;
    for st in &program.stmts {
        match eval_stmt(cx, &mut ec, st) {
            Ok(v) => result = v,
            Err(JsError::Flow(f)) => match f {
                Flow::Return(v) => {
                    result = v;
                    break;
                }
                Flow::Throw(v) => return Err(JsError::Throw(crate::error::Thrown(v))),
                _ => break,
            },
            Err(e) => return Err(e),
        }
    }
    cx.run_jobs()?;
    Ok(result)
}

/// Hoist `var` and function declarations into the nearest var scope.
pub fn hoist_var_scope(cx: &mut Context, stmts: &[Stmt], env: &Rc<Environment>) {
    for st in stmts {
        match st {
            Stmt::Var { decls, kind, .. } => {
                if *kind == VarKind::Var {
                    for d in decls {
                        bind_names(&d.target).iter().for_each(|n| {
                            env.define(n, VarSlot { value: JSValue::Undefined, kind: SlotKind::Var, initialized: true });
                        });
                    }
                }
            }
            Stmt::FunctionDef(f) => {
                if let Some(n) = &f.name {
                    let fv = make_function(cx, f, env.clone());
                    env.define(n, VarSlot { value: fv, kind: SlotKind::FnDecl, initialized: true });
                }
            }
            Stmt::Block(_) | Stmt::If { .. } | Stmt::For(_) | Stmt::While { .. } | Stmt::DoWhile { .. } | Stmt::Labeled { .. } | Stmt::Try { .. } | Stmt::Switch { .. } => {
                // nested blocks have their own let scopes; only var/fn hoist up.
                nested_var_hoist(cx, st, env);
            }
            _ => {}
        }
    }
}

fn nested_var_hoist(cx: &mut Context, st: &Stmt, env: &Rc<Environment>) {
    match st {
        Stmt::Block(b) => hoist_var_scope(cx, &b.stmts, env),
        Stmt::If { then, els, .. } => {
            nested_stmt_hoist(cx, then, env);
            if let Some(e) = els {
                nested_stmt_hoist(cx, e, env);
            }
        }
        Stmt::For(f) => {
            if let Some(crate::ast::ForInit::Var { decls, .. }) = &f.init {
                for d in decls {
                    bind_names(&d.target).iter().for_each(|n| env.define(n, VarSlot { value: JSValue::Undefined, kind: SlotKind::Var, initialized: true }));
                }
            }
            nested_stmt_hoist(cx, &f.body, env);
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => nested_stmt_hoist(cx, body, env),
        Stmt::Try { body, catch, finally, .. } => {
            hoist_var_scope(cx, &body.stmts, env);
            if let Some(c) = catch {
                hoist_var_scope(cx, &c.body.stmts, env);
            }
            if let Some(f) = finally {
                hoist_var_scope(cx, &f.stmts, env);
            }
        }
        Stmt::Switch { cases, .. } => {
            for c in cases {
                hoist_var_scope(cx, &c.body, env);
            }
        }
        _ => {}
    }
}

fn nested_stmt_hoist(cx: &mut Context, st: &Stmt, env: &Rc<Environment>) {
    match st {
        Stmt::Block(b) => hoist_var_scope(cx, &b.stmts, env),
        other => nested_var_hoist(cx, other, env),
    }
}

/// All identifier names bound by an assignment target (incl. destructuring).
pub fn bind_names(t: &AssignTarget) -> Vec<Atom> {
    match t {
        AssignTarget::Ident(a, _) => vec![a.clone()],
        AssignTarget::Member { .. } => vec![],
        AssignTarget::Pattern(p, _) => pattern_names(p),
    }
}

fn pattern_names(p: &crate::ast::Pattern) -> Vec<Atom> {
    use crate::ast::Pattern;
    match p {
        Pattern::Ident(a) => vec![a.clone()],
        Pattern::Array { items, rest } => {
            let mut v = Vec::new();
            for it in items {
                match it {
                    crate::ast::PatternItem::Pat(p) => v.extend(pattern_names(p)),
                    crate::ast::PatternItem::Default { target, .. } => v.extend(pattern_names(target)),
                    crate::ast::PatternItem::Hole => {}
                }
            }
            if let Some(r) = rest {
                v.extend(pattern_names(r));
            }
            v
        }
        Pattern::Object { props, rest } => {
            let mut v = Vec::new();
            for pp in props {
                if let Some(e) = &pp.value {
                    v.extend(expr_names(e));
                } else if let Some(a) = key_atom(&pp.key) {
                    v.push(a.clone());
                }
            }
            if let Some(r) = rest {
                v.extend(pattern_names(r));
            }
            v
        }
    }
}

fn expr_names(e: &Expr) -> Vec<Atom> {
    match e {
        Expr::Ident(a, _) => vec![a.clone()],
        _ => vec![],
    }
}

fn key_atom(k: &crate::ast::PropKey) -> Option<&Atom> {
    match k {
        crate::ast::PropKey::Ident(a) | crate::ast::PropKey::Private(a) => Some(a),
        _ => None,
    }
}

/// Build a JS function value from a parsed definition, in its defining env.
pub fn make_function(cx: &mut Context, def: &crate::ast::FunctionDef, env: Rc<Environment>) -> JSValue {
    let body = FnBody {
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: def.is_arrow,
        is_async: def.is_async,
        is_generator: def.is_generator,
        is_expr_body: def.is_expr_body,
    };

    let arrow_this = if def.is_arrow { Some(env_this_placeholder()) } else { None };
    cx.new_function_js(body, Some(env), def.name.clone(), arrow_this)
}

/// Arrow `this` placeholder: the evaluator passes the defining scope `this`
/// into make_function_with_this in practice.
fn env_this_placeholder() -> JSValue {
    JSValue::Undefined
}

/// Entry for `Context::call_obj` on JS functions.
pub fn eval_function(cx: &mut Context, func: JSObject, this: JSValue, args: &[JSValue], env: Option<Rc<Environment>>, body: &Rc<FnBody>) -> JsResult<JSValue> {
    crate::runtime::eval::eval_function(cx, func, this, args, env, body)
}

/// Evaluate one statement (delegates to runtime::eval).
pub fn eval_stmt(cx: &mut Context, ec: &mut ExecCtx, st: &Stmt) -> JsResult<JSValue> {
    crate::runtime::eval::eval_stmt(cx, ec, st)
}

/// Evaluate one expression (delegates to runtime::eval).
pub fn eval_expr(cx: &mut Context, ec: &mut ExecCtx, e: &Expr) -> JsResult<JSValue> {
    crate::runtime::eval::eval_expr(cx, ec, e)
}

pub mod eval;
pub mod destructure;

impl From<Flow> for JsError {
    fn from(f: Flow) -> JsError {
        JsError::Flow(f)
    }
}
