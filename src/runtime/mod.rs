//! Interpreter runtime: environments, preferred-type hint, control-flow signals,
//! and the tree-walking evaluator entry points.

use crate::ast::{AssignTarget, ExportDecl, Expr, Program, Stmt, VarKind};
use crate::context::Context;
use crate::error::{JsError, JsResult};
use crate::object::{FnBody, JSObject, Prop, PropFlags, PropKey};
use crate::value::{JsStr,Atom, JSValue};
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

/// spec 13.11.1.1 GetBindingValue steps 4-8 / HasBinding steps 4-7: a truthy
/// `with`-scope object's `@@unscopables[name]` blocks the binding; the name
/// then resolves in the outer scope. `@@unscopables` absent or non-object ⇒
/// no blocking (node-pinned truthiness: 0/''/false/null/undefined pass).
fn with_unscoped(cx: &mut Context, with: JSObject, name: &Atom) -> JsResult<bool> {
    let uk = cx.realm().wks.unscopables.clone();
    // getter throws propagate (spec GetBindingValue/HasBinding completions)
    let u = cx.get(JSValue::Object(with), uk)?;
    let u = match u.as_object() {
        Some(o) => o,
        None => return Ok(false),
    };
    let blocked = cx.get(JSValue::Object(u), JSValue::from(name.as_str()))?;
    Ok(Context::to_boolean(blocked))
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
    /// live import bindings: name -> (exporting namespace, exported key);
    /// reads forward at access time (spec live bindings via ns accessors)
    fwd: RefCell<Vec<(Atom, JSValue, Atom)>>,
    pub parent: Option<Rc<Environment>>,
    pub with_obj: Option<JSObject>,
    /// marks the function/global var scope: `var` and hoisted fns land here
    pub is_var_scope: bool,
    /// per-class-evaluation private-name table: `#name` -> a symbol minted
    /// when the OWNING class was evaluated. Methods/constructors close over
    /// the declaring class's env, so `this.#x` resolves through the env
    /// chain (nearest declaration wins) and two evaluations of the same
    /// class source get DISJOINT brands (spec PrivateIdentifier identity)
    privs: RefCell<Vec<(Atom, crate::value::JSValue)>>,
    /// `new.target` legality of direct eval parsed at this frame: TRUE in
    /// a non-arrow function/method frame, inherited by blocks and arrows,
    /// FALSE at module/script top level and under indirect eval
    pub nt_ok: std::cell::Cell<bool>,
    /// the global var scope: `var`/function bindings are global-object
    /// properties, not private slots (spec 18.2.1.3: the global environment
    /// record's DeclarativeRecord is empty — it delegates to the object);
    /// set ONLY for the program's root env, never module envs
    pub is_global: bool,
}

impl Environment {
    pub fn new(parent: Option<Rc<Environment>>, is_var_scope: bool) -> Rc<Environment> {
        let nt_ok = std::cell::Cell::new(parent.as_ref().map(|p| p.nt_ok.get()).unwrap_or(false));
        Rc::new(Environment { vars: RefCell::new(Vec::new()), fwd: RefCell::new(Vec::new()), parent, with_obj: None, is_var_scope, is_global: false, nt_ok, privs: RefCell::new(Vec::new()) })
    }

    /// The program's root var scope (spec 19.2: var-scoped globals live on
    /// the global object as non-configurable properties).
    pub fn new_global() -> Rc<Environment> {
        Rc::new(Environment { vars: RefCell::new(Vec::new()), fwd: RefCell::new(Vec::new()), parent: None, with_obj: None, is_var_scope: true, is_global: true, nt_ok: std::cell::Cell::new(false), privs: RefCell::new(Vec::new()) })
    }

    pub fn with_scope(parent: Option<Rc<Environment>>, obj: JSObject) -> Rc<Environment> {
        let nt_ok = std::cell::Cell::new(parent.as_ref().map(|p| p.nt_ok.get()).unwrap_or(false));
        Rc::new(Environment { vars: RefCell::new(Vec::new()), fwd: RefCell::new(Vec::new()), parent, with_obj: Some(obj), is_var_scope: false, is_global: false, nt_ok, privs: RefCell::new(Vec::new()) })
    }

    /// GC: push every object reachable through this env's bindings onto
    /// `work`, its parent onto `envs`. (with_obj: `with (obj)` scope.)
    pub fn gc_push(&self, work: &mut Vec<crate::value::JSValue>, envs: &mut Vec<Rc<Environment>>) {
        for (_, slot) in self.vars.borrow().iter() {
            work.push(slot.value.clone());
        }
        for (_, ns, _) in self.fwd.borrow().iter() {
            work.push(ns.clone());
        }
        for (_, s) in self.privs.borrow().iter() {
            work.push(s.clone());
        }
        if let Some(o) = self.with_obj {
            work.push(crate::value::JSValue::Object(o));
        }
        if let Some(p) = &self.parent {
            envs.push(p.clone());
        }
    }

    /// Record a private name minted by this class's evaluation.
    pub fn add_priv(&self, name: &Atom, sym: crate::value::JSValue) {
        self.privs.borrow_mut().push((name.clone(), sym));
    }

    /// Resolve `#name` through the env chain: the NEAREST declaring class
    /// wins (spec lexical PrivateIdentifier resolution).
    pub fn priv_lookup(&self, name: &Atom) -> Option<crate::value::JSValue> {
        if let Some((_, s)) = self.privs.borrow().iter().rev().find(|(n, _)| n == name) {
            return Some(s.clone());
        }
        self.parent.as_ref().and_then(|p| p.priv_lookup(name))
    }

    /// Every private name visible from this env chain (inner-first,
    /// deduped) — seeds the direct-eval parser so `eval("this.#x")`
    /// accepts lexically-bound private names.
    pub fn priv_seed(&self, out: &mut Vec<Atom>) {
        for (n, _) in self.privs.borrow().iter().rev() {
            if !out.iter().any(|x| x == n) {
                out.push(n.clone());
            }
        }
        if let Some(p) = &self.parent {
            p.priv_seed(out);
        }
    }

    /// Bind an import name live to `ns.exported` (read-through accessors).
    pub fn define_forward(&self, name: &Atom, ns: JSValue, exported: Atom) {
        self.fwd.borrow_mut().push((name.clone(), ns, exported));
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

    /// Declaration that knows about the global object: var/function bindings
    /// on the program's ROOT (global) env materialize as global-object
    /// properties (spec 18.2.1.3 CreateGlobalVarBinding — `delete x`,
    /// `this.x`, `Object.keys(globalThis)` observe them); let/const stay
    /// declarative slots even at global scope.
    /// Hoist-time var/function ensure: create the binding if absent, never
    /// touch an existing value (ng-pinned: `function f(x){ var x; return x }`
    /// ⇒ 7, `var x=1; { var x; }` ⇒ 1). A function declaration SETS the
    /// name; TDZ init and initialized-var writes go through declare(),
    /// which overwrites.
    pub fn ensure_binding(&self, cx: &mut Context, name: &Atom, is_fn: bool, v: JSValue) {
        if self.is_global {
            if self.vars.borrow().iter().any(|(n, _)| n == name) {
                if is_fn {
                    crate::runtime::destructure::bind_global_var(cx, name, v);
                }
                return;
            }
            // only OWN globals count as existing bindings (spec checks
            // GetOwnProperty on the global object): an inherited
            // Object.prototype accessor must NOT shadow the new binding
            let gk = crate::object::PropKey::from_atom(name.clone());
            if cx.find_own(cx.realm().global, &gk).is_some() {
                // existing global property: `var` keeps its value; a function
                // declaration overwrites per the var/fn merge
                if is_fn {
                    let _ = cx.set(JSValue::Object(cx.realm().global), JSValue::from(name.as_str()), v, false);
                }
                return;
            }
            if is_fn {
                crate::runtime::destructure::bind_global_var(cx, name, v);
            } else {
                crate::runtime::destructure::declare_global_var(cx, name);
            }
            return;
        }
        if let Some((_, s)) = self.vars.borrow_mut().iter_mut().find(|(n, _)| n == name) {
            if is_fn && s.kind != SlotKind::Const && s.kind != SlotKind::Let {
                s.value = v.clone();
                s.kind = SlotKind::FnDecl;
            }
            return;
        }
        self.define(name, VarSlot { value: v, kind: if is_fn { SlotKind::FnDecl } else { SlotKind::Var }, initialized: true });
    }

    pub fn declare(&self, cx: &mut Context, name: &Atom, v: JSValue, kind: SlotKind) {
        if self.is_global && (kind == SlotKind::Var || kind == SlotKind::FnDecl) {
            crate::runtime::destructure::bind_global_var(cx, name, v);
            return;
        }
        self.define(name, VarSlot { value: v, kind, initialized: true });
    }

    pub fn get(&self, cx: &mut Context, name: &Atom) -> JsResult<JSValue> {
        if let Some((_, ns, en)) = self.fwd.borrow().iter().find(|(n, _, _)| n == name) {
            let (ns, en) = (ns.clone(), en.clone());
            return cx.get(ns, JSValue::Str(JsStr::new(en.0.clone())));
        }
        if let Some((_, slot)) = self.vars.borrow().iter().find(|(n, _)| n == name) {
            if !slot.initialized {
                return Err(JsError::reference_err(format!("Cannot access '{}' before initialization", name.as_str())));
            }
            return Ok(slot.value.clone());
        }
        if let Some(with) = self.with_obj {
            // Resolve (spec 13.1): HasBinding = HasProperty then @@unscopables.
            // Once resolved, GetBindingValue re-runs HasProperty and reads
            // the property — the second check is DISCARDED as a gate: a name
            // deleted meanwhile reads back `undefined`, never falls back to
            // the outer scope (ng-pinned, observable via Proxy/unscopables)
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str()))? && !with_unscoped(cx, with, name)? {
                cx.has(JSValue::Object(with), JSValue::from(name.as_str()))?;
                return cx.get(JSValue::Object(with), JSValue::from(name.as_str()));
            }
        }
        match &self.parent {
            Some(p) => p.get(cx, name),
            None => {
                // root: global object is the outermost scope. ONE chain walk
                // (profiled: `has`+`get` walked it twice per global read);
                // accessors get the global as receiver, spec 9.1.9.1.2
                let g = cx.realm().global;
                let k = crate::object::PropKey::from_atom(name.clone());
                // by-ref probe: clone only the data slot's value (a full
                // `Prop::clone` rode along on every global read); the
                // accessor arm gets the global as receiver (spec 9.1.9.1.2)
                let data = cx.heap.find_own_map(g, &k, |_, p| match p {
                    Prop::Data { value, .. } => Some(Ok(value.clone())),
                    Prop::Accessor { get, .. } => {
                        if get.is_undefined() {
                            Some(Err(JsError::reference_err(format!("'{}' is not defined", name.as_str()))))
                        } else {
                            None
                        }
                    }
                });
                if let Some(r) = data {
                    return r;
                }
                match cx.find_own(g, &k) {
                    Some((_, Prop::Accessor { get, .. })) => cx.call(get, JSValue::Object(g), &[]),
                    _ => Err(JsError::reference_err(format!("'{}' is not defined", name.as_str()))),
                }
            }
        }
    }

    pub fn has(&self, cx: &mut Context, name: &Atom) -> bool {
        if self.fwd.borrow().iter().any(|(n, _, _)| n == name) {
            return true;
        }
        if self.vars.borrow().iter().any(|(n, _)| n == name) {
            return true;
        }
        if let Some(with) = self.with_obj {
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str())).unwrap_or(false)
                && !with_unscoped(cx, with, name).unwrap_or(true)
            {
                return true;
            }
        }
        match &self.parent {
            Some(p) => p.has(cx, name),
            None => cx.has(JSValue::Object(cx.realm().global), JSValue::from(name.as_str())).unwrap_or(false),
        }
    }

    pub fn set(&self, cx: &mut Context, name: &Atom, v: JSValue, strict: bool) -> JsResult<()> {
        if self.fwd.borrow().iter().any(|(n, _, _)| n == name) {
            return Err(JsError::reference_err(format!("'{}' is read-only", name.as_str())));
        }
        let _ = &v;
        if let Some((_, slot)) = self.vars.borrow_mut().iter_mut().find(|(n, _)| n == name) {
            if !slot.initialized {
                return Err(JsError::reference_err(format!("Cannot access '{}' before initialization", name.as_str())));
            }
            if slot.kind == SlotKind::Const {
                return Err(JsError::type_err("Assignment to constant variable."));
            }
            slot.value = v;
            return Ok(());
        }
        if let Some(with) = self.with_obj {
            // resolve, then the PutValue re-observation of HasBinding
            // (ng-pinned trap order: has, unscopables, has, set)
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str()))? && !with_unscoped(cx, with, name)? {
                cx.has(JSValue::Object(with), JSValue::from(name.as_str()))?;
                return cx.set(JSValue::Object(with), JSValue::from(name.as_str()), v, strict);
            }
        }
        match &self.parent {
            Some(p) => p.set(cx, name, v, strict),
            None => {
                // global env: existing global-object properties ARE bindings
                // (spec 9.1.1.4.6 — HasBinding delegates to the global
                // object); strict only rejects writes to ABSENT names.
                // ONE walk: OrdinarySet on the global object answers every
                // case the old `has`-then-`set` pair did, and the key is an
                // Rc bump instead of a fresh string JSValue per write
                // (profiled: hottest path in `for (i…) i++` loops)
                let g = cx.realm().global;
                let k = crate::object::PropKey::from_atom(name.clone());
                if strict && cx.find_own(g, &k).is_none() {
                    return Err(JsError::reference_err(format!("'{}' is not defined", name.as_str())));
                }
                cx.set_obj_key(g, &k, v, strict)
            }
        }
    }

    /// spec 13.5.1.2 Runtime Semantics: Evaluation for `delete <name>`
    /// (sloppy mode): walk the scope chain; a live binding (var/let/const/
    /// param/catch/function) is non-configurable ⇒ `false`; a `with`-scope
    /// hit deletes a configurable property ⇒ `true`; an unresolvable
    /// reference ⇒ `true` (no-op).
    pub fn delete_binding(&self, cx: &mut Context, name: &Atom) -> JsResult<bool> {
        if self.fwd.borrow().iter().any(|(n, _, _)| n == name) {
            return Ok(false); // module import bindings are non-configurable
        }
        if self.vars.borrow().iter().any(|(n, _)| n == name) {
            return Ok(false); // lexical/var/function bindings
        }
        if let Some(with) = self.with_obj {
            if cx.has(JSValue::Object(with), JSValue::from(name.as_str()))? && !with_unscoped(cx, with, name)? {
                return cx.delete(with, JSValue::from(name.as_str()), false);
            }
        }
        match &self.parent {
            Some(p) => p.delete_binding(cx, name),
            // spec 9.1.1.1.8 CanDelete (global): absent ⇒ true;
            // non-configurable (var/function decl) ⇒ false;
            // configurable (implicit global / assigned) ⇒ DeleteProperty
            None => {
                let g = cx.realm().global;
                let key = PropKey::from_atom(cx.intern(name.as_str()));
                match cx.heap.own_prop(g, &key) {
                    Some(Prop::Data { flags, .. }) | Some(Prop::Accessor { flags, .. }) => {
                        if !flags.configurable {
                            return Ok(false);
                        }
                        cx.delete(g, JSValue::from(name.as_str()), false)
                    }
                    None => Ok(true), // unresolvable reference ⇒ true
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
    /// [[HomeObject]] override for static-block bodies (no enclosing method
    /// frame exists; the block's `super.x` reads the class's base)
    pub home_override: Option<JSObject>,
    /// inside a class field initializer / static block evaluation: ng's
    /// field/static function-def context — `new.target` reads undefined and
    /// direct eval seeds `arguments`/`super()` as closed (plain function
    /// invocations open a fresh frame where this is false again)
    pub in_field: bool,
    /// the current frame OWNS an `arguments` binding: plain function/method
    /// frames (and field/static-block fds, covered by `in_field`) do,
    /// arrows and top-level scripts do not. Seeds the direct-eval
    /// restricted-name ban (spec 19.2.1.3 step 2: declaring eval/arguments
    /// in direct eval is a SyntaxError iff the caller's var environment
    /// already has an `arguments` binding)
    pub has_arguments: bool,
    /// shared completion-value slot (quickjs `eval_ret`, one per function
    /// frame): expression statements write it; `if`/loop/`switch`/`with`
    /// heads reset it to undefined; loops/switch/labeled blocks complete
    /// with its current content. Rc so every child ExecCtx of the same
    /// frame reads and updates the same slot.
    pub eval_ret: Rc<RefCell<JSValue>>,
}

impl ExecCtx {
    pub fn new(env: Rc<Environment>, this: JSValue) -> ExecCtx {
        ExecCtx { env, this, new_target: JSValue::Undefined, cur_func: None, in_strict: false, is_generator: false, is_async: false, labels: Vec::new(), home_override: None, in_field: false, has_arguments: false, eval_ret: Rc::new(RefCell::new(JSValue::Undefined)) }
    }
}

/// Evaluate a script: parse, hoist, run top-level statements. The script's
/// text becomes the active span source; stack rows report against `filename`
/// (`<input>` for eval, the path for CLI files). Syntax/Reference failures
/// upgrade while `<input>` is still current so their row names the eval text.
pub fn eval_script(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    eval_script_at(cx, src, filename, false)
}

/// Parse+run under the MODULE goal (spec 16): `flags: [module]` test262
/// files and any source the caller declares a module. Module early errors
/// (top-level `return`, non-top-level `import`, contextual-keyword rules)
/// surface as parse-time SyntaxErrors, never at run time.
pub fn eval_script_as_module(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    eval_script_at(cx, src, filename, true)
}

fn eval_script_at(cx: &mut Context, src: &str, filename: &str, as_module: bool) -> JsResult<JSValue> {
    // a leading `#!` shebang comments its line out (spec A.1: Scripts,
    // Modules, and every script-level eval); blank it in place so the span
    // source keeps byte offsets. `Function("#!\n…")` bodies are wrapped off
    // position 0 upstream and stay SyntaxErrors (test262 function-
    // constructor.js), which is why the strip lives HERE and not in the
    // tokenizer.
    let blanked = crate::lexer::blank_hashbang(src);
    let src: &str = blanked.as_deref().unwrap_or(src);
    let rc_src: Rc<str> = Rc::from(src);
    cx.begin_src(rc_src.clone(), Rc::from(filename));
    let r = match if as_module { eval_module_inner(cx, &rc_src, filename) } else { eval_script_inner(cx, &rc_src, filename) } {
        Ok(v) => Ok(v),
        Err(e @ (JsError::Syntax(..) | JsError::Reference(..))) => Err(cx.upgraded(e)),
        Err(e) => Err(e),
    };
    cx.end_src();
    r
}

fn eval_script_inner(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    match crate::parser::parse_script(cx, src) {
        Ok(program) => {
            if !program.imports.is_empty() || !program.exports.is_empty() {
                eval_module(cx, &program, filename)?;
                return Ok(JSValue::Undefined); // module completion value is undefined
            }
            eval_program(cx, &program)
        }
        // CLI/corpus convenience (ng/node parity): a source the SCRIPT goal
        // rejects ONLY because of import/export syntax is re-parsed under
        // the module goal, so `qjs module.js` and `import`-using corpus
        // tests just work. A script error that survives module parsing is a
        // genuine SyntaxError and stands.
        Err(e @ JsError::Syntax(..)) => match crate::parser::parse_script_as_module(cx, src) {
            Ok(program) if !program.imports.is_empty() || !program.exports.is_empty() => {
                eval_module(cx, &program, filename)?;
                Ok(JSValue::Undefined)
            }
            _ => Err(e),
        },
        Err(e) => Err(e),
    }
}

fn eval_module_inner(cx: &mut Context, src: &str, filename: &str) -> JsResult<JSValue> {
    let program = crate::parser::parse_script_as_module(cx, src)?;
    // a module ALWAYS links through the module machinery, even with no
    // import/export statements (fresh declarative env, strict bindings)
    eval_module(cx, &program, filename)?;
    Ok(JSValue::Undefined) // module completion value is undefined
}

// ————————————————————————— module linking —————————————————————————

/// Namespace getter: reads the live module binding named by `$data` ("" ⇒
/// "default") from the env bound on this native function.
fn ns_getter(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = cx.fn_data(f);
    let name: Rc<str> = match &d {
        JSValue::Str(s) => s.rc().clone(),
        _ => Rc::from(""),
    };
    let env = cx.fn_env(f).ok_or_else(|| JsError::type_err("detached namespace"))?;
    if name.is_empty() {
        return env.get(cx, &Atom::from("default"));
    }
    env.get(cx, &Atom::from(&*name))
}

/// star-export / re-export accessor: `$data` = exported name, `home` =
/// source namespace — reads `name` through the source, never this module's
/// own env (which is what breaks self-import cycles)
fn ns_star_getter(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = cx.fn_data(f);
    let name: Rc<str> = match &d {
        JSValue::Str(s) => s.rc().clone(),
        _ => Rc::from(""),
    };
    let home = cx.fn_home(f).ok_or_else(|| JsError::type_err("detached star namespace"))?;
    cx.get(JSValue::Object(home), JSValue::Str(JsStr::new(name)))
}

/// Module namespace object: getter accessors over the live module env
/// (cycles: bindings are live, visible once initialized).
fn make_namespace(cx: &mut Context, program: &Program, env: &Rc<Environment>, shell: bool) -> JSValue {
    let ns = cx.new_plain();
    let o = ns.as_object().unwrap();
    cx.define_value(o, PropKey::Atom(Atom::from("$ns")), JSValue::Bool(true), PropFlags::HIDDEN);
    if shell {
        return ns;
    }
    populate_namespace(cx, &ns, program, env);
    ns
}

/// The resolved `export * from "src"` path of a namespace, if any —
/// recorded at populate time so a BFS expansion can step transitively.
fn ns_star_src(cx: &Context, ns: JSObject) -> Vec<Rc<str>> {
    match cx.heap.own_prop(ns, &PropKey::Atom(Atom::from("$starPath"))) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) => s.split('\n').filter(|p| !p.is_empty()).map(Rc::from).collect(),
        _ => Vec::new(),
    }
}

/// Define this module's OWN export accessors (+ the `export *` expansion)
/// on a namespace object. Star expansion is BFS with a visited set: a
/// circular `export *` graph terminates, re-exported names are added once
/// (first definition wins), `default` is excluded from star, and a key the
/// namespace already owns is never overwritten (local > star order).
fn populate_namespace(cx: &mut Context, ns: &JSValue, program: &Program, env: &Rc<Environment>) {
    let o = ns.as_object().unwrap();
    let mut declared: Vec<(Atom, Atom)> = Vec::new(); // (local, exported)
    // re-exports: (exported, source, exported-IN-source) — accessors read
    // the SOURCE namespace, never this module's env (self-import cycles!)
    let mut reexports: Vec<(Atom, Rc<str>, Atom)> = Vec::new();
    let mut star_sources: Vec<Rc<str>> = Vec::new(); // every `export * from`
    let mut star_as: Vec<(Atom, Rc<str>)> = Vec::new(); // (alias, source)
    let mut has_default = false;
    for ex in &program.exports {
        match ex {
            ExportDecl::Named { names, source } => match source {
                None => declared.extend(names.iter().cloned()),
                Some(src) => {
                    for (local, exported) in names {
                        reexports.push((exported.clone(), src.clone(), local.clone()));
                    }
                }
            },
            ExportDecl::Var { decls, .. } => {
                for dd in decls {
                    for a in bind_names(&dd.target) {
                        declared.push((a.clone(), a.clone()));
                    }
                }
            }
            ExportDecl::Func(f) => {
                if let Some(n) = &f.name {
                    declared.push((n.clone(), n.clone()));
                    if n.as_str() == "default" {
                        has_default = true;
                    }
                }
            }
            ExportDecl::Class(c) => {
                if let Some(n) = &c.name {
                    declared.push((n.clone(), n.clone()));
                    if n.as_str() == "default" {
                        has_default = true;
                    }
                }
            }
            ExportDecl::DefaultExpr(_) => has_default = true,
            ExportDecl::DefaultFunc(_) | ExportDecl::DefaultClass(_) => has_default = true,
            ExportDecl::All { source, alias } => match alias {
                None => star_sources.push(source.clone()),
                Some(a) => star_as.push((a.clone(), source.clone())),
            },
        }
    }
    let fname0 = cx.filename.clone();
    // re-export accessors: home = source namespace, name = exported-in-source
    for (exported, src, local) in &reexports {
        let path = resolve_module_path(cx, &fname0, src);
        let so = match link_namespace(cx, &path) {
            Ok(v) => v.as_object(),
            Err(e) => {
                eprintln!("warning: export re-export \"{}\": {}", src, e);
                None
            }
        };
        let home = match so {
            Some(o) => o,
            None => continue,
        };
        let g = cx.new_native_fn_with_home("get", 0, ns_star_getter, JSValue::Str(JsStr::new(local.0.clone())), home);
        let k = PropKey::Atom(cx.intern(exported.as_str()));
        cx.define_accessor(o, k, g, JSValue::Undefined, PropFlags { writable: false, enumerable: true, configurable: false });
    }
    // `export * as ns from "./m"`: the ns key holds the source namespace
    for (alias, src) in &star_as {
        let path = resolve_module_path(cx, &fname0, src);
        if let Ok(v) = link_namespace(cx, &path) {
            let k = PropKey::Atom(cx.intern(alias.as_str()));
            cx.define_value(o, k, v, PropFlags { writable: false, enumerable: true, configurable: false });
        }
    }
    for (local, exported) in &declared {
        let data = if exported.as_str() == "default" || local.as_str() == "default" {
            JSValue::Str(JsStr::new(Rc::from("")))
        } else {
            JSValue::Str(JsStr::new(local.0.clone()))
        };
        let g = cx.new_native_fn_in_env("get", 0, ns_getter, data, Some(env.clone()));
        let k = PropKey::Atom(cx.intern(exported.as_str()));
        cx.define_accessor(o, k, g, JSValue::Undefined, PropFlags { writable: false, enumerable: true, configurable: false });
    }
    if has_default && !declared.iter().any(|(_, e)| e.as_str() == "default") {
        let g = cx.new_native_fn_in_env("get", 0, ns_getter, JSValue::Str(JsStr::new(Rc::from(""))), Some(env.clone()));
        let k = PropKey::Atom(cx.intern("default"));
        cx.define_accessor(o, k, g, JSValue::Undefined, PropFlags { writable: false, enumerable: true, configurable: false });
    }
    if !star_sources.is_empty() {
        let fname = cx.filename.clone();
        // record EVERY star path (newline-joined) so a cyclic partner's BFS
        // can step through this namespace's full re-export set
        let paths: Vec<Rc<str>> = star_sources.iter().map(|src| resolve_module_path(cx, &fname, src)).collect();
        let joined: Rc<str> = Rc::from(paths.join("\n").as_str());
        cx.define_value(o, PropKey::Atom(Atom::from("$starPath")), JSValue::Str(JsStr::new(joined)), PropFlags::HIDDEN);
        let mut visited: std::collections::HashSet<Rc<str>> = std::collections::HashSet::new();
        visited.insert(cx.filename.clone());
        let mut queue: std::collections::VecDeque<Rc<str>> = paths.iter().rev().cloned().collect();
        while let Some(path) = queue.pop_front() {
            if !visited.insert(path.clone()) {
                continue;
            }
            let src_ns = match link_namespace(cx, &path) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("warning: export * from \"{}\": {}", path, e);
                    continue;
                }
            };
            let Some(so) = src_ns.as_object() else { continue };
            // transitively re-exported star sources queued by that module
            for inner in ns_star_src(cx, so) {
                queue.push_back(inner);
            }
            let keys = cx.own_keys(so);
            for k in keys {
                if let JSValue::Str(s) = &k {
                    if &**s == "$ns" || &**s == "default" || &**s == "$starSrc" {
                        continue;
                    }
                    let ki = PropKey::Atom(cx.intern(s));
                    if cx.heap.own_prop(o, &ki).is_some() {
                        continue;
                    }
                    let g = cx.new_native_fn_with_home("get", 0, ns_star_getter, JSValue::Str(s.clone()), so);
                    cx.define_accessor(o, ki, g, JSValue::Undefined, PropFlags { writable: false, enumerable: true, configurable: false });
                }
            }
        }
    }
}

/// Resolve a module specifier relative to `from` (file path).
pub fn resolve_module_path(_cx: &Context, from: &str, spec: &str) -> Rc<str> {
    if spec.starts_with("./") || spec.starts_with("../") {
        // base = directory of `from` (empty => cwd-relative, no leading token)
        let dir = from.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        let absolute = from.starts_with('/');
        let mut segs: Vec<&str> = dir.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        for part in spec.split('/') {
            match part {
                "." | "" => {}
                ".." => {
                    segs.pop();
                }
                p => segs.push(p),
            }
        }
        if absolute {
            Rc::from(format!("/{}", segs.join("/")).as_str())
        } else {
            Rc::from(segs.join("/").as_str())
        }
    } else {
        Rc::from(spec)
    }
}

/// Instantiate a module at LINK time: env with hoisted exports, live
/// namespace, imports bound — no body evaluation. Spec's bind-before-evaluate
/// order, so a cyclic partner's body may read this module's namespace.
fn instantiate_module(cx: &mut Context, program: &Program, filename: &str) -> JsResult<JSValue> {
    if let Some(ns) = cx.module_cache.get(filename) {
        return Ok(ns.clone());
    }
    if cx.link_stack.iter().any(|f| &**f == filename) {
        // cycle: the in-flight instantiation owns the namespace — return
        // its shell (re-linking it here would recurse through `export *`)
        if let Some(ns) = cx.module_cache.get(filename) {
            return Ok(ns.clone());
        }
        let env = cx.module_envs.get(filename).cloned().unwrap_or_else(|| {
            let fresh = Environment::new(None, true);
            hoist_var_scope(cx, &program.stmts, &fresh);
            fresh
        });
        return Ok(make_namespace(cx, program, &env, false));
    }
    let prev_file = cx.filename.clone();
    let prev_strict = cx.strict;
    cx.filename = Rc::from(filename);
    cx.strict = true;
    let r = (|cx: &mut Context| -> JsResult<JSValue> {
        let env = Environment::new(None, true);
        // shell first: `export *` (possibly of a cycle back to this very
        // module) re-enters link_namespace and must find the cache entry —
        // the SAME object populate_namespace later fills in
        let shell = make_namespace(cx, program, &env, true);
        cx.module_cache.insert(Rc::from(filename), shell.clone());
        hoist_var_scope(cx, &program.stmts, &env);
        // exported function declarations hoist at instantiation (cycles see them)
        for st in &program.stmts {
            if let Stmt::Export { decl, .. } = st {
                if let ExportDecl::Func(f) = decl {
                    if let Some(n) = &f.name {
                        let fv = make_function(cx, f, env.clone());
                        env.define(n, VarSlot { value: fv, kind: SlotKind::FnDecl, initialized: true });
                    }
                }
            }
        }
        cx.module_envs.insert(Rc::from(filename), env.clone());
        cx.link_stack.push(Rc::from(filename));
        for imp in &program.imports {
            let path = resolve_module_path(cx, filename, &imp.source);
            let ns = link_namespace(cx, &path)?;
            if let Some(dl) = &imp.default_local {
                env.define_forward(dl, ns.clone(), Atom::from("default"));
            }
            if let Some(nl) = &imp.namespace_local {
                env.define(nl, VarSlot { value: ns.clone(), kind: SlotKind::Const, initialized: true });
            }
            for (imported, local) in &imp.named {
                env.define_forward(local, ns.clone(), imported.clone());
            }
        }
        cx.link_stack.pop();
        // reuse the shell (star-expanded into the real env now)
        let ns = cx.module_cache.get(filename).cloned().unwrap_or_else(|| make_namespace(cx, program, &env, false));
        populate_namespace(cx, &ns, program, &env);
        Ok(ns)
    })(cx);
    cx.strict = prev_strict;
    cx.filename = prev_file;
    r
}

/// Link-only: read + parse + instantiate the module at `path`; the live
/// namespace may still hold uninitialized bindings until bodies run.
pub fn link_namespace(cx: &mut Context, path: &str) -> JsResult<JSValue> {
    if let Some(ns) = cx.module_cache.get(path) {
        return Ok(ns.clone());
    }
    let prog = match cx.module_progs.get(path) {
        Some(p) => p.clone(),
        None => {
            let src = std::fs::read_to_string(path)
                .map_err(|e| JsError::type_err(format!("cannot open module {}: {}", path, e)))?;
            // imported files ALWAYS parse under the module goal
            let p = Rc::new(crate::parser::parse_script_as_module(cx, &src)?);
            cx.module_progs.insert(Rc::from(path), p.clone());
            p
        }
    };
    instantiate_module(cx, &prog, path)
}

/// Evaluate the linked graph rooted at `filename` post-order: a module's
/// body runs only after every dependency's. Cycles skip (body already on
/// the stack); failures leave the module un-evaluated so a later load
/// retries it (upstream stores the error once — documented simplification).
/// `owned` marks dependency bodies: they get their own `begin_src` window
/// (the entry file's window is already open from `eval_script`), which is
/// what scopes the body frame materialized by `tick_frame`.
fn eval_module_body(cx: &mut Context, filename: &str, owned: bool) -> JsResult<()> {
    if cx.module_evaluated.contains(filename) {
        return Ok(());
    }
    if cx.module_stack.iter().any(|f| &**f == filename) {
        return Ok(()); // cycle: body already running
    }
    let prog = cx
        .module_progs
        .get(filename)
        .cloned()
        .ok_or_else(|| JsError::type_err(format!("module not linked: {}", filename)))?;
    let env = cx
        .module_envs
        .get(filename)
        .cloned()
        .ok_or_else(|| JsError::type_err(format!("module not linked: {}", filename)))?;
    if owned {
        let src = std::fs::read_to_string(filename)
            .map_err(|e| JsError::type_err(format!("cannot open module {}: {}", filename, e)))?;
        cx.begin_src(Rc::from(src.as_str()), Rc::from(filename));
    }
    let prev_strict = cx.strict;
    cx.filename = Rc::from(filename);
    cx.strict = true;
    cx.module_stack.push(Rc::from(filename));
    let r = (|cx: &mut Context| -> JsResult<()> {
        // dependencies: static imports AND `export … from` re-export sources
        // — both are ModuleRequests (spec 16.2.1.7); a re-export's source
        // body MUST run before its accessors can read initialized bindings
        for imp in &prog.imports {
            let path = resolve_module_path(cx, filename, &imp.source);
            eval_module_body(cx, &path, true)?;
        }
        for ex in &prog.exports {
            let src = match ex {
                ExportDecl::Named { source: Some(s), .. } => Some(s),
                ExportDecl::All { source, .. } => Some(source),
                _ => None,
            };
            if let Some(s) = src {
                let path = resolve_module_path(cx, filename, s);
                // export-from sources are ModuleRequests too; they may never
                // have been instantiated (no import pointed at them) — link
                // before evaluating so the env exists
                link_namespace(cx, &path)?;
                eval_module_body(cx, &path, true)?;
            }
        }
        let mut ec = ExecCtx::new(env.clone(), JSValue::Object(cx.realm().global));
        ec.in_strict = true;
        for st in &prog.stmts {
            match eval_stmt(cx, &mut ec, st) {
                Ok(_) => {}
                Err(JsError::Flow(Flow::Throw(v))) => return Err(JsError::Throw(crate::error::Thrown(v))),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    })(cx);
    cx.module_stack.pop();
    cx.strict = prev_strict;
    if owned {
        cx.end_src();
    }
    if r.is_ok() {
        cx.module_evaluated.insert(Rc::from(filename));
    }
    r
}

/// Link + evaluate a module program, returning its live namespace. The
/// entry's `begin_src` window is the caller's (`eval_script`).
pub fn eval_module(cx: &mut Context, program: &Program, filename: &str) -> JsResult<JSValue> {
    cx.module_progs.insert(Rc::from(filename), Rc::new(program.clone()));
    let ns = instantiate_module(cx, program, filename)?;
    eval_module_body(cx, filename, false)?;
    Ok(ns)
}

/// Load, link, and evaluate the module at `path`; cached namespace.
pub fn load_module(cx: &mut Context, path: &str) -> JsResult<JSValue> {
    if cx.module_evaluated.contains(path) {
        if let Some(ns) = cx.module_cache.get(path) {
            return Ok(ns.clone());
        }
    }
    link_namespace(cx, path)?;
    eval_module_body(cx, path, true)?;
    Ok(cx.module_cache.get(path).cloned().unwrap_or(JSValue::Undefined))
}

/// Location carried by a statement, for frame ticks / stack rows.
fn st_loc(st: &crate::ast::Stmt) -> crate::ast::Loc {
    crate::runtime::eval::st_loc(st)
}

/// Run an already-parsed program in the global environment.
pub fn eval_program(cx: &mut Context, program: &Program) -> JsResult<JSValue> {
    // program root = the GLOBAL var scope: var/function land on globalThis
    let env = Environment::new_global();
    hoist_var_scope(cx, &program.stmts, &env);
    let mut ec = ExecCtx::new(env, JSValue::Object(cx.realm().global));
    ec.in_strict = program.strict || cx.strict;
    let mut result = JSValue::Undefined;
    let mut result_pin = None;
    for st in &program.stmts {
        cx.tick_frame(st_loc(st));
        result_pin = cx.sticky(&result);
        match eval_stmt(cx, &mut ec, st) {
            Ok(_) => {}
            Err(JsError::Flow(f)) => match f {
                Flow::Return(v) => {
                    *ec.eval_ret.borrow_mut() = v;
                    break;
                }
                Flow::Throw(v) => return Err(JsError::Throw(crate::error::Thrown(v))),
                _ => break,
            },
            Err(e) => return Err(e),
        }
    }
    cx.run_jobs()?;
    // script completion is the eval_ret slot (ng parity: `3;var x` ⇒ 3)
    let rv = ec.eval_ret.borrow().clone();
    Ok(rv)
}

/// Hoist `var` and function declarations into the nearest var scope.
/// `declare` matters at the ROOT: global var/function land on the global
/// object, not in the declarative record (spec 18.2.1.3).
pub fn hoist_var_scope(cx: &mut Context, stmts: &[Stmt], env: &Rc<Environment>) {
    for st in stmts {
        match st {
            Stmt::Var { decls, kind, .. } => {
                if *kind == VarKind::Var {
                    for d in decls {
                        bind_names(&d.target).iter().for_each(|n| {
                            env.ensure_binding(cx, n, false, JSValue::Undefined);
                        });
                    }
                }
            }
            Stmt::FunctionDef(f) => {
                if let Some(n) = &f.name {
                    let fv = make_function(cx, f, env.clone());
                    env.ensure_binding(cx, n, true, fv);
                }
            }
            Stmt::Export { decl, .. } => match decl {
                // module `export var x = v`: the binding is INSTANTIATED at
                // link time as `undefined` (spec 16.2.1.4 InitializeEnvironment);
                // self-imports observe exactly that before the body runs.
                // let/const export the same, as uninitialized TDZ slots
                ExportDecl::Var { decls, kind } => {
                    for d in decls {
                        for n in bind_names(&d.target) {
                            if *kind == VarKind::Var {
                                env.declare(cx, &n, JSValue::Undefined, SlotKind::Var);
                            } else {
                                env.define(&n, VarSlot { value: JSValue::Undefined, kind: SlotKind::Let, initialized: false });
                            }
                        }
                    }
                }
                ExportDecl::Func(f) => {
                    if let Some(n) = &f.name {
                        let fv = make_function(cx, f, env.clone());
                        env.define(n, VarSlot { value: fv, kind: SlotKind::FnDecl, initialized: true });
                    }
                }
                _ => {}
            },
            Stmt::Block(_) | Stmt::If { .. } | Stmt::For(_) | Stmt::While { .. } | Stmt::DoWhile { .. } | Stmt::Labeled { .. } | Stmt::Try { .. } | Stmt::Switch { .. } | Stmt::With { .. } => {
                // nested blocks have their own let scopes; only var/fn hoist up.
                nested_var_hoist(cx, st, env);
            }
            _ => {}
        }
    }
}

pub(crate) fn nested_var_hoist(cx: &mut Context, st: &Stmt, env: &Rc<Environment>) {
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
                    bind_names(&d.target).iter().for_each(|n| env.ensure_binding(cx, n, false, JSValue::Undefined));
                }
            }
            nested_stmt_hoist(cx, &f.body, env);
        }
        Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } | Stmt::With { body, .. } => nested_stmt_hoist(cx, body, env),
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
        // `[...o.p] = x` binds the base expression's names, nothing new
        Pattern::Target(e) => expr_names(e),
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
        needs_arguments: def.needs_arguments,
        // a plain function opens a fresh fd (arguments allowed)
        in_field: false,
        params: def.params.clone(),
        body: def.body.clone(),
        is_arrow: def.is_arrow,
        is_async: def.is_async,
        is_generator: def.is_generator,
        is_expr_body: def.is_expr_body,
        is_strict: def.is_strict,
        span: def.span,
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
