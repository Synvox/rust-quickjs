//! Engine spine: `Context` owns the heap, interned atoms, Symbol registry,
//! realm, microtask queue, and the ES object/call/conversion algorithms.
//! Every other layer touches JS only through these methods (mirrors quickjs.c).

use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::runtime::Environment;
use crate::value::{JsStr,Atom, JSValue};
use std::rc::Rc;

/// native fn signature: (`this`, args, the-function-object).
pub type NativeFn = fn(&mut Context, JSValue, &[JSValue], JSObject) -> JsResult<JSValue>;
/// native constructor: (this-new-object, args, the-function-object).
pub type NativeCtor = fn(&mut Context, JSObject, &[JSValue], JSObject) -> JsResult<JSValue>;

/// Side-effect-free rendering of a property key for nullish-access messages
/// (mirrors quickjs-ng `JS_TO_STRING_NO_SIDE_EFFECTS`: objects stringify to
/// `{}` without invoking hooks, symbols render as `Symbol(desc)`).
pub(crate) fn key_hint(cx: &Context, v: &JSValue) -> String {
    match v {
        JSValue::Str(s) => s.to_string(),
        JSValue::Number(n) => crate::number::to_js_string(*n),
        JSValue::Bool(b) => b.to_string(),
        JSValue::Null => "null".into(),
        JSValue::Undefined => "undefined".into(),
        JSValue::Symbol(s) => match cx.symbol_desc(JSValue::Symbol(*s)) {
            Some(d) => format!("Symbol({d})"),
            None => "Symbol()".into(),
        },
        JSValue::Object(_) => "{}".into(),
    }
}

/// `cannot read property '<key>' of <null|undefined>` (quickjs-ng wording).
pub(crate) fn nullish_read_msg(cx: &Context, base: &JSValue, key: &JSValue) -> String {
    format!(
        "cannot read property '{}' of {}",
        key_hint(cx, key),
        if base.is_null() { "null" } else { "undefined" }
    )
}

/// Well-known symbols, pre-created one per realm.
#[derive(Clone, Debug)]
pub struct WellKnown {
    pub iterator: JSValue,
    pub async_iterator: JSValue,
    pub has_instance: JSValue,
    pub to_primitive: JSValue,
    pub to_string_tag: JSValue,
    pub species: JSValue,
    pub unscopables: JSValue,
    pub match_: JSValue,
    pub match_all: JSValue,
    pub replace: JSValue,
    pub search: JSValue,
    pub split: JSValue,
    pub is_concat_spreadable: JSValue,
    pub async_dispose: JSValue,
    pub dispose: JSValue,
}

/// One realm: intrinsic registry + global object.
#[derive(Clone, Debug)]
pub struct Realm {
    pub global: JSObject,
    pub object_proto: JSObject,
    pub function_proto: JSObject,
    pub array_proto: JSObject,
    pub string_proto: JSObject,
    pub number_proto: JSObject,
    pub boolean_proto: JSObject,
    pub symbol_proto: JSObject,
    pub error_protos: std::collections::HashMap<&'static str, JSObject>,
    pub date_proto: JSObject,
    pub regexp_proto: JSObject,
    pub map_proto: JSObject,
    pub set_proto: JSObject,
    pub weak_map_proto: JSObject,
    pub weak_set_proto: JSObject,
    pub promise_proto: JSObject,
    pub array_buffer_proto: JSObject,
    pub data_view_proto: JSObject,
    pub typed_array_proto: JSObject,
    pub iterator_proto: JSObject,
    /// intermediate collection/wrap iterator protos (each -> %Iterator
    /// .prototype%): @@toStringTag "Array/Map/Set Iterator", next, @@iterator
    pub array_iterator_proto: JSObject,
    pub map_iterator_proto: JSObject,
    pub set_iterator_proto: JSObject,
    pub wrap_iterator_proto: JSObject,
    /// `%IteratorHelperPrototype%` — the shared proto of every iterator
    /// helper (map/filter/take/…/chunks/windows/concat): identity-identical
    /// `next`/`return`, `@@toStringTag` "Iterator Helper".
    pub iterator_helper_proto: JSObject,
    pub generator_proto: JSObject,
    pub async_generator_proto: JSObject,
    /// intrinsic resource-stack protos: `move()` builds instances on these
    /// directly, so a tampered global binding cannot redirect the transfer.
    pub disposable_stack_proto: JSObject,
    pub async_disposable_stack_proto: JSObject,
    pub wks: WellKnown,
    /// constructors + namespaces by name (Object, Array, Math, JSON, ...).
    pub ctors: std::collections::HashMap<&'static str, JSObject>,
}

impl Realm {
    pub fn err_proto(&self, kind: &str) -> JSObject {
        self.error_protos.get(kind).copied().unwrap_or(self.error_protos["Error"])
    }
}

/// The engine state for one thread.
pub struct Context {
    /// The `new.target` of the native [[Construct]] currently executing
    /// (%Iterator%'s direct-call check). Undefined outside a construct.
    pub ctor_new_target: JSValue,
    pub heap: Heap,
    /// dedupe table for atoms.
    atoms: std::collections::HashSet<Atom>,
    /// Symbol.for registry.
    symbol_registry: std::collections::HashMap<String, JSValue>,
    /// compiled regexp literals keyed by the AST's stable `Rc<str>`
    /// addresses (pattern + flags); the cache entry holds Rc clones so a
    /// pointer hit pins the allocation and implies identical contents
    pub(crate) regexp_cache: std::collections::HashMap<(usize, usize), (Rc<str>, Rc<str>, Rc<crate::regexp::RegExpData>)>,
    pub(crate) realm: Realm,
    jobs: std::collections::VecDeque<Job>,
    pub(crate) call_depth: u32,
    pub stack_limit: u32,
    /// script-level strict (modules set true).
    pub strict: bool,
    /// filename of the running script (for error stacks).
    pub filename: Rc<str>,
    /// eval'd sources with live functions/frames (innermost last); JS
    /// function spans resolve against the top at creation time.
    pub(crate) src_stack: Vec<Rc<str>>,
    /// filenames superseded by `src_stack` entries (restored on pop).
    pub(crate) prev_files: Vec<Rc<str>>,
    /// live JS call frames (innermost last); promotion of a typed engine
    /// error reports against the innermost row.
    pub(crate) frames: Vec<FrameRow>,
    /// Loc/ctor recorded by the evaluator's dispatch nodes (`Call`, `New`,
    /// `super()`) for the frame `call_obj` pushes for their callee (quickjs
    /// frames every invocation once, inside JS_Call); builtin-dispatched
    /// callbacks and iterator closes carry no loc and frame at `UNKNOWN`,
    /// ticking to their first statement.
    pub(crate) pending_frame: Option<(crate::ast::Loc, bool)>,
    /// ctors currently entered through [[Construct]]: `call_obj` lets a
    /// class constructor run ONLY when its frame was entered by
    /// [[Construct]] (`super()` re-enters the base through [[Construct]]
    /// too, so the stack stays matched)
    pub(crate) ctor_pending: Vec<JSObject>,
    /// A script/module body frame was materialized by `tick_frame` and is
    /// live until `end_src` pops it (quickjs JS_Eval runs the body in its
    /// own frame).
    pub(crate) body_frame: bool,
    /// `Error.prepareStackTrace` (quickjs-ng `ctx->error_prepare_stack`).
    pub(crate) error_prepare_stack: JSValue,
    /// `Error.stackTraceLimit` (quickjs-ng `ctx->error_stack_trace_limit`).
    /// Holds the raw assigned value (default `10`; `Infinity`, `-0`, `NaN`
    /// and objects are stored verbatim); reads coerce it to the row count
    /// exactly like quickjs's `build_backtrace` (`JS_ToFloat64`, whose
    /// failure is swallowed and yields `NaN` → zero rows).
    pub(crate) error_stack_trace_limit: JSValue,
    /// quickjs `rt->in_build_stack_trace`: while a backtrace is being
    /// rendered (a user `prepareStackTrace` may throw and build another),
    /// nested builds are skipped.
    pub(crate) in_build_stack_trace: bool,
    /// iterators opened while a destructuring for-of head binds: quickjs
    /// closes the pattern's iterators at the loop's source_loc
    /// (`OP_iterator_close` behind `OP_source_loc`); the driver opens this
    /// window so iterators `bind_pattern` fetches inside it can be closed
    /// there.
    pub(crate) iter_log: Option<Vec<JSObject>>,
    /// CallSite prototype (installed by `error::install_callsite`).
    pub(crate) callsite_proto: Option<JSObject>,
    /// instantiated modules by resolved path (namespace objects).
    pub module_cache: std::collections::HashMap<Rc<str>, JSValue>,
    /// stack of modules currently being instantiated (cycle detection).
    pub module_stack: Vec<Rc<str>>,
    /// live envs of modules currently being instantiated (cycles share it).
    pub(crate) module_envs: std::collections::HashMap<Rc<str>, Rc<crate::runtime::Environment>>,
    /// parsed programs recorded at LINK time (body evaluation reuses them).
    pub(crate) module_progs: std::collections::HashMap<Rc<str>, Rc<crate::ast::Program>>,
    /// modules whose bodies have run (post-order evaluation bookkeeping).
    pub(crate) module_evaluated: std::collections::HashSet<Rc<str>>,
    /// stack of modules currently LINKING (link cycle detection).
    pub(crate) link_stack: Vec<Rc<str>>,
    /// scratch of live ExecCtx frames: eval_stmt registers the frame it is
    /// about to run, so a GC fired at any statement tick reaches the
    /// Environments and `this`/`new.target`/`cur_func` of every live frame
    pub(crate) ec_scratch: Vec<crate::runtime::ExecCtx>,
    /// native frames currently running: GC NEVER fires inside one (their
    /// intermediate values live in Rust locals the roots cannot see)
    pub(crate) native_depth: u32,
    /// objects allocated since the last collect (trigger bookkeeping)
    pub(crate) gc_last_live: usize,
    /// pins for values held ONLY in engine locals across statement ticks
    /// (pending thrown values, switch completions, iterators, class ctors…).
    /// A shared store so RAII guards (`sticky`) can release out of order.
    pub(crate) gc_sticky: std::rc::Rc<std::cell::RefCell<Vec<JSObject>>>,
    /// eval_expr frames in flight: GC NEVER fires while any expression is
    /// mid-evaluation (its intermediates live in unrootable Rust locals)
    pub(crate) expr_depth: u32,
    /// collect triggers after this many allocations since the last one
    gc_growth: usize,
    /// objects adopted by native-base `super(...)` calls in derived
    /// constructors (spec InitializeThisValue): exotic base state cannot be
    /// copied, so [[Construct]] hands the base's object back instead of the
    /// allocated `this`. (ctor, adopted) pairs, innermost last — the frame
    /// whose [[Construct]] finishes first consumes its own entry first
    pub(crate) pending_adopts: Vec<(JSObject, JSValue)>,
}

/// RAII sticky-pin: keeps one object slot reachable until the guard drops.
pub(crate) struct StickyPin {
    o: JSObject,
    store: std::rc::Rc<std::cell::RefCell<Vec<JSObject>>>,
}

impl Drop for StickyPin {
    fn drop(&mut self) {
        let mut v = self.store.borrow_mut();
        if let Some(pos) = v.iter().position(|x| *x == self.o) {
            v.swap_remove(pos);
        }
    }
}



/// One live call frame: name of the callee (`None` when anonymous),
/// source file, and the position of the call (or, for the innermost frame of
/// a promoted typed error, the position of the failing operation). A
/// `native` frame has no source position (file/line/col are sentinel 0 and
/// render `at fn (native)`); `ctor` marks a frame entered via `new`.
#[derive(Clone, Debug)]
pub struct FrameRow {
    pub name: Option<Rc<str>>,
    pub file: Rc<str>,
    pub line: u32,
    pub col: u32,
    pub native: bool,
    pub ctor: bool,
}

/// Enqueued microtask (Promise reaction, etc.).
#[derive(Clone, Debug)]
pub struct Job {
    pub callback: JSValue,
    pub this: JSValue,
    pub args: Vec<JSValue>,
    /// resolve/reject of the capability that produced this job, for chaining.
    pub cap: Option<(JSValue, JSValue)>,
}

impl Context {
    /// Build a context: allocate the realm intrinsics, then install builtins.
    pub fn new() -> Context {
        let mut cx = Context {
            ctor_new_target: JSValue::Undefined,
            pending_adopts: Vec::new(),
            heap: Heap::default(),
            atoms: std::collections::HashSet::new(),
            symbol_registry: std::collections::HashMap::new(),
            regexp_cache: std::collections::HashMap::new(),
            realm: RealmSkeleton::zeroed(),
            jobs: std::collections::VecDeque::new(),
            call_depth: 0,
            stack_limit: 8192,
            strict: false,
            filename: Rc::from("<input>"),
            src_stack: Vec::new(),
            prev_files: Vec::new(),
            frames: Vec::new(),
            pending_frame: None,
            ctor_pending: Vec::new(),
            body_frame: false,
            error_prepare_stack: JSValue::Undefined,
            error_stack_trace_limit: JSValue::from(10.0),
            in_build_stack_trace: false,
            iter_log: None,
            callsite_proto: None,
            module_cache: std::collections::HashMap::new(),
            module_stack: Vec::new(),
            module_envs: std::collections::HashMap::new(),
            module_progs: std::collections::HashMap::new(),
            module_evaluated: std::collections::HashSet::new(),
            link_stack: Vec::new(),
            ec_scratch: Vec::new(),
            native_depth: 0,
            gc_last_live: 0,
            gc_sticky: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
            expr_depth: 0,
            gc_growth: std::env::var("QJS_GC_THRESHOLD").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000),
        };
        cx.realm = crate::builtins::create_realm(&mut cx);
        cx
    }

    #[inline]
    pub fn realm(&self) -> &Realm {
        &self.realm
    }

    // ——— atoms ———

    pub fn intern(&mut self, s: &str) -> Atom {
        if let Some(a) = self.atoms.get(s) {
            return a.clone();
        }
        let a: Atom = Atom::from(s);
        self.atoms.insert(a.clone());
        a
    }

    pub fn intern_rc(&mut self, rc: Rc<str>) -> Atom {
        if let Some(a) = self.atoms.get(&*rc) {
            return a.clone();
        }
        let a = Atom(rc);
        self.atoms.insert(a.clone());
        a
    }

    // ——— symbols ———

    pub fn new_symbol(&mut self, desc: Option<&str>) -> JSValue {
        JSValue::Symbol(self.heap.alloc(ObjectData::SymbolObj {
            desc: desc.map(Rc::from),
            proto: self.realm.symbol_proto,
        }))
    }

    pub fn symbol_for(&mut self, key: &str) -> JSValue {
        if let Some(s) = self.symbol_registry.get(key) {
            return s.clone();
        }
        let s = self.new_symbol(Some(key));
        self.symbol_registry.insert(key.to_string(), s.clone());
        s
    }

    pub fn symbol_key_for(&self, sym: JSValue) -> Option<&str> {
        // reverse registry lookup
        for (k, v) in self.symbol_registry.iter() {
            if let (Some(a), Some(b)) = (v.as_symbol(), sym.as_symbol()) {
                if a == b {
                    return Some(k.as_str());
                }
            }
        }
        None
    }

    pub fn symbol_desc(&self, sym: JSValue) -> Option<&str> {
        match sym.as_symbol().and_then(|o| self.heap.get(o)) {
            Some(ObjectData::SymbolObj { desc, .. }) => desc.as_deref(),
            _ => None,
        }
    }

    // ——— source spans & stack frames ———

    /// Push an eval'd source as the active one; JS functions created while it
    /// is active capture their definition spans from it (function_source.js).
    pub(crate) fn begin_src(&mut self, src: Rc<str>, file: Rc<str>) {
        self.src_stack.push(src);
        self.prev_files.push(std::mem::replace(&mut self.filename, file));
    }

    pub(crate) fn end_src(&mut self) {
        self.src_stack.pop();
        if let Some(f) = self.prev_files.pop() {
            self.filename = f;
        }
        // pop the script/module body frame materialized by tick_frame
        if std::mem::take(&mut self.body_frame) {
            if let Some(f) = self.frames.last() {
                if !f.native && f.name.is_none() {
                    self.frames.pop();
                }
            }
        }
    }

    /// Push a JS call frame at `loc` (the call site); its position ticks
    /// forward with each statement executed in the callee (`tick_frame`).
    /// An unnamed row renders `    at file:line:col`; `ctor` marks frames
    /// entered via `new` (quickjs `sf->is_constructor`).
    pub(crate) fn push_frame(&mut self, callee: JSObject, loc: crate::ast::Loc, ctor: bool) {
        let name = match self.heap.get(callee) {
            Some(ObjectData::Function { func: fd, .. }) => fd.name.as_ref().map(|a| a.0.clone()),
            _ => None,
        };
        self.frames.push(FrameRow { name, file: self.filename.clone(), line: loc.line, col: loc.col, native: false, ctor });
    }

    /// Push a native frame (`at fn (native)`): a builtin running over live
    /// JS frames gets a positionless row instead of invisibility, and its
    /// CallSite reports `null` file/line/col with `isNative()` true.
    pub(crate) fn push_native_frame(&mut self, callee: JSObject, ctor: bool) {
        let name = match self.heap.get(callee) {
            Some(ObjectData::Function { func: fd, .. }) => fd.name.clone().map(|a| a.0),
            _ => None,
        };
        self.frames.push(FrameRow { name, file: Rc::from(""), line: 0, col: 0, native: true, ctor });
    }

    pub(crate) fn pop_frame(&mut self) {
        self.frames.pop();
    }

    /// True when the object is a JS (non-native) function: it needs a JS
    /// stack frame while running.
    pub fn is_js_fn(&self, o: JSObject) -> bool {
        matches!(self.heap.get(o), Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::Js(_)))
    }

    /// True when the object is a native function/constructor (no source
    /// spans; renders `(native)`).
    pub fn is_native_fn(&self, o: JSObject) -> bool {
        matches!(self.heap.get(o), Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::Native { .. } | FnFlavor::NativeCtor { .. }))
    }

    /// The exact source text slice of a JS function (`toString`), resolved
    /// from its captured span; `None` for native/synthesized functions.
    pub(crate) fn fn_source(&self, o: JSObject) -> Option<Rc<str>> {
        let fd = match self.heap.get(o) {
            Some(ObjectData::Function { func, .. }) => func,
            _ => return None,
        };
        let sp = fd.src.as_ref()?;
        let (a, b) = (sp.span.0 as usize, (sp.span.1 as usize).min(sp.src.len()));
        if a >= b || !sp.src.is_char_boundary(a) || !sp.src.is_char_boundary(b) {
            return None;
        }
        Some(Rc::from(&sp.src[a..b]))
    }

    /// Tick the innermost scripted frame's position to the running
    /// statement's loc (native frames carry no position). Inside an active
    /// eval/script window (`src_stack`) the script/module body runs in its
    /// own frame (quickjs `JS_Eval`): unnamed, materialized on the first
    /// statement, so natives and iterator closes invoked from top-level code
    /// have the body's row as their caller; `end_src` pops it.
    #[inline]
    pub(crate) fn tick_frame(&mut self, loc: crate::ast::Loc) {
        match self.frames.iter_mut().rev().find(|f| !f.native) {
            Some(f) => {
                f.line = loc.line;
                f.col = loc.col;
            }
            None if !self.src_stack.is_empty() => {
                self.frames.push(FrameRow { name: None, file: self.filename.clone(), line: loc.line, col: loc.col, native: false, ctor: false });
                self.body_frame = true;
            }
            None => {}
        }
    }

    /// Rewrite the innermost scripted frame's position (call-site fixes,
    /// pinned error rows reuse the same slot).
    #[inline]
    pub(crate) fn set_innermost(&mut self, loc: crate::ast::Loc) {
        if let Some(f) = self.frames.iter_mut().rev().find(|f| !f.native) {
            f.line = loc.line;
            f.col = loc.col;
        }
    }

    /// Render rows for a captured frame list (newest first).
    pub(crate) fn stack_rows_of(&self, rows: &[FrameRow]) -> String {
        let mut out = String::new();
        for f in rows.iter() {
            if f.native {
                match &f.name {
                    Some(n) if !n.is_empty() => out.push_str(&format!("    at {} (native)\n", n)),
                    _ => out.push_str("    at native\n"),
                }
            } else {
                match &f.name {
                    Some(n) if !n.is_empty() => out.push_str(&format!("    at {} ({}:{}:{})\n", n, f.file, f.line, f.col)),
                    _ => out.push_str(&format!("    at {}:{}:{}\n", f.file, f.line, f.col)),
                }
            }
        }
        out
    }

    /// Render `    at name (file:line:col)` rows for the live frames, newest
    /// first (`    at file:line:col` for anonymous ones,
    /// `    at name (native)` for natives).
    pub(crate) fn stack_rows(&self) -> String {
        let mut out = String::new();
        for f in self.frames.iter().rev() {
            if f.native {
                match &f.name {
                    Some(n) if !n.is_empty() => out.push_str(&format!("    at {} (native)\n", n)),
                    _ => out.push_str("    at native\n"),
                }
            } else {
                match &f.name {
                    Some(n) if !n.is_empty() => out.push_str(&format!("    at {} ({}:{}:{})\n", n, f.file, f.line, f.col)),
                    _ => out.push_str(&format!("    at {}:{}:{}\n", f.file, f.line, f.col)),
                }
            }
        }
        out
    }

    /// Snapshot the live frames as CallSite objects, newest first.
    pub(crate) fn callsites(&mut self) -> Vec<JSValue> {
        let rows: Vec<FrameRow> = self.frames.iter().rev().cloned().collect();
        rows.into_iter().map(|r| self.make_callsite(r)).collect()
    }

    /// Capture the definition span of a freshly created JS function from the
    /// active source (the text is shared by Rc; sliced only by `toString`).
    /// `(0, 0)` spans (synthesized functions) carry no span.
    /// `new.target` captured on an arrow function at creation (arrows
    /// inherit the enclosing function's).
    pub(crate) fn fn_arrow_nt(&self, func: JSObject) -> Option<JSValue> {
        match self.heap.get(func) {
            Some(ObjectData::Function { func: fd, .. }) => fd.arrow_nt.clone(),
            _ => None,
        }
    }

    pub(crate) fn fn_span(&self, span: (u32, u32)) -> Option<Rc<FnSpan>> {
        if span == (0, 0) {
            return None;
        }
        let top = self.src_stack.last()?;
        Some(Rc::new(FnSpan { src: top.clone(), file: self.filename.clone(), span }))
    }

    pub(crate) fn make_callsite(&mut self, row: FrameRow) -> JSValue {
        let FrameRow { name, file, line, col, native, ctor } = row;
        let o = self.heap.alloc(ObjectData::Ordinary {
            shape: Shape::new(ObjKind::Ordinary, Atom::from("CallSite")),
            proto: self.callsite_proto,
            props: PropMap::new(),
        });
        let hidden = PropFlags::HIDDEN;
        // native frames have no source position: null, not the sentinel 0
        if native {
            self.define_value(o, PropKey::Atom(Atom::from("$file")), JSValue::Null, hidden);
            self.define_value(o, PropKey::Atom(Atom::from("$line")), JSValue::Null, hidden);
            self.define_value(o, PropKey::Atom(Atom::from("$col")), JSValue::Null, hidden);
        } else {
            self.define_value(o, PropKey::Atom(Atom::from("$file")), JSValue::Str(JsStr::new(file)), hidden);
            self.define_value(o, PropKey::Atom(Atom::from("$line")), JSValue::number(line as f64), hidden);
            self.define_value(o, PropKey::Atom(Atom::from("$col")), JSValue::number(col as f64), hidden);
        }
        self.define_value(o, PropKey::Atom(Atom::from("$fname")), name.map(|s| JSValue::Str(JsStr::new(s))).unwrap_or(JSValue::Null), hidden);
        self.define_value(o, PropKey::Atom(Atom::from("$native")), JSValue::Bool(native), hidden);
        self.define_value(o, PropKey::Atom(Atom::from("$ctor")), JSValue::Bool(ctor), hidden);
        JSValue::Object(o)
    }

    /// Give an error object its `stack`: `"Kind: msg"` + `    at …` rows
    /// (newest first), honoring `Error.prepareStackTrace` (which receives
    /// CallSite objects; a non-string return becomes the stack verbatim).
    /// `pinned` (a parse/reference failure position inside the current eval)
    /// becomes the innermost row.
    pub(crate) fn apply_stack(&mut self, e: JSValue, kind: &str, msg: &str, pinned: Option<crate::ast::Loc>) {
        self.apply_stack_prepare(e, kind, msg, pinned, true);
    }

    /// The live frames newest first.
    fn snapshot_frames(&self) -> Vec<FrameRow> {
        self.frames.iter().rev().cloned().collect()
    }

    /// `allow_prepare=false` is the stack-overflow path: quickjs-ng raises
    /// `JS_ThrowStackOverflow` with `add_backtrace=false`, so an unwinding
    /// overflow never reaches `Error.prepareStackTrace` — its `stack` is the
    /// plain header + rows.
    pub(crate) fn apply_stack_prepare(&mut self, e: JSValue, kind: &str, msg: &str, pinned: Option<crate::ast::Loc>, allow_prepare: bool) {
        let Some(o) = e.as_object() else { return };
        // quickjs `rt->in_build_stack_trace`: a user `prepareStackTrace` may
        // throw and build another stack; the nested build is skipped.
        if self.in_build_stack_trace {
            return;
        }
        self.in_build_stack_trace = true;
        let r = self.apply_stack_inner(e, kind, msg, pinned, allow_prepare);
        self.in_build_stack_trace = false;
        r
    }

    /// The row count `Error.stackTraceLimit` allows (quickjs
    /// `build_backtrace`): soft `JS_ToFloat64` (conversion failure is
    /// swallowed → `NaN`), `NaN`/negative → 0 rows, `Infinity` and
    /// everything above `INT32_MAX` clamp to `INT32_MAX`, then to the
    /// 64-frame render cap.
    fn stack_limit(&mut self) -> usize {
        let d = match self.to_number(self.error_stack_trace_limit.clone()) {
            Ok(d) => d,
            Err(_) => f64::NAN,
        };
        let n = if d.is_nan() || d < 0.0 {
            0.0
        } else if d > i32::MAX as f64 {
            i32::MAX as f64
        } else {
            d.abs()
        };
        (n as usize).min(64)
    }

    fn apply_stack_inner(&mut self, e: JSValue, kind: &str, msg: &str, pinned: Option<crate::ast::Loc>, allow_prepare: bool) {
        let Some(o) = e.as_object() else { return };
        let limit = self.stack_limit();
        let header = if msg.is_empty() { kind.to_string() } else { format!("{kind}: {msg}") };
        let prepare = self.error_prepare_stack.clone();
        let callable = allow_prepare && matches!(&prepare, JSValue::Object(po) if self.is_callable(*po));
        // quickjs emits the script/pinned head row first (`if (filename)`),
        // then live frames newest first, truncating the combined list at the
        // limit — so limit 0 means header only.
        let mut rows: Vec<FrameRow> = Vec::new();
        if let Some(l) = pinned {
            rows.push(FrameRow { name: None, file: self.filename.clone(), line: l.line, col: l.col, native: false, ctor: false });
        }
        if rows.len() < limit {
            let mut tail = self.snapshot_frames();
            let take = (limit - rows.len()).min(tail.len());
            rows.extend(tail.drain(..take));
        }
        let body = self.stack_rows_of(&rows);
        let render = |s: &str| -> String {
            if body.is_empty() {
                s.to_string()
            } else {
                format!("{s}\n{body}")
            }
        };
        if !callable {
            let v = JSValue::from(Rc::<str>::from(render(&header).as_str()));
            self.define_value(o, PropKey::Atom(Atom::from("stack")), v, PropFlags::HIDDEN);
            return;
        }
        if limit == 0 {
            let v = JSValue::from(Rc::<str>::from(header.as_str()));
            self.define_value(o, PropKey::Atom(Atom::from("stack")), v, PropFlags::HIDDEN);
            return;
        }
        let sites: Vec<JSValue> = rows.into_iter().map(|r| self.make_callsite(r)).collect();
        let arr = self.new_array_of(sites);
        let err = JSValue::Object(o);
        let msg_v = JSValue::from(Rc::<str>::from(header.as_str()));
        let v = match self.call(prepare, err, &[msg_v, arr]) {
            Ok(JSValue::Str(s)) => JSValue::from(Rc::<str>::from(s.as_ref())),
            Ok(v) => v,
            Err(_) => JSValue::from(Rc::<str>::from(render(&header).as_str())),
        };
        self.define_value(o, PropKey::Atom(Atom::from("stack")), v, PropFlags::HIDDEN);
    }


    /// Upgrade a typed engine error into a real Error object carrying the live
    /// stack rows. A pinned position (parse/reference failure inside eval)
    /// rewrites the innermost row when the failure has no JS frame of its
    /// own yet (the eval'd script runs without entering a function).
    pub(crate) fn upgraded(&mut self, e: JsError) -> JsError {
        match e.kind_message() {
            Some((kind, msg)) => {
                let mut pinned = e.loc();
                // A runtime error inside the innermost frame's own file
                // rewrites that frame's position (quickjs reports the failing
                // pc of the current frame); anything else prepends its row.
                if let Some(l) = pinned {
                    let same_file = self.frames.last().map(|f| &*f.file == &*self.filename).unwrap_or(false);
                    if same_file {
                        self.set_innermost(l);
                        pinned = None;
                    }
                }
                let obj = self.new_error(kind, &msg);
                // stack overflow: quickjs raises it with add_backtrace=false,
                // so prepare never runs (bug904)
                let allow_prepare = !matches!(e, JsError::StackOverflow);
                self.apply_stack_prepare(obj.clone(), kind, &msg, pinned, allow_prepare);
                JsError::Throw(crate::error::Thrown(obj))
            }
            None => e,
        }
    }

    pub fn new_object(&mut self, proto: Option<JSObject>) -> JSValue {
        JSValue::Object(self.heap.alloc(ObjectData::Ordinary {
            shape: Shape::new(ObjKind::Ordinary, Atom::from("Object")),
            proto,
            props: PropMap::new(),
        }))
    }

    pub fn new_plain(&mut self) -> JSValue {
        let p = self.realm.object_proto;
        self.new_object(Some(p))
    }

    pub fn new_array(&mut self) -> JSValue {
        self.new_array_of(Vec::new())
    }

    pub fn new_array_of(&mut self, elems: Vec<JSValue>) -> JSValue {
        self.new_array_holes(elems, Vec::new())
    }

    /// Array literal with recorded hole indices (elisions); `holes` are
    /// ascending `< elems.len()`.
    pub fn new_array_holes(&mut self, elems: Vec<JSValue>, holes: Vec<u32>) -> JSValue {
        let proto = self.realm.array_proto;
        let len = elems.len() as u32;
        JSValue::Object(self.heap.alloc(ObjectData::Array {
            shape: Shape::new(ObjKind::Array, Atom::from("Array")),
            proto: Some(proto),
            props: PropMap::new(),
            data: ArrayData { elems, length: len, holes },
        }))
    }

    pub fn new_error(&mut self, kind: &str, msg: &str) -> JSValue {
        let proto = self.realm.err_proto(kind);
        let kind_s: &'static str = match kind {
            "TypeError" => "TypeError",
            "RangeError" => "RangeError",
            "ReferenceError" => "ReferenceError",
            "SyntaxError" => "SyntaxError",
            "EvalError" => "EvalError",
            "URIError" => "URIError",
            "AggregateError" => "AggregateError",
            _ => "Error",
        };
        let o = self.heap.alloc(ObjectData::Error {
            shape: Shape::new(ObjKind::Error, Atom::from(kind_s)),
            proto: Some(proto),
            props: PropMap::new(),
            err: ErrorData { kind: kind_s, dom: None },
        });
        if !msg.is_empty() {
            let k = PropKey::Atom(self.intern("message"));
            self.define(o, k, Prop::data(JSValue::from(Rc::<str>::from(msg)), PropFlags { writable: true, enumerable: false, configurable: true }));
        }
        JSValue::Object(o)
    }

    /// Allocate an ordinary proto object with a given proto+class (realm builder).
    pub fn alloc_proto(&mut self, kind: ObjKind, class: &str, proto: Option<JSObject>) -> JSObject {
        self.heap.alloc(ObjectData::Ordinary {
            shape: Shape::new(kind, Atom::from(class)),
            proto,
            props: PropMap::new(),
        })
    }

    /// True when the running native ctor was invoked directly (`new F()`),
    /// not via `super()`/Reflect.construct from a subclass.
    pub fn new_target_is_direct(&self, f: JSObject) -> bool {
        matches!((&self.ctor_new_target, &JSValue::Object(f)), (JSValue::Object(t), JSValue::Object(o)) if t == o)
    }

    pub fn new_function_js(&mut self, body: crate::object::FnBody, env: Option<Rc<Environment>>, name: Option<Atom>, arrow_this: Option<JSValue>) -> JSValue {
        // spec 20.2.4.3/function [[Length]]: number of leading parameters
        // without initializers — counting stops at the FIRST default/rest
        let length = body.params.iter().take_while(|p| !p.rest && p.default.is_none()).count();
        let is_arrow = body.is_arrow;
        let is_gen = body.is_generator;
        let body_span = body.span;
        let proto_obj = self.new_plain();
        let po = proto_obj.as_object().unwrap();
        let fproto = self.realm.function_proto;
        let func = self.heap.alloc(ObjectData::Function {
            shape: Shape::new(ObjKind::Function, Atom::from("Function")),
            proto: Some(fproto),
            props: PropMap::new(),
            func: FnData {
                flavor: FnFlavor::Js(Rc::new(body)),
                env,
                proto_obj: Some(po),
                home: None,
                length,
                name: name.clone(),
                class_ctor: false,
                fields: Rc::new(Vec::new()),
                arrow_this,
                arrow_nt: None,
                src: self.fn_span(body_span),
            },
        });
        // spec order for function own props: `length`, `name`, `prototype`
        let len_key = PropKey::Atom(self.intern("length"));
        self.define(func, len_key, Prop::data(JSValue::int(length as i32), PropFlags { writable: false, enumerable: false, configurable: true }));
        let name_key = PropKey::Atom(self.intern("name"));
        self.define(func, name_key, Prop::data(JSValue::from(name.map(|a| a.0.clone()).unwrap_or_else(|| Rc::from(""))), PropFlags { writable: false, enumerable: false, configurable: true }));
        if !is_arrow && !is_gen {
            let ctor_key = PropKey::Atom(self.intern("constructor"));
            self.define(po, ctor_key, Prop::data(JSValue::Object(func), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO));
            let proto_key = PropKey::Atom(self.intern("prototype"));
            self.define(func, proto_key, Prop::data(proto_obj, PropFlags { writable: true, enumerable: false, configurable: false }));
        }
        JSValue::Object(func)
    }

    /// Native function; `data` is stashed (trampolines read it via `fn_data`).
    pub fn new_native_fn(&mut self, name: &str, length: usize, call: NativeFn, data: JSValue) -> JSValue {
        let name_a = self.intern(name);
        let fproto = self.realm.function_proto;
        let f = self.heap.alloc(ObjectData::Function {
            shape: Shape::new(ObjKind::Function, Atom::from("Function")),
            proto: Some(fproto),
            props: PropMap::new(),
            func: FnData {
                flavor: FnFlavor::Native { call, name: name_a.clone(), length },
                env: None,
                proto_obj: None,
                home: None,
                length,
                name: Some(name_a.clone()),
                class_ctor: false,
                fields: Rc::new(Vec::new()),
                arrow_this: None,
                arrow_nt: None,
                src: None,
            },
        });
        // property order per spec/node: `length` precedes `name`; the
        // engine-internal `$data` slot is never observable
        let lk = PropKey::Atom(self.intern("length"));
        self.define(f, lk, Prop::data(JSValue::int(length as i32), PropFlags { writable: false, enumerable: false, configurable: true }));
        let nk = PropKey::Atom(self.intern("name"));
        self.define(f, nk, Prop::data(JSValue::Str(JsStr::new(name_a.0.clone())), PropFlags { writable: false, enumerable: false, configurable: true }));
        if !data.is_undefined() {
            let dk = PropKey::Atom(self.intern("$data"));
            self.define(f, dk, Prop::data(data, PropFlags::HIDDEN));
        }
        JSValue::Object(f)
    }

    /// Native constructor + its `.prototype` (class-shaped) + proto.constructor.
    pub fn new_native_ctor(&mut self, name: &str, length: usize, construct: NativeCtor, data: JSValue, proto_kind: Option<(ObjKind, &str)>) -> JSValue {
        let name_a = self.intern(name);
        let (pk, pc) = proto_kind.unwrap_or((ObjKind::Ordinary, name));
        let fproto = self.realm.function_proto;
        let f = self.heap.alloc(ObjectData::Function {
            shape: Shape::new(ObjKind::Function, Atom::from("Function")),
            proto: Some(fproto),
            props: PropMap::new(),
            func: FnData {
                flavor: FnFlavor::NativeCtor { construct, name: name_a.clone(), length },
                env: None,
                proto_obj: None,
                home: None,
                length,
                name: Some(name_a.clone()),
                class_ctor: false,
                fields: Rc::new(Vec::new()),
                arrow_this: None,
                arrow_nt: None,
                src: None,
            },
        });
        // spec order: `length`, `name`, `prototype`; the engine-internal
        // `$data` slot stays hidden (never enumerable / observable)
        let lk = PropKey::Atom(self.intern("length"));
        self.define(f, lk, Prop::data(JSValue::int(length as i32), PropFlags { writable: false, enumerable: false, configurable: true }));
        let nk = PropKey::Atom(self.intern("name"));
        self.define(f, nk, Prop::data(JSValue::Str(JsStr::new(name_a.0.clone())), PropFlags { writable: false, enumerable: false, configurable: true }));
        let po = self.alloc_proto(pk, pc, Some(self.realm.object_proto));
        let proto_key = PropKey::Atom(self.intern("prototype"));
        self.define(f, proto_key, Prop::data(JSValue::Object(po), PropFlags { writable: true, enumerable: false, configurable: false }));
        let ctor_key = PropKey::Atom(self.intern("constructor"));
        self.define(po, ctor_key, Prop::data(JSValue::Object(f), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO));
        if !data.is_undefined() {
            let dk = PropKey::Atom(self.intern("$data"));
            self.define(f, dk, Prop::data(data, PropFlags::HIDDEN));
        }
        JSValue::Object(f)
    }

    /// The `home` slot (unused for natives; reused for namespace sources).
    pub fn fn_home(&self, func: JSObject) -> Option<JSObject> {
        match self.heap.get(func) {
            Some(ObjectData::Function { func: fd, .. }) => fd.home,
            _ => None,
        }
    }

    /// Native fn with `home` set (star-namespace source).
    pub fn new_native_fn_with_home(&mut self, name: &str, length: usize, call: NativeFn, data: JSValue, home: JSObject) -> JSValue {
        let v = self.new_native_fn(name, length, call, data);
        if let JSValue::Object(o) = v {
            if let Some(ObjectData::Function { func, .. }) = self.heap.get_mut(o) {
                func.home = Some(home);
            }
        }
        v
    }

    /// The captured environment of any function (JS or native).
    pub fn fn_env(&self, func: JSObject) -> Option<Rc<crate::runtime::Environment>> {
        match self.heap.get(func) {
            Some(ObjectData::Function { func: fd, .. }) => fd.env.clone(),
            _ => None,
        }
    }

    /// Native fn with an explicit captured env (module namespace getters).
    pub fn new_native_fn_in_env(&mut self, name: &str, length: usize, call: NativeFn, data: JSValue, env: Option<Rc<crate::runtime::Environment>>) -> JSValue {
        let v = self.new_native_fn(name, length, call, data);
        if let JSValue::Object(o) = v {
            if let Some(ObjectData::Function { func, .. }) = self.heap.get_mut(o) {
                func.env = env;
            }
        }
        v
    }

    /// Read the hidden `$data` of a native fn (identity magic).
    pub fn fn_data(&self, func: JSObject) -> JSValue {
        let k = PropKey::Atom(Atom::from("$data"));
        match self.heap.own_prop(func, &k) {
            Some(Prop::Data { value, .. }) => value.clone(),
            _ => JSValue::Undefined,
        }
    }

    /// The native flavor's `name` atom for native fns (for diagnostics).
    pub fn fn_native_name(&self, func: JSObject) -> Option<&str> {
        match self.heap.get(func) {
            Some(ObjectData::Function { func: fd, .. }) => match &fd.flavor {
                FnFlavor::Native { name, .. } | FnFlavor::NativeCtor { name, .. } => Some(name.as_str()),
                _ => None,
            },
            _ => None,
        }
    }

    // ——— property algorithms ———

    pub fn find_own(&self, start: JSObject, k: &PropKey) -> Option<(JSObject, Prop)> {
        let mut cur = Some(start);
        while let Some(o) = cur {
            if let Some(p) = self.heap.own_prop(o, &k) {
                return Some((o, p.clone()));
            }
            if let Some(p) = self.exotic_prop(o, k) {
                return Some((o, p));
            }
            cur = self.heap.proto_of(o).flatten();
        }
        None
    }

    /// The exotic slots that live OUTSIDE `props` (spec 10.4.1): an array's
    /// dense `length` and present non-hole indices, a typed array's
    /// `length`/elements. `own_prop` sees only the props map, so every
    /// prototype-chain walk must consult this too — an ordinary object whose
    /// `[[Prototype]]` is an array inherits its live `length` and elements
    /// (the ~380-test subclassed-array cluster: `Foo.prototype = [1,2,3]`).
    fn exotic_prop(&self, o: JSObject, k: &PropKey) -> Option<Prop> {
        let od = self.heap.get(o)?;
        // sealing rewrites the exotic slots' flags exactly like it rewrites
        // the props map's (freeze: writable off; seal: configurable off)
        let (sealed, frozen) =
            shape_of(od).map_or((false, false), |s| (s.sealed, s.frozen));
        match (od, k) {
            (ObjectData::Array { data, .. }, PropKey::Atom(a)) if a.as_str() == "length" => {
                Some(Prop::data(
                    JSValue::uint(data.length),
                    PropFlags {
                        writable: !frozen,
                        enumerable: false,
                        configurable: false,
                    },
                ))
            }
            (ObjectData::Array { data, .. }, PropKey::Index(i)) => {
                let i = *i as usize;
                // absent / hole indices synthesize NOTHING — the walk keeps
                // climbing (ng parity: holes fall through the chain)
                if i < data.length as usize && !data.is_hole(i) {
                    Some(Prop::data(
                        data.elems.get(i).cloned().unwrap_or(JSValue::Undefined),
                        PropFlags {
                            writable: !frozen,
                            enumerable: true,
                            configurable: !sealed,
                        },
                    ))
                } else {
                    None
                }
            }
            (ObjectData::TypedArray { view, .. }, PropKey::Atom(a)) if a.as_str() == "length" => {
                Some(Prop::data(JSValue::uint(view.length as u32), PropFlags::READ_ONLY))
            }
            _ => None,
        }
    }

    /// Chain-step lookup: props map first, then the exotic slots.
    #[inline]
    fn chain_prop(&self, o: JSObject, k: &PropKey) -> Option<Prop> {
        if let Some(p) = self.heap.own_prop(o, k) {
            return Some(p.clone());
        }
        self.exotic_prop(o, k)
    }

    /// `v[key]` — OrdinaryGet incl. dense arrays, typed arrays, string exotics, getters.
    pub fn get(&mut self, v: JSValue, key: JSValue) -> JsResult<JSValue> {
        match v {
            JSValue::Undefined => Err(JsError::type_err(format!("cannot read property '{}' of undefined", key_hint(self, &key)))),
            JSValue::Null => Err(JsError::type_err(format!("cannot read property '{}' of null", key_hint(self, &key)))),
            JSValue::Object(o) => self.get_obj(o, key),
            prim => {
                let k = self.to_property_key(key)?;
                self.get_prim_key(prim, &k)
            }
        }
    }

    /// `v[k]` with the property key ALREADY resolved. A compound assignment
    /// converts ToPropertyKey once for its reference and reuses the key for
    /// both the [[Get]] and the [[Set]] (spec 13.15.2), so the key's
    /// `toString`/`Symbol.toPrimitive` side effects run exactly once.
    pub fn get_key(&mut self, v: JSValue, k: &PropKey) -> JsResult<JSValue> {
        match v {
            JSValue::Undefined => Err(JsError::type_err("cannot read property of undefined")),
            JSValue::Null => Err(JsError::type_err("cannot read property of null")),
            JSValue::Object(o) => self.get_obj_key(o, k),
            prim => self.get_prim_key(prim, k),
        }
    }

    fn get_prim_key(&mut self, prim: JSValue, k: &PropKey) -> JsResult<JSValue> {
        let proto = match prim {
            JSValue::Str(_) => Some(self.realm.string_proto),
            JSValue::Number(_) => Some(self.realm.number_proto),
            JSValue::Bool(_) => Some(self.realm.boolean_proto),
            JSValue::Symbol(_) => Some(self.realm.symbol_proto),
            _ => None,
        };
        let proto = match proto {
            Some(p) => p,
            None => return Ok(JSValue::Undefined),
        };
        if let JSValue::Str(ref s) = prim {
            if let PropKey::Index(i) = k {
                return match utf16_char_at(s, *i as usize) {
                    Some(c) => Ok(JSValue::from(Rc::<str>::from(c.to_string().as_str()))),
                    None => Ok(JSValue::Undefined),
                };
            }
            if let PropKey::Atom(ref a) = k {
                if a.as_str() == "length" {
                    return Ok(JSValue::uint(utf16_len(s) as u32));
                }
            }
        }
        match self.find_own(proto, k) {
            None => Ok(JSValue::Undefined),
            Some((_, Prop::Data { value, .. })) => Ok(value),
            Some((_, Prop::Accessor { get, .. })) => {
                if get.is_undefined() {
                    Ok(JSValue::Undefined)
                } else {
                    self.call(get, prim, &[])
                }
            }
        }
    }

    pub fn get_obj(&mut self, o: JSObject, key: JSValue) -> JsResult<JSValue> {
        let k = self.to_property_key(key)?;
        self.get_obj_key(o, &k)
    }

    pub fn get_obj_key(&mut self, o: JSObject, k: &PropKey) -> JsResult<JSValue> {
        self.get_key_rx(o, k, JSValue::Object(o))
    }

    /// OrdinaryGet-with-receiver (spec 10.4.5 / OrdinaryGetWithReceiver):
    /// one spine for exotic reads (dense Array, TypedArray, String-wrapper
    /// chars), own slots and the `[[GetPrototypeOf]]`-based chain walk;
    /// accessors and proxy ancestors receive `receiver` verbatim.
    pub fn get_key_rx(&mut self, o: JSObject, k: &PropKey, receiver: JSValue) -> JsResult<JSValue> {
        // Proxy: [[Get]] — trap (this=handler, receiver=receiver) plus the
        // post-trap invariants; absent trap → the target's own [[Get]]
        // (exotic targets included).
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_get(self, o, k, receiver);
        }
        if let Some(ObjectData::Array { data, props, .. }) = self.heap.get(o) {
            if let PropKey::Index(i) = k {
                // a redefined index (accessor / non-default flags) lives in
                // `props` and shadows the dense slot (spec 10.4.1.4); a plain
                // index reads the dense buffer
                if let Some(p) = props.get(k) {
                    return match p {
                        Prop::Data { value, .. } => Ok(value.clone()),
                        Prop::Accessor { get, .. } => {
                            if get.is_undefined() {
                                Ok(JSValue::Undefined)
                            } else {
                                self.call(get.clone(), receiver, &[])
                            }
                        }
                    };
                }
                let hit = match data.elems.get(*i as usize) {
                    Some(v) if !data.is_hole(*i as usize) => Some(v.clone()),
                    _ => None,
                };
                if let Some(v) = hit {
                    return Ok(v);
                }
                // a HOLE (or out-of-range index) is an ABSENT index: the
                // placeholder `undefined` does not answer — OrdinaryGet
                // consults the prototype chain (ng: JS_TryGetPropertyInt64);
                // `Array.prototype[3] = 3; [0,,2,,4][3]` is 3
            }
            if let PropKey::Atom(a) = &k {
                if a.as_str() == "length" {
                    return Ok(JSValue::uint(data.length));
                }
            }
        }
        if let Some(ObjectData::TypedArray { view, .. }) = self.heap.get(o) {
            if let PropKey::Index(i) = k {
                return self.ta_get(o, *i);
            }
            if let PropKey::Atom(a) = &k {
                if a.as_str() == "length" {
                    return Ok(JSValue::uint(view.length as u32));
                }
            }
        }
        // String-wrapper exotic indices (spec 20.1.1.4): chars read off the
        // wrapped primitive, `length` its UTF-16 length
        if let Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) = self.heap.get(o) {
            if let PropKey::Index(i) = k {
                return match utf16_char_at(s, *i as usize) {
                    Some(c) => Ok(JSValue::from(Rc::<str>::from(c.to_string().as_str()))),
                    None => Ok(JSValue::Undefined),
                };
            }
            if let PropKey::Atom(a) = &k {
                if a.as_str() == "length" {
                    return Ok(JSValue::uint(utf16_len(s) as u32));
                }
            }
        }
        // own slot first; an accessor runs with the RECEIVER as `this`
        if let Some(p) = self.heap.own_prop(o, k) {
            return match p {
                Prop::Data { value, .. } => Ok(value.clone()),
                Prop::Accessor { get, .. } => {
                    if get.is_undefined() {
                        Ok(JSValue::Undefined)
                    } else {
                        self.call(get.clone(), receiver, &[])
                    }
                }
            };
        }
        // OrdinaryGet chain walk (spec 10.4.5): the prototype chain is
        // `[[GetPrototypeOf]]`-based and a proxy anywhere up the chain
        // owns the answer through its own [[Get]] — traps stay observable,
        // receiver stays the original receiver.
        let mut cur = crate::builtins::proxy::trapped_get_proto(self, o)?;
        while let Some(c) = cur {
            if crate::builtins::proxy::is_proxy(self, c) {
                return crate::builtins::proxy::trapped_get(self, c, k, receiver);
            }
            // TypedArray ancestor: elements live in the backing buffer, not
            // props; the exotic slot answers through ta_get
            if let PropKey::Index(i) = k {
                let inb = matches!(self.heap.get(c), Some(ObjectData::TypedArray { view, .. }) if (*i as usize) < view.length);
                if inb {
                    return self.ta_get(c, *i);
                }
            }
            if let Some(p) = self.chain_prop(c, k) {
                return match p {
                    Prop::Data { value, .. } => Ok(value),
                    Prop::Accessor { get, .. } => {
                        if get.is_undefined() {
                            Ok(JSValue::Undefined)
                        } else {
                            self.call(get, receiver, &[])
                        }
                    }
                };
            }
            cur = crate::builtins::proxy::trapped_get_proto(self, c)?;
        }
        Ok(JSValue::Undefined)
    }

    /// `key in v`.
    pub fn has(&mut self, v: JSValue, key: JSValue) -> JsResult<bool> {
        let o = match v {
            JSValue::Object(o) => o,
            JSValue::Str(ref s) => {
                let k = self.to_property_key(key)?;
                if let PropKey::Index(i) = k {
                    return Ok((i as usize) < utf16_len(s));
                }
                return Ok(self.find_own(self.realm.string_proto, &k).is_some());
            }
            _ => return Err(JsError::type_err("Cannot use 'in' operator")),
        };
        let k = self.to_property_key(key)?;
        // Proxy: [[HasProperty]] — trap plus invariants (a falsy trap may
        // not hide a non-configurable target key; the target check runs
        // through the trap-aware descriptor read and IsExtensible, bug1626).
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_has(self, o, &k);
        }
        if let Some(ObjectData::Array { data, .. }) = self.heap.get(o) {
            if let PropKey::Index(i) = &k {
                // in-bounds non-hole index → own property; out of bounds
                // (and, matching quickjs-ng, holes) fall through to the
                // prototype chain walk below
                if (*i as usize) < data.length as usize && !data.is_hole(*i as usize) {
                    return Ok(true);
                }
            }
        }
        // String-wrapper and TypedArray exotic indices live outside
        // `props` (they mirror the synthesized descriptors the gopd spine
        // hands back)
        if let PropKey::Index(i) = &k {
            match self.heap.get(o) {
                Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => {
                    if (*i as usize) < utf16_len(s) {
                        return Ok(true);
                    }
                }
                Some(ObjectData::TypedArray { view, .. }) => {
                    if (*i as usize) < view.length {
                        return Ok(true);
                    }
                }
                _ => {}
            }
        }
        if self.heap.own_prop(o, &k).is_some() {
            return Ok(true);
        }
        // the prototype chain walk is `[[GetPrototypeOf]]`-based (spec
        // 7.3.9): a proxy anywhere up the chain gets its `has` trap asked
        let mut cur = crate::builtins::proxy::trapped_get_proto(self, o)?;
        while let Some(c) = cur {
            if crate::builtins::proxy::is_proxy(self, c) {
                return crate::builtins::proxy::trapped_has(self, c, &k);
            }
            if self.heap.own_prop(c, &k).is_some() || self.exotic_prop(c, &k).is_some() {
                return Ok(true);
            }
            cur = crate::builtins::proxy::trapped_get_proto(self, c)?;
        }
        Ok(false)
    }

    /// OrdinarySet incl. dense arrays, length, strict rules.
    /// [[Set]] with the key ALREADY resolved (see `get_key`).
    pub fn set_key(&mut self, v: JSValue, k: &PropKey, value: JSValue, strict: bool) -> JsResult<()> {
        match v {
            JSValue::Undefined | JSValue::Null => Err(JsError::type_err("cannot set property of nullish")),
            JSValue::Object(o) => self.set_obj_key(o, k, value, strict),
            // primitive base: ToObject wrapper, then [[Set]] (prototype chain
            // consulted; expandos land on the throwaway wrapper)
            _ => {
                let o = self.to_object(v)?;
                self.set_obj_key(o, k, value, strict)
            }
        }
    }

    pub fn set(&mut self, v: JSValue, key: JSValue, value: JSValue, strict: bool) -> JsResult<()> {
        match v {
            JSValue::Undefined => Err(JsError::type_err(format!("cannot set property '{}' of undefined", key_hint(self, &key)))),
            JSValue::Null => Err(JsError::type_err(format!("cannot set property '{}' of null", key_hint(self, &key)))),
            JSValue::Object(o) => self.set_obj(o, key, value, strict),
            // spec 6.2.3.2 PutValue: a primitive base is ToObject()'d and
            // [[Set]] runs against the fresh wrapper (the prototype chain is
            // consulted — a Proxy on Number.prototype MUST observe the set);
            // an ordinary expando lands on the throwaway wrapper and vanishes.
            // strict mode: writes to a primitive base are a TypeError
            // (auto-boxing-strict)
            _ if strict => Err(JsError::type_err(format!("Cannot assign to read only property '{}' of {}", key_hint(self, &key), self.typeof_value(v)))),
            _ => {
                let o = self.to_object(v)?;
                self.set_obj(o, key, value, strict)
            }
        }
    }

    pub fn set_obj(&mut self, o: JSObject, key: JSValue, value: JSValue, strict: bool) -> JsResult<()> {
        let k = self.to_property_key(key)?;
        self.set_obj_key(o, &k, value, strict)
    }

    pub fn set_obj_key(&mut self, o: JSObject, k: &PropKey, value: JSValue, strict: bool) -> JsResult<()> {
        // Proxy: [[Set]] — trap plus invariants; falsish throws strict
        // ("proxy: cannot set property"); the trap owns the write.
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_set(self, o, k, value, JSValue::Object(o), strict);
        }
        // TypedArray: index writes go to the backing buffer (`ta_set`
        // no-ops out-of-range and detached), `length` is a non-writable
        // data slot (reject: false sloppy, TypeError strict); other keys
        // stay ordinary expandos.
        if matches!(self.heap.get(o), Some(ObjectData::TypedArray { .. })) {
            match k {
                PropKey::Index(i) => return self.ta_set(o, *i, value),
                PropKey::Atom(a) if a.as_str() == "length" => {
                    return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
                }
                _ => {}
            }
        }
        // String-wrapper chars/`length` are read-only exotic slots
        // (spec 20.1.1.4): `Object("ab")[0] = "z"` rejects (silent sloppy,
        // TypeError strict) — never an expando shadow.
        if let Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) = self.heap.get(o) {
            let exotic = match k {
                PropKey::Index(i) => (*i as usize) < utf16_len(s),
                PropKey::Atom(a) => a.as_str() == "length",
                PropKey::Symbol(_) => false,
            };
            if exotic {
                return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
            }
        }
        let is_array = matches!(self.heap.get(o), Some(ObjectData::Array { .. }));
        if is_array {
            match k {
                PropKey::Index(i) => {
                    let i = *i as usize;
                    // ONE mutable borrow drives the whole dense path; the
                    // profile showed 4-6 re-borrows and two cloned `own_prop`
                    // probes per `tab[i] = v`
                    let (present, sealed, walk_chain) = match self.heap.get_mut(o) {
                        Some(ObjectData::Array { data, props, .. }) => {
                            match props.get(k) {
                                // a props-held index (redefined accessor /
                                // non-default flags) owns the write through
                                // OrdinarySet semantics; the dense buffer is
                                // not consulted
                                Some(Prop::Accessor { set, .. }) => {
                                    let set = set.clone();
                                    if set.is_undefined() {
                                        return if strict { Err(JsError::type_err("Cannot set property with no setter")) } else { Ok(()) };
                                    }
                                    self.call(set, JSValue::Object(o), &[value])?;
                                    return Ok(());
                                }
                                Some(Prop::Data { flags, .. }) => {
                                    let flags = *flags;
                                    if !flags.writable {
                                        return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
                                    }
                                    // writable props-held index: overwrite in
                                    // place, keeping its flags (`define` routes
                                    // plain back to dense)
                                    if let Some(Prop::Data { value: slot, .. }) = props.get_mut(k) {
                                        *slot = value;
                                    }
                                    return Ok(());
                                }
                                None => {}
                            }
                            let present = i < data.elems.len() && !data.is_hole(i);
                            if present {
                                // a PRESENT element: overwrite in place (the
                                // chain is not consulted)
                                data.elems[i] = value;
                                data.clear_hole(i);
                                return Ok(());
                            }
                            // absent index: sealed/frozen gates the add
                            let sealed = shape_of(self.heap.get(o).ok_or_else(|| JsError::type_err("non-extensible"))?).map_or(false, |s| s.sealed || s.frozen);
                            // OrdinarySetWithOwnDescriptor walks the proto
                            // chain for the absent key — a setter or proxy
                            // trap there owns the write and the slot stays
                            // absent (node/ng agree). A chain whose every
                            // props map holds NO integer keys provably has no
                            // own descriptor for `i`, so the walk is skipped.
                            let mut walk = true;
                            let mut cur = self.heap.proto_of(o).flatten();
                            let mut clean = true;
                            while let Some(po) = cur {
                                if crate::builtins::proxy::is_proxy(self, po) {
                                    clean = false;
                                    break;
                                }
                                // an array ancestor owns its dense indices as
                                // exotic slots — props_of alone would miss them
                                if let Some(ObjectData::Array { data, .. }) = self.heap.get(po) {
                                    if (i as u32) < data.length && !data.is_hole(i) {
                                        clean = false;
                                        break;
                                    }
                                }
                                let idx_free = self.heap.props_of(po).map_or(false, |p| p.idx_keys() == 0);
                                if !idx_free {
                                    clean = false;
                                    break;
                                }
                                cur = self.heap.proto_of(po).flatten();
                            }
                            if clean {
                                walk = false;
                            }
                            (present, sealed, walk)
                        }
                        _ => return Err(JsError::type_err("non-array in array store")),
                    };
                    let _ = present;
                    if walk_chain {
                        // full OrdinarySetWithOwnDescriptor chain walk; a
                        // setter/trap owns the write even on a sealed
                        // receiver (extensibility gates only the create), so
                        // the walk runs before the sealed reject
                        let mut cur = self.heap.proto_of(o).flatten();
                        while let Some(po) = cur {
                            if crate::builtins::proxy::is_proxy(self, po) {
                                crate::builtins::proxy::check_live(self, po)?;
                                return crate::builtins::proxy::trapped_set(self, po, k, value, JSValue::Object(o), strict);
                            }
                            match self.chain_prop(po, k) {
                                Some(Prop::Accessor { set, .. }) => {
                                    if set.is_undefined() {
                                        return if strict { Err(JsError::type_err("Cannot set property with no setter")) } else { Ok(()) };
                                    }
                                    self.call(set, JSValue::Object(o), &[value])?;
                                    return Ok(());
                                }
                                Some(Prop::Data { flags, .. }) => {
                                    if !flags.writable {
                                        return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
                                    }
                                    break;
                                }
                                None => cur = self.heap.proto_of(po).flatten(),
                            }
                        }
                    }
                    if sealed {
                        return if strict { Err(JsError::type_err("Cannot add property, object is not extensible")) } else { Ok(()) };
                    }
                    // dense store (extensible, no trap owns the write)
                    if let Some(ObjectData::Array { data, .. }) = self.heap.get_mut(o) {
                        if i < data.elems.len() {
                            data.elems[i] = value;
                            data.clear_hole(i);
                        } else {
                            data.elems.resize(i, JSValue::Undefined);
                            data.elems.push(value);
                            if (i as u32) >= data.length {
                                data.length = i as u32 + 1;
                            }
                        }
                    }
                    return Ok(());
                }
                PropKey::Atom(a) if a.as_str() == "length" => return self.set_array_length(o, value, strict),
                _ => {}
            }
        }
        // own slot: ONE mutable probe decides both arms (data: move the
        // value in place keeping flags; accessor: run the setter)
        match self.heap.own_prop_mut(o, k) {
            Some(Prop::Data { value: slot, flags }) => {
                if !flags.writable {
                    return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
                }
                *slot = value;
                return Ok(());
            }
            Some(Prop::Accessor { set, .. }) => {
                let set = set.clone();
                if set.is_undefined() {
                    return if strict { Err(JsError::type_err("Cannot set property with no setter")) } else { Ok(()) };
                }
                self.call(set, JSValue::Object(o), &[value])?;
                return Ok(());
            }
            None => {}
        }
        // OrdinarySet (spec 10.4.4.5 step 4): walk the proto chain; a
        // Proxy ancestor's [[Set]] is RECURSED into (its trap must run — a
        // spy on Number.prototype observes the set); an ordinary ancestor
        // with an accessor fires the setter, with non-writable data blocks.
        let mut cur = self.heap.proto_of(o).flatten();
        while let Some(po) = cur {
            if crate::builtins::proxy::is_proxy(self, po) {
                crate::builtins::proxy::check_live(self, po)?;
                return crate::builtins::proxy::trapped_set(self, po, k, value, JSValue::Object(o), strict);
            }
            match self.chain_prop(po, k) {
                Some(Prop::Accessor { set, .. }) => {
                    if set.is_undefined() {
                        return if strict { Err(JsError::type_err("Cannot set property with no setter")) } else { Ok(()) };
                    }
                    self.call(set, JSValue::Object(o), &[value])?;
                    return Ok(());
                }
                Some(Prop::Data { flags, .. }) => {
                    if !flags.writable {
                        return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(()) };
                    }
                    // writable data ancestor: shadow it on the receiver below
                    break;
                }
                None => cur = self.heap.proto_of(po).flatten(),
            }
        }
        let sealed = shape_of(self.heap.get(o).ok_or_else(|| JsError::type_err("non-extensible"))?).map_or(false, |s| s.sealed || s.frozen);
        if sealed {
            return if strict { Err(JsError::type_err("Cannot add property, object is not extensible")) } else { Ok(()) };
        }
        self.define(o, k.clone(), Prop::data(value, PropFlags::DEFAULT));
        Ok(())
    }

    fn set_array_length(&mut self, o: JSObject, v: JSValue, strict: bool) -> JsResult<()> {
        let n = self.to_number(v)?;
        let t = crate::number::to_integer(n);
        if !n.is_finite() || t < 0.0 || t > 4294967295.0 || n.trunc() != t {
            return Err(JsError::range_err("Invalid array length"));
        }
        let target = t as u32;
        if let Some(ObjectData::Array { data, .. }) = self.heap.get_mut(o) {
            if target < data.length {
                // shrinking truncates the buffer and the hole marks with it
                data.elems.truncate(target as usize);
                data.holes.retain(|h| *h < target);
            }
            // growing past the buffer stays virtual: [elems.len(), length)
            // reads undefined, reports absent, and materializes on write.
            data.length = target;
            let _ = strict;
            Ok(())
        } else {
            Ok(())
        }
    }

    fn proto_excluding(&self, o: JSObject, k: &PropKey) -> Option<(JSObject, Prop)> {
        let mut cur = self.heap.proto_of(o).flatten();
        while let Some(po) = cur {
            if let Some(p) = self.chain_prop(po, k) {
                return Some((po, p));
            }
            cur = self.heap.proto_of(po).flatten();
        }
        None
    }

    /// DefineOwnProperty (unconditional set of a slot with flags).
    pub fn define(&mut self, o: JSObject, k: PropKey, p: Prop) {
        // unified array index model (spec 10.4.1.4): a plain W/E/C data index
        // lives in the dense buffer (props cleared); an index with any other
        // flags or an accessor lives in `props` and punches its dense slot to
        // a hole. One key lives in at most one space, so every reader agrees.
        // `length` drives the dense size; non-default length flags (rare)
        // ride in props and are merged by gopd.
        if let Some(od) = self.heap.get_mut(o) {
            if let ObjectData::Array { data, props, .. } = od {
                match (&k, &p) {
                    (PropKey::Index(ii), Prop::Data { value, flags }) => {
                        let i = *ii as usize;
                        if flags.writable && flags.enumerable && flags.configurable {
                            if i >= data.elems.len() {
                                data.elems.resize(i, JSValue::Undefined);
                                data.elems.push(value.clone());
                            } else {
                                data.elems[i] = value.clone();
                            }
                            data.clear_hole(i);
                            if (i as u32) >= data.length {
                                data.length = i as u32 + 1;
                            }
                            props.remove(&k);
                            return;
                        }
                        if i < data.elems.len() {
                            data.elems[i] = JSValue::Undefined;
                            data.mark_hole(i);
                        }
                        if (i as u32) >= data.length {
                            data.length = i as u32 + 1;
                        }
                    }
                    (PropKey::Index(ii), Prop::Accessor { .. }) => {
                        let i = *ii as usize;
                        if i < data.elems.len() {
                            data.elems[i] = JSValue::Undefined;
                            data.mark_hole(i);
                        }
                        if (i as u32) >= data.length {
                            data.length = i as u32 + 1;
                        }
                    }
                    (PropKey::Atom(a), Prop::Data { value, flags }) if a.as_str() == "length" => {
                        // length value is already numeric here (ToNumber ran
                        // in the ODP/set builtin before defining)
                        let n = value.as_number().map(|n| n as u32).unwrap_or(data.length);
                        if (n as usize) < data.elems.len() {
                            data.elems.truncate(n as usize);
                            data.holes.retain(|h| *h < n);
                        }
                        data.length = n;
                        // keep non-default length flags visible to gopd
                        if !(flags.writable && !flags.enumerable && !flags.configurable) {
                            own_set_any(od, k.clone(), Prop::data(JSValue::uint(n), *flags));
                            return;
                        }
                        props.remove(&k);
                        return;
                    }
                    _ => {}
                }
            }
            own_set_any(od, k, p);
            return;
        }
    }

    pub fn define_value(&mut self, o: JSObject, k: PropKey, value: JSValue, flags: PropFlags) {
        self.define(o, k, Prop::data(value, flags));
    }

    /// NamedEvaluation of anonymous functions (spec 10.2.1.3 RS
    /// AnonymousFunctionDefinitions): an anonymous function created in an
    /// inferring position (`var x = function(){}`, `{ foo: function(){} }`,
    /// `{ foo(){} }`, `class { foo = function(){} }`, `{foo = fn}` in
    /// destructuring/params, …) receives `name` as its `name` own property
    /// (non-enumerable, configurable, non-writable — matching the slot the
    /// creation site wrote). Non-functions and already-named functions are
    /// left untouched.
    pub fn set_anon_name(&mut self, v: JSValue, name: &str) {
        let Some(o) = v.as_object() else { return };
        if !matches!(self.heap.get(o), Some(ObjectData::Function { .. })) {
            return;
        }
        let nk = PropKey::Atom(self.intern("name"));
        let anon = match self.get_own_prop_with(o, &nk) {
            Some(Prop::Data { value: JSValue::Str(s), .. }) => s.is_empty(),
            _ => false,
        };
        if anon {
            self.define(o, nk, Prop::data(JSValue::Str(JsStr::new(Rc::from(name))), PropFlags { writable: false, enumerable: false, configurable: true }));
        }
    }

    pub fn define_accessor(&mut self, o: JSObject, k: PropKey, get: JSValue, set: JSValue, flags: PropFlags) {
        self.define(o, k, Prop::accessor(get, set, flags));
    }

    pub fn delete(&mut self, o: JSObject, key: JSValue, strict: bool) -> JsResult<bool> {
        let k = self.to_property_key(key)?;
        // Proxy: [[Delete]] — trap plus invariants against the trap-aware
        // target (bug1626: IsExtensible may throw through the trap).
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_delete(self, o, &k, strict);
        }
        let props = match self.heap.get_mut(o) {
            Some(od) => match od {
                ObjectData::Ordinary { props, .. }
                | ObjectData::Array { props, .. }
                | ObjectData::Function { props, .. }
                | ObjectData::Error { props, .. }
                | ObjectData::Wrapper { props, .. }
                | ObjectData::Date { props, .. }
                | ObjectData::RegExp { props, .. }
                | ObjectData::Map { props, .. }
                | ObjectData::Set { props, .. }
                | ObjectData::Weak { props, .. }
                | ObjectData::ArrayBuffer { props, .. }
                | ObjectData::TypedArray { props, .. }
                | ObjectData::DataView { props, .. }
                | ObjectData::Promise { props, .. } => props,
                _ => return Ok(true),
            },
            None => return Ok(true),
        };
        if let Some(p) = props.get(&k) {
            if !p.flags().configurable {
                return if strict { Err(JsError::type_err("Cannot delete property")) } else { Ok(false) };
            }
        }
        if props.has(&k) {
            return Ok(props.remove(&k).is_some());
        }
        // Array index delete: punch a hole (the slot keeps an `undefined`
        // placeholder, length is untouched, `in` reports absence).
        if let (Some(ObjectData::Array { data, .. }), PropKey::Index(i)) = (self.heap.get_mut(o), &k) {
            let i = *i as usize;
            if i < data.elems.len() {
                data.elems[i] = JSValue::Undefined;
                data.mark_hole(i);
            }
            return Ok(true);
        }
        // OrdinaryDelete on the exotic spaces (ng pins): live TypedArray
        // indices and String-wrapper chars are non-configurable (reject),
        // `length` is non-configurable on Arrays but an unmaterialized
        // exotic read on TypedArrays (both engines: delete → true); a key
        // genuinely absent from an ordinary object deletes successfully
        // (spec 10.4.6 step 1).
        match (self.heap.get(o), &k) {
            (Some(ObjectData::TypedArray { view, .. }), PropKey::Index(i)) => Ok((*i as usize) >= view.length),
            (Some(ObjectData::Array { .. }), PropKey::Atom(a)) => Ok(a.as_str() != "length"),
            (Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }), PropKey::Index(i)) => Ok((*i as usize) >= crate::context::utf16_len(s)),
            (Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. }), PropKey::Atom(a)) => Ok(a.as_str() != "length"),
            _ => Ok(true),
        }
    }

    // ——— conversions ———

    pub fn to_primitive(&mut self, v: JSValue, hint: crate::runtime::PreferredType) -> JsResult<JSValue> {
        if let JSValue::Symbol(s) = v {
            return Ok(JSValue::Symbol(s));
        }
        if !v.is_object() {
            return Ok(v);
        }
        let wks_tp = self.realm.wks.to_primitive.clone();
        if let Some(mo) = self.get(v.clone(), wks_tp)?.as_object() {
            if self.is_callable(mo) {
                let r = self.call(JSValue::Object(mo), v.clone(), &[JSValue::from(hint.as_str())])?;
                if !r.is_object() {
                    return Ok(r);
                }
                return Err(JsError::type_err("@@toPrimitive must return a primitive value"));
            }
        }
        let order: [&str; 2] = match hint {
            crate::runtime::PreferredType::String => ["toString", "valueOf"],
            _ => ["valueOf", "toString"],
        };
        for name in order {
            let m = self.get(v.clone(), JSValue::from(name))?;
            if let Some(mo) = m.as_object() {
                if self.is_callable(mo) {
                    let r = self.call(m, v.clone(), &[])?;
                    if !r.is_object() {
                        return Ok(r);
                    }
                }
            }
        }
        Err(JsError::type_err("Cannot convert object to primitive value"))
    }

    pub fn to_number(&mut self, v: JSValue) -> JsResult<f64> {
        match v {
            JSValue::Undefined => Ok(f64::NAN),
            JSValue::Null => Ok(0.0),
            JSValue::Bool(b) => Ok(if b { 1.0 } else { 0.0 }),
            JSValue::Number(n) => Ok(n),
            JSValue::Str(ref s) => Ok(crate::number::parse(s).unwrap_or(f64::NAN)),
            JSValue::Symbol(_) => Err(JsError::type_err("Cannot convert a Symbol value to a number")),
            JSValue::Object(_) => {
                let p = self.to_primitive(v, crate::runtime::PreferredType::Number)?;
                self.to_number(p)
            }
        }
    }

    pub fn to_string(&mut self, v: JSValue) -> JsResult<Rc<str>> {
        match v {
            JSValue::Undefined => Ok(Rc::from("undefined")),
            JSValue::Null => Ok(Rc::from("null")),
            JSValue::Bool(b) => Ok(Rc::from(if b { "true" } else { "false" })),
            JSValue::Number(n) => Ok(Rc::from(crate::number::to_js_string(n).as_str())),
            JSValue::Str(s) => Ok(s.rc().clone()),
            JSValue::Symbol(_) => Err(JsError::type_err("Cannot convert a Symbol value to a string")),
            JSValue::Object(_) => {
                let p = self.to_primitive(v, crate::runtime::PreferredType::String)?;
                self.to_string(p)
            }
        }
    }

    /// quickjs-style rendering of a thrown value ("Error: msg" for errors).
    pub fn format_uncaught(&mut self, v: &JSValue) -> String {
        if let JSValue::Object(o) = v {
            if let Some(ObjectData::Error { err, .. }) = self.heap.get(*o) {
                let kind = err.kind;
                // DOMException keeps name/message in dom slots (no own
                // message property); render "name: message" like quickjs.
                if kind == "DOMException" {
                    if let Some(dom) = &err.dom {
                        return if dom.message.is_empty() {
                            dom.name.to_string()
                        } else {
                            format!("{}: {}", dom.name, dom.message)
                        };
                    }
                }
                let msg = match self.heap.own_prop(*o, &PropKey::Atom(Atom::from("message"))) {
                    Some(Prop::Data { value: JSValue::Str(s), .. }) => s.to_string(),
                    _ => String::new(),
                };
                return if msg.is_empty() { kind.to_string() } else { format!("{kind}: {msg}") };
            }
        }
        match v {
            JSValue::Str(s) => format!("Uncaught {s}"),
            other => self.to_string(other.clone()).map(|s| s.to_string()).unwrap_or_else(|_| "Uncaught".to_string()),
        }
    }

    pub fn to_string_value(&mut self, v: JSValue) -> JsResult<JSValue> {
        Ok(JSValue::Str(JsStr::new(self.to_string(v)?)))
    }

    pub fn to_object(&mut self, v: JSValue) -> JsResult<JSObject> {
        match v {
            JSValue::Undefined | JSValue::Null => Err(JsError::type_err("Cannot convert undefined or null to object")),
            JSValue::Object(o) => Ok(o),
            prim => {
                let (proto, kind, cls): (Option<JSObject>, ObjKind, &str) = match prim {
                    JSValue::Str(_) => (Some(self.realm.string_proto), ObjKind::String, "String"),
                    JSValue::Number(_) => (Some(self.realm.number_proto), ObjKind::Number, "Number"),
                    JSValue::Bool(_) => (Some(self.realm.boolean_proto), ObjKind::Boolean, "Boolean"),
                    JSValue::Symbol(_) => (Some(self.realm.symbol_proto), ObjKind::Symbol, "Symbol"),
                    _ => (Some(self.realm.object_proto), ObjKind::Ordinary, "Object"),
                };
                Ok(self.heap.alloc(ObjectData::Wrapper {
                    shape: Shape::new(kind, Atom::from(cls)),
                    proto,
                    props: PropMap::new(),
                    prim,
                }))
            }
        }
    }

    pub fn to_property_key(&mut self, v: JSValue) -> JsResult<PropKey> {
        match v {
            JSValue::Symbol(s) => Ok(PropKey::Symbol(s)),
            // key-collection paths (`{...o}` spread, own_keys) hand back the
            // SymbolObj as a bare Object wrapper; its identity IS the symbol
            // (same_key normalizes identically), so resolve it without the
            // doomed to_primitive coercion
            JSValue::Object(o) if matches!(self.heap.get(o), Some(ObjectData::SymbolObj { .. })) => {
                Ok(PropKey::Symbol(o))
            }
            // string keys are already canonical (spec ToPropertyKey of a
            // String is the string): reuse the Rc directly — `Atom` compares
            // by content (ptr fast path), so skipping the intern table costs
            // no correctness and removes a hash-probe from every access
            // (profiled hottest literal-key path)
            JSValue::Str(s) => {
                if let Some(i) = canonical_index(&s) {
                    Ok(PropKey::Index(i))
                } else {
                    Ok(PropKey::Atom(crate::value::Atom(s.rc().clone())))
                }
            }
            // number keys canonicalize to their string form (array indices)
            JSValue::Number(n) => {
                let s = crate::number::to_js_string(n);
                if let Some(i) = canonical_index(&s) {
                    Ok(PropKey::Index(i))
                } else {
                    Ok(PropKey::Atom(crate::value::Atom(Rc::from(s.as_str()))))
                }
            }
            _ => {
                let p = self.to_primitive(v, crate::runtime::PreferredType::String)?;
                // symbols reaching here come from computed member/get access:
                // keep symbol identity
                if let JSValue::Symbol(s) = p {
                    return Ok(PropKey::Symbol(s));
                }
                match p {
                    JSValue::Str(s) => {
                        if let Some(i) = canonical_index(&s) {
                            Ok(PropKey::Index(i))
                        } else {
                            Ok(PropKey::Atom(self.intern_rc(s.rc().clone())))
                        }
                    }
                    _ => Err(JsError::type_err("invalid property key")),
                }
            }
        }
    }

    #[inline]
    pub fn to_boolean(v: JSValue) -> bool {
        match v {
            JSValue::Undefined | JSValue::Null => false,
            JSValue::Bool(b) => b,
            JSValue::Number(n) => n != 0.0 && !n.is_nan(),
            JSValue::Str(ref s) => !s.is_empty(),
            _ => true,
        }
    }

    pub fn to_index(&mut self, v: JSValue) -> JsResult<u32> {
        // spec ToIndex: undefined→0; ToInteger truncates (NaN→0, -0.5→0);
        // only negative/>2^32-1 throw
        if v.is_undefined() {
            return Ok(0);
        }
        let n = self.to_number(v)?;
        let t = crate::number::to_integer(n);
        if !(0.0..=4294967295.0).contains(&t) {
            return Err(JsError::range_err("Invalid index"));
        }
        Ok(t as u32)
    }

    pub fn to_len(&mut self, v: JSValue) -> JsResult<usize> {
        let n = self.to_number(v)?;
        if n.is_nan() || n <= 0.0 {
            return Ok(0);
        }
        // ToLength clamps at 2^53-1 (spec 7.1.20); it never throws — the
        // huge-length probe tests early-exit via their callbacks
        let t = crate::number::to_integer(n);
        Ok((t.min(9007199254740991.0)) as usize)
    }

    // ——— call / construct ———

    #[inline]
    /// get with explicit receiver (Reflect.get): one spine with
    /// `get_obj_key` — exotic reads, own slots and the trap-aware chain
    /// walk all preserve the receiver.
    pub fn get_with_receiver(&mut self, target: JSValue, key: JSValue, receiver: JSValue) -> JsResult<JSValue> {
        let o = self.to_object(target)?;
        let k = self.to_property_key(key)?;
        self.get_key_rx(o, &k, receiver)
    }

    /// set with explicit receiver (Reflect.set): returns success bool.
    pub fn set_with_receiver(&mut self, target: JSValue, key: JSValue, value: JSValue, receiver: JSValue, has_receiver: bool) -> JsResult<bool> {
        let o = self.to_object(target)?;
        let k = self.to_property_key(key.clone())?;
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_set_v(self, o, &k, value, receiver.clone());
        }
        // exotic read-only slots reject (spec 23.2.5 / 20.1.1.4 attributes:
        // non-configurable ⇒ OrdinarySet step 3 returns false); TypedArray
        // live indices write through the buffer, out-of-range creates an
        // ordinary expando on the receiver (node/ng: true)
        match self.heap.get(o) {
            Some(ObjectData::TypedArray { view, .. }) => match &k {
                PropKey::Index(i) if (*i as usize) < view.length => {
                    self.ta_set(o, *i, value)?;
                    return Ok(true);
                }
                PropKey::Atom(a) if a.as_str() == "length" => return Ok(false),
                _ => {}
            },
            Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => match &k {
                PropKey::Index(i) if (*i as usize) < utf16_len(s) => return Ok(false),
                PropKey::Atom(a) if a.as_str() == "length" => return Ok(false),
                _ => {}
            },
            _ => {}
        }
        // OrdinarySet (spec 10.4.4.5) with the receiver: proxy ancestors in
        // the chain dispatch through their `set` traps, accessors run with
        // the receiver, and the create runs through the receiver's trapped
        // [[GetOwnProperty]]/[[DefineOwnProperty]]
        crate::builtins::proxy::ordinary_set_wod(self, o, &k, value, receiver, has_receiver)
    }

    /// All own keys (enumerable or not) as JSValues, spec order.
    pub fn own_keys_full(&mut self, o: JSObject) -> JsResult<JSValue> {
        // Proxy: the `ownKeys` trap result goes through CreateListFromArrayLike
        // (strict — primitives throw) plus the invariant suite (duplicates,
        // non-configurable coverage, bug1626/bug1628); no trap → target keys.
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            // a trap's result order is authoritative (spec 10.5.12); the
            // no-trap arm returns the target's own keys in OrdinaryOwn
            // PropertyKeys order (indices asc, strings, symbols)
            let list = crate::builtins::proxy::trapped_own_keys(self, o)?;
            return Ok(self.new_array_of(list));
        }
        let mut out: Vec<JSValue> = Vec::new();
        match self.heap.get(o) {
            Some(ObjectData::Array { data, props, .. }) => {
                // recorded (deleted) holes drop out; a normal Array(n) tail
                // still enumerates, a degenerate virtual tail stops at the cap;
                // a props-held index (redefined accessor / custom flags) owns
                // its own enumerability and shadows the dense slot
                for i in 0..data.enum_limit() {
                    match props.get(&PropKey::Index(i as u32)) {
                        Some(p) => {
                            if p.flags().enumerable {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                        None => {
                            if !data.recorded_hole(i) {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                    }
                }
                let mut strs: Vec<JSValue> = Vec::new();
                let mut idx_keys: Vec<u32> = Vec::new();
                let mut syms: Vec<JSValue> = Vec::new();
                for (k, _p) in props.iter() {
                    match k {
                        PropKey::Atom(a) => {
                            if !internal_slot(a.as_str()) {
                                strs.push(JSValue::Str(JsStr::new(a.0.clone())));
                            }
                        }
                        PropKey::Index(i) => idx_keys.push(i),
                        PropKey::Symbol(s) => syms.push(JSValue::Symbol(s)),
                    }
                }
                idx_keys.sort_unstable();
                for i in idx_keys {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                out.extend(strs);
                out.extend(syms);
            }
            _ => {
                let (mut e, mut n) = self.own_keys_partition(o);
                // own keys order: indices asc then strings then symbols —
                // partition already groups enums/non-enums, merge by kind
                let mut strs: Vec<JSValue> = Vec::new();
                let mut idxs: Vec<(u32, JSValue)> = Vec::new();
                let mut syms: Vec<JSValue> = Vec::new();
                for v in e.drain(..).chain(n.drain(..)) {
                    match &v {
                        JSValue::Str(s) => {
                            if let Some(i) = crate::number::canonical_numeric_index(s) {
                                idxs.push((i, v));
                            } else {
                                strs.push(v);
                            }
                        }
                        JSValue::Symbol(_) | JSValue::Object(_) => syms.push(v.clone()),
                        _ => strs.push(v),
                    }
                }
                idxs.sort_by_key(|(i, _)| *i);
                let mut seen_idx: Vec<u32> = Vec::new();
                for (i, v) in idxs {
                    if !seen_idx.contains(&i) {
                        seen_idx.push(i);
                        out.push(v);
                    }
                }
                let mut seen_s: Vec<String> = Vec::new();
                for v in strs {
                    let key = match &v {
                        JSValue::Str(s) => s.as_ref().to_string(),
                        _ => continue,
                    };
                    if !seen_s.contains(&key) {
                        seen_s.push(key);
                        out.push(v);
                    }
                }
                out.extend(syms);
            }
        }
        Ok(self.new_array_of(out))
    }

    /// descriptor object or undefined (as JSValue).
    pub fn get_own_descriptor(&mut self, o: JSObject, key: JSValue) -> JsResult<JSValue> {
        let k = self.to_property_key(key)?;
        // Proxy: [[GetOwnProperty]] — the trap plus quickjs-ng's invariant
        // suite; invariant reads run against the trap-aware target and
        // IsExtensible (bug1626). No trap → the target's own descriptor.
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::trapped_gopd(self, o, &k);
        }
        // snapshot the slot before mutating (heap borrow ends here)
        let snap: Option<(bool, JSValue, JSValue, JSValue, bool, bool, bool)> = match self.heap.own_prop(o, &k) {
            Some(Prop::Data { value, flags }) => Some((true, value.clone(), JSValue::Undefined, JSValue::Undefined, flags.writable, flags.enumerable, flags.configurable)),
            Some(Prop::Accessor { get, set, flags }) => Some((false, JSValue::Undefined, get.clone(), set.clone(), false, flags.enumerable, flags.configurable)),
            None => None,
        };
        // exotic index/length live outside `props` (Array.elems/length,
        // TypedArray view; String-wrapper chars the ctor materializes into
        // props) — synthesize their descriptors so [[GetOwnProperty]] and
        // the proxy invariant reads (`desc_of`) see them
        // (spec 10.4.5.2 / 10.5.8 invariants)
        let mut ta_idx: Option<u32> = None;
        let exo: Option<(JSValue, bool, bool, bool)> = match self.heap.get(o) {
            Some(ObjectData::Array { data, .. }) => match &k {
                // a hole has no descriptor at all (spec 10.4.5.2 step 6);
                // an ordinary index is W/E/C
                PropKey::Index(i) if (*i as usize) < data.length as usize && !data.is_hole(*i as usize) => Some((
                    data.elems.get(*i as usize).cloned().unwrap_or(JSValue::Undefined),
                    true,
                    true,
                    true,
                )),
                PropKey::Atom(a) if a.as_str() == "length" => {
                    Some((JSValue::uint(data.length), true, false, false))
                }
                _ => None,
            },
            Some(ObjectData::TypedArray { view, .. }) => match &k {
                PropKey::Index(i) if (*i as usize) < view.length => {
                    ta_idx = Some(*i);
                    Some((JSValue::Undefined, true, true, true))
                }
                PropKey::Atom(a) if a.as_str() == "length" => {
                    Some((JSValue::uint(view.length as u32), false, false, false))
                }
                _ => None,
            },
            // String-wrapper exotic slots (spec 20.1.1.4 Table 17/18):
            // chars readOnly-enumerable, `length` readOnly
            Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => match &k {
                PropKey::Index(i) if (*i as usize) < utf16_len(s) => Some((
                    match utf16_char_at(s, *i as usize) {
                        Some(c) => JSValue::from(Rc::<str>::from(c.to_string().as_str())),
                        None => JSValue::Undefined,
                    },
                    false,
                    true,
                    false,
                )),
                PropKey::Atom(a) if a.as_str() == "length" => {
                    Some((JSValue::uint(utf16_len(s) as u32), false, false, false))
                }
                _ => None,
            },
            _ => None,
        };
        let snap = match snap {
            Some(t) => Some(t),
            None => exo.map(|(v, w, e, c)| {
                // TypedArray element values must come off the buffer view
                let v = match ta_idx {
                    Some(i) => self.ta_get(o, i).unwrap_or(v),
                    None => v,
                };
                (true, v, JSValue::Undefined, JSValue::Undefined, w, e, c)
            }),
        };
        let (is_data, value, get, set, writable, enumerable, configurable) = match snap {
            Some(t) => t,
            None => return Ok(JSValue::Undefined),
        };
        let d = self.new_plain().as_object().unwrap();
        if is_data {
            self.define_value(d, PropKey::from_atom(Atom::from("value")), value, PropFlags::DEFAULT);
            self.define_value(d, PropKey::from_atom(Atom::from("writable")), JSValue::Bool(writable), PropFlags::DEFAULT);
        } else {
            self.define_value(d, PropKey::from_atom(Atom::from("get")), get, PropFlags::DEFAULT);
            self.define_value(d, PropKey::from_atom(Atom::from("set")), set, PropFlags::DEFAULT);
        }
        self.define_value(d, PropKey::from_atom(Atom::from("enumerable")), JSValue::Bool(enumerable), PropFlags::DEFAULT);
        self.define_value(d, PropKey::from_atom(Atom::from("configurable")), JSValue::Bool(configurable), PropFlags::DEFAULT);
        Ok(JSValue::Object(d))
    }

    /// `Object.defineProperty` semantics from a descriptor object: the single
    /// ValidateAndApply spine (spec 10.1.6.3); rejections surface as
    /// TypeErrors at the builtin layer.
    pub fn define_property_js(&mut self, o: JSObject, key: JSValue, desc: JSValue) -> JsResult<()> {
        let k = self.to_property_key(key)?;
        // Proxy: [[DefineOwnProperty]] — the trap owns the write, then the
        // invariant suite runs against the trap-aware target (bug1626).
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            crate::builtins::proxy::trapped_define(self, o, &k, desc)?;
            return Ok(());
        }
        if !crate::builtins::object::define_own_prop_bool(self, o, &k, desc)? {
            let sealed = shape_of(self.heap.get(o).ok_or_else(|| JsError::type_err("Cannot convert undefined or null to object"))?).map_or(false, |s| s.sealed || s.frozen);
            if sealed {
                return Err(JsError::type_err(format!("Cannot define property {}, object is not extensible", k.display())));
            }
            return Err(JsError::type_err(format!("Cannot redefine property: {}", k.display())));
        }
        Ok(())
    }

    fn set_obj_data(&mut self, o: JSObject, k: &PropKey, value: JSValue) -> JsResult<bool> {
        let new_prop = match self.heap.get_mut(o) {
            Some(od) => match od {
                ObjectData::Ordinary { props, .. }
                | ObjectData::Array { props, .. }
                | ObjectData::Function { props, .. }
                | ObjectData::Error { props, .. }
                | ObjectData::Wrapper { props, .. }
                | ObjectData::Date { props, .. }
                | ObjectData::RegExp { props, .. }
                | ObjectData::Map { props, .. }
                | ObjectData::Set { props, .. }
                | ObjectData::Weak { props, .. }
                | ObjectData::ArrayBuffer { props, .. }
                | ObjectData::TypedArray { props, .. }
                | ObjectData::DataView { props, .. }
                | ObjectData::Promise { props, .. } => match props.get(k) {
                    Some(Prop::Data { flags, .. }) => Some(Prop::data(value.clone(), *flags)),
                    _ => None,
                },
                _ => None,
            },
            None => None,
        };
        match new_prop {
            Some(p) => {
                if let Some(od) = self.heap.get_mut(o) {
                    match od {
                        ObjectData::Ordinary { props, .. }
                        | ObjectData::Array { props, .. }
                        | ObjectData::Function { props, .. }
                        | ObjectData::Error { props, .. }
                        | ObjectData::Wrapper { props, .. }
                        | ObjectData::Date { props, .. }
                        | ObjectData::RegExp { props, .. }
                        | ObjectData::Map { props, .. }
                        | ObjectData::Set { props, .. }
                        | ObjectData::Weak { props, .. }
                        | ObjectData::ArrayBuffer { props, .. }
                        | ObjectData::TypedArray { props, .. }
                        | ObjectData::DataView { props, .. }
                        | ObjectData::Promise { props, .. } => {
                            props.set(k.clone(), p);
                            return Ok(true);
                        }
                        _ => {}
                    }
                }
                Ok(false)
            }
            None => Ok(false),
        }
    }

    pub fn set_prototype_of(&mut self, o: JSObject, p: Option<JSObject>) -> JsResult<bool> {
        // NOTE: Proxy dispatch lives in the builtins
        // (`Object.setPrototypeOf`/`Reflect.setPrototypeOf` call
        // `proxy::trapped_set_proto` first); this is the ordinary
        // [[SetPrototypeOf]] the trap-less path and the trap dispatcher use
        // to write the target's slot.
        let cur_is_non_ext = {
            let od = match self.heap.get(o) {
                Some(od) => od,
                None => return Ok(false),
            };
            matches!(shape_of(od), Some(s) if s.sealed || s.frozen)
        };
        if cur_is_non_ext {
            return Ok(false);
        }
        // spec 9.4.7 Immutable Prototype Exotic Objects [[SetPrototypeOf]]:
        // %Object.prototype% accepts ONLY SameValue(V, current) — any other
        // target (even a fresh `{__proto__: null}` that is already
        // prototype-less) is refused with false
        if o.idx == self.realm.object_proto.idx && o.gen == self.realm.object_proto.gen {
            return Ok(p.is_none());
        }
        // cycle guard: walking p's chain must not reach o
        if let Some(pp) = p {
            let mut cur = Some(pp);
            while let Some(c) = cur {
                if c.idx == o.idx && c.gen == o.gen {
                    return Ok(false);
                }
                cur = self.heap.proto_of(c).flatten();
            }
        }
        match self.heap.get_mut(o) {
            Some(od) => match od {
                ObjectData::Ordinary { proto, .. }
                | ObjectData::Array { proto, .. }
                | ObjectData::Function { proto, .. }
                | ObjectData::Error { proto, .. }
                | ObjectData::Wrapper { proto, .. }
                | ObjectData::Date { proto, .. }
                | ObjectData::RegExp { proto, .. }
                | ObjectData::Map { proto, .. }
                | ObjectData::Set { proto, .. }
                | ObjectData::Weak { proto, .. }
                | ObjectData::ArrayBuffer { proto, .. }
                | ObjectData::TypedArray { proto, .. }
                | ObjectData::DataView { proto, .. }
                | ObjectData::Promise { proto, .. } => {
                    *proto = p;
                    Ok(true)
                }
                _ => Ok(false),
            },
            None => Ok(false),
        }
    }

    /// Ordinary extensibility of the object's shape (no proxy dispatch).
    pub(crate) fn raw_extensible(&self, o: JSObject) -> bool {
        match self.heap.get(o) {
            Some(od) => match shape_of(od) {
                Some(s) => !(s.sealed || s.frozen),
                None => true,
            },
            None => false,
        }
    }

    /// `IsExtensible(o)`: on a proxy the `isExtensible` trap owns the
    /// answer (and may lie — TypeError — or throw, bug1626); ordinary
    /// objects answer from their shape.
    pub fn is_extensible(&mut self, o: JSObject) -> JsResult<bool> {
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
            return crate::builtins::proxy::is_extensible_trapped(self, o);
        }
        Ok(self.raw_extensible(o))
    }

    pub fn prevent_extensions(&mut self, o: JSObject) -> JsResult<()> {
        // a revoked proxy answers every internal method with TypeError; a
        // live proxy currently falls through to the ordinary shape seal
        // (`preventExtensions` trap dispatch: known gap)
        if crate::builtins::proxy::is_proxy(self, o) {
            crate::builtins::proxy::check_live(self, o)?;
        }
        if let Some(od) = self.heap.get_mut(o) {
            if let Some(sh) = shape_of_mut(od) {
                sh.sealed = true;
            }
        }
        Ok(())
    }

    /// own property (including symbols) raw lookup helper
    pub fn get_own_prop_with(&self, o: JSObject, k: &PropKey) -> Option<&Prop> {
        self.heap.own_prop(o, k)
    }

    #[inline]
    /// Genuine builtin constructors are tagged at registration (`attach_ctor`);
    /// everything else installed as a plain native is a non-constructible
    /// method (spec 10.3: ordinary function objects have no [[Construct]]).
    pub(crate) fn ctor_marker(&self, o: JSObject) -> bool {
        self.heap.own_prop(o, &PropKey::from_atom(Atom::from("$ctor"))).is_some()
    }

    pub fn mark_ctor(&mut self, o: JSObject) {
        let k = PropKey::from_atom(Atom::from("$ctor"));
        self.define_value(o, k, JSValue::Bool(true), PropFlags::HIDDEN);
    }

    /// Allow a `NativeCtor` to be invoked WITHOUT `new` (spec's callable
    /// builtins: `RegExp`, `Date`, `Symbol`, `Function`, `Error`, …).
    pub fn mark_callable(&mut self, o: JSObject) {
        let k = PropKey::from_atom(Atom::from("$callable"));
        self.define_value(o, k, JSValue::Bool(true), PropFlags::HIDDEN);
    }

    /// `Symbol` has a [[Construct]] slot (so `isConstructor(Symbol)` is
    /// true and Reflect.construct accepts it as newTarget) that only throws
    /// when actually invoked (`new Symbol()` ⇒ TypeError, spec 20.4.1).
    pub(crate) fn ctor_throws(&self, o: JSObject) -> bool {
        self.heap.own_prop(o, &PropKey::from_atom(Atom::from("$ctor-throws"))).is_some()
    }

    pub fn mark_ctor_throws(&mut self, o: JSObject) {
        let k = PropKey::from_atom(Atom::from("$ctor-throws"));
        self.define_value(o, k, JSValue::Bool(true), PropFlags::HIDDEN);
    }

    pub fn is_callable(&self, o: JSObject) -> bool {
        match self.heap.get(o) {
            Some(ObjectData::Function { .. }) => true,
            // a Proxy is callable iff its target is (spec 10.5.8 [[Call]])
            Some(ObjectData::Proxy { target, .. }) => self.is_callable(*target),
            _ => false,
        }
    }

    pub fn is_ctor(&self, o: JSObject) -> bool {
        match self.heap.get(o) {
            Some(ObjectData::Function { func: fd, .. }) => match &fd.flavor {
                FnFlavor::Js(b) => !b.is_arrow && !b.is_async && !b.is_generator,
                // only genuine constructors construct: spec 10.3 gives ordinary
                // (native) function objects no [[Construct]], so every builtin
                // *method* (`Array.prototype.map`, `JSON.parse`, …) is
                // `isConstructor() === false`; real builtins are `NativeCtor`s
                FnFlavor::NativeCtor { .. } => true,
                FnFlavor::Native { .. } => self.ctor_marker(o) || self.ctor_throws(o),
                // a bound function is constructible iff its target is
                FnFlavor::Bound { target, .. } => self.is_ctor(*target),
            },
            // a Proxy is constructible iff its target is constructible
            // (spec 10.5.9 [[Construct]]: IsConstructor(target))
            Some(ObjectData::Proxy { target, .. }) => self.is_ctor(*target),
            _ => false,
        }
    }

    pub fn call(&mut self, func: JSValue, this: JSValue, args: &[JSValue]) -> JsResult<JSValue> {
        let o = match func {
            JSValue::Object(o) if self.is_callable(o) => o,
            _ => {
                let t = self.typeof_value(func);
                return Err(JsError::type_err(format!("{t} is not a function")));
            }
        };
        self.call_obj(o, this, args)
    }

    pub fn call_obj(&mut self, func: JSObject, this: JSValue, args: &[JSValue]) -> JsResult<JSValue> {
        if self.call_depth >= self.stack_limit {
            if std::env::var_os("QJS_DEBUG").is_some() {
                let nm = match self.heap.get(func) {
                    Some(ObjectData::Function { func: fd, .. }) => fd.name.as_ref().map(|a| a.as_str().to_string()).unwrap_or_default(),
                    _ => "?".to_string(),
                };
                eprintln!("CALLOF depth={} func={} this={}", self.call_depth, nm, self.typeof_value(this));
            }
            return Err(JsError::StackOverflow);
        }
        enum D {
            Native(NativeFn),
            Js(Rc<crate::object::FnBody>, Option<Rc<Environment>>, Option<JSValue>),
            Recurse(JSObject, JSValue, Vec<JSValue>),
        }
        // class constructors are not plain-callable (`C.call({})`,
        // `Function.prototype.apply.call(C, …)` — ng-pinned)
        if matches!(self.heap.get(func), Some(ObjectData::Function { func: fd, .. }) if fd.class_ctor)
            && self.ctor_pending.last() != Some(&func)
        {
            return Err(JsError::type_err("class constructors must be invoked with 'new'"));
        }
        let d = match self.heap.get(func) {
            Some(ObjectData::Function { func: fd, .. }) => match &fd.flavor {
                FnFlavor::Native { call, .. } => D::Native(*call),
                FnFlavor::NativeCtor { name, .. } => {
                    // plain-call callability is an explicit per-ctor marker
                    // (`mark_callable`): RegExp, Date, Function and the Error
                    // family construct without `new`; class-style ctors
                    // (`Map`, `Promise`, `Proxy`, TypedArrays …) throw.
                    // All heap reads happen BEFORE the mutable construct.
                    let callable = matches!(
                        self.heap.own_prop(func, &PropKey::from_atom(Atom::from("$callable"))),
                        Some(Prop::Data { value: JSValue::Bool(true), .. })
                    );
                    // `Date()` called as a function returns the formatted
                    // date string, not an instance (spec 21.4.1.1)
                    let is_date = name.as_str() == "Date";
                    if !callable {
                        return Err(JsError::type_err(format!(
                            "Class constructor {} cannot be invoked without 'new'",
                            name.as_str()
                        )));
                    }
                    let r = self.construct(JSValue::Object(func), args, None)?;
                    if is_date {
                        let ts = self.get(r.clone(), JSValue::from("toString"))?;
                        if let Some(so) = ts.as_object() {
                            if self.is_callable(so) {
                                return self.call(ts, r, &[]);
                            }
                        }
                    }
                    return Ok(r);
                }
                FnFlavor::Js(b) => D::Js(b.clone(), fd.env.clone(), fd.arrow_this.clone()),
                FnFlavor::Bound { target, this: bt, args: ba } => {
                    let mut full = ba.clone();
                    full.extend_from_slice(args);
                    D::Recurse(*target, bt.clone(), full)
                }
            },
            // Proxy [[Call]] (spec 10.5.8): the `apply` trap receives
            // (target, thisArg, argsArray); absent trap delegates straight
            // to the target. The proxy itself must be callable — its target
            // must have [[Call]] (checked by the caller via is_callable).
            Some(ObjectData::Proxy { target, handler, revoked, .. }) => {
                if revoked.get() {
                    return Err(JsError::type_err("proxy has been revoked"));
                }
                let (t, h) = (*target, *handler);
                let argv = self.new_array_of(args.to_vec());
                match crate::builtins::proxy::get_trap(self, func, "apply")? {
                    Some(f) => {
                        let r = self.call(f, JSValue::Object(h), &[JSValue::Object(t), this, argv])?;
                        return Ok(r);
                    }
                    None => return self.call(JSValue::Object(t), this, args),
                }
            }
            _ => return Err(JsError::type_err("not a function")),
        };
        match d {
            D::Native(f) => {
                // quickjs `js_call_c_function` pushes a (positionless) stack
                // frame whenever script is live: builtins become `(native)`
                // rows and `isNative()` CallSites instead of vanishing.
                let framed = !self.frames.is_empty();
                if framed {
                    self.push_native_frame(func, false);
                }
                // GC never fires inside native frames: builtin locals hold
                // handles across callbacks the roots cannot see
                self.native_depth += 1;
                let r = f(self, this, args, func);
                self.native_depth -= 1;
                if framed {
                    self.pop_frame();
                }
                r
            }
            D::Js(body, env, arrow_this) => {
                let this = if body.is_arrow { arrow_this.unwrap_or(this) } else { this };
                // quickjs JS_CallInternal frames every JS invocation: the
                // evaluator's dispatch nodes record the call-site loc in
                // `pending_frame`; builtin-dispatched callbacks (map's
                // callback, iterator return()) carry none and frame at
                // UNKNOWN, ticking to their first executed statement.
                let (loc, ctor) = self.pending_frame.take().unwrap_or((crate::ast::Loc::UNKNOWN, false));
                self.push_frame(func, loc, ctor);
                self.call_depth += 1;
                let r = crate::runtime::eval_function(self, func, this, args, env, &body);
                self.call_depth -= 1;
                self.pop_frame();
                r
            }
            D::Recurse(t, bt, full) => self.call_obj(t, bt, &full),
        }
    }

    /// OrdinaryConstruct honoring new.target.
    pub fn construct(&mut self, func: JSValue, args: &[JSValue], new_target: Option<JSValue>) -> JsResult<JSValue> {
        let o = match func {
            JSValue::Object(o) if self.is_callable(o) => o,
            _ => return Err(JsError::type_err("not a constructor")),
        };
        let has_nt = new_target.is_some();
        let nt = new_target.unwrap_or_else(|| func.clone());
        if self.call_depth >= self.stack_limit {
            return Err(JsError::StackOverflow);
        }
        // spec 10.2.2 / Reflect.construct: `new_target` must itself be an
        // object with a [[Construct]] internal method
        if has_nt {
            let ctor_ok = match &nt {
                JSValue::Object(t) => self.is_ctor(*t),
                _ => false,
            };
            if !ctor_ok {
                return Err(JsError::type_err("new.target is not a constructor"));
            }
        }
        // the *function* must be constructible too: arrow JS functions and
        // plain native methods have no [[Construct]]
        if !self.is_ctor(o) {
            return Err(JsError::type_err("function is not a constructor"));
        }
        let is_native_ctor = matches!(self.heap.get(o), Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::NativeCtor { .. }));
        if is_native_ctor {
            // side channel for intrinsics whose [[Construct]] must inspect
            // new.target (%Iterator%: TypeError iff invoked directly)
            self.ctor_new_target = nt.clone();
            let proto = match self.get(nt.clone(), JSValue::from("prototype"))? {
                JSValue::Object(p) => p,
                _ => self.realm.object_proto,
            };
            let inst = self.new_object(Some(proto));
            self.call_depth += 1;
            self.native_depth += 1;
            let _inst_pin = self.sticky(&inst);
            let r = match self.heap.get(o) {
                Some(ObjectData::Function { func, .. }) => match &func.flavor {
                    FnFlavor::NativeCtor { construct, .. } => {
                        let c = *construct;
                        c(self, inst.as_object().unwrap(), args, o)
                    }
                    _ => Err(JsError::type_err("not a constructor")),
                },
                _ => Err(JsError::type_err("not a constructor")),
            };
            self.native_depth -= 1;
            self.call_depth -= 1;
            match r {
                Ok(v) if v.is_object() => Ok(v),
                Ok(_) => Ok(inst),
                Err(e) => Err(e),
            }
        } else if matches!(self.heap.get(o), Some(ObjectData::Proxy { .. })) {
            // Proxy [[Construct]] (spec 10.5.9): the `construct` trap receives
            // (target, argsArray, newTarget) and MUST return an object;
            // absent trap → Reflect.construct(target, args, newTarget)
            crate::builtins::proxy::check_live(self, o)?;
            let (t, h) = match crate::builtins::proxy::parts(self, o) {
                Some(p) => p,
                None => return Err(JsError::type_err("not a constructor")),
            };
            let argv = self.new_array_of(args.to_vec());
            match crate::builtins::proxy::get_trap(self, o, "construct")? {
                Some(f) => {
                    self.call_depth += 1;
                    let r = self.call(f, JSValue::Object(h), &[JSValue::Object(t), argv, nt.clone()]);
                    self.call_depth -= 1;
                    let v = r?;
                    if !v.is_object() {
                        return Err(JsError::type_err("proxy: construct trap returned a non-object"));
                    }
                    Ok(v)
                }
                None => {
                    self.call_depth += 1;
                    let r = self.construct(JSValue::Object(t), args, Some(nt.clone()));
                    self.call_depth -= 1;
                    r
                }
            }
        } else if matches!(
            self.heap.get(o),
            Some(ObjectData::Function { func, .. }) if matches!(func.flavor, FnFlavor::Bound { .. })
        ) {
            // Bound function [[Construct]] (spec 10.2.2): boundArgs ++
            // args go to the TARGET's [[Construct]] with the ORIGINAL
            // newTarget — the bound `this` plays no part in construction.
            // When newTarget exposes no object `prototype` (bound functions
            // have no own prototype), the instance takes the TARGET's
            // prototype (ng + node pin `new Foo.bind(...)( ) instanceof Foo`)
            let (target, ba) = match self.heap.get(o) {
                Some(ObjectData::Function { func, .. }) => match &func.flavor {
                    FnFlavor::Bound { target, args, .. } => (*target, args.clone()),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            };
            let mut full = ba;
            full.extend_from_slice(args);
            let nt_eff = match self.get(nt.clone(), JSValue::from("prototype"))? {
                JSValue::Object(_) => nt,
                _ => match self.get(JSValue::Object(target), JSValue::from("prototype"))? {
                    JSValue::Object(_) => JSValue::Object(target),
                    _ => nt,
                },
            };
            self.call_depth += 1;
            let r = self.construct(JSValue::Object(target), &full, Some(nt_eff));
            self.call_depth -= 1;
            r
        } else {
            // native namespace callable with a throwing [[Construct]] (`Symbol`)
            if self.ctor_throws(o) {
                return Err(JsError::type_err("Symbol is not a constructor"));
            }
            let proto = match self.get(nt.clone(), JSValue::from("prototype"))? {
                JSValue::Object(p) => p,
                _ => self.realm.object_proto,
            };
            let this_arg = self.new_object(Some(proto));
            self.ctor_pending.push(o);
            let r = self.call_obj(o, this_arg.clone(), args);
            self.ctor_pending.pop();
            match r {
                Ok(ret) if ret.is_object() => {
                    // an explicit object return wins; a native-base super()
                    // adopt on this frame's stack becomes garbage — drain
                    // this frame's entries to keep the stack honest
                    Self::drain_adopts(&mut self.pending_adopts, o);
                    // a native plain-callable ctor that built a DEFAULT
                    // instance (its own prototype) is re-targeted to the
                    // new-target-derived instance's prototype when subclassed
                    // (ng subclass-builtins parity); `Object(1)` returns a
                    // Number wrapper — NOT the ctor's own prototype — so it
                    // keeps that prototype, and a JS ctor's object return is
                    // explicit and stands
                    if let Some(ro) = ret.as_object() {
                        let own_proto = match self.get(JSValue::Object(o), JSValue::from("prototype"))? {
                            JSValue::Object(p) => Some(p),
                            _ => None,
                        };
                        let is_default_instance = self.heap.proto_of(ro).flatten() == own_proto;
                        if is_default_instance {
                            let expect = self.heap.proto_of(this_arg.as_object().unwrap()).flatten();
                            if self.heap.proto_of(ro).flatten() != expect {
                                self.set_prototype_of(ro, expect)?;
                            }
                        }
                    }
                    Ok(ret)
                }
                // a native-base super() deep in the body adopted its
                // constructed object as `this` — that object IS the instance
                Ok(_) => Ok(Self::take_adopt(&mut self.pending_adopts, o).unwrap_or(this_arg)),
                Err(e) => {
                    Self::drain_adopts(&mut self.pending_adopts, o);
                    Err(e)
                }
            }
        }
    }

    // ——— jobs ———

    pub fn enqueue_job(&mut self, job: Job) {
        self.jobs.push_back(job);
    }

    /// Drain the microtask queue; jobs may enqueue more jobs.
    /// Statement tick: collect when the safe-point conditions hold — no
    /// native and no expression frame in flight — and enough objects have
    /// been allocated since the last cycle.
    #[inline]
    pub(crate) fn gc_tick(&mut self) {
        if self.native_depth != 0 || self.expr_depth != 0 {
            return;
        }
        let live = self.heap.live;
        if live > 50_000 && live.saturating_sub(self.gc_last_live) > self.gc_growth {
            self.gc_collect();
        }
    }

    /// Pop this ctor frame's adopted-`this` entries (innermost first,
    /// while the recorded ctor matches `o`).
    fn take_adopt(stack: &mut Vec<(JSObject, JSValue)>, o: JSObject) -> Option<JSValue> {
        if stack.last().map(|(f, _)| *f == o).unwrap_or(false) {
            return stack.pop().map(|(_, v)| v);
        }
        None
    }
    fn drain_adopts(stack: &mut Vec<(JSObject, JSValue)>, o: JSObject) {
        while stack.last().map(|(f, _)| *f == o).unwrap_or(false) {
            stack.pop();
        }
    }

    /// RAII: pin `v` (if an object) in `gc_sticky` until the guard drops.
    /// Used for engine locals that hold handles across GC ticks (try
    /// outcomes, switch completions, iterators, class ctors, job records).
    pub(crate) fn sticky(&mut self, v: &JSValue) -> Option<StickyPin> {
        let o = match v {
            JSValue::Object(o) => *o,
            _ => return None,
        };
        let st = self.gc_sticky.clone();
        st.borrow_mut().push(o);
        Some(StickyPin { o, store: st })
    }

    /// Mark-sweep the slot arena. Roots: realm intrinsics + ctx state +
    /// live frames (`ec_scratch`, sticky pins) + module registries. The
    /// Environment Rc graph is walked, never freed (acyclic parent-only
    /// chains die with the function slots that hold them).
    pub(crate) fn gc_collect(&mut self) {
        self.heap.unmark_all();
        let mut work: Vec<JSObject> = Vec::new();
        let mut envs: Vec<Rc<crate::runtime::Environment>> = Vec::new();

        // — context roots —
        let r = &self.realm;
        for o in [
            r.global, r.object_proto, r.function_proto, r.array_proto, r.string_proto,
            r.number_proto, r.boolean_proto, r.symbol_proto, r.date_proto, r.regexp_proto,
            r.map_proto, r.set_proto, r.weak_map_proto, r.weak_set_proto, r.promise_proto,
            r.array_buffer_proto, r.data_view_proto, r.typed_array_proto, r.iterator_proto,
            r.array_iterator_proto, r.map_iterator_proto, r.set_iterator_proto,
            r.wrap_iterator_proto, r.iterator_helper_proto, r.generator_proto,
            r.async_generator_proto, r.disposable_stack_proto, r.async_disposable_stack_proto,
        ] {
            work.push(o);
        }
        for (_, o) in r.error_protos.iter() {
            work.push(*o);
        }
        for (_, o) in r.ctors.iter() {
            work.push(*o);
        }
        let w = &self.realm.wks;
        for s in [
            w.iterator.clone(), w.async_iterator.clone(), w.has_instance.clone(),
            w.to_primitive.clone(), w.to_string_tag.clone(), w.species.clone(),
            w.unscopables.clone(), w.match_.clone(), w.match_all.clone(), w.replace.clone(),
            w.search.clone(), w.split.clone(), w.is_concat_spreadable.clone(),
            w.async_dispose.clone(), w.dispose.clone(),
        ] {
            self.root_push(&mut work, &s);
        }
        self.root_push(&mut work, &self.ctor_new_target);
        for (_, v) in self.pending_adopts.iter() {
            self.root_push(&mut work, v);
        }
        self.root_push(&mut work, &self.error_prepare_stack);
        self.root_push(&mut work, &self.error_stack_trace_limit);
        if let Some(o) = self.callsite_proto {
            work.push(o);
        }
        for (_, v) in self.symbol_registry.iter() {
            self.root_push(&mut work, v);
        }
        for o in self.iter_log.iter().flatten() {
            work.push(*o);
        }
        // jobs still on the queue
        for j in self.jobs.iter() {
            self.root_push(&mut work, &j.callback);
            self.root_push(&mut work, &j.this);
            for a in &j.args {
                self.root_push(&mut work, a);
            }
            if let Some((res, rej)) = &j.cap {
                self.root_push(&mut work, res);
                self.root_push(&mut work, rej);
            }
        }
        // module registries: namespaces and their live envs
        for ns in self.module_cache.values() {
            self.root_push(&mut work, ns);
        }
        envs.extend(self.module_envs.values().cloned());
        // live ExecCtx scratch: every statement tick registers its frame
        for ec in self.ec_scratch.iter() {
            self.root_push(&mut work, &ec.this);
            self.root_push(&mut work, &ec.new_target);
            self.root_push(&mut work, &ec.eval_ret.borrow());
            if let Some(f) = ec.cur_func {
                work.push(f);
            }
            envs.push(ec.env.clone());
        }
        // sticky pins (engine locals holding handles across ticks)
        for o in self.gc_sticky.borrow().iter() {
            work.push(*o);
        }

        // — mark closure: objects <-> envs interleaved to fixpoint —
        let mut seen_envs: std::collections::HashSet<usize> = std::collections::HashSet::new();
        loop {
            while let Some(o) = work.pop() {
                if !self.heap.is_live(o) || self.heap.marked(o) {
                    continue;
                }
                self.heap.mark(o);
                if let Some(ObjectData::Function { func, .. }) = self.heap.get(o) {
                    if let Some(e) = &func.env {
                        envs.push(e.clone());
                    }
                }
                self.heap.walk(o, &mut work);
            }
            while let Some(e) = envs.pop() {
                if !seen_envs.insert(Rc::as_ptr(&e) as usize) {
                    continue;
                }
                let mut vals: Vec<JSValue> = Vec::new();
                let mut child_envs: Vec<Rc<crate::runtime::Environment>> = Vec::new();
                e.gc_push(&mut vals, &mut child_envs);
                envs.extend(child_envs);
                for v in vals.iter() {
                    self.root_push(&mut work, v);
                }
            }
            if work.is_empty() && envs.is_empty() {
                break;
            }
        }
        // — weak purge: entries whose KEY died lose the pair (quickjs
        // js_weakmap_mark's "live key ⇒ keep value" rule applied at sweep) —
        self.heap.purge_weak();
        // — sweep —
        let cand = self.heap.live_handles();
        let mut freed = 0usize;
        for o in cand {
            if !self.heap.marked(o) {
                self.heap.free(o);
                freed += 1;
            }
        }
        self.gc_last_live = self.heap.live;
        if std::env::var_os("QJS_DEBUG").is_some() {
            eprintln!("[gc] freed {} live={} pins={}", freed, self.heap.live, self.gc_sticky.borrow().len());
        }
    }

    #[inline]
    fn root_push(&self, work: &mut Vec<JSObject>, v: &JSValue) {
        match v {
            JSValue::Object(o) => {
                if self.heap.get(*o).is_some() {
                    work.push(*o);
                }
            }
            JSValue::Symbol(o) => work.push(*o),
            _ => {}
        }
    }

    pub fn run_jobs(&mut self) -> JsResult<()> {
        while let Some(job) = self.jobs.pop_front() {
            // the popped job lives only in Rust locals from here on — pin
            // every handle it holds across the callback and settlement calls
            let _pin_cb = self.sticky(&job.callback);
            let _pin_this = self.sticky(&job.this);
            let _pin_args: Vec<StickyPin> = job.args.iter().filter_map(|a| self.sticky(a)).collect();
            let cap_res = job.cap.as_ref().map(|(r, _)| self.sticky(r));
            let cap_rej = job.cap.as_ref().map(|(_, r)| self.sticky(r));
            let r = self.call(job.callback, job.this, &job.args);
            let v_pin = r.as_ref().ok().and_then(|v| self.sticky(v));
            match (r, job.cap) {
                (Ok(v), Some((resolve, _))) => {
                    drop(v_pin);
                    let _ = self.call(resolve, JSValue::Undefined, &[v]);
                }
                (Ok(_), None) => {}
                (Err(e), Some((_, reject))) => {
                    let _ = self.call(reject, JSValue::Undefined, &[e.thrown_value()]);
                }
                (Err(e), None) => return Err(e),
            }
            drop((cap_res, cap_rej));
        }
        Ok(())
    }

    pub fn has_jobs(&self) -> bool {
        !self.jobs.is_empty()
    }

    // ——— iterators ———

    pub fn get_iterator(&mut self, v: JSValue) -> JsResult<JSObject> {
        let m = self.get(v.clone(), self.realm.wks.iterator.clone())?;
        if m.is_undefined() {
            return Err(JsError::type_err("value is not iterable"));
        }
        let it = self.call(m, v, &[])?;
        let it = self.to_object(it)?;
        // log for the destructuring-close window the for-of driver opens
        if let Some(l) = &mut self.iter_log {
            l.push(it);
        }
        Ok(it)
    }

    /// `GetIteratorRecord` (spec 7.4.2): the iterator object **and** its
    /// `next` method, captured ONCE at loop entry — ES2017 semantics
    /// (node/ng agree): replacing `it.next` mid-loop does NOT redirect the
    /// loop; re-getting it per iteration would hang.
    pub fn get_iterator_record(&mut self, v: JSValue) -> JsResult<(JSObject, JSValue)> {
        let it = self.get_iterator(v)?;
        let next = self.get(JSValue::Object(it), JSValue::from("next"))?;
        let callable = matches!(next, JSValue::Object(o) if self.is_callable(o));
        if !callable {
            return Err(JsError::type_err("iterator.next is not a function"));
        }
        Ok((it, next))
    }

    /// `IteratorStep` on a captured record: invoke the captured `next` with
    /// the iterator as receiver (no per-step method lookup).
    pub fn iter_step_rec(&mut self, it: JSObject, next: &JSValue) -> JsResult<Option<JSValue>> {
        // native values-iterator: drive the cursor inline — no call frame,
        // no step object (fn-pointer identity pins spec-identical behavior;
        // foreign or tampered iterators answer `Generic`)
        match crate::builtins::iterator::values_iter_step(self, it, next) {
            crate::builtins::iterator::NativeStep::Value(v) => return Ok(Some(v)),
            crate::builtins::iterator::NativeStep::Done => return Ok(None),
            crate::builtins::iterator::NativeStep::Generic => {}
        }
        let step = self.call(next.clone(), JSValue::Object(it), &[])?;
        let so = self.to_object(step)?;
        // fast path: BOTH slots own data — answer without chain walk; any
        // other shape (proto-only slot, accessor, proxy) falls to generic
        let done_own = self.heap.own_prop(so, &PropKey::from_atom(crate::value::Atom::from("done")));
        let value_own = self.heap.own_prop(so, &PropKey::from_atom(crate::value::Atom::from("value")));
        if let (Some(Prop::Data { value: d, .. }), Some(Prop::Data { value: v, .. })) = (done_own, value_own) {
            if Self::to_boolean(d.clone()) {
                return Ok(None);
            }
            return Ok(Some(v.clone()));
        }
        let done = Self::to_boolean(self.get(JSValue::Object(so), JSValue::from("done"))?);
        if done {
            Ok(None)
        } else {
            Ok(Some(self.get(JSValue::Object(so), JSValue::from("value"))?))
        }
    }

    /// quickjs-ng `JS_IteratorClose` (upstream bcac5c2): call `it.return()`
    /// when present; `OP_iterator_close` is preceded by `OP_source_loc` at
    /// the loop position, so the frame that resumes here ticks to
    /// `close_loc` before `return()` runs — an error made inside `return()`
    /// reports the loop's line as its caller row. `abrupt` (unwinding an
    /// existing exception) swallows this close's own completion; a normal
    /// close propagates a throw or a non-object result.
    pub(crate) fn iterator_close(&mut self, it: JSObject, abrupt: bool, close_loc: crate::ast::Loc) -> JsResult<()> {
        let m = match self.get(JSValue::Object(it), JSValue::from("return")) {
            Ok(m) => m,
            Err(e) => return if abrupt { Ok(()) } else { Err(e) },
        };
        if m.is_nullish() {
            return Ok(());
        }
        self.tick_frame(close_loc);
        let r = self.call(m, JSValue::Object(it), &[]);
        match r {
            Ok(v) if abrupt => {
                let _ = v;
                Ok(())
            }
            Ok(v) if v.is_object() => Ok(()),
            Ok(_) => Err(JsError::type_err("iterator return() must return an object")),
            Err(e) => return if abrupt { Ok(()) } else { Err(e) },
        }
    }

    pub fn iter_step(&mut self, it: JSObject) -> JsResult<Option<JSValue>> {
        let next = self.get(JSValue::Object(it), JSValue::from("next"))?;
        let step = self.call(next, JSValue::Object(it), &[])?;
        let so = self.to_object(step)?;
        let done = Self::to_boolean(self.get(JSValue::Object(so), JSValue::from("done"))?);
        if done {
            Ok(None)
        } else {
            Ok(Some(self.get(JSValue::Object(so), JSValue::from("value"))?))
        }
    }

    // ——— typeof / instanceof ———

    pub fn typeof_value(&self, v: JSValue) -> &'static str {
        match v {
            JSValue::Undefined => "undefined",
            JSValue::Null => "object",
            JSValue::Bool(_) => "boolean",
            JSValue::Number(_) => "number",
            JSValue::Str(_) => "string",
            JSValue::Symbol(_) => "symbol",
            JSValue::Object(o) => {
                if self.is_callable(o) {
                    "function"
                } else {
                    "object"
                }
            }
        }
    }

    pub fn instance_of(&mut self, lhs: JSValue, rhs: JSValue) -> JsResult<bool> {
        let ro = rhs.as_object().ok_or_else(|| JsError::type_err("Right-hand side of 'instanceof' is not an object"))?;
        let hi = self.get(rhs.clone(), self.realm.wks.has_instance.clone())?;
        if let Some(ho) = hi.as_object() {
            if self.is_callable(ho) {
                let r = self.call(hi, rhs.clone(), &[lhs])?;
                return Ok(Self::to_boolean(r));
            }
        }
        if !self.is_callable(ro) {
            return Err(JsError::type_err("Right-hand side of 'instanceof' is not callable"));
        }
        let lo = match lhs {
            JSValue::Object(o) => o,
            _ => return Ok(false),
        };
        let proto = match self.get(rhs, JSValue::from("prototype"))? {
            JSValue::Object(p) => p,
            _ => return Ok(false),
        };
        // the chain walk is [[GetPrototypeOf]] — trap-aware all the way
        // (a proxy in the lhs chain gets its trap consulted, and a trap
        // that throws propagates out of `instanceof`)
        let mut cur = crate::builtins::proxy::trapped_get_proto(self, lo)?;
        while let Some(c) = cur {
            if c == proto {
                return Ok(true);
            }
            cur = crate::builtins::proxy::trapped_get_proto(self, c)?;
        }
        Ok(false)
    }

    // ——— typed array element access ———

    pub fn ta_get(&mut self, o: JSObject, i: u32) -> JsResult<JSValue> {
        let (buffer, byte_offset, len, elem, auto) = match self.heap.get(o) {
            Some(ObjectData::TypedArray { view, .. }) => {
                (view.buffer, view.byte_offset, view.length, view.elem, view.auto)
            }
            _ => return Ok(JSValue::Undefined),
        };
        let bytes: Vec<u8> = match self.heap.get(buffer) {
            Some(ObjectData::ArrayBuffer { data, .. }) => data.bytes.clone(),
            _ => return Ok(JSValue::Undefined),
        };
        let es = elem.size();
        // length-tracking views answer from the buffer's current size; the
        // stored length covers fixed views (resize keeps it in step).
        let len = if auto {
            bytes.len().saturating_sub(byte_offset) / es
        } else {
            len
        };
        if i as usize >= len {
            return Ok(JSValue::Undefined);
        }
        let off = byte_offset + i as usize * es;
        if off + es > bytes.len() {
            return Ok(JSValue::Undefined);
        }
        Ok(read_typed(elem, &bytes[off..off + es]))
    }

    pub fn ta_set(&mut self, o: JSObject, i: u32, v: JSValue) -> JsResult<()> {
        let n = self.to_number(v)?;
        // `to_number` may run evil code that resizes the buffer; the view is
        // read *after* coercion so length-tracking views see the new size.
        let (buffer, byte_offset, len, elem, auto) = match self.heap.get(o) {
            Some(ObjectData::TypedArray { view, .. }) => {
                (view.buffer, view.byte_offset, view.length, view.elem, view.auto)
            }
            _ => return Ok(()),
        };
        if let Some(ObjectData::ArrayBuffer { data, .. }) = self.heap.get_mut(buffer) {
            let es = elem.size();
            let len = if auto {
                data.bytes.len().saturating_sub(byte_offset) / es
            } else {
                len
            };
            if i as usize >= len {
                return Ok(());
            }
            let off = byte_offset + i as usize * es;
            if off + es <= data.bytes.len() {
                write_typed(elem, &mut data.bytes[off..off + es], n);
            }
        }
        Ok(())
    }

    // ——— array helper ———

    pub fn array_len(&self, o: JSObject) -> u32 {
        match self.heap.get(o) {
            Some(ObjectData::Array { data, .. }) => data.length,
            _ => 0,
        }
    }

    /// Snapshot of array elements (dense; holes read as undefined).
    pub fn array_elems(&self, o: JSObject) -> Vec<JSValue> {
        match self.heap.get(o) {
            Some(ObjectData::Array { data, .. }) => data.elems.clone(),
            _ => Vec::new(),
        }
    }

    /// Throw with a fresh error object (kind e.g. "TypeError").
    pub fn throw_err(&mut self, kind: &str, msg: &str) -> JsError {
        JsError::Throw(crate::error::Thrown(self.new_error(kind, msg)))
    }

    // ——— enumeration ———

    /// Own keys through the trap-aware path: on a Proxy the list comes from
    /// the `ownKeys` trap (CreateListFromArrayLike strict) filtered by trap
    /// descriptors when `enumerable_only`; ordinary objects keep the exact
    /// behaviour of `own_keys`/`own_property_names`. Errors when a trap
    /// throws (JSON.stringify / spread / Object.keys consumers surface it).
    pub fn own_keys_trap(&mut self, o: JSObject, enumerable_only: bool) -> JsResult<Vec<JSValue>> {
        crate::builtins::proxy::trapped_keys(self, o, enumerable_only)
    }

    /// for-in keys through the trap-aware path (see `own_keys_trap`).
    pub fn for_in_keys_trap(&mut self, o: JSObject) -> JsResult<Vec<JSValue>> {
        crate::builtins::proxy::for_in_keys(self, o)
    }

    /// Own enumerable keys in ES order (dense array indices, strings, symbols).
    pub fn own_keys(&mut self, o: JSObject) -> Vec<JSValue> {
        let mut out = Vec::new();
        match self.heap.get(o) {
            Some(ObjectData::Array { data, props, .. }) => {
                // recorded (deleted) holes drop out; a normal Array(n) tail
                // still enumerates, a degenerate virtual tail stops at the cap;
                // a props-held index (redefined accessor / custom flags) owns
                // its own enumerability and shadows the dense slot
                for i in 0..data.enum_limit() {
                    match props.get(&PropKey::Index(i as u32)) {
                        Some(p) => {
                            if p.flags().enumerable {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                        None => {
                            if !data.recorded_hole(i) {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                    }
                }
                for (k, p) in props.iter() {
                    if p.flags().enumerable {
                        if let PropKey::Atom(a) = &k {
                            if a.as_str() != "length" {
                                out.push(JSValue::Str(JsStr::new(a.0.clone())));
                            }
                        } else if let PropKey::Symbol(s) = k {
                            out.push(JSValue::Symbol(s));
                        }
                    }
                }
            }
            // TypedArray elements enumerate as indices (spec 23.2.3.1
            // table: W/E/C) outside `props`
            Some(ObjectData::TypedArray { view, props, .. }) => {
                for i in 0..view.length {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                for (k, p) in props.iter() {
                    if !p.flags().enumerable {
                        continue;
                    }
                    match k {
                        PropKey::Atom(a) => out.push(JSValue::Str(JsStr::new(a.0.clone()))),
                        PropKey::Index(i) => out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str()))),
                        PropKey::Symbol(s) => out.push(JSValue::Symbol(s)),
                    }
                }
            }
            Some(od) => {
                let props = match od {
                    ObjectData::Ordinary { props, .. }
                    | ObjectData::Function { props, .. }
                    | ObjectData::Error { props, .. }
                    | ObjectData::Wrapper { props, .. }
                    | ObjectData::Date { props, .. }
                    | ObjectData::RegExp { props, .. }
                    | ObjectData::Map { props, .. }
                    | ObjectData::Set { props, .. }
                    | ObjectData::Weak { props, .. }
                    | ObjectData::ArrayBuffer { props, .. }
                    | ObjectData::TypedArray { props, .. }
                    | ObjectData::DataView { props, .. }
                    | ObjectData::Promise { props, .. } => props,
                    _ => return out,
                };
                let mut strs: Vec<JSValue> = Vec::new();
                let mut syms: Vec<JSValue> = Vec::new();
                let mut idx_keys: Vec<u32> = Vec::new();
                for (k, p) in props.iter() {
                    if !p.flags().enumerable {
                        continue;
                    }
                    match k {
                        PropKey::Atom(a) => strs.push(JSValue::Str(JsStr::new(a.0.clone()))),
                        PropKey::Index(i) => idx_keys.push(i),
                        PropKey::Symbol(s) => syms.push(JSValue::Symbol(s)),
                    }
                }
                // spec OrdinaryOwnPropertyKeys: integer keys ascending, then
                // string keys in insertion order, then symbols.
                idx_keys.sort_unstable();
                for i in idx_keys {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                out.extend(strs);
                out.extend(syms);
                // string wrapper char indices
                if let ObjectData::Wrapper { prim: JSValue::Str(s), .. } = od {
                    for i in 0..utf16_len(s) {
                        out.insert(0, JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                    }
                }
            }
            None => {}
        }
        out
    }

    /// Own keys ignoring enumerability (Object.getOwnPropertyNames incl. length).
    pub fn own_property_names(&mut self, o: JSObject) -> Vec<JSValue> {
        let mut out = Vec::new();
        match self.heap.get(o) {
            Some(ObjectData::Array { data, props, .. }) => {
                // recorded (deleted) holes drop out; a normal Array(n) tail
                // still enumerates, a degenerate virtual tail stops at the cap;
                // a props-held index (redefined accessor / custom flags) owns
                // its own enumerability and shadows the dense slot
                for i in 0..data.enum_limit() {
                    match props.get(&PropKey::Index(i as u32)) {
                        Some(p) => {
                            if p.flags().enumerable {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                        None => {
                            if !data.recorded_hole(i) {
                                out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                            }
                        }
                    }
                }
                for (k, _) in props.iter() {
                    if let PropKey::Atom(a) = &k {
                        if !internal_slot(a.as_str()) {
                            out.push(JSValue::Str(JsStr::new(a.0.clone())));
                        }
                    } else if let PropKey::Symbol(s) = k {
                        out.push(JSValue::Symbol(s));
                    }
                }
            }
            Some(ObjectData::Wrapper { prim: JSValue::Str(s), props, .. }) => {
                // string-wrapper exotic keys (spec 20.1.1.4): char indices
                // ascending, then the string props (`length` lives in props)
                for i in 0..utf16_len(s) {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                for (k, _) in props.iter() {
                    match k {
                        PropKey::Atom(a) => {
                            if !internal_slot(a.as_str()) {
                                out.push(JSValue::Str(JsStr::new(a.0.clone())));
                            }
                        }
                        PropKey::Index(i) => out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str()))),
                        PropKey::Symbol(sy) => out.push(JSValue::Symbol(sy)),
                    }
                }
            }
            // TypedArray elements are own enumerable indices (spec 23.2.3.1)
            Some(ObjectData::TypedArray { view, props, .. }) => {
                for i in 0..view.length {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                for (k, _) in props.iter() {
                    match k {
                        PropKey::Atom(a) => {
                            if !internal_slot(a.as_str()) {
                                out.push(JSValue::Str(JsStr::new(a.0.clone())));
                            }
                        }
                        PropKey::Index(i) => out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str()))),
                        PropKey::Symbol(sy) => out.push(JSValue::Symbol(sy)),
                    }
                }
            }
            Some(od) => {
                let props = match od {
                    ObjectData::Ordinary { props, .. }
                    | ObjectData::Function { props, .. }
                    | ObjectData::Error { props, .. }
                    | ObjectData::Wrapper { props, .. }
                    | ObjectData::Date { props, .. }
                    | ObjectData::RegExp { props, .. }
                    | ObjectData::Map { props, .. }
                    | ObjectData::Set { props, .. }
                    | ObjectData::Weak { props, .. }
                    | ObjectData::ArrayBuffer { props, .. }
                    | ObjectData::TypedArray { props, .. }
                    | ObjectData::DataView { props, .. }
                    | ObjectData::Promise { props, .. } => props,
                    _ => return out,
                };
                // OrdinaryOwnPropertyKeys order: integer keys ascending, then
                // strings in insertion order, then symbols in insertion order
                // (the proxy no-trap [[OwnPropertyKeys]] arm lands here, and
                // a wrapper's char indices + `length` live in props)
                let mut strs: Vec<JSValue> = Vec::new();
                let mut syms: Vec<JSValue> = Vec::new();
                let mut idx_keys: Vec<u32> = Vec::new();
                let is_wrapper = matches!(od, ObjectData::Wrapper { prim: JSValue::Str(_), .. });
                let wlen = if let ObjectData::Wrapper { prim: JSValue::Str(s), .. } = od {
                    utf16_len(s)
                } else {
                    0
                };
                if is_wrapper {
                    idx_keys.extend(0..wlen as u32);
                }
                for (k, _) in props.iter() {
                    match k {
                        PropKey::Atom(a) => {
                            if !internal_slot(a.as_str()) {
                                strs.push(JSValue::Str(JsStr::new(a.0.clone())));
                            }
                        }
                        PropKey::Index(i) => {
                            if !idx_keys.contains(&i) {
                                idx_keys.push(i);
                            }
                        }
                        PropKey::Symbol(s) => syms.push(JSValue::Symbol(s)),
                    }
                }
                idx_keys.sort_unstable();
                for i in idx_keys {
                    out.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                out.extend(strs);
                out.extend(syms);
            }
            None => {}
        }
        out
    }

    /// for-in key set: enumerable own keys up the prototype chain.
    pub fn for_in_keys(&mut self, o: JSObject) -> Vec<JSValue> {
        let mut out: Vec<JSValue> = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        let mut cur = Some(o);
        while let Some(c) = cur {
            let (enums, nonenums) = self.own_keys_partition(c);
            // spec EnumerateObjectProperties: first encounter of a key wins —
            // it is marked seen whatever its enumerability, but only yielded
            // when enumerable at that level (own non-enumerables hide proto's).
            for k in enums.iter() {
                // EnumerateObjectProperties yields STRING keys only; symbols
                // are marked seen (they shadow a proto string of same text is
                // impossible) but never pushed
                let is_sym = matches!(k, JSValue::Symbol(_))
                    || matches!(k, JSValue::Object(o) if matches!(self.heap.get(*o), Some(ObjectData::SymbolObj { .. })));
                if is_sym {
                    continue;
                }
                let key = Self::for_in_key_id(k);
                if !seen.contains(&key) {
                    seen.push(key);
                    out.push(k.clone());
                }
            }
            for k in nonenums.iter() {
                let key = Self::for_in_key_id(k);
                if !seen.contains(&key) {
                    seen.push(key);
                }
            }
            cur = self.heap.proto_of(c).flatten();
        }
        out
    }

    fn for_in_key_id(v: &JSValue) -> String {
        match v {
            JSValue::Str(s) => s.as_ref().into(),
            JSValue::Symbol(s) => format!("@sym{}", s.idx),
            JSValue::Object(o) => format!("@sym{}", o.idx),
            JSValue::Number(n) => n.to_string(),
            _ => String::new(),
        }
    }

    /// (enumerable, non-enumerable) own keys in spec order.
    fn own_keys_partition(&mut self, o: JSObject) -> (Vec<JSValue>, Vec<JSValue>) {
        let mut enums = Vec::new();
        let mut nonenums = Vec::new();
        match self.heap.get(o) {
            // string-wrapper chars enumerate (spec 20.1.1.4 Table 18);
            // `length` sits in props and enumerates non-enumerable
            Some(ObjectData::Wrapper { prim: JSValue::Str(s), props, .. }) => {
                for i in 0..utf16_len(s) {
                    enums.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                for (k, p) in props.iter() {
                    // engine-internal marker slots never surface
                    if let PropKey::Atom(a) = &k {
                        if internal_slot(a.as_str()) {
                            continue;
                        }
                    }
                    let id = match k {
                        PropKey::Atom(a) => JSValue::Str(JsStr::new(a.0.clone())),
                        PropKey::Index(i) => JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())),
                        PropKey::Symbol(sy) => JSValue::Symbol(sy),
                    };
                    if p.flags().enumerable {
                        enums.push(id);
                    } else {
                        nonenums.push(id);
                    }
                }
                return (enums, nonenums);
            }
            // TypedArray elements enumerate (spec 23.2.3.1: W/E/C)
            Some(ObjectData::TypedArray { view, props, .. }) => {
                for i in 0..view.length {
                    enums.push(JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())));
                }
                for (k, p) in props.iter() {
                    if let PropKey::Atom(a) = &k {
                        if internal_slot(a.as_str()) {
                            continue;
                        }
                    }
                    let id = match k {
                        PropKey::Atom(a) => JSValue::Str(JsStr::new(a.0.clone())),
                        PropKey::Index(i) => JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())),
                        PropKey::Symbol(sy) => JSValue::Symbol(sy),
                    };
                    if p.flags().enumerable {
                        enums.push(id);
                    } else {
                        nonenums.push(id);
                    }
                }
                return (enums, nonenums);
            }
            Some(ObjectData::Array { data, props, .. }) => {
                // recorded (deleted) holes drop out; a normal Array(n) tail
                // still enumerates, a degenerate virtual tail stops at the cap;
                // a props-held index (redefined accessor / custom flags)
                // shadows the dense slot and carries its own enumerability
                for i in 0..data.enum_limit() {
                    let id = std::rc::Rc::<str>::from(i.to_string().as_str());
                    // props owns a redefined index (accessor / custom flags),
                    // even one punched out of the dense buffer
                    match props.get(&PropKey::Index(i as u32)) {
                        Some(p) if p.flags().enumerable => enums.push(JSValue::from(id)),
                        Some(_) => nonenums.push(JSValue::from(id)),
                        None => {
                            if data.recorded_hole(i) {
                                continue;
                            }
                            enums.push(JSValue::from(id));
                        }
                    }
                }
                for (k, p) in props.iter() {
                    let is_len = matches!(&k, PropKey::Atom(a) if a.as_str() == "length");
                    if is_len {
                        continue;
                    }
                    // dense-range indices were already partitioned above
                    if let PropKey::Index(i) = k {
                        if (i as usize) < data.enum_limit() {
                            continue;
                        }
                    }
                    let id = match k {
                        PropKey::Atom(a) => JSValue::Str(JsStr::new(a.0.clone())),
                        PropKey::Index(i) => JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())),
                        PropKey::Symbol(s) => JSValue::Symbol(s),
                    };
                    if p.flags().enumerable {
                        enums.push(id);
                    } else {
                        nonenums.push(id);
                    }
                }
            }
            Some(od) => {
                let props = match od {
                    ObjectData::Ordinary { props, .. }
                    | ObjectData::Function { props, .. }
                    | ObjectData::Error { props, .. }
                    | ObjectData::Wrapper { props, .. }
                    | ObjectData::Date { props, .. }
                    | ObjectData::RegExp { props, .. }
                    | ObjectData::Map { props, .. }
                    | ObjectData::Set { props, .. }
                    | ObjectData::Weak { props, .. }
                    | ObjectData::ArrayBuffer { props, .. }
                    | ObjectData::TypedArray { props, .. }
                    | ObjectData::DataView { props, .. }
                    | ObjectData::Promise { props, .. } => props,
                    _ => return (enums, nonenums),
                };
                let mut strs: Vec<(JSValue, bool)> = Vec::new();
                let mut idx_keys: Vec<(u32, bool)> = Vec::new();
                let mut syms: Vec<(JSValue, bool)> = Vec::new();
                for (k, p) in props.iter() {
                    match k {
                        PropKey::Atom(a) => {
                            if !internal_slot(a.as_str()) {
                                strs.push((JSValue::Str(JsStr::new(a.0.clone())), p.flags().enumerable));
                            }
                        }
                        PropKey::Index(i) => idx_keys.push((i, p.flags().enumerable)),
                        PropKey::Symbol(s) => syms.push((JSValue::Symbol(s), p.flags().enumerable)),
                    }
                }
                idx_keys.sort_unstable();
                for (i, en) in idx_keys {
                    let id = JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str()));
                    if en { enums.push(id) } else { nonenums.push(id) }
                }
                for (id, en) in strs {
                    if en { enums.push(id) } else { nonenums.push(id) }
                }
                for (id, en) in syms {
                    if en { enums.push(id) } else { nonenums.push(id) }
                }
            }
            None => {}
        }
        (enums, nonenums)
    }

    /// Resolve a global `eval`-style realm ref (helper for builtins).
    pub fn global_value(&self) -> JSValue {
        JSValue::Object(self.realm.global)
    }

    // ——— promises ———

    /// Allocate a pending promise with its native resolve/reject capabilities.
    pub fn new_promise(&mut self) -> (JSObject, JSValue, JSValue) {
        let p_proto = self.realm.promise_proto;
        let p = self.heap.alloc(ObjectData::Promise {
            shape: Shape::new(ObjKind::Promise, Atom::from("Promise")),
            proto: Some(p_proto),
            props: PropMap::new(),
            promise: PromiseData { state: 0, result: JSValue::Undefined, reactions: Vec::new() },
        });
        let pv = JSValue::Object(p);
        let resolve = self.new_native_fn("resolve", 1, promise_resolve_tramp, pv.clone());
        let reject = self.new_native_fn("reject", 1, promise_reject_tramp, pv.clone());
        (p, resolve, reject)
    }

    /// Settle: pending -> fulfilled/rejected; runs reactions via jobs.
    /// Resolving with a thenable adopts it (calls its `then`).
    pub fn settle(&mut self, p: JSObject, resolve: bool, mut value: JSValue) -> JsResult<()> {
        // thenable adoption on fulfillment: forward to p via its own resolvers
        if resolve {
            if let Some(vo) = value.as_object() {
                let then = self.get(value.clone(), JSValue::from("then"))?;
                if let Some(to) = then.as_object() {
                    if self.is_callable(to) {
                        let r = self.resolver_for(p, true);
                        let j = self.resolver_for(p, false);
                        // recursion guard: the native resolvers re-enter settle(p)
                        self.call(then, value.clone(), &[r, j])?;
                        return Ok(());
                    }
                }
                let _ = vo;
            }
        }
        let reactions = {
            let od = self.heap.get_mut(p).ok_or_else(|| JsError::type_err("dead promise"))?;
            if let ObjectData::Promise { promise, .. } = od {
                if promise.state != 0 {
                    return Ok(());
                }
                promise.state = if resolve { 1 } else { 2 };
                promise.result = value.clone();
                std::mem::take(&mut promise.reactions)
            } else {
                return Err(JsError::type_err("not a promise"));
            }
        };
        for rx in reactions {
            let cb = if resolve { rx.on_fulfilled } else { rx.on_rejected };
            let cap_p = rx.capability_promise.clone();
            if cb.is_undefined() {
                // capability settles directly
                if let Some(co) = cap_p.as_object() {
                    self.settle(co, resolve, value.clone())?;
                }
                continue;
            }
            let (cr, cj) = if let Some(co) = cap_p.as_object() {
                (self.resolver_for(co, true), self.resolver_for(co, false))
            } else {
                (JSValue::Undefined, JSValue::Undefined)
            };
            self.enqueue_job(crate::context::Job {
                callback: cb,
                this: JSValue::Undefined,
                args: vec![value.clone()],
                cap: Some((cr, cj)),
            });
        }
        Ok(())
    }

    /// Get stored resolver functions for a promise object (cached in props).
    fn resolver_for(&mut self, p: JSObject, resolve: bool) -> JSValue {
        let name = if resolve { "$resolve" } else { "$reject" };
        let k = PropKey::Atom(self.intern(name));
        match self.heap.own_prop(p, &k) {
            Some(Prop::Data { value, .. }) => value.clone(),
            _ => {
                let f = self.new_native_fn(name, 1, if resolve { promise_resolve_tramp } else { promise_reject_tramp }, JSValue::Object(p));
                self.define(p, k, Prop::data(f.clone(), PropFlags::DEFAULT));
                f
            }
        }
    }

    /// Create a resolved/rejected promise.
    pub fn promise_with(&mut self, resolve: bool, value: JSValue) -> JsResult<JSValue> {
        let (p, _, _) = self.new_promise();
        self.settle(p, resolve, value)?;
        Ok(JSValue::Object(p))
    }

    /// Attach reaction; returns capability promise.
    pub fn then(&mut self, p: JSObject, on_f: JSValue, on_r: JSValue) -> JsResult<JSValue> {
        let cap = self.new_promise();
        let (cap_o, cr, cj) = cap;
        {
            let od = self.heap.get_mut(p).ok_or_else(|| JsError::type_err("not a promise"))?;
            if let ObjectData::Promise { promise, .. } = od {
                if promise.state == 0 {
                    promise.reactions.push(crate::object::Reaction {
                        on_fulfilled: on_f.clone(),
                        on_rejected: on_r.clone(),
                        capability_promise: JSValue::Object(cap_o),
                        resolve: cr.clone(),
                        reject: cj.clone(),
                    });
                }
            } else {
                return Err(JsError::type_err("not a promise"));
            }
        }
        // if already settled, schedule immediately
        let (state, result) = {
            match self.heap.get(p) {
                Some(ObjectData::Promise { promise, .. }) => (promise.state, promise.result.clone()),
                _ => (0, JSValue::Undefined),
            }
        };
        if state != 0 {
            let cb = if state == 1 { on_f } else { on_r };
            if cb.is_undefined() {
                self.settle(cap_o, state == 1, result)?;
            } else {
                self.enqueue_job(crate::context::Job { callback: cb, this: JSValue::Undefined, args: vec![result], cap: Some((cr, cj)) });
            }
        }
        Ok(JSValue::Object(cap_o))
    }
}

/// trampolines reading $data = target promise
fn promise_resolve_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    if let JSValue::Object(p) = cx.fn_data(f) {
        cx.settle(p, true, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    }
    Ok(JSValue::Undefined)
}

fn promise_reject_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    if let JSValue::Object(p) = cx.fn_data(f) {
        cx.settle(p, false, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    }
    Ok(JSValue::Undefined)
}


// ——— UTF-16 helpers (JS string indices are code units) ———

#[inline]
pub fn utf16_len(s: &str) -> usize {
    s.chars().map(|c| if c as u32 > 0xFFFF { 2 } else { 1 }).sum()
}

pub fn utf16_char_at(s: &str, i: usize) -> Option<char> {
    let mut pos = 0usize;
    for c in s.chars() {
        if c as u32 > 0xFFFF {
            if pos == i || pos + 1 == i {
                return Some(c);
            }
            pos += 2;
        } else {
            if pos == i {
                return Some(c);
            }
            pos += 1;
        }
    }
    None
}

// ——— arena patch helpers ———

pub fn own_set_any(data: &mut ObjectData, k: PropKey, p: Prop) {
    match data {
        ObjectData::Ordinary { props, .. }
        | ObjectData::Array { props, .. }
        | ObjectData::Function { props, .. }
        | ObjectData::Error { props, .. }
        | ObjectData::Wrapper { props, .. }
        | ObjectData::Date { props, .. }
        | ObjectData::RegExp { props, .. }
        | ObjectData::Map { props, .. }
        | ObjectData::Set { props, .. }
        | ObjectData::Weak { props, .. }
        | ObjectData::ArrayBuffer { props, .. }
        | ObjectData::TypedArray { props, .. }
        | ObjectData::DataView { props, .. }
        | ObjectData::Promise { props, .. } => props.set(k, p),
        ObjectData::SymbolObj { .. } | ObjectData::Proxy { .. } | ObjectData::Dead => {}
    }
}

pub fn shape_of_mut(data: &mut ObjectData) -> Option<&mut Shape> {
    match data {
        ObjectData::Ordinary { shape, .. }
        | ObjectData::Array { shape, .. }
        | ObjectData::Function { shape, .. }
        | ObjectData::Error { shape, .. }
        | ObjectData::Wrapper { shape, .. }
        | ObjectData::Date { shape, .. }
        | ObjectData::RegExp { shape, .. }
        | ObjectData::Map { shape, .. }
        | ObjectData::Set { shape, .. }
        | ObjectData::Weak { shape, .. }
        | ObjectData::ArrayBuffer { shape, .. }
        | ObjectData::TypedArray { shape, .. }
        | ObjectData::DataView { shape, .. }
        | ObjectData::Promise { shape, .. } => Some(shape),
        _ => None,
    }
}

pub fn shape_of(data: &ObjectData) -> Option<&Shape> {
    match data {
        ObjectData::Ordinary { shape, .. }
        | ObjectData::Array { shape, .. }
        | ObjectData::Function { shape, .. }
        | ObjectData::Error { shape, .. }
        | ObjectData::Wrapper { shape, .. }
        | ObjectData::Date { shape, .. }
        | ObjectData::RegExp { shape, .. }
        | ObjectData::Map { shape, .. }
        | ObjectData::Set { shape, .. }
        | ObjectData::Weak { shape, .. }
        | ObjectData::ArrayBuffer { shape, .. }
        | ObjectData::TypedArray { shape, .. }
        | ObjectData::DataView { shape, .. }
        | ObjectData::Promise { shape, .. } => Some(shape),
        ObjectData::SymbolObj { .. } | ObjectData::Proxy { .. } | ObjectData::Dead => None,
    }
}

// ——— typed element codecs ———

pub fn read_typed(elem: ElementType, b: &[u8]) -> JSValue {
    macro_rules! ld {
        ($t:ty) => {{
            let mut a = [0u8; std::mem::size_of::<$t>()];
            a.copy_from_slice(b);
            <$t>::from_le_bytes(a)
        }};
    }
    match elem {
        ElementType::Uint8 => JSValue::number(b[0] as f64),
        ElementType::Int8 => JSValue::number(b[0] as i8 as f64),
        ElementType::Uint8Clamped => JSValue::number(b[0] as f64),
        ElementType::Uint16 => JSValue::number(ld!(u16) as f64),
        ElementType::Int16 => JSValue::number(ld!(i16) as f64),
        ElementType::Uint32 => JSValue::number(ld!(u32) as f64),
        ElementType::Int32 => JSValue::number(ld!(i32) as f64),
        ElementType::Float32 => JSValue::number(ld!(f32) as f64),
        ElementType::Float64 => JSValue::number(ld!(f64)),
    }
}

pub fn write_typed(elem: ElementType, b: &mut [u8], n: f64) {
    macro_rules! st {
        ($t:ty, $v:expr) => {{
            // cast FIRST: the wrap helpers return u64/i64 (8 bytes) and the
            // 32-bit slots are 4 bytes wide
            b.copy_from_slice(&($v as $t).to_le_bytes());
        }};
    }
    match elem {
        ElementType::Uint8 => b[0] = to_uint_n_wrap(n, 8) as u8,
        ElementType::Int8 => b[0] = to_uint_n_wrap(n, 8) as u8,
        ElementType::Uint8Clamped => b[0] = clamp_uint8(n),
        ElementType::Uint16 => st!(u16, to_uint_n_wrap(n, 16) as u16),
        ElementType::Int16 => st!(i16, to_int_n_wrap(n, 16) as i16),
        ElementType::Uint32 => st!(u32, to_uint_n_wrap(n, 32)),
        ElementType::Int32 => st!(i32, to_uint_n_wrap(n, 32) as i32),
        ElementType::Float32 => st!(f32, n as f32),
        ElementType::Float64 => st!(f64, n),
    }
}

pub fn to_uint_n_wrap(n: f64, bits: u32) -> u64 {
    if n.is_nan() || n.is_infinite() {
        return 0;
    }
    let m = 1u64 << bits;
    let t = n.trunc();
    ((t.rem_euclid(m as f64)) as u64) % m
}

fn to_int_n_wrap(n: f64, bits: u32) -> i64 {
    let u = to_uint_n_wrap(n, bits);
    let half = 1i64 << (bits - 1);
    let u = u as i64;
    if u >= half {
        u - (1i64 << bits)
    } else {
        u
    }
}

fn clamp_uint8(n: f64) -> u8 {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= 255.0 {
        255
    } else {
        round_ties_even(n) as u8
    }
}

pub fn round_ties_even(n: f64) -> f64 {
    let f = n.floor();
    let d = n - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

impl Default for Context {
    fn default() -> Self {
        Context::new()
    }
}

/// realm placeholder: every field points at its own slot until patched
/// (never observable: `Context::new` replaces the whole Realm in its ctor
/// before any JS runs).
struct RealmSkeleton;
impl RealmSkeleton {
    fn zeroed() -> Realm {
        let s = JSObject { idx: u32::MAX, gen: u32::MAX };
        Realm {
            global: s,
            object_proto: s,
            function_proto: s,
            array_proto: s,
            string_proto: s,
            number_proto: s,
            boolean_proto: s,
            symbol_proto: s,
            error_protos: std::collections::HashMap::new(),
            date_proto: s,
            regexp_proto: s,
            map_proto: s,
            set_proto: s,
            weak_map_proto: s,
            weak_set_proto: s,
            promise_proto: s,
            array_buffer_proto: s,
            data_view_proto: s,
            typed_array_proto: s,
            iterator_proto: s,
            array_iterator_proto: s,
            map_iterator_proto: s,
            set_iterator_proto: s,
            wrap_iterator_proto: s,
            iterator_helper_proto: s,
            generator_proto: s,
            async_generator_proto: s,
            disposable_stack_proto: s,
            async_disposable_stack_proto: s,
            wks: WellKnown {
                iterator: JSValue::Undefined,
                async_iterator: JSValue::Undefined,
                has_instance: JSValue::Undefined,
                to_primitive: JSValue::Undefined,
                to_string_tag: JSValue::Undefined,
                species: JSValue::Undefined,
                unscopables: JSValue::Undefined,
                match_: JSValue::Undefined,
                match_all: JSValue::Undefined,
                replace: JSValue::Undefined,
                search: JSValue::Undefined,
                split: JSValue::Undefined,
                is_concat_spreadable: JSValue::Undefined,
                async_dispose: JSValue::Undefined,
                dispose: JSValue::Undefined,
            },
            ctors: std::collections::HashMap::new(),
        }
    }
}

/// engine-internal payload/marker slots (quickjs-ng keeps these in C-level
/// internal slots; the port stashes them under `$`-names on the property
/// map) — they must never surface through enumeration or `getOwnPropertyNames`
pub(crate) fn internal_slot(name: &str) -> bool {
    matches!(
        name,
        "$args" | "$arr" | "$buf" | "$callable" | "$col" | "$ctor" | "$ctor-throws"
            | "$data" | "$file" | "$fname" | "$hint" | "$idx" | "$i" | "$line" | "$method"
            | "$native" | "$ns" | "$prev" | "$prim" | "$re" | "$reject" | "$src" | "$ta"
            | "$value" | "$views" | "$done" | "$recs" | "$dsp"
    )
}
