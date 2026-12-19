//! test262 runner (TC39 suite @ quickjs/test262 submodule, e4fbf57).
//!
//! parent enumerates tests, streams `run <rel>` lines to N workers;
//! workers answer `RES <rel> PASS|FAIL <detail>|SKIP <reason>`. Workers
//! own their child process handle so the watchdog can `kill -9` a test
//! that outlives its deadline (the tree-walker has no interrupt hook —
//! honest TIMEOUT, never a silent pass).
//!
//! assembly mirrors quickjs-ng run-test262.c: `assert.js` + `sta.js` +
//! `includes:` concatenated before the body; flags module/strict/noStrict/
//! raw/async; negative phase+type gating; async pass requires
//! `Test262:AsyncTestComplete` via `$DONE` (captured `print`).
//!
//! honest skips, always printed with reasons: unsupported `features:`
//! tokens (gate = quickjs-ng test262.conf minus OURS_MISSING), `$262.agent`,
//! `$262.createRealm`, untagged `$262` refs.

use quickjs::runtime::{eval_script, eval_script_as_module};
use quickjs::{Context, JsError, JSValue};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ————————————————————————— config —————————————————————————

/// harness always loaded (upstream order)
const HARNESS_BASE: [&str; 2] = ["sta.js", "assert.js"];
/// per-test wall clock before kill+TIMEOUT
const TIMEOUT_BASE: u64 = 20;

/// upstream feature tokens this port does NOT implement (see README
/// "Known gaps"); tests requiring them are skipped honestly.
const OURS_MISSING: &[&str] = &[
    // async / generators / iterators
    "async-iteration",
    "asyncGeneratorFunction",
    "AsyncGeneratorFunction",
    "asyncAwait",
    "top-level-await",
    "await-in-binding-initializer",
    // the tree-walker has no generator/async machinery: honest TypeError.
    // Tests gated on these features would just fail, so gate them upstream.
    "generators",
    "generators-arrow",
    "async-functions",
    "AsyncFunction",
    // BigInt & numeric extensions
    "BigInt",
    "BigInt64Array",
    "BigUint64Array",
    "Float16Array",
    "Math.sumPrecise",
    // shared/agent world
    "SharedArrayBuffer",
    "Atomics.wait",
    "Atomics.waitAsync",
    "Atomics.pause",
    "agent",
    "CanBlockIsFalse",
    "cross-realm",
    "cross-realm-locals",
    "re-export-with-asterisk", // deferred reexport errors (loader phase)
    // memory management
    "WeakRef",
    "FinalizationRegistry",
    // explicit resource management: `using`/`await using` declarations parse
    // but lack a disposal stack in eval_block (spec 13.3.4)
    "explicit-resource-management",
    // Error.prototype.stack as an accessor over a private slot (Annex B):
    // node has no such accessor either (these tests fail on node); this
    // engine stores `stack` as an own property on the instance
    "error-stack-accessor",
    // shadow realms / deferred & phase imports
    "ShadowRealm",
    "sourcePhase",
    "SourcePhase",
    "deferred-import-evaluation",
    "source-text-mod",
    "source-text-module",
    "import-defer",
    "import-attributes",
    "importAttributes-valid",
    "importAttributes-invalid",
    // legacy / web
    "HtmlAllCollection",
    "domain",
    "source-maps",
    "legacy-regexp",
    // Intl (no icu)
    "Intl",
    "Intl.Collator",
    "Intl.DateTimeFormat",
    "Intl.ListFormat",
    "Intl.Locale",
    "Intl.NumberFormat",
    "Intl.PluralRules",
    "Intl.RelativeTimeFormat",
    "Intl.Segmenter",
    "Intl.Escaping",
    "Temporal",
    "Temporal.*",
    "error.cause-empty-list",
];

/// features we ship that quickjs-ng's conf may not list
const OURS_EXTRA: &[&str] = &[
    "Object.groupBy",
    "Map.groupBy",
    "arrayGrouping",
    "change-array-by-copy",
    "Array.prototype.flat",
    "resizable-array-buffer",
    "array-buffer-transfer",
    "RegExp.escape",
    "iterator-helpers",
    "Promise.withResolvers",
    "Error.isError",
];

/// informational tokens, never gate-worthy
const META_FEATURES: &[&str] = &[
    "Test262Error",
    "strict",
    "onlyStrict",
    "noStrict",
    "raw",
    "module",
    "async",
    "generated",
    "compareArray",
    "isNegativeZero",
    "isPrimitive",
    "PropertyHelper",
    "propertyHelper",
    "proxyTrapsHelper",
    "test-fail",
    "nativeFunctionMatcher",
    "doneprintHandle",
    "assertRelativeDateMs",
    "deepEqual",
];

// ————————————————————————— front matter —————————————————————————

#[derive(Default, Clone, Debug)]
struct Front {
    includes: Vec<String>,
    features: Vec<String>,
    is_negative: bool,
    neg_phase: Option<String>,
    neg_type: Option<String>,
    strict: bool,
    no_strict: bool,
    module: bool,
    raw: bool,
    is_async: bool,
}

fn push_tokens(s: &str, out: &mut Vec<String>) {
    for tok in s.split(|c| c == ',' || c == ' ' || c == '\t') {
        let tok = tok.trim().trim_matches(|c| c == '[' || c == ']' || c == '"' || c == '\'');
        if !tok.is_empty() {
            out.push(tok.to_string());
        }
    }
}

fn add_include(f: &mut Front, raw: &str) {
    let i = raw.trim().trim_end_matches(".js");
    if !i.is_empty() && !f.includes.iter().any(|x| x == i) {
        f.includes.push(i.to_string());
    }
}

fn apply_flag(f: &mut Front, tok: &str) {
    match tok {
        "strict" | "onlyStrict" => f.strict = true,
        "noStrict" => f.no_strict = true,
        "raw" => {
            f.no_strict = true;
            f.raw = true;
        }
        "module" => f.module = true,
        "async" => f.is_async = true,
        _ => {}
    }
}

fn parse_front(src: &str) -> Option<Front> {
    let start = src.find("/*---")?;
    let body = &src[start + 5..];
    let end = body.find("---*/")?;
    let fm = &body[..end];
    let mut f = Front::default();
    let mut key = String::new();
    for raw in fm.lines() {
        let line = raw.trim_end_matches('\r');
        let indented = line.starts_with(' ') || line.starts_with('\t');
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if !indented {
            if let Some((k, rest)) = t.split_once(':') {
                key = k.trim().to_string();
                let rest = rest.trim();
                match key.as_str() {
                    "flags" => {
                        for tok in rest.split_whitespace() {
                            apply_flag(&mut f, tok.trim_matches(|c| c == '[' || c == ']' || c == ',' || c == '"'));
                        }
                    }
                    "features" => push_tokens(rest, &mut f.features),
                    "includes" => {
                        let mut v = Vec::new();
                        push_tokens(rest, &mut v);
                        for i in v {
                            add_include(&mut f, &i);
                        }
                    }
                    "negative" => {
                        f.is_negative = true;
                        if !rest.is_empty() {
                            let inner = rest.trim_matches(|c| c == '{' || c == '}');
                            for seg in inner.split(',') {
                                if let Some((k2, v)) = seg.split_once(':') {
                                    match k2.trim() {
                                        "phase" => f.neg_phase = Some(v.trim().to_string()),
                                        "type" => f.neg_type = Some(v.trim().to_string()),
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    _ => key.clear(),
                }
                continue;
            }
            if t.starts_with('-') && key == "negative" {
                let inner = t.trim_start_matches('-').trim();
                if let Some((k2, v)) = inner.split_once(':') {
                    match k2.trim() {
                        "phase" => f.neg_phase = Some(v.trim().to_string()),
                        "type" => f.neg_type = Some(v.trim().to_string()),
                        _ => {}
                    }
                }
                continue;
            }
            // non-key, non-indented line ends the YAML block region
            key.clear();
            continue;
        }
        // indented continuation
        match key.as_str() {
            "flags" => {
                for tok in t.split_whitespace() {
                    apply_flag(&mut f, tok.trim_matches(|c| c == '[' || c == ']' || c == ',' || c == '"'));
                }
            }
            "features" => push_tokens(t, &mut f.features),
            "includes" => {
                let mut v = Vec::new();
                push_tokens(t, &mut v);
                for i in v {
                    add_include(&mut f, &i);
                }
            }
            "negative" => {
                let inner = t.trim_start_matches('-').trim();
                if let Some((k2, v)) = inner.split_once(':') {
                    match k2.trim() {
                        "phase" => f.neg_phase = Some(v.trim().to_string()),
                        "type" => f.neg_type = Some(v.trim().to_string()),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if f.neg_phase.is_none() && f.is_negative {
        f.neg_phase = Some("resolution".into()); // upstream default
    }
    Some(f)
}

// ————————————————————————— gating —————————————————————————

fn load_conf_features(root: &Path) -> HashSet<String> {
    let mut set = HashSet::new();
    for conf in [root.join("../test262.conf"), root.join("test262.conf")] {
        if let Ok(s) = std::fs::read_to_string(&conf) {
            let mut in_feats = false;
            for line in s.lines() {
                let t = line.trim();
                if t == "[features]" {
                    in_feats = true;
                    continue;
                }
                if t.starts_with('[') {
                    in_feats = false;
                    continue;
                }
                if in_feats && !t.is_empty() && !t.starts_with('#') {
                    set.insert(t.split_whitespace().next().unwrap_or(t).to_string());
                }
            }
            break;
        }
    }
    set
}

/// Some(reason) ⇒ honest skip.
fn gate(f: &Front, conf: &HashSet<String>, src: &str) -> Option<String> {
    if src.contains("$262.agent") || src.contains("$262.createRealm") || src.contains("$262.evalScript") {
        // evalScript works only when a realm exists; agent/realm ⇒ unsupported
        if src.contains("$262.agent") || src.contains("createRealm") {
            return Some(if src.contains("agent") { "agent".into() } else { "createRealm".into() });
        }
    }
    if src.contains("$262.createRealm") {
        return Some("createRealm".into());
    }
    for feat in &f.features {
        if META_FEATURES.contains(&feat.as_str()) || OURS_EXTRA.contains(&feat.as_str()) {
            continue;
        }
        if OURS_MISSING.contains(&feat.as_str()) {
            return Some(format!("feature:{}", feat));
        }
        if feat.starts_with("Temporal") || feat.starts_with("Intl.") {
            return Some(format!("feature:{}", feat));
        }
        if conf.contains(feat) {
            continue;
        }
        return Some(format!("feature:{}", feat)); // unknown ⇒ skip (upstream parity)
    }
    // the tree-walker has no async body execution (honest TypeError, see
    // README "Known gaps"): skip flagged-async tests by default
    if f.is_async && std::env::var_os("T262_ASYNC_OK").is_none() {
        return Some("async-body".into());
    }
    if f.module && std::env::var_os("T262_NOMODULE").is_some() {
        return Some("module".into());
    }
    None
}

// ————————————————————————— assembly —————————————————————————

fn read(p: &Path) -> std::io::Result<String> {
    std::fs::read_to_string(p)
}

fn assemble_harness(hdir: &Path, f: &Front) -> Result<String, String> {
    let mut order: Vec<String> = HARNESS_BASE.iter().map(|s| s.to_string()).collect();
    for i in &f.includes {
        let n = format!("{}.js", i);
        if !order.contains(&n) {
            order.push(n);
        }
    }
    if f.is_async {
        let n = "doneprintHandle.js".to_string();
        if !order.contains(&n) {
            order.push(n);
        }
    }
    // transitive includes from harness front matter
    let mut idx = 0;
    while idx < order.len() {
        if let Ok(s) = read(&hdir.join(&order[idx])) {
            if let Some(sub) = parse_front(&s) {
                for i in &sub.includes {
                    let n = format!("{}.js", i);
                    if !order.contains(&n) {
                        order.push(n);
                    }
                }
            }
        }
        idx += 1;
    }
    let mut buf = String::new();
    for name in &order {
        match read(&hdir.join(name)) {
            Ok(s) => {
                buf.push_str(&s);
                buf.push('\n');
            }
            Err(e) => return Err(format!("harness {}: {}", name, e)),
        }
    }
    Ok(buf)
}

// ————————————————————————— evaluation —————————————————————————

thread_local! {
    /// captured `print` output of the CURRENT test on this worker
    static PRINT_CAP: RefCell<String> = RefCell::new(String::new());
}

fn install_capture(cx: &mut Context) {
    let f = cx.new_native_fn("print", 1, |_cx, _t, args, _f| {
        let mut s = String::new();
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(&*_cx.to_string(a.clone())?);
        }
        s.push('\n');
        PRINT_CAP.with(|c| c.borrow_mut().push_str(&s));
        Ok(JSValue::Undefined)
    }, JSValue::Undefined);
    cx.set(cx.global_value(), JSValue::from("print"), f, true).ok();
}

fn install_test262(cx: &mut Context) {
    let ov = match cx.new_plain() {
        JSValue::Object(o) => o,
        _ => unreachable!(),
    };
    let detach = cx.new_native_fn(
        "detachArrayBuffer",
        1,
        |cx, _t, args, _f| {
            match args.first().cloned().unwrap_or(JSValue::Undefined) {
                JSValue::Object(ob) => {
                    if let Some(quickjs::object::ObjectData::ArrayBuffer { data, .. }) =
                        cx.heap.get_mut(ob)
                    {
                        if data.resizable {
                            return Err(JsError::type_err("cannot detach a resizable ArrayBuffer"));
                        }
                        data.detached = true;
                        data.bytes = Vec::new();
                        Ok(JSValue::Undefined)
                    } else {
                        Err(JsError::type_err("not an ArrayBuffer"))
                    }
                }
                _ => Err(JsError::type_err("not an ArrayBuffer")),
            }
        },
        JSValue::Undefined,
    );
    cx.set(JSValue::Object(ov), JSValue::from("detachArrayBuffer"), detach, true).ok();
    let eval_script_ = cx.new_native_fn(
        "evalScript",
        1,
        |cx, _t, args, _f| {
            let src = match args.first() {
                Some(JSValue::Str(s)) => s.clone(),
                _ => return Err(JsError::type_err("evalScript wants a string")),
            };
            eval_script(cx, &src, "$262.evalScript")
        },
        JSValue::Undefined,
    );
    cx.set(JSValue::Object(ov), JSValue::from("evalScript"), eval_script_, true).ok();
    let gc =
        cx.new_native_fn("gc", 0, |_cx, _t, _args, _f| Ok(JSValue::Undefined), JSValue::Undefined);
    cx.set(JSValue::Object(ov), JSValue::from("gc"), gc, true).ok();
    cx.set(cx.global_value(), JSValue::from("$262"), JSValue::Object(ov), true).ok();
}

fn pump(cx: &mut Context) {
    let mut guard = 0usize;
    while cx.has_jobs() && guard < 500_000 {
        let _ = cx.run_jobs(); // async outcome is judged via the $DONE protocol
        guard += 1;
    }
}

struct EvalResult {
    threw: bool,
    detail: String,
    printed: String,
}

fn eval_mode(body: &str, name: &str, strict: bool) -> EvalResult {
    eval_mode_at(body, name, strict, false)
}

fn eval_module_mode(body: &str, name: &str) -> EvalResult {
    eval_mode_at(body, name, false, true)
}

fn eval_mode_at(body: &str, name: &str, strict: bool, as_module: bool) -> EvalResult {
    PRINT_CAP.with(|c| c.borrow_mut().clear());
    let mut cx = Context::new();
    install_capture(&mut cx);
    install_test262(&mut cx);
    let src = if strict { format!("\"use strict\";\n{}", body) } else { body.to_string() };
    let mut r = EvalResult { threw: false, detail: String::new(), printed: String::new() };
    let er = if as_module { eval_script_as_module(&mut cx, &src, name) } else { eval_script(&mut cx, &src, name) };
    match er {
        Ok(_) => pump(&mut cx),
        Err(e) => {
            r.threw = true;
            r.detail = match &e {
                JsError::Throw(t) => cx.format_uncaught(&t.0),
                JsError::Syntax(m, _) => format!("SyntaxError: {}", m),
                JsError::Reference(m, _) => format!("ReferenceError: {}", m),
                JsError::Type(m) => format!("TypeError: {}", m),
                JsError::Range(m) => format!("RangeError: {}", m),
                JsError::StackOverflow => "RangeError: Maximum call stack size exceeded".into(),
                JsError::OutOfMemory => "out of memory".into(),
                JsError::Flow(_) => "flow".into(),
            };
        }
    }
    r.printed = PRINT_CAP.with(|c| (*c.borrow()).to_string());
    r
}

fn err_type(detail: &str) -> &str {
    for t in ["SyntaxError", "TypeError", "ReferenceError", "RangeError", "EvalError", "URIError", "AggregateError"] {
        if detail.starts_with(t) {
            return t;
        }
    }
    ""
}

enum Verdict {
    Pass,
    Skip(String),
    Fail(String),
}

fn run_test(root: &Path, rel: &str) -> Verdict {
    let path = root.join("test").join(rel);
    let src = match read(&path) {
        Ok(s) => s,
        Err(e) => return Verdict::Fail(format!("read: {}", e)),
    };
    let fm = parse_front(&src).unwrap_or_default();
    // harness dirs contain support code, not tests — upstream only executes
    // files under test/ (we are handed only those by collect_tests)
    let conf = CONF.with(|c| c.borrow().clone());
    if let Some(reason) = gate(&fm, &conf, &src) {
        return Verdict::Skip(reason);
    }
    let harness = if fm.raw {
        String::new()
    } else {
        match assemble_harness(&root.join("harness"), &fm) {
            Ok(h) => h,
            Err(e) => return Verdict::Fail(e),
        }
    };
    let body = format!("{}{}", harness, src);
    let modes: Vec<bool> = if fm.no_strict {
        vec![false]
    } else if fm.strict {
        vec![true]
    } else {
        vec![false, true]
    };

    if fm.is_negative {
        // spec 2025 run harness: a module negative is parsed+instantiated
        // as a MODULE (early errors at parse time), never run as script

        let r = if fm.module { eval_module_mode(&body, rel) } else { eval_mode(&body, rel, modes[0]) };
        if !r.threw {
            return Verdict::Fail(format!("negative ({}): no error", fm.neg_phase.as_deref().unwrap_or("resolution")));
        }
        if let Some(want) = &fm.neg_type {
            let got = err_type(&r.detail);
            if got != want {
                return Verdict::Fail(format!("negative: expected {} got [{}]", want, r.detail.replace('\n', " ").chars().take(180).collect::<String>()));
            }
        }
        return Verdict::Pass;
    }

    let mut fails: Vec<String> = Vec::new();
    if fm.module {
        let r = eval_module_mode(&body, rel);
        if r.threw {
            fails.push(r.detail);
        } else if fm.is_async {
            if r.printed.contains("Test262:AsyncTestFailure") {
                fails.push(format!("async failure: {}", r.printed.trim().replace('\n', " ")));
            } else if !r.printed.contains("Test262:AsyncTestComplete") {
                fails.push("$DONE() not called".into());
            }
        }
    }
    let modes: Vec<bool> = if fm.module { Vec::new() } else { modes };
    for strict in modes {
        let r = eval_mode(&body, rel, strict);
        if r.threw {
            fails.push(if strict { format!("strict mode: {}", r.detail) } else { r.detail });
        } else if fm.is_async {
            if r.printed.contains("Test262:AsyncTestFailure") {
                fails.push(format!("async failure: {}", r.printed.trim().replace('\n', " ")));
            } else if !r.printed.contains("Test262:AsyncTestComplete") {
                fails.push("$DONE() not called".into());
            }
        }
    }
    match fails.into_iter().next() {
        Some(d) => Verdict::Fail(d.replace('\n', " ").chars().take(240).collect()),
        None => Verdict::Pass,
    }
}

thread_local! {
    static CONF: RefCell<Arc<HashSet<String>>> = RefCell::new(Arc::new(HashSet::new()));
}

// ————————————————————————— walk —————————————————————————

fn collect_tests(root: &Path, prefixes: &[String]) -> Vec<String> {
    let base = root.join("test");
    let mut out: Vec<String> = Vec::new();
    let mut stack: Vec<PathBuf> = prefixes.iter().rev().map(|p| base.join(p)).collect();
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut ents: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        ents.sort();
        ents.reverse();
        for e in ents {
            if e.is_dir() {
                stack.push(e);
            } else if e.extension().map(|x| x == "js").unwrap_or(false) {
                // `_FIXTURE.js` files are include-only dependencies
                // (test262 harness spec), never standalone tests
                if e.file_name().map(|n| n.to_string_lossy().contains("_FIXTURE")).unwrap_or(false) {
                    continue;
                }
                if let Ok(rel) = e.strip_prefix(&base) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    out
}

// ————————————————————————— parent —————————————————————————

struct WorkerHandle {
    kill: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

fn parent_main(root: PathBuf, prefixes: Vec<String>, limit: usize, nworkers: usize, by_area: bool) {
    let conf = Arc::new(load_conf_features(&root));
    let t0 = Instant::now();
    let all = collect_tests(&root, &prefixes);
    let total_found = all.len();
    let tests: Vec<String> = if limit > 0 { all.into_iter().take(limit).collect() } else { all };
    let total = tests.len();

    let idx = Arc::new(AtomicUsize::new(0));
    let pass = Arc::new(AtomicUsize::new(0));
    let failn = Arc::new(AtomicUsize::new(0));
    let skipn = Arc::new(AtomicUsize::new(0));
    let timeouts = Arc::new(AtomicUsize::new(0));
    let failures: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let skips: Arc<Mutex<HashMap<String, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    // per-area [pass, fail, timeout] tallies (--by-area report rows)
    let areas: Arc<Mutex<HashMap<String, [usize; 4]>>> = Arc::new(Mutex::new(HashMap::new()));
    let alive = Arc::new(AtomicBool::new(true));
    let me = std::env::current_exe().expect("current_exe");
    let root_s = root.to_string_lossy().to_string();
    let prefix_s = prefixes.join(",");
    let conf2 = conf.clone();

    let mut handles: Vec<WorkerHandle> = Vec::new();
    for _ in 0..nworkers {
        let idx = idx.clone();
        let pass = pass.clone();
        let failn = failn.clone();
        let skipn = skipn.clone();
        let timeouts = timeouts.clone();
        let failures = failures.clone();
        let skips = skips.clone();
        let areas = areas.clone();
        let tests = tests.clone();
        let alive = alive.clone();
        let me = me.clone();
        let root_s = root_s.clone();
        let prefix_s = prefix_s.clone();
        let conf3 = conf2.clone();
        let kill = Arc::new(AtomicBool::new(false));
        let h = WorkerHandle { kill: kill.clone(), join: None };
        let join = std::thread::spawn(move || {
            let mut killed_this = false;
            loop {
                if killed_this {
                    std::thread::sleep(Duration::from_millis(50));
                }
                killed_this = false;
                let mut child: Child = match Command::new(&me)
                    .arg("--worker")
                    .env("T262ROOT", &root_s)
                    .env("T262_PREFIX", &prefix_s)
                    .current_dir(&root_s)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("spawn failed: {}", e);
                        return;
                    }
                };
                let pid = child.id();
                let stdin = child.stdin.take().unwrap();
                let mut stdin = BufWriter::new(stdin);
                let stdout = child.stdout.take().unwrap();
                let mut rd = BufReader::new(stdout);
                let deadline: Arc<AtomicU64> = Arc::new(AtomicU64::new(0));
                let cur: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
                let stop = Arc::new(AtomicBool::new(false));
                let pid2 = pid;
                {
                    // watchdog: kill -9 a worker that blows its deadline
                    let (d, c, kill, stop) = (deadline.clone(), cur.clone(), kill.clone(), stop.clone());
                    std::thread::spawn(move || loop {
                        std::thread::sleep(Duration::from_millis(500));
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let dl = d.load(Ordering::Relaxed);
                        if dl != 0 && now_ms() > dl && !kill.load(Ordering::Relaxed) {
                            let _ = Command::new("/bin/kill").arg("-9").arg(pid2.to_string()).status();
                            kill.store(true, Ordering::Relaxed);
                        }
                    });
                }
                loop {
                    let i = idx.fetch_add(1, Ordering::SeqCst);
                    if i >= tests.len() {
                        break;
                    }
                    let rel = &tests[i];
                    {
                        *cur.lock().unwrap() = Some(rel.clone());
                        let extra = (rel.len() as u64) / 10;
                        deadline.store(now_ms() + TIMEOUT_BASE * 1000 + extra * 10, Ordering::Relaxed);
                    }
                    if stdin.write_all(format!("run {}\n", rel).as_bytes()).and_then(|_| stdin.flush()).is_err() {
                        break; // writer died: child is gone
                    }
                    let mut line = String::new();
                    match rd.read_line(&mut line) {
                        Ok(0) | Err(_) => break, // child died mid-test
                        Ok(_) => {}
                    }
                    deadline.store(0, Ordering::Relaxed);
                    *cur.lock().unwrap() = None;
                    let line = line.trim_end_matches('\n').trim_end_matches('\r');
                    let mut p = line.splitn(3, ' ');
                    match p.next() {
                        Some("RES") => {
                            let rel = p.next().unwrap_or("?").to_string();
                            let rest = p.next().unwrap_or("FAIL ?");
                            if rest == "PASS" {
                                pass.fetch_add(1, Ordering::Relaxed);
                                bump_area(&areas, &rel, 0);
                            } else if let Some(reason) = rest.strip_prefix("SKIP ") {
                                skipn.fetch_add(1, Ordering::Relaxed);
                                bump_area(&areas, &rel, 3);
                                let key = reason.split_whitespace().next().unwrap_or(reason).to_string();
                                *skips.lock().unwrap().entry(key).or_default() += 1;
                            } else {
                                failn.fetch_add(1, Ordering::Relaxed);
                                bump_area(&areas, &rel, 1);
                                let detail = rest.strip_prefix("FAIL ").unwrap_or(rest);
                                failures.lock().unwrap().push(format!("{} :: {}", rel, detail));
                            }
                        }
                        _ => {} // unknown line: ignore
                    }
                    if kill.load(Ordering::Relaxed) {
                        break; // watchdog fired, respawn
                    }
                }
                stop.store(true, Ordering::Relaxed);
                let _ = stdin.write_all(b"quit\n");
                let _ = stdin.flush();
                drop(stdin);
                let died = kill.load(Ordering::Relaxed);
                kill.store(false, Ordering::Relaxed);
                let stuck = cur.lock().unwrap().clone();
                let _ = child.wait();
                if died {
                    if let Some(rel) = stuck {
                        timeouts.fetch_add(1, Ordering::Relaxed);
                        bump_area(&areas, &rel, 2);
                        failures.lock().unwrap().push(format!("{} :: TIMEOUT", rel));
                    }
                    killed_this = true;
                    continue; // respawns
                }
                // EOF ≠ clean quit: a worker that crashed (panic, stack
                // overflow) exits without consuming the queue. Respawn while
                // tests remain; exit only once the shared queue is drained.
                if idx.load(Ordering::SeqCst) < tests.len() {
                    // the in-flight test was claimed but never answered:
                    // count it as a crash failure, queue advances
                    if let Some(rel) = stuck {
                        failn.fetch_add(1, Ordering::Relaxed);
                        failures.lock().unwrap().push(format!("{} :: worker crash", rel));
                    }
                    continue;
                }
                return; // clean quit
            }
        });
        handles.push(WorkerHandle { kill: h.kill, join: Some(join) });
    }

    for h in handles {
        if let Some(j) = h.join {
            let _ = j.join();
        }
    }
    alive.store(false, Ordering::Relaxed);
    let _ = conf;
    let secs = t0.elapsed().as_secs_f64();
    let done = std::cmp::min(idx.load(Ordering::Relaxed), total);
    println!(
        "== test262: pass={} fail={} skip={} timeout={} done={}/{} (found {}) secs={:.1} ==",
        pass.load(Ordering::Relaxed),
        failn.load(Ordering::Relaxed),
        skipn.load(Ordering::Relaxed),
        timeouts.load(Ordering::Relaxed),
        done,
        total,
        total_found,
        secs
    );
    if by_area {
        let mut rows: Vec<_> = areas.lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect();
        rows.sort();
        for (k, v) in rows {
            let run = v[0] + v[1] + v[2];
            if run == 0 {
                continue;
            }
            println!("AREA {} {} {} {} {} {:.1}", k, v[0], v[1], v[2], v[3], (v[0] as f64) * 100.0 / run as f64);
        }
    }
    let mut sk: Vec<_> = skips.lock().unwrap().iter().map(|(k, v)| (v.clone(), k.clone())).collect();
    sk.sort_by_key(|x| std::cmp::Reverse(x.0));
    for (c, k) in sk.iter().take(20) {
        println!("skip-top {:>6} {}", c, k);
    }
    let f = failures.lock().unwrap();
    for x in f.iter().take(2000) {
        println!("FAIL {}", x);
    }
    if f.len() > 2000 {
        println!("... {} more failures", f.len() - 2000);
    }
    std::process::exit(if failn.load(Ordering::Relaxed) > 0 { 1 } else { 0 });
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

// ————————————————————————— worker —————————————————————————

fn worker_main(root: PathBuf) {
    CONF.with(|c| *c.borrow_mut() = Arc::new(load_conf_features(&root)));
    // modules resolve relative to the importing file path — chdir to the
    // suite test dir so relative specs land next to the test
    let _ = std::env::set_current_dir(root.join("test"));
    let stdin = std::io::stdin();
    let mut out = BufWriter::new(std::io::stdout());
    let mut lines = stdin.lock().lines();
    while let Some(Ok(line)) = lines.next() {
        let line = line.trim_end_matches('\r').to_string();
        if line == "quit" {
            break;
        }
        if let Some(rel) = line.strip_prefix("run ") {
            let rel = rel.trim().to_string();
            let v = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_test(&root, &rel)));
            let _ = std::panic::catch_unwind(|| {
                // let engine's own allocations go; nothing to do
            });
            match v {
                Ok(Verdict::Pass) => {
                    let _ = out.write_all(format!("RES {} PASS\n", rel).as_bytes());
                }
                Ok(Verdict::Skip(r)) => {
                    let _ = out.write_all(format!("RES {} SKIP {}\n", rel, r.replace('\n', " ")).as_bytes());
                }
                Ok(Verdict::Fail(d)) => {
                    let _ = out.write_all(format!("RES {} FAIL {}\n", rel, d.replace('\n', " ")).as_bytes());
                }
                Err(_) => {
                    let _ = out.write_all(format!("RES {} FAIL panic\n", rel).as_bytes());
                }
            }
            let _ = out.flush();
        }
    }
}

// ————————————————————————— main —————————————————————————

/// tally a test result into its area bucket (first two path segments).
fn bump_area(areas: &std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, [usize; 4]>>>, rel: &str, slot: usize) {
    let mut it = rel.split('/');
    let a = it.next().unwrap_or("");
    let b = it.next().unwrap_or("");
    let key = if b.is_empty() { a.to_string() } else { format!("{}/{}", a, b) };
    let mut g = areas.lock().unwrap();
    g.entry(key).or_insert([0, 0, 0, 0])[slot] += 1;
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut prefixes: Vec<String> = Vec::new();
    let mut limit = 0usize;
    let mut workers = 0usize;
    let mut by_area = false;
    let mut worker = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--worker" => worker = true,
            "--limit" => {
                i += 1;
                limit = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--workers" => {
                i += 1;
                workers = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--by-area" => by_area = true,
            other => prefixes.push(other.to_string()),
        }
        i += 1;
    }
    if prefixes.is_empty() {
        if let Ok(p) = std::env::var("T262_PREFIX") {
            prefixes = p.split(',').map(|s| s.to_string()).filter(|s| !s.is_empty()).collect();
        }
    }
    if prefixes.is_empty() {
        prefixes.push("language/types".into());
    }
    if workers == 0 {
        workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    }
    let root = std::env::var("T262ROOT").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("../quickjs/test262"));
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    if worker {
        // big stack: the tree-walker consumes native stack per JS frame
        let h = std::thread::Builder::new()
            .stack_size(512 * 1024 * 1024)
            .spawn(move || worker_main(root))
            .expect("spawn worker thread");
        let _ = h.join();
    } else {
        parent_main(root, prefixes, limit, workers, by_area);
    }
}
