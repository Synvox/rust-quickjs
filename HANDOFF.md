# HANDOFF — rust-quickjs port

Working dir: `/Users/ryanallred/Projects/quickjs-rust-port/rust-quickjs`
Upstream C reference (READ ONLY, never copy code): `../quickjs/`
Corpus: `../quickjs/tests/*.js`  Runner: `./run_corpus.sh` (portable, handles `negative:` front-matter + scoped skips)
Push target: `git push -q origin main` (github.com:Synvox/rust-quickjs) — commit+push at every green gate.

## Mission
Clean-room **pure-Rust** QuickJS port. std-only, **no crates**, rustc 1.93 macOS arm64. Tree-walking evaluator, no FFI. `rquickjs/` in parent dir is reference-only.

## Verification workflow (USE THESE)
```
cargo check --message-format=short 2>&1 | grep -E "^src.*error" | cut -d: -f1 | sort | uniq -c   # per-file error counts
cargo build --release 2>&1 | tail -1
./run_corpus.sh            # "== corpus: pass=N+M(neg) fail=F skip=S ==" then FAIL lines
./target/release/qjs <file.js>      # single test, exit 0 = pass
./target/release/qjs -e '<expr>'    # one-liner probe
```

## CURRENT STATE (tree compiles 0 errors, working tree clean, pushed)
- HEAD `29f6466` (for-in spec order+shadowing, switch continue bubbles, sloppy var-init heads, live import bindings, module cycles). **test_loop.js + atom-string-concat.js + bug567.js exit 0.**
- Corpus: **pass=19+3(neg) fail=60 skip=38**. **UNCOMMITTED (unverified) work in tree — commit it once verified:**
  - `src/runtime/mod.rs` — live import bindings via namespace-forwarding (`Environment::fwd`, `define_forward`, `ns_getter`, `ns_star_getter`), module cycle support (`module_envs`), exported-function hoisting in `eval_module`. Fixes bug567 ✓.
  - `src/parser.rs` — sloppy `for (var k = init in it)` rewritten to `{ var k=init; for(k in it) }` via `wrap_var_init_decl`. **STILL FAILS** `for(var j in {...})` and `for(a.x in ...)` — see Open bug #1.
  - `src/context.rs` — `module_cache`, `module_stack`, `module_envs` fields; `fn_env`/`fn_home`/`new_native_fn_in_env`/`new_native_fn_with_home`; callable error ctors; `format_uncaught`.
  - `src/builtins/collections.rs` — possibly-partial ES2025 Set methods (an agent was editing; VERIFY it compiles+tests before trusting, or revert).
  - `src/builtins/atomics.rs` — `Atomics` namespace (agent-written, **NOT yet wired**: needs `pub mod atomics;` + `atomics::install(cx, &mut realm);` in `src/builtins/mod.rs`). VERIFY then wire.
  - `run_corpus.sh` — negative-test + skip handling.

## Corpus baseline
Was **pass=17+3(neg) fail=62 skip=38**. Re-run `./run_corpus.sh` for the live number. 38 skips = std/os/BigInt/WeakRef/FinalizationRegistry/async-await/generators — **out of scope by design, leave skipped**.

## Architecture (read these files first)
- `src/context.rs` — `Context` (arena `heap`, realm, jobs, interner). `cx.get(v:JSValue,key:JSValue)`, `cx.set(v,key,val,strict)`, `cx.define_value(o:JSObject,k:PropKey,value,PropFlags)`, `cx.call/construct`, `cx.new_native_fn(name,len,NativeFn,data)`, `cx.realm()->Realm(Clone)`, `cx.heap.get/get_mut/own_prop/proto_of`.
- `NativeFn = fn(&mut Context, JSValue, &[JSValue], JSObject) -> JsResult<JSValue>`; `cx.fn_data(f)`.
- `src/object.rs` — `ObjectData::{Ordinary,Array,Function,Error,RegExp,Date,Map,Set,Wrapper,TypedArray,DataView,ArrayBuffer,Proxy,Dead}`. `ArrayBuffer{shape,proto,props,data:BufferData{bytes:Vec<u8>,detached:bool}}`. `TypedArray{view:View{buffer:JSObject,byte_offset,length:elem-count,elem:ElementType}}`.
- `src/error.rs` — `JsError::{Type,Range,Reference,Syntax(msg,Loc),StackOverflow,Throw,Flow}`; `kind_message()`, `thrown_value()`.
- `src/runtime/mod.rs` + `src/runtime/eval.rs` — evaluator. `Environment{vars:RefCell, fwd:RefCell, parent, with_obj, is_var_scope}`; `ExecCtx{env,this,new_target,...}`.
- `src/regexp/engine.rs` — CPS backtracking matcher, node arena. `RegExpData::execute(input:&[u16],start)->Option<MatchInfo>`; `MatchInfo.caps[0]`=whole match. `builtins/regexp.rs` implements @@match/replace/search/split/matchAll.
- Builtins install order in `builtins/mod.rs` (Object first, global LAST). Installers read `cx.realm()` or the `realm` param.

## Ownership
- **Spine (main agent owns, edit freely):** `value.rs object.rs context.rs error.rs parser.rs lexer.rs runtime/mod.rs runtime/eval.rs runtime/destructure.rs builtins/mod.rs regexp/engine.rs regexp/mod.rs builtins/regexp.rs`.
- Family files (`builtins/array.rs string.rs number.rs collections.rs typedarray.rs date.rs json.rs promise.rs ...`) each have one owner — do NOT let two agents touch one file.

## Constraints / gotchas
- std-only, no external crates, no `unsafe` (except the `setrlimit` extern in `bin/qjs.rs` — keep).
- Generators / `await` / `for await` / `yield` → honest `TypeError("generators/async unsupported")`. **Keep skipped, not failing.**
- BigInt unsupported (parsed as `Str("12n")` marker) — documented gap.
- Regexp: lookbehind `(?<=`/`(?<!`, possessive `?+ *+`, v-mode `v` set-ops / double-punctuators → `SyntaxError` (matches QuickJS libregexp — these are INTENDED failures; the tests that need them are scoped).
- CLI runs on a 512MB worker thread (`bin/qjs.rs`) so deep recursion hits `RangeError: Maximum call stack size exceeded` (upstream parity) instead of OS abort.
- `commit` via the eval `commit` namespace (`d=await commit.draft(); await d.commit("subject",["- body"])`), NOT raw `git add`.

## Open bugs — priority order (fix + verify each, commit green gates)
1. **`test_loop.js` — `invalid for-in/of head`** (parser.rs). Works: `for(x in o)`, `for(var j in o)`? — CONFIRM. Fails at line 136 `for(var j in {x:1,y:2})`. My `wrap_var_init_decl` path is wrong for the **no-init** var case (`head_target` on a declarator without init should be the plain target, no wrap). Root cause likely: the var/no-init case should set `enumerate` directly like the pre-existing code did, only wrapping when `d.init.is_some()`. Verify each form: `for(v in o)`, `for(var v in o)`, `for(a.x in o)`, `for(a[0] in o)`, `for(var k=2 in o)` — all must work (sloppy mode).
2. **Function.prototype.toString** — needs original source. Currently `[native code]`. `function_source.js`, `test_closure.js` fail. Requires threading token byte-offset → `FunctionDef.src` → `FnData.src` across ast/parser/runtime/context/error (spine). Upstream reports source slices. Big task; do after small fixes.
3. **Error message parity**: `null_or_undefined.js` wants `"cannot read property 'x' of null"` (quickjs style, lowercase + quoted key) not `"Cannot read properties of null"`. Change the member-access error sites in `context.rs`/`eval.rs` to include the property key; make `SyntaxError`/`TypeError` carry `filename:line:col` in `.stack` for `parse-error-column.js`/`global-reference-column.js` (stack format `at <file>:<line>:<col>`).
4. **Wire `Atomics`** (`atomics.rs` exists) into `builtins/mod.rs` if it compiles+tests green → fixes bug1301/1302/1691 (resizable-adjacent). Atomics tests need `print` (done) + Atomics global.
5. **Missing globals**: `Reflect` (`reflect.rs` stub), `Proxy` (`proxy.rs` stub — needs real trap dispatch, biggest), `Iterator`/`DOMException`/`DisposableStack`/`SuppressedError` (`stdlib.rs` stub). Blocks ~10 tests. `Reflect` is easy (delegate to cx ops); do Reflect before Proxy.
6. **`fixture_cyclic_import.js` `f is not defined`** — re-check after parser fix; live-binding forwards may now resolve it (bug567 already passes).
7. `function_source`/`bug1468`/`bug1735` (array/pad limits), `typedarray-*` — check which need only missing methods (`lastIndexOf`/`subarray` species) vs resizable buffers.

## One-agent-at-a-time policy (user directive)
Spawn agents **sequentially**, one task at a time, to isolate context — NOT to parallelize. Never two agents editing overlapping files. A broken agent edit reverts to git HEAD. Verify the agent's file compiles before accepting.

## First action for new agent
Run `./run_corpus.sh` + `cargo check` to confirm baseline, then fix Open bug #1 (test_loop for-in), verify with `./target/release/qjs ../quickjs/tests/test_loop.js` → exit 0, commit+push. Then proceed down the list.
