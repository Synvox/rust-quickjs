# HANDOFF — rust-quickjs port (2026-11-29)

Working dir: `/Users/ryanallred/Projects/quickjs-rust-port/rust-quickjs` (git root, remote origin=github.com:Synvox/rust-quickjs, branch main)
Upstream C reference (READ ONLY, never copy code): `../quickjs/`
Corpus: `../quickjs/tests/*.js` via `./run_corpus.sh`.

## Mission
Clean-room pure-Rust QuickJS port. std-only, no crates, no `unsafe` (except `setrlimit` extern in `bin/qjs.rs` — keep). Tree-walking evaluator, no FFI. rustc 1.93 macOS arm64. `rquickjs/` in parent dir is reference-only too.

## Baseline RIGHT NOW (verified)
- `cargo check --message-format=short 2>&1 | grep -cE "^src.*error"` → **0**
- Corpus: **pass=19+3(neg) fail=60 skip=38**
- HEAD `29f6466` pushed, working tree clean.
- Recently green: `test_loop.js`, `atom-string-concat.js`, `bug567.js` (module live bindings), regexp whole-match protocol, direct-eval scoping.

## Verification workflow
```
cargo build --release 2>&1 | tail -1
./target/release/qjs ../quickjs/tests/<t>.js        # exit 0 = pass
./target/release/qjs -e '<expr>'                      # probe
./run_corpus.sh > /tmp/c.txt 2>&1; tail -n +2 /tmp/c.txt   # NEVER pipe summary through head — SIGPIPE eats FAIL lines
```
38 skips are INTENTIONAL (std/os imports, BigInt, WeakRef/FinalizationRegistry, async/await, generators, regexp lookbehind/v-mode — engine reports honest TypeErrors/SyntaxErrors for these). QuickJS libregexp also lacks lookbehind/possessive/v-mode — matches upstream, leave as is.

## Architecture map
- `context.rs` — hub. `cx.get(v:JSValue,key:JSValue)`, `cx.set(v,key,val,strict)`, `cx.define_value(o,k:PropKey,value,PropFlags)`, `cx.call/construct`, `cx.new_native_fn(name,len:f,NativeFn,data)`, `cx.realm()` (Realm: Clone), `cx.heap.get/get_mut/own_prop/proto_of`, `cx.to_property_key`, `cx.for_in_keys`, `cx.get_iterator`, `cx.iter_step`, `cx.new_promise`, `cx.module_cache/module_stack/module_envs`, `cx.fn_data/fn_env/fn_home`.
  - `own_keys_partition(o) -> (enums, nonenums)` spec-ordered — used by `for_in_keys` (first-encounter-wins shadowing).
- `object.rs` — `JSObject{idx,gen}`; `ObjectData::{Ordinary,Array,Function,Error,RegExp,Date,Map,Set,Wrapper,TypedArray,DataView,ArrayBuffer,Proxy,Promise,Dead}`. `BufferData{bytes:Vec<u8>,detached:bool}` (NO max_byte_len — resizable needs a spine edit). `TypedArray{view:View{buffer,byte_offset,length(elem-count),elem}}`. `Proxy` variant EXISTS — read it before implementing proxy.rs.
- `error.rs` — `JsError::{Type,Range,Reference,Syntax(msg,Loc),StackOverflow,Throw(msg,value),Flow}`; `kind_message()`, `thrown_value()`. quickjs-style messages: `"cannot read property 'x' of null"` (lowercase, quoted key) — current engine says `"Cannot read properties of null"`; parity work pending at member-access sites.
- `runtime/mod.rs` — `Environment{vars,fwd,parent,with_obj,is_var_scope}`; live import bindings = `define_forward(local, ns, exported)` reading through namespace accessor getters (`ns_getter`/`ns_star_getter`, fn_data/fn_home carry keys); `eval_module` hoists exported fns before body (cycle fix); `make_namespace`, `load_module`.
- `runtime/eval.rs` — `run_enumeration` (for-in/of loop), `eval_switch` (absorbs unlabeled `break` ONLY; `continue` bubbles), `carry_head`/`loop_child` (per-iteration let scoping).
- `parser.rs` — `wrap_var_init_decl` handles sloppy `for(var k=init in it)`; `DepthGuard` Drop-guarded recursion depth; `prologue_strict_here`.
- `regexp/engine.rs` — CPS arena backtracker; `RegExpData::execute(&[u16],start)->Option<MatchInfo>`, `caps[0]`=whole match; loop protocol fixed. `builtins/regexp.rs`: @@match/@@replace/@@search/@@split/@@matchAll.
- `builtins/mod.rs` — installer registry; `reflect::install`/`proxy::install`/`stdlib::install` ALREADY WIRED (151-153) but stubs. `atomics.rs` EXISTS untracked-unwired? (committed 5196927; check `grep atomics builtins/mod.rs` — not wired).
- `NativeFn = fn(&mut Context, this:JSValue, args:&[JSValue], f:JSObject)->JsResult<JSValue>`; data via `cx.fn_data(f)`; env-capable native ctors via `new_native_fn_in_env`; DataView home views via `new_native_fn_with_home`.
- CLI `bin/qjs.rs`: program runs on 512MB worker thread → deep recursion = `RangeError: Maximum call stack size exceeded` (upstream parity, no OS abort).

## Failure clusters (60 fail) — priority order, group by fix
1. **`Iterator` ES2025 helper** (5+: bug1368 bug1552 bug1557 bug1916 iterator-tostringtag-setter iterator-filter-leak): `Iterator.from/close/consume` + `Iterator.prototype.{map,filter,take,drop,flatMap,reduce,forEach,toArray,find,some,every}`. Build on `cx.get_iterator`/`iter_step`; helper-iterator objects can be ordinary objects with `next`+`[Symbol.iterator]`+`return`. Put in stdlib.rs or new builtins/iterator.rs (wire installer).
2. **`Reflect`** (bug1730 + prerequisite of Proxy tests): 11 static methods delegating to cx ops. Stub + install wiring exist — fill in only.
3. **`Proxy`** (bug1305 bug1628): real trap dispatch; `ObjectData::Proxy` variant exists. Biggest single task; traps-first, spec invariants may degrade honestly. Reflect must route through it (`cx.get/set` must consult Proxy traps — CHECK how `ObjectData::Proxy` currently behaves in context.rs get/set — earlier note says it "transparently routes to target with zero trap hooks" → trap dispatch belongs IN cx.get/set_obj etc, spine-sensitive).
4. **base64/hex ES2024** (test_base64 + bug492?): global `atob`/`btoa` (binary-string domain), `Uint8Array.{to,from}{Base64,Hex}`. Pure codec loops; no crates.
5. **resizable ArrayBuffer** (bug1301 bug1302 bug1691 resize_array_buffer_index_valueOf): add `max_byte_len` to `BufferData`, `$views` bookkeeping exists, `resize/transfer/resizable/maxByteLength`; typedarray.rs has been broken twice by agents — verify compile immediately after touching, revert on breakage (`git checkout -- src/builtins/typedarray.rs`).
6. **`new Function(src)`** (bug1732 eval-closure-var-limit wasi-stack-limit): ctor concatenates args → parse_script → closure. Tests USE it legitimately.
7. **Function.prototype.toString source** (function_source test_closure callsite-*): thread byte offsets from lexer → `FunctionDef.src` → FnData → toString. Spine-wide; DO IT ALONE, nothing else in flight.
8. **error parity** (null_or_undefined, parse-error-column, global-reference-column, bug1498 number-literal text): `"cannot read property 'x' of null"` at member-access sites; `.stack` lines `at <file>:<line>:<col>` (`<input>` for eval); SyntaxError cols are what parse-error-column asserts (got NaN → stack line missing col).
9. **module fixtures** (fixture_cyclic_import `'a' not defined` — live bindings partly work, debug the value-export cycle path; fixture_failed_resolution_a/b error MESSAGE text; fixture_throwing_module thrown-value identity across import boundary).
10. **misc one-offs**: bug1296 (redefine prototype), bug1430, bug1468 (Invalid array length), bug1498, bug1571/1572/988 (probe `typeof` first), bug1626, bug1693, bug1835 (weak-collection key msg), bug1865, bug1908, new-super (`new super()` derived ctor), json-parse-source-many-keys, regexp-delete-lastindex-recompile, test_for_of_line_numbers (`value is not iterable` — String iterator?), bug741 TIMEOUT (find quadratic loop), bug999/bug488/bug493 = generators → ADD generator/yield patterns to run_corpus.sh skip-grep so they're SKIPPED not failed.

## Working rules (user-enforced)
- **One agent at a time**, sequential, for context isolation — NOT parallelism. Never two on overlapping files. Verify any delivered file compiles (`cargo check`) before accepting; revert to HEAD on breakage.
- Commit ONLY via eval `commit` namespace: `d=await commit.draft(repo='/Users/ryanallred/Projects/quickjs-rust-port/rust-quickjs')`, `d.show(path)` to list hunk units, `d.take(path,[units])`, `await d.commit(subject,[bullets])`, then `git push -q origin main`. Commit at every green gate.
- Tests are SCOPED-SKIPPED vs FAILING: keep unsupported features failing honestly but SKIPPED in the runner (generators/async/BigInt/lookbehind/std). Never fake a pass.
- Fix root causes at member/loop/module level in the spine; no per-test hacks, no message-string special-casing beyond real quickjs-format parity.
- After edits: ONE check (build + the specific test), not the world; corpus once per gate.

## Next 3 steps for new agent
1. `cargo build --release && ./run_corpus.sh > /tmp/c.txt 2>&1; tail -n +2 /tmp/c.txt` — confirm baseline 19+3/60/38, error count 0.
2. Implement `Reflect` in `builtins/reflect.rs` (installer already wired), green-check `../quickjs/tests/bug1730.js`, probe `qjs -e 'Reflect.ownKeys({a:1})'`; commit+push.
3. Then cluster #1 (Iterator helper). One cluster per green gate.
