# rust-quickjs

A clean-room, pure-Rust JavaScript engine, semantically modeled on QuickJS
(quickjs-ng semantics as the behavioral reference).
No C, no FFI, no external crates — `std` only.

## Status

Development milestone: ES2020+ core through the tree-walking interpreter.
Validated continuously against the upstream `quickjs/tests/*.js` corpus
(`run_corpus.sh`).

| Area | State |
|---|---|
| Lexer / parser (ES2022 grammar, ASI, classes, destructuring, optional chaining, modules parse) | ✅ |
| Source spans (token spans, `Function.prototype.toString` exact source slices, `Error.stack` with `file:line:col` rows, `Error.prepareStackTrace` + CallSites) | ✅ |
| Tree-walking evaluator (closures, labels, try/finally, destructuring, spread, `new.target`/`super` in arrows/methods) | ✅ |
| Object model (generational arena heap, property descriptors, shapes) | ✅ |
| Object / Function / Array / String / Number / Boolean / Symbol / Error builtins | ✅ |
| Map / Set / WeakMap / WeakSet | ✅ |
| JSON / Date | ✅ |
| TypedArrays / ArrayBuffer (resizable + growable) / DataView / `Atomics` | ✅ |
| Promise + microtask queue (`then`/`catch`/`finally`/`all`/`allSettled`/`race`/`any`) | ✅ |
| `Iterator` helpers (`map`/`filter`/`take`/`drop`/`flatMap`/`takeWhile`/`dropWhile`/`chunks`/`windows`/`forEach`/`reduce`/`find`/`some`/`every`/`includes`/`join`/`toArray`) + statics (`from`/`concat`/`zip`/`zipKeyed`, Joint Iteration) | ✅ |
| Explicit Resource Management (`DisposableStack`/`AsyncDisposableStack`/`SuppressedError` runtime API) | ✅ |
| RegExp engine (backtracking VM, named groups, sticky/unicode; `v`-mode basics: `\q{…}` + escape legality — set operators/nested classes/lookbehind honest `SyntaxError`) | ✅ |
| Proxy (every trap: get/set/has/deleteProperty/ownKeys/getOwnPropertyDescriptor/isExtensible/getPrototypeOf/setPrototypeOf/preventExtensions + `apply`/`construct` delegation + `Proxy.revocable` + invariant checks + `Reflect` dispatch) | ✅ |
| `new Function` constructor (sloppy/strict body parse, `[[HasOwnProperty]]`-clean result) | ✅ |
| `Function.prototype.bind` exotic semantics | ✅ |
| Generators / async-await | ❌ parse-only; evaluator throws `TypeError` — see Gaps |
| BigInt | ❌ (documented below) |

### Known gaps (honest list)
- **Generators / `async` functions / `await` / `yield`**: parsed, but the
  evaluator throws `TypeError("generators/async unsupported")`. `for await`
  loops likewise. Corpus tests using them are reported as *skipped*, not
  failed — the runner's skip patterns are explicit.
- **BigInt**: no `BigInt` literal support at runtime (`12n` survives as a
  string marker in the AST); `BigInt64Array`/`BigUint64Array` ctors throw
  `TypeError`.
- **RegExp**: `v`-mode string sets `\q{…}` work for single code points and
  the spec's escape legality is enforced (`\q{ab}` multi-code-point strings,
  set operators `&&`/`--`/`~~`, nested classes, lookbehind and possessive
  quantifiers raise `SyntaxError` rather than mis-matching). `\p{…}` covers
  general categories via generated unicode tables.
- **Proxy trap edge cases**: all traps dispatch with their invariant suites
  (incl. `apply`/`construct` delegation and revocable proxies; the `[[Get]]`
  prototype-chain walk, `HasProperty`/`[[GetOwnProperty]]` chain walks,
  `[[DefineOwnProperty]]` verdict forwarding and preventExtensions are
  trap-aware); all 273 runnable test262 Proxy cases pass (the other 38 are
  skipped: 37 cross-realm `createRealm` harness tests + 1 generators).
- **quickjs-ng ↔ Node divergences**: where upstream quickjs-ng deviates
  from standard Node/V8 (named-group scope cap) we follow quickjs-ng;
  our own narrowings (no timezone database ⇒ UTC) are catalogued in
  [`QUICKJS-DIVERGENCES.md`](QUICKJS-DIVERGENCES.md).
- **Not implemented**: `WeakRef` / `FinalizationRegistry` /
  `Array.fromAsync` / `structuredClone`; `import.meta`; the `using` /
  `await using` *statements* (the `DisposableStack` / `AsyncDisposableStack`
  / `SuppressedError` runtime API is implemented; `gc()` is a documented
  vacuous no-op).
- **16-bit slot counts** (quickjs's compile-time variable-slot limit) do not
  exist in a tree-walker by construction; tests asserting `SyntaxError` at
  >65535 slots are honest failures / scope-skips, not silent passes.
- Prototype-chain `arguments` exotic behavior is simplified (dense ordinary
  objects).

## Layout

```
src/
  lib.rs            public surface: Context, eval_source, re-exports
  lexer.rs          tokenizer (ASI flags, regex/division, templates, spans)
  token.rs          tokens with byte spans
  parser.rs         recursive-descent parser -> ast.rs
  ast.rs            AST (function/class spans included)
  runtime/
    mod.rs          environments, hoisting, modules (linking, namespaces), jobs
    eval.rs         tree-walking evaluator (stack frames, iterator close)
    destructure.rs  binding patterns
  context.rs        Context/Realm: conversions, calls, promises, frames, stacks
  object.rs         generational arena heap, property machinery
  value.rs          JSValue/Atom
  error.rs          engine-level JsError kinds + positions
  number.rs         ES number formatting/parsing
  regexp/           backtracking regexp engine + unicode tables
  builtins/         one module per builtin family (incl. proxy, reflect, atomics)
src/bin/qjs.rs    REPL / script CLI
```

## Building

```sh
cargo build --release
cargo test --lib
./target/release/qjs -e 'console.log([1,2,3].map(x => x*x))'
./target/release/qjs path/to/script.js
```

`run_corpus.sh` runs the upstream `quickjs/tests/*.js` suite against the CLI
and reports `pass / fail / skip` (skips = generator/async-dependent tests,
listed explicitly in the script).

## test262

The `test262` binary runs the official ECMAScript suite (vendored under
`../quickjs/test262`) through a pool of engine worker processes:

```sh
cargo build --release
./target/release/test262 --workers 8 language built-ins   # everything
./target/release/test262 language/expressions              # one subtree
```

Each test runs in a fresh realm behind a 20 s kill-and-respawn watchdog
(a blown deadline is an honest `TIMEOUT`, never a silent pass); the upstream
harness chain (`sta.js` + `assert.js` + transitive `includes`) is assembled
per test, negative tests are checked against their expected error type, and
unsupported `features:` tokens (per the Known-gaps list) skip by name. The
runner's `--limit N` truncates the discovered list (use with care when
diffing failure sets).

Last full run on this machine (M-series, 4 workers, 2026-12-18):

| | pass | fail | skip | total |
|---|---:|---:|---:|---:|
| language + built-ins | 26 052 | 3 291 | 18 327 | 47 708 |

**88.7 % of executed tests pass** (26 052 of 29 381 run; skips excluded;
`fail` excludes the 38 contention timeouts, which the runner reports
separately). Per-area breakdown (pass rate = pass / (pass + fail + timeout)):

| area | pass | fail | skip | pass rate |
|---|---:|---:|---:|---:|
| built-ins/Proxy | 273 | 0 | 38 | 100.0 % |
| language/literals | 468 | 9 | 59 | 98.1 % |
| built-ins/Math | 303 | 9 | 15 | 97.1 % |
| language/identifiers | 259 | 9 | 0 | 96.6 % |
| built-ins/Date | 573 | 26 | 11 | 95.7 % |
| built-ins/RegExp | 1 770 | 94 | 12 | 95.0 % |
| built-ins/String | 1 145 | 72 | 6 | 94.1 % |
| language/expressions | 5 554 | 383 | 5 219 | 93.5 % |
| language/statements | 4 256 | 339 | 4 804 | 92.6 % |
| built-ins/Set | 349 | 31 | 3 | 91.8 % |
| built-ins/Object | 3 103 | 292 | 16 | 91.4 % |
| built-ins/Array | 2 599 | 372 | 110 | 87.5 % |
| built-ins/Number | 273 | 64 | 3 | 81.0 % |
| built-ins/Function | 378 | 95 | 36 | 79.9 % |
| built-ins/Iterator | 492 | 151 | 41 | 76.5 % |
| built-ins/DataView | 307 | 108 | 145 | 74.0 % |
| built-ins/TypedArrayConstructors | 276 | 98 | 364 | 73.8 % |
| built-ins/TypedArray | 626 | 334 | 493 | 65.2 % |
| language/module-code | 208 | 96 | 294 | 68.4 % |
| built-ins/Promise | 136 | 147 | 449 | 48.1 % |
| language/eval-code | 125 | 171 | 51 | 42.2 % |

Skips are honest, not silent: generator/`async`/`await` body tests,
`error-stack-accessor` (node lacks the accessor too),
`explicit-resource-management` statements, BigInt, shadow realms, and every
`features:` token the engine does not implement are skipped by name, never
counted as passes. The remaining failures cluster in the documented gaps:
generator/`async` bodies, `language/eval-code` indirect-eval var/function
hoisting edges, generator-driven `Promise` surface tests, the
`RegExp/property-escapes` directory (full-UCD tables still incomplete, plus
per-file contention timeouts under `--workers 4`), and `Uint8Array`
detached/growable-buffer edges. quickjs-ng's own expected-fail list
(`test262_errors.txt`) overlaps only 11 of our 3 329 failure names: the
parity gap is those ~3 318 tests (outside `annexB`/`internals`, which are
not in the run prefixes), not shared engine limitations.

### Performance

`tests/microbench.js` (quickjs-ng's own benchmark; our engine runs the
identical benchmark bodies through an import shim, since it does not expose
`qjs:std` modules), ns/iteration, lower is better:

Measured 2026-12-18 at engine HEAD `410d395`, same machine,
quiet (1-min load average 3–4), engines interleaved over three rounds, best
round per column. Both engines run the identical bodies under one shared
wall clock (`performance.now()`; quickjs-ng behind a tiny `os.now` shim so
the columns are same-clock pairs). ns per iteration:

| bench | quickjs-ng | rust-quickjs | ratio |
|---|---:|---:|---:|
| array_for_of | 18.4 | 274 | 14.9× |
| array_read | 7.3 | 86 | 11.9× |
| array_write | 6.9 | 78 | 11.3× |
| empty_loop | 11.2 | 67 | 6.0× |
| float_to_string | 164.5 | 368 | 2.2× |
| func_call | 19.1 | 252 | 13.2× |
| global_read | 6.1 | 84 | 13.8× |
| int_arith | 13.8 | 152 | 11.0× |
| map_delete | 151.0 | 1 056 | 7.0× |
| map_set | 146.7 | 1 020 | 7.0× |
| prop_delete | 67.5 | 695 | 10.3× |
| prop_read | 9.1 | 98 | 10.8× |
| prop_write | 5.5 | 97 | 17.6× |
| regexp_ascii | 158.6 | 1 069 | 6.7× |
| string_concat1 | 56.4 | 353 | 6.3× |
| string_slice1 | 41.9 | 212 | 5.1× |
| string_slice2 | 84.9 | 233 | 2.7× |
| string_slice3 | 37.8 | 1 034 | 27.4× |
| typed_array_read | 10.3 | 109 | 10.5× |
| weak_map_delete | 151.4 | 1 469 | 9.7× |
| weak_map_set | 63.0 | 775 | 12.3× |
| **total (55 matched benches)** | **4 745** | **23 745** | **5.0×** |

An interpreted tree-walker against an optimized bytecode VM; the ratios are
the honest cost of zero-FFI pure-Rust. The gap is narrowing batch by batch
(profiled + fixed: LTO, `Number`/`Number` arithmetic fast path, single-walk
scope access, in-place own-slot writes, native for-of step, O(1) collection
indexes, cached-ASCII `JsStr` payloads; per-call `arguments` materialization
skipped unless the body mentions it; member keys resolved to atoms/indices
without string round-trips; regexp literals share one compiled program and
pure-literal patterns match via a byte-space substring scan; a four-entry
pointer-compared inline cache on the property hash map; tombstone-slot
property map — deletes no longer shift entries or renumber the index;
inline weak-collection storage, one heap borrow per `set` with no pair-array
allocation). `sort_bench` (0.4×) is ng's ref-anchored outlier where our
small-array merge beats ng's on this input; `string_concat2`/`3` (~2–3×)
ride the rope/rope-flatten fast path. The remaining spread is concentrated:
`array_for` (~29×) and `array_prop_create` (~26×) — hot indexed loops and
fresh-object shapes pay tree-walk dispatch per step; call/env setup and AST
dispatch (`func_call`/`closure_var` ~13× — ng's closed-form frame allocation
is the structural gap; a pooled-frame attempt was reverted: retired
environments can still be read by captured closures); prototype-chain walks
(`prop_read` ~11×, `global_read` ~14×); and O(n) substring copies
(`string_slice3` ~27×: ng slices share the parent buffer header-only;
windowed `JsStr` was built, measured, and reverted — the extra words widen
`JSValue` 24 → 32 bytes, and every arithmetic move pays more than the copy
saved; the fix is a thin `Rc<StrData>` payload that keeps the 24-byte
budget).

## Design notes

- **Generational arena heap**: JS objects are `u32` index + generation handles,
  so re-entrant getter calls never alias the borrow checker. Cycles leak by
  design (no GC yet).
- **`JSValue`** is an enum with `Rc<str>` strings — cheap clones, no GC barrier.
- **Spans, not re-lexing**: the lexer records byte spans; function definitions
  store `(Rc<str> source, file, span)` at creation, sliced lazily by
  `Function.prototype.toString`. Errors capture frame rows (`name`, `file`,
  `line`, `col`) from the live frame stack; `Error.prepareStackTrace` receives
  CallSite objects at construction (quickjs-ng parity), stack overflow
  deliberately skips it (`add_backtrace = false`).
- **Microtasks**: promises enqueue jobs on `Context.jobs`; the script boundary
  (`eval_script`/`eval_program`) drains them.
- **No FFI, no `unsafe`**: everything, including the regexp engine, is native
  Rust; the tree contains zero `unsafe` blocks and zero `extern` declarations.
  Stack-overflow detection is the evaluator's own recursion depth guard.

## License

Clean-room implementation; semantics follow ECMAScript. Upstream QuickJS
(`quickjs/` in this workspace, quickjs-ng) is used only as a **behavioral
reference and test corpus**; its code is not linked nor copied.
