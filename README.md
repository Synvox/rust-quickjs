# rust-quickjs

A clean-room, pure-Rust JavaScript engine, semantically modeled on QuickJS.
No C, no FFI, no external crates — `std` only.

## Status

Development milestone: ES2020+ core through the tree-walking interpreter.

| Area | State |
|---|---|
| Lexer / parser (ES2022 grammar, ASI, classes, destructuring, optional chaining, modules parse) | ✅ |
| Tree-walking evaluator (closures, labels, try/finally, destructuring, spread) | ✅ |
| Object model (generational arena heap, property descriptors, shapes) | ✅ |
| Object / Function / Array / String / Number / Boolean / Symbol / Error builtins | ✅ |
| Map / Set / WeakMap / WeakSet | ✅ |
| JSON / Date | ✅ |
| TypedArrays / ArrayBuffer / DataView | ✅ |
| Promise + microtask queue (`then`/`catch`/`finally`/`all`/`allSettled`/`race`/`any`) | ✅ |
| RegExp engine (backtracking VM, lre-style opcode plan) | 🚧 |
| Generators / async-await | ❌ parse-only; evaluator throws `TypeError` — see Gaps |
| BigInt | ❌ (documented below) |

### Known gaps (honest list)
- **Generators / `async` functions / `await` / `yield`**: parsed, but the
  evaluator throws `TypeError("generators/async unsupported")`. `for await`
  loops likewise.
- **BigInt**: no `BigInt` literal support at runtime (`12n` survives as a
  string marker in the AST); `BigInt64Array`/`BigUint64Array` ctors throw
  `TypeError`.
- **RegExp `v`-mode set operators** (`&&`, `--`, `~~`, `\q{}`) and full
  property-of-strings are limited; `\p{…}` covers general categories.
- **Spec corner cases** such as `import.meta`, `export * as ns` aliasing,
  proxy/Reflect, `WeakRef`/`FinalizationRegistry`, Intl, and `eval` scoping
  subtleties are not implemented or simplified.
- Prototype-chain `arguments` exotic behavior is simplified (dense ordinary
  objects).

## Layout

```
src/
  lib.rs            public surface: Context, eval_source, re-exports
  lexer.rs          tokenizer (ASI flags, regex/division, templates)
  parser.rs         recursive-descent parser -> ast.rs (frozen contract)
  ast.rs            AST
  runtime/
    mod.rs          environments, hoisting, script entry, job plumbing
    eval.rs         tree-walking evaluator
    destructure.rs  binding patterns
  context.rs        Context/Realm: conversions, calls, promises, jobs
  object.rs         generational arena heap, property machinery
  value.rs          JSValue/Atom
  number.rs         ES number formatting/parsing
  regexp/           backtracking regexp engine (in progress)
  builtins/         one module per builtin family
src/bin/qjs.rs    REPL / script CLI
```

## Building

```sh
cargo build --release
cargo test --lib
./target/release/qjs -e 'console.log([1,2,3].map(x => x*x))'
./target/release/qjs path/to/script.js
```

`run_corpus.sh` runs the upstream `quickjs/tests/*.js` suite against the CLI.

## Design notes

- **Generational arena heap**: JS objects are `u32` index + generation handles,
  so re-entrant getter calls never alias the borrow checker. Cycles leak by
  design (no GC yet).
- **`JSValue`** is an enum with `Rc<str>` strings — cheap clones, no GC barrier.
- **Microtasks**: promises enqueue jobs on `Context.jobs`; the script boundary
  (`eval_script`/`eval_program`) drains them.
- **No FFI**: everything, including the regexp engine, is native Rust.

## License

Clean-room implementation; semantics follow ECMAScript. Upstream QuickJS
(`quickjs/` in this workspace) is used only as a **test corpus**, its code is
not linked nor copied.
