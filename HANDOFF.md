# HANDOFF — quickjs-rust-port parity drive

## Goal
Drive the pure-Rust QuickJS port (`/Users/ryanallred/Projects/quickjs-rust-port/rust-quickjs`) to test262 parity-or-better vs quickjs-ng (`quickjs/build-ng/qjs`). Batches: pick fail cluster → ng-arbitrate semantics → fix root cause → gate (dir → units 539 → corpus → full workers=4) → eval-commit → push.

## State NOW (verified)
- HEAD `12dd80c` "CoverInitializedName cover grammar" PUSHED, tree CLEAN,
  compiles, cap=2000. Prior: `a6942ae` (d-flag indices+for-in), `8669197`
  (RegExp rewrite) — all pushed.
- **FULL GATE v48 CLEAN**: pass=25820 fail=3523 (+34 vs v47, ZERO new);
  names `/tmp/fv48.txt` = **/tmp/fvBASE.txt (3561)**.
- Remaining biggest clusters in fvBASE (grep the log
  `/tmp/full_v48.log`): TypedArray/prototype 343, Array/prototype 342
  (mostly `RangeError: Invalid ArrayBuffer length` = resizable-buffer ctor),
  class dirs ~314, Iterator 136 + generators/async 219 (`unsupported`),
  unicodeSets/generated 105 (string-literal sets = engine multi-char),
  DataView 105, for-of residue ~70.

## Committed this session (all pushed to origin/main)
- `8669197` spec-shaped RegExp rewrite (see prior HANDOFF notes in git log; summary in commit msg).
- `a6942ae` d-flag indices + for-in var-head binding:
  - exec result under `d`: `indices` [[s,e]] per capture (`undefined` unmatched), `indices.groups` null-proto named spans matched-wins; result props **enumerable** (PropFlags::DEFAULT not HIDDEN); `groups` ALWAYS own (undefined unnamed / null-proto object named); `indices.groups` always own too (ng quickjs.c ~50313-50420).
  - **for-in/of var-head bug**: `for (var x in o)` never created the var binding — first assignment walked to Object.prototype and fired inherited accessors (broke harness `isEnumerable`/propertyHelper globally). Fix: parser `enum_kind = Some(kind)` incl. Var (was None); `run_enumeration` takes `ek: Option<VarKind>`, ensures var binding in var_scope before first bind; global `ensure_binding` existence check now `find_own` only (inherited accessors must not shadow).
  - ng-target sweep re-verified 157/164 post-change; d-indices+flags dir 30/30.

## Constraints (NEVER violate)
- Pure Rust std, zero unsafe/extern in src/. JSValue NOT Clone (24B). Rc<Environment>.
- **Heavy jobs STRICTLY SERIAL**: cargo build/test/corpus/full-gate/ours-qjs probes never overlap. Full gate workers=4 max. ng-vs-ours concurrent probes OK (different binaries).
- bash cwd resets to repo parent every call; use `cd X && …`. /tmp persists.
- Commits ONLY via eval `commit` ns (language:'py'): draft → take(path) → commit(subject,[bullets]) → subprocess git push -q origin main → verify log+status. `d.status()` doesn't exist (draft prints itself).
- ng BINARY = observable-arbiter; ng SOURCE quickjs/quickjs.c = algorithm ref. ng silent exit-0 = pass.
- test262 runner: `./target/release/test262 --workers 4 <dirs>`; parse output `^FAIL path :: msg`/`^PASS`; `^==` summary line ONLY at end of log — never declare a gate complete from a 0-byte log (this bit me: log buffered until process exit).
- property-escapes/generated flakes + replaceAll TIMEOUT at workers=4 = contention; arbiter serially, don't bump timeouts.
- Full-gate cap bump idiom in src/bin/test262.rs: take(2000)/> 2000/- 2000 ↔ 9000; revert+rebuild+verify CLEAN after gates (committed state=2000).

## v-mode class-set engine (UNCOMMITTED: engine.rs, mod.rs, parser.rs; clean full gate v51 RUNNING as test262-23, binary = current/final, cap-9000)
- FULL REWRITE of v-mode classes in src/regexp/engine.rs:
  - parse_class dispatches parse_class_v when flags.unicode_sets; ng
    `re_parse_nested_class` port: operand loop, first-element-only `&&`/`--`
    chains (range LHS kills ops — ng quirk, arbiter-accepted), operands =
    nested|\d\w\s\p escape|single atom (never \q, never range); bare
    `[` = nested union; nested neg materialized at body end (complement);
    neg-with-strings error after body (ng message verbatim incl
    "debugger eval code").
  - \q{…} entries: ng get_class_atom parity — `\u{} \xHH \cX \n…` +
    ANY non-alnum escaped punct legal (\- \& \[ \|); bare syntax chars
    and alnum escapes invalid; single-cp strings fold into ranges
    (re_string_add), multi-cp -> ClassSet.strings; `[\q{}]` legal.
  - VM: ClassSet.strings matched longest-first BEFORE ranges (ng
    re_match_string_set), ci folds both sides (match_str_at).
  - mod.rs LreFlags.parse: unicode = u||v (v implies full-unicode: astral
    cp pairing, fold, atom syntax-char rejects); parser.rs regexp_flags_ok:
    u+v = invalid flags (ng).
  - helpers: intersect_ranges/subtract_ranges in engine.rs; ClassBuilder
    gets strings + union_with/inter/sub (merge before ops; retain-filter
    strings per ng re_string_list_op).
- FLAG ARCHITECTURE (regression caught in v51): LreFlags.parse stores RAW
  bits (u/v separate); engine internal checks all call
  `flags.full_unicode()` (u||v) — 29 sites in engine.rs;
  builtins `.flags`/`.unicode` accessors read raw bits via internal_flag,
  so /./v.flags === "v" (test262 this-val-regexp pinned the bug when
  parse conflated them). DO NOT re-conflate parse-time again.
- Gates so far: ng-pinned 44-case matrix parity EXCEPT msg-text diffs
  (none test-relevant — tests check type) + seq-property data (39 files:
  \p{Emoji_Keycap_Sequence} ~33, \p{RGI_Emoji} ~6 — need REAL sequence
  data + VM, see backlog note below); unicodeSets+proto/unicodeSets dirs
  112/39 (was 105+); RegExp dir test262-22 pass=1723 nonpe_new=0; units
  539; corpus 0 incl bug1598; uv-reject parity.
- v51 MUST BE CLEAN: poisoned attempt killed mid-flight once (rebuilt
  during gate — never again); after v51: revert cap 9000->2000, rebuild,
  git status must show only engine.rs mod.rs parser.rs, commit via eval
  commit (+HANDOFF), push, refresh fvBASE from v51 minus pe dir
  (pe tracked in /tmp/pe_dir_fails.txt, re-track from v51).

## DECLARE-ARGUMENTS CLUSTER (ABANDONED THIS BATCH — context-blind ban
  reverted; 40 fixes were real but NEW=5 arrow-default regressions. tree
  back at 2f7435d clean)
- eval("var arguments") SyntaxError rule lives in spec 19.2.1.3
  EvalDeclarationInstantiation and DEPENDS ON THE CALLER ENV AT CALL TIME:
  banned iff caller varEnv owns an `arguments` binding (plain fn/method
  body or params: yes; arrow: no — no arguments at all; script top-level:
  no). eval in an ARROW parameter default is ALLOWED (varEnv walks to
  global) — the 5 arrow-fn-*declare-arguments* canon tests need this.
- ng quirk (arbiter caution): ng passes `(p=eval("var arguments"))=>{ var
  arguments="local"; }` but throws on identical eval text when the arrow
  body does NOT declare arguments (dbg3/dbg4) — it keys the ban on the
  caller BYTECODE var list, not the live env. ng CI passes all 139
  canon declare-* tests, so ng's real-runner behavior is canon-clean; my
  cat-harness probes had `this`=undefined artifacts on ng (script-vs-module).
- Next attempt: arm the ban at RUNTIME — direct_eval checks whether
  var_scope(ec.env) has an own `arguments` binding (or ec.in_field) before
  arming p.eval_track. Parser eval_track plumbing already reverted; redo
  from git history e26f078..: eval_text_name + eval_track/param_track
  fields + arrow_params disarm live in commit 410d395-era edits (see this
  HANDOFF text; re-derive fresh, ~40 LOC).
- ng source: quickjs.c:38653 direct eval takes b->is_strict_mode from the
  CALLER BYTECODE; 26801/37791 are the message sites.

 (UNCOMMITTED: runtime/eval.rs, mod.rs
  nested_var_hoist pub(crate); eval-code dir +6 fixed NEW=0; v58 RUNNING)
- sloppy direct eval now DOES EvalDeclarationInstantiation on the caller's
  var scope: var names pre-ensured (fixes `eval("x=1; var x")` reaching
  past its own hoisted binding - 6 var-env-* tests fixed), then function
  decls in REVERSE order CanDeclareGlobalFunction-checked: a blocked global
  (non-configurable non-writable-data own prop, e.g. NaN) ABORTS the whole
  fn-init pass SILENTLY (ng-observed; spec says TypeError; non-definable-
  function-with-function pinned this at ng). Writable-data globals pass the
  check and keep attrs (var-env-func-init-global-update-non-configurable).
- test262 canon (var-env-func-non-strict): function decls DO leak to caller
  varEnv; ng says undefined - ng DEVIATES here, we follow test262.
- perf table RE-MEASURED 2026-12-18 @410d395: 55 matched, ng 4 745 vs ours
  23 745 = 5.0x (was 4.5x; ours regressed ~10% on array/prop loops,
  ng stable; interleaved 3 rounds, min-of-runs; stability median dev 2%).
- README compliance table committed in 410d395; PERF table edit is
  UNCOMMITTED working-tree (land it with the eval-hoist batch).

 (UNCOMMITTED: ast.rs object.rs parser.rs runtime/{eval,mod}.rs builtins/function.rs; dir gate v-evg2 RUNNING)
- ng's direct-eval seeds = CALLER FD flags (quickjs.c ~38674 direct eval
  copies super_call/super/arguments/new_target from the caller function-def).
  Field-init fd: arguments=false super_call=false super=true home=base,
  new.target PARSES but reads UNDEFINED. Static-block fd: same.
- OURs port: `Expr::FieldInit{init}` wraps field values at PARSE (parser.rs
  class-field); eval evaluates it with ec.new_target=Undefined +
  ec.in_field=true (ExecCtx). Static blocks run_seq with child.in_field +
  new_target=Undefined + home_override=super_v (ExecCtx.home_override feeds
  home_of + eval-parse home seed). Arrow FnBody.in_field captures
  ec.in_field at creation; eval_function installs ec.in_field=body.in_field
  (plain fns/methods default false = arguments allowed again).
- direct_eval: ctor seed AND-in_field off; parse_script_eval gains
  field_track seed param (arms p.field_track for eval text -> `arguments`
  SyntaxError inside eval-in-field incl. through arrows; plain fns disarm).
- parser.rs field-init ctor.push(false) (super() NEVER legal in field init;
  old is_ctor_field exception was WRONG, ng-pinned).
- ng-verbatim msgs now: "'super' is only valid in a method" /
  "super() is only valid in a derived class constructor".
- name_init peels FieldInit (static-field-anonymous-function-name was the
  regression that taught it).
- Matrix ALL ng-parity EXCEPT derived-ctor eval('super()') runtime
  (ng ReferenceError this-init; ours calls base ctor again -> different but
  NOT tested by test262; eval-code/direct/super-call{,-arrow} PASS).
- cluster: eval-err/direct-eval fails 54->0; FULL v56 CLEAN pass=26043
  fail=3300 timeout=38 (v55 timeout=48 was contention noise, back to
  stable baseline; property-escapes serial arbitration 9/10 pass, the 10th
  Script_Extensions_-_Unknown is a known fvBASE slow-fail). README
  compliance + by-area tables refreshed from v56 --by-area output.
- runner: NEW `--by-area` flag prints `AREA <area> <pass> <fail> <timeout>
  <skip> <rate>` rows (authoritative per-dir stats for README; areas =
  first two path segments).
  vs base, new=0 (2 static-field-name regressions fixed+re-gating).
- After gate green: units, corpus, FULL gate cap-9000, revert, commit,
  refresh fvBASE.


- src/regexp/sequence_tables.rs: ng libunicode-table.h byte tables VERBATIM
  + exact ng `unicode_prop1` (HALF-OPEN intervals!) + `unicode_sequence_prop1`
  generators; 7 props (Basic_Emoji 1400, Keycap 12, Modifier 670, Flag 259,
  Tag 3, ZWJ 440 recs -> 1614 variants, RGI_Emoji union). Validated 112/112
  samples vs ng live + all 4 test262 rgi-emoji-* version files pass.
- engine: `\p{seq}` routes at CLASS (parse_v_escape) AND ATOM (parse_escape)
  to ClassBuilder strings (v-only, positive-only; `\P{seq}` = unknown prop).
- CRITICAL SURROGATE BUG FIXED (engine.rs match_str_at): low-surrogate
  accept-range was `0xDC00..0xDFFF` (exclusive) -> every codepoint ending in
  low surrogate 0xDFFF (U+1F3FF dark tones etc.) failed string-set match.
  MUST be `0xDC00..=0xDFFF`. Audit: grep -n '0xDC00..' src → all inclusive
  except that one site now fixed.
- Gates: unicodeSets+proto dirs 151/0 COMPLETE; RegExp dir 1770 pass (+47),
  non-pe new=0, pe new=0; full v54 RUNNING on cap-9000 binary (as of last
  session step; do NOT rebuild until it ends). After gate: revert cap->2000,
  rebuild, units 539, corpus, commit(engine.rs mod.rs sequence_tables.rs
  test262.rs reverted HANDOFF), refresh fvBASE from v54-log minus pe.
- SLOPPY identity-escape divergence noted (out of scope, NOT fixed):
  /\p{X}/ (no u/v) — ng: SyntaxError; ours: identity 'p{X}' literal? NO —
  ours ALSO errors "unknown unicode property" but at DIFFERENT offsets; both
  reject `\p{RGI_Emoji}` w/o v. Only sloppy `\q`/misc identity differs;
  revisit only if a corpus test demands.
 (the remaining 39 unicodeSets files + more)
- ng has REAL properties-of-strings: ported generator ALREADY VALIDATED
  (/tmp/seqdata.json from ng headers via Python port of ng CDB decoder +
  generators: basic=16021 mod=4810 flag=329 kc=7 tag=3 zwj=1614) —
  decode VALIDATED against ng live behavior for keycap union tests.
- Engine needs: \p{seq-name} inside class parse -> CP::Set with strings
  (names: Basic_Emoji, Emoji_Keycap_Sequence, RGI_Emoji_{Modifier,Flag,
  Tag,ZWJ}_Sequence, RGI_Emoji = union prev; \P{seq} = ng: "unknown
  unicode property name"). Union semantics = string-set members (keycap
  tests match "#\uFE0F\u20E3"); ops inter/sub filter strings by
  membership (already implemented). Data size ~40KB generated tables in
  rust — add to property_tables.rs (keep generated header style) or new
  sequence_tables.rs; sort desc shared with \q strings in finish().
- \p{seq} AT ATOM level (outside class, `\p{RGI_Emoji}` as atom):
  ng = full string-set alternation — NOT required by these 39 tests
  (all class-level); if needed later: engine CP::Set at atom parse ->
  expand to Alt of Concat[char] node list.
- after v-mode commit: this is the next batch; gate unicodeSets dir ->
  expect 39 fixed, full gate, commit.

## %TypedArray% methods findLast/findLastIndex/toReversed/toSorted (UNCOMMITTED typedarray.rs; v50 gate RUNNING job 'grep' PID varies)
- Added ta_find_last/ta_find_last_index (descending scan), ta_to_reversed,
  ta_to_sorted (fresh-species clone, ta_sort NaN-sink semantics mirrored);
  methods table now `[..; 31]`. ng-pinned: toSorted leaves original
  untouched, returns new TA of same ctor; comparator NaN -> Equal.
- Gated: TypedArray+TypedArrayConstructors dirs 432 vs 473 base = 41
  fixed, 0 new; units 539; corpus fail=0; ng cmp matrix 12 cases parity
  (Array.from formatting diff = print() formatting only, values match).
- After gate: revert cap 9000->2000, rebuild, commit typedarray.rs (+
  HANDOFF) via eval commit, push, refresh fvBASE from v50 MINUS any
  property-escapes flakes (serial-arbitrate new names if >0).

## Unicode property-escapes GENERATED flakes (baseline handling)
- /tmp/fvBASE.txt EXCLUDES built-ins/RegExp/property-escapes/generated/*
  (contention flakes at workers=4; serially 66/66 pass). That dir's
  fails tracked separately: /tmp/pe_dir_fails.txt (v49: 82). Do NOT count
  new names there as regressions without serial arbitration; the 559-file
  dir serially takes ~10min — only arbitrate suspect NEW names, serially,
  with harness assert.js+regExpUtils.js (buildString needs regExpUtils!).

## v-mode class-set plan (engine.rs ~880-1080) — ng-PROBED semantics
- ng ACCEPTS: `[a[b]]` (bare nested [b] union, b chars added),
  `[-]` etc inside \q entries? NO — \q entries: alnum escapes invalid;
  ng ERR `invalid escape '\u' in \q set` is OUR message; ng's own \q
  multi-char works (`[\q{ab}c]` matches "ab").
- ng op validity observed: `[a&&bc]` ERR ("invalid operation" — operand
  `bc`? NO: intersection operand must be ClassSet, `bc` = two chars is
  fine in CLASS... ng says ERR) — CAREFUL: `[a&&b]` OK earlier, `[a&&bc]`
  ERRs (operand `bc` juxtaposition) => inside op operands, juxtaposed
  multiple literals without union are INVALID (ClassSetRangesAndStrings
  grammar: operand = ClassRanges, `bc` IS valid there... ng ERRs; re-probe
  `[\q{bc}&&b]` before implementing intersection semantics!)
- `[a--ab]` ERR in ng too?? earlier probe said OK `[a--b]`... `[a--ab]`
  ERR "invalid operation" (rhs `ab` juxtaposed). => rhs of --/&& must be
  single ClassAtom or nested class or \q.
- `[a~~b]` `[a!!b]` ERR (reserved double punctuators — NOT ops).
- `[a-z&&[^aeiou]]` ERR in ng?! re-probe — nested `[^aeiou]` as operand
  ERRs "invalid class set operation" — ng quirk?? VERIFY before coding.
- `[[a][b]--[a]]` ERR (nested juxtaposition then op — grammar:
  ClassSetUnion without operator between `[a][b]` is OK as union... ng
  ERRs; quirk verify).
- Current engine.rs gaps to implement (bitmap-level, VM unchanged):
  nested class parse + union into ranges; `&&` intersection (need NEG-aware
  bitmap merge: intersection/difference require materializing neg classes
  as full-range-minus-ranges), `--` difference, multi-char \q{ab|c} =>
  string sets need alternation-in-class VM support = HARD (VM matches one
  codepoint); skip multi-char \q (ng supports, many tests use it —
  string-literal-* files need it: those files ALSO need VM alternation;
  ~105 unicodeSets files largely gated on it; intersection/difference with
  single-atom operands + nested classes = bitmap-only ~40-60 files).
- PLAN: (1) fix unescaped `[` -> nested class UNION (parser-only, bitmap)
  (~42 files? verify by probe which of the unescaped-[ files are union
  tests); (2) `[x&&y]`/`[x--y]` bitmap ops incl. neg operands — VERIFY ng
  operand validity FIRST (probes above show ng quirks contradict spec:
  ng ERRs `[a&&bc]`/`[a-z&&[^aeiou]]` — arbiter ng binary wins);
  (3) multi-char \q/strings-literal support in VM = separate big batch
  (engine alternation inside classes); (4) RGI_Emoji/Emoji_Keycap_Sequence
  property DATA tables (~21 files; data-driven, look at uni.rs table
  structure; RGI_Emoji = sequence property -> needs strings anyway).
- Gate: built-ins/RegExp/unicodeSets (minus property-escapes) +
  built-ins/RegExp/prototype/unicodeSets; probe every pattern decision
  against ng FIRST (single-line /tmp/v.js loop).

## ArrayBuffer ToIndex (UNCOMMITTED working tree: typedarray.rs+context.rs; v49 gate RUNNING as test262-20)
- ROOT CAUSE of the 105 "Invalid ArrayBuffer length" spread: `ab_ctor`
  rejected undefined/NaN (to_number→NaN→RangeError) AND threw on FRACTIONAL
  lengths. Spec ToIndex: undefined→0, NaN→0, truncates; ng stages errors:
  ToIndex range first ("invalid array index", >2^32-1/negative/Infinity),
  then ng's INT32_MAX alloc cap ("invalid array buffer length").
  maxByteLength NaN→0 resizable; negative/>INT32_MAX/"< len" →
  "invalid max array buffer length".
- Also fixed cx.to_index (same NaN bug; undefined→0; truncates; only
  negative/>2^32-1 throws; message "Invalid index").
- Unit test array_buffer_length_and_ctor UPDATED to ng values (fractional
  truncates; -1→"array index"; 2^31→"array buffer length"; undefined→0).
- Gates: ab scope dirs 0 new; wide scope (Array/TypedArray/Object/Function/
  lang) 1915 fails vs 2071 base = ~156 fixed 0 new; units 539; corpus 0.
- After v48: fvBASE=/tmp/fvBASE.txt = fv48 (3561 names).
- WORKING TREE also has the cap-bump churn (9000) in src/bin/test262.rs —
  REVERT + rebuild + verify clean before commit; commit typedarray.rs +
  context.rs only.

## Cover-init ledger (UNCOMMITTED, working tree; v48 gate RUNNING)
- Impl: `covers: Vec<(Atom,Loc)>` ledger — shorthand `=` records + parses;
  consumption: paren primary truncates-to-mark if `)` followed by `=`/`=>`;
  assign() LHS truncates at lhs_mark; call_args/member-brackets/for-head
  spans check leftover → SyntaxError at cover `=`; parse_statement wrapper
  `covers_done(0)` per statement. for-in/of head consumes head covers.
- Matrix vs ng: 23/23 parse verdicts match incl `(({k=1})={})` reject,
  `f({m=1})` reject, `for({h=1} of [{}])` accept-bind, wrapped binds.
- dir gate for-of/assignment/object/for: pass=1769 fail=161 = +35 fixed,
  0 new vs fvBASE. units 539 ok, corpus fail=0.
- NOT done (next): ng's per-iteration lexical head promotion:
  `for ([a] of [[7]]) print(a)` → ng ReferenceError (ForBinding LET), but
  MIXED heads `for ([a, o.p] of …)` ng = member writes work AND bare id
  `a` inside head evaluates… ng ERRs `a is not defined` AT the pattern
  position: ng's SET-semantics rejects the pattern re-analysis? ng model:
  LET promotion + member PutValue + identifier-ref-evaluation happens
  BEFORE binding creation?? — ng ERRS reading `print(a)` line2 = `a` leaks
  not; member writes DID happen (o.p set, proven). Simple LET promotion
  broke member writes (28 regressed) — pattern bind pass must distinguish
  ident-bind (lexical slot) from member-write (PutValue) — find where the
  pattern-bind writes idents when enum_kind=Let for the enumerate run path.
  28 regressions were: prop-ref put + obj-id-simple(-no-strict) + put-const
  (assignment-target writes must survive LET promotion). Re-approach: Let
  promotion ONLY for binding-identifier leaves; Member leaves always
  PutValue; const-head writes TypeError at run.

## Next clusters (ranked; fvBASE=/tmp/fvBASE.txt 3595 names)
1. **CoverInitializedName `{a=init}` (for-of dstr cluster, ~40-80 yield)** — ng-VALIDATED ACCEPTANCE MATRIX (this session's probes; /tmp/p.js single-line loop pattern):
   - ng ACCEPTS (rc=0): `for({a=1} of [])`, `for({a=1} in {})`, `for(var {a=1} of [{}])`, `var {a=1}={}`, `let {a=1}={}`, `function f({a=1}){}`, `try{}catch({a=1}){}`, `({a=1})=>0` (arrow params!), `for({a:{b=1}} of [{}])` (runtime TypeError — parses), `for([a=1] of [[7]])print(a)`? NO — rc=1 run err… actually ng rc=1 there too but *ReferenceError at run* on `[{a=1}]` in for-of ([[[]] iterated]; treat as parse-accepted, run-dependent), `var a; ({a=1} = {}); print(a)` → **prints 1** (wrapped destructure-assignment LEGAL incl. cover init!), `({a: {b=1}}={})` rc=1 runtime (parses).
   - ng REJECTS parse ("Unexpected token '='" at the cover `=` col): `({a=1})` standalone, `var x=({a=1})`, `x=({a=1})`, `[({a=1})]`, `f({a=1})`, `print.bind(null,{a=1})`, `x={a=1}`, `[{a=1}]` statement?, `(({a=1})={})`, `({a=1}={})` … CAREFUL: `({a=1}={})` ng = rc=1 `ReferenceError a is not defined` at :1:1 = PARSED (runtime err, `a` leaks then print fails) — ng binds a=1 then errors on later stmt? verify: run `var o={};({a=1}=o);print(a)` — ng printed 1 earlier. So wrapped assignment target: cover CONSUMED → binds. Standalone: parse error at col of `=`.
   - RULE: shorthand-with-`= = CoverInitializedName parses ANYWHERE syntactically but the whole program must re-analyze: paren group immediately followed by `=` → destructuring (consume covers); `(...)=>` → params; for-head before in/of; DECL/param/catch positions parse as patterns directly. Standalone leftover cover → SyntaxError at the FIRST cover `=`. Our parser has NO backtracking/re-analysis → implement via token-window: object_literal records covers in a ledger ONLY when a `cover_ok` window is armed (for-in/of head lhs, expression `({...})=` where scan finds `=<non-=>` right after matching RParen — scan paren depth BEFORE parsing, arm window; arrow via existing try_arrow scan arms windows too), ledger flushed empty at expr-statement end else error at recorded Loc. **`for(({a=1}) of [])` ng REJECTS (col of cover `=` inside double-paren) — nested parens do NOT count as target.** `[{a=1}]` for-of head ng run-executes it as ARRAY pattern → array-pattern cover: `[a=1]` inside `[...]` is valid nested pattern in for-of head (binds) — head patterns parse via bind_target path natively, no cover needed.
   - This session's earlier attempt: reverted (`git checkout parser.rs`) — tree at a6942ae does NOT parse `({a=1}={})` NOR `for({a=1} of…)` NOR `({a=1});`. The 406-test sweep `ng-pass∩ours-pass=406 ours-fail=109` snapshot is from the PARTIAL attempt (shorthand consumed `=` unconditionally): obj-id-init-in/order PASS with it but `cover-initialized-name.js` negative failed (standalone must reject). Approach: ledger + window arming per above; then gate `language/statements/for-of language/expressions/assignment/destructuring language/expressions/object` + negative dir, check comm vs fvBASE.
   - Harness sweep script pattern: `cat harness/assert.js propertyHelper.js compareArray.js sta.js $f > /tmp/x.js; ng-rc decides target set` (from repo root).
2. **v-mode class-sets** (engine.rs ~880-1030): multi-char `\q{}` strings (needs alternation in engine — ng supports), nested classes `[[a]b]`, ops `[a&&b] [a--b]`, per ng binary probe set (this session: ng OK `[\q{abc}] [[a]b] [a--b] [\cA] [\-a] [\q{}]`; ERR `[^&&]` `[a-\-]` `[--\-]`). unescaped `[` in v = nested class opener (NOT an error). ~42+21+21 fails in dir.
3. **resizable ArrayBuffer** (~150-200: `RangeError: Invalid ArrayBuffer length` = ctor/`{maxByteLength}` + views + detach semantics; TypedArray 343-dir + DataView 105 + for-of 94 overlap heavily).
4. **generators MVP** (219 "generators/async unsupported" eval.rs ~2502 + 136 Iterator + cascade) — needs resumable eval; threads impossible (Rc). Consider re-execution-resumption ("DOPPELGANGER") ONLY if a clean skip-mechanism survives; likely multi-session.
5. lone-surrogate string layer; class-dir residue 314 (ng-probe each); BigInt-blocked ~105; perf backlog (regex class-loop ~10×, string_slice ~32×); README refresh.

## Key APIs (verified present)
- regexp.rs: exec_one(cx,o,input) fetches program AFTER lastIndex Get; build_match_array(cx,&mi,&re,&utf,input,has_indices); last_index/set_last_index(STRICT)/quiet; species_ctor; internal_flag; acc_flags_generic Get-chain; strv; validate_flags; new_regexp_string_iter/regexp_string_iter_next ($re/$str/$rsi); regexp_ctor (IsRegExp via @@match).
- Context: to_string→Rc<str>, to_len→2^53-1 clamp, to_boolean static fn, jsvalue same_value, construct, get/set/get_obj/define_value(PropKey), new_plain/new_object(Option<JSObject>) (None=null-proto ✓), new_array_of, is_native_fn, array_len, heap.get/find_own/own_prop/alloc, new_symbol, intern/intern_rc; realm().ctors/iterator_proto/regexp_proto/wks.
- PropFlags (src/object.rs): DEFAULT=C_W_E, HIDDEN=non-enum configurable writable.
- Env (src/runtime/mod.rs): ensure_binding(cx,&Atom,is_fn,v) global branch = find_own only now; set walks chain→global; set_existing (no-strict walk; fires proto setters — DO NOT use for var-head binding).
- eval.rs run_enumeration(cx,ec,target,body,it,keys,loop_loc,destructure,ek:Option<VarKind>) — ek=Some(Var) ensures var bindings; Some(Let)→per-iter scope.
- Parser: struct fields incl. no_in, enum_kind Some(all kinds incl Var); object_literal shorthand currently plain (no cover); try_arrow scans by token loop; paren primary `((`/`([` guard rejects wrapped-pattern-as-LHS at assign() line ~1501 (KEEP for non-cover cases; ng's `({a}=o)` works via… CHECK: `({a}=o)` parses today w1 ours printed 1 — so wrapped simple destructure ALREADY works; the assign() guard must be distinguishing something else — read it before touching!).

## Verification ledger
- ng probes this session all recorded above (matrix) — re-run before implementing, ng binary is authoritative.
- Don't trust rc alone for "reject" — read the message (SyntaxError vs ReferenceError = parse-OK-runtime-fail).