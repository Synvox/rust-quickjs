# quickjs-ng ↔ Node/V8 divergences

When our engine follows quickjs-ng but **standard Node/V8 differs**, it lives
here — before someone "fixes" the port toward quickjs and silently breaks web
compat, or vice versa. Every entry was verified side-by-side against
`node v25.2.0` and the quickjs-ng sources in `../quickjs/`.

## Hard limits quickjs enforces where V8 succeeds

### Named capture groups: 255-alternative scope cap
A pattern whose disjunction contains named captures and **more than 256
alternatives** throws `SyntaxError: too many named groups`.

- Root cause: quickjs-ng stores the per-alternative *name scope* in a
  `uint8_t` (`group_name_scope`, `GROUP_NAME_SCOPE_MAX = 255`),
  `libregexp.c` `re_parse_disjunction`. The number of distinct scopes
  is capped by the byte, not by the spec.
- ECMA-262 has no such limit; V8/Node compiles
  `(?<g>a)|x|…(504×)|(?<g>c)` happily (`new RegExp` ok, `test()` ok).
- Our port reproduces the cap *faithfully* (`src/regexp/engine.rs`
  `parse_disjunction`: `scope >= 255 && has_named`), because `bug1591`
  pins it upstream: before quickjs-ng's fix the same patterns wrongly
  reported "duplicate group name". Upstream chose the honest 8-bit cap;
  we match upstream, not Node.

**Do not relax to Node's behavior** without updating `bug1591.js`.

## Date/timezone: local adjustments are zero (ours only)

quickjs-ng applies the **platform timezone** to local time, exactly like
V8/Node. Our port has **no timezone database**: every local adjustment is
zero, so all times are UTC.

| input | ours (no tz db) | quickjs-ng & node (platform zone) |
|---|---|---|
| `Date.parse("2000-1")` | `946684800000` (2000-01-01T00 UTC) | `946710000000` (local midnight, UTC−7 host) |
| `new Date("March 2023")` | `1677628800000` (UTC) | `1677654000000` (local) |

- The ISO date-only forms (`"2000-01-01"`, `"2023-11-14"`, …) are UTC in
  all three (spec) — they match Node exactly.
- Loose formats (`YYYY-M`, `"Month YYYY"`, …): quickjs-ng marks them local
  (`quickjs.c:58600` `*is_local = true`) and consults the platform zone
  (`getTimezoneOffset` → `localtime`, `quickjs.c:49626`), like V8. **This
  divergence is ours-only**: the port has **no timezone database** — every
  local adjustment (`G_TZ`, `getTimezoneOffset`) is zero, so *every* time is
  UTC. On a UTC host we agree with both engines; on a shifted host we say
  UTC where quickjs-ng and Node apply the platform offset.

**Consequence for tests**: never pin a loose-format parse to a shifted
local timestamp; never pin `parse(toUTCString(d))` to the original
millisecond value (`toUTCString` carries second precision — the ms are
genuinely dropped by *both* engines, `951827696000 ≠ 951827696789`).

## quickjs-only extensions we carry (non-standard, shared with V8 mostly)

- `Error.stackTraceLimit` — V8 also ships it (default 10); we mirror
  quickjs's accessors (`error.rs`). Not standard ECMAScript: code that
  feature-detects other engines should not rely on it.
- `gc()` — quickjs's collect hook. Our port is a **vacuous no-op**
  (Rc + arena, no cycle collector). Node: `globalThis.gc` absent (it's a
  `--expose-gc` V8 flag only).
- `Iterator` namespace — ES2025 `Iterator` + helpers. Node 22+ / V8 ship
  it; we ship it too, so this is *not* a divergence anymore — recorded
  here because `builtins/iterator.rs`'s `installs_no_globals` test predates
  the global and now asserts the opposite of what ships.

## Bugs quickjs-ng had that our tests document (fixed upstream — we ship the FIXED behavior)

These upstream tickets exist precisely because quickjs once disagreed with
the spec; we implement spec/Node-correct behavior, so **do not** regress
them back toward the old quickjs bug while chasing parity:

- `bug1591.js` — false `duplicate group name` past ~255 alternatives
  (became the honest cap above).
- `bug1598.js` — `\q{…}` unsupported and identity-escape legality wrong
  (`\-` outside a class must throw in `v`; `[\&]` must throw in `u`; the
  reserved punctuators are legal *escaped* only inside `v`-mode classes).

## Sloppy-mode assignment: quickjs-ng throws where spec/Node stay silent

Two exotic-write cases where quickjs-ng reports a `TypeError` even in
**sloppy** mode — the spec (and Node) only throw in strict mode. Our port
follows spec/Node, so sloppy assignments here silently no-op; do not
"fix" toward quickjs-ng:

| sloppy assignment | quickjs-ng | spec & Node & ours |
|---|---|---|
| `var a=[1,,2]; Object.preventExtensions(a); a[1]=9;` | `TypeError` | silent (write fails, stays a hole) |
| `var t=new Int8Array(1); t.length=5;` | `TypeError` ("no setter") | silent (length is a non-writable data slot → false) |

- Root cause (inference from ng's observable behaviour): ng models both
  slots as raising on the write path regardless of strictness, while the
  spec routes them through the ordinary reject contract —
  non-writable data (`23.2.5.1` / array `length`) ⇒ PutValue returns
  `false` sloppy, `TypeError` strict. Node agrees with the spec on both.
- Verified side-by-side on `node v25.2.0`, quickjs-ng (`../quickjs`) and
  this port; the port's `set_obj`/`Array length`/TypedArray-`length` paths
  implement the spec answer.

## Where the honest narrowings live (cross-reference)

`README.md` — "Known gaps": generators/async, BigInt, lookbehind,
possessive quantifiers, v-mode set operators (`&&`/`--`/`~~`), nested
classes, multi-codepoint `\q{ab}` strings, 16-bit slot-limit trio,
Proxy apply/construct traps. Those are *ours-only*, not quickjs-ng
behavioral divergences; V8 supports some of them.
