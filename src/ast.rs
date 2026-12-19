//! Abstract syntax tree. Parser produces; tree-walk evaluator consumes.

use crate::value::Atom;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
    pub line: u32,
    pub col: u32,
}

impl Loc {
    pub const UNKNOWN: Loc = Loc { line: 0, col: 0 };
}

/// A parsed script: top-level statements + global var scope info.
#[derive(Clone, Debug)]
pub struct Program {
    pub stmts: Vec<Stmt>,
    pub scope: Rc<FunctionScope>,
    pub strict: bool,
    /// static import/export declarations (modules only)
    pub imports: Vec<ImportDecl>,
    pub exports: Vec<ExportDecl>,
}

// ——— Expressions ———

#[derive(Clone, Debug)]
pub enum Expr {
    Bool(bool, Loc),
    Number(f64, Loc),
    Str(Rc<str>, Loc),
    Null(Loc),
    Ident(Atom, Loc),
    This(Loc),
    Super(Loc),
    /// `new.target`
    NewTarget(Loc),
    /// [a, , ...b]
    Array { items: Vec<ArrayItem>, loc: Loc,
        /// TRUE when a `...rest` is followed by a comma or any element
        /// (e.g. `[...a,]`, `[...a, b]`) — legal as a literal spread,
        /// illegal as a destructuring target (ng-pinned cover re-check)
        rest_comma: bool },
    /// { a: 1, ...b, get x(){}, m(){} }
    Object { props: Vec<ObjectProp>, loc: Loc, rest_comma: bool },
    /// `a, b`
    Seq(Vec<Expr>, Loc),
    Unary { op: UnaryOp, arg: Box<Expr>, loc: Loc },
    Update { prefix: bool, inc: bool, arg: Box<Expr>, loc: Loc },
    Binary { op: BinaryOp, lhs: Box<Expr>, rhs: Box<Expr>, loc: Loc },
    Logical { op: LogicalOp, lhs: Box<Expr>, rhs: Box<Expr>, loc: Loc },
    /// `lhs_paren` records a parenthesized target (`(fn) = function(){}`),
    /// which DISABLES NamedEvaluation for a fresh anonymous function
    /// (spec 13.15.1 RS, node-verified); the parens stay transparent
    /// everywhere else.
    Assign { target: Box<AssignTarget>, op: AssignOp, value: Box<Expr>, loc: Loc, lhs_paren: bool },
    Cond { cond: Box<Expr>, cons: Box<Expr>, alt: Box<Expr>, loc: Loc },
    /// class FIELD INITIALIZER value (parser-wrapped): the evaluator runs
    /// the initializer in ng's field function-def context — `new.target`
    /// reads undefined, direct eval seeds `arguments`/`super()` as closed
    FieldInit { init: Box<Expr>, loc: Loc },
    Call { callee: Box<Expr>, args: Vec<CallArg>, optional: bool, loc: Loc },
    New { callee: Box<Expr>, args: Vec<CallArg>, loc: Loc },
    Member { obj: Box<Expr>, prop: MemberProp, computed: bool, optional: bool, loc: Loc },
    Template { parts: Vec<Rc<str>>, cooked: Option<Vec<Rc<str>>>, exprs: Vec<Expr>, tag: Option<Box<Expr>>, loc: Loc },
    RegExp { pattern: Rc<str>, flags: Rc<str>, loc: Loc },
    Arrow(Rc<FunctionDef>, Loc),
    Function(Rc<FunctionDef>, Loc),
    Class(Rc<ClassDecl>, Loc),
    Yield { arg: Option<Box<Expr>>, delegate: bool, loc: Loc },
    Await(Box<Expr>, Loc),
    /// dynamic `import(spec)` / `import(spec, options)` — the options
    /// argument parses (import attributes) but the loader ignores it
    /// (documented simplification: no module-type assertions)
    ImportCall(Box<Expr>, Option<Box<Expr>>, Loc),
    /// `#x in obj` brand check (spec BinaryExpression: PrivateIdentifier `in`)
    BrandCheck(Atom, Box<Expr>, Loc),
}

#[derive(Clone, Debug)]
pub enum ArrayItem {
    Expr(Expr),
    Spread(Expr),
    Hole,
}

#[derive(Clone, Debug)]
pub enum PropKey {
    Ident(Atom),
    Str(Rc<str>),
    Num(f64),
    Computed(Expr),
    /// #name
    Private(Atom),
}

#[derive(Clone, Debug)]
pub struct ObjectProp {
    pub key: PropKey,
    pub kind: ObjectPropKind,
}

#[derive(Clone, Debug)]
pub enum ObjectPropKind {
    /// { a }
    Shorthand(Atom),
    /// { a: v }
    Value(Expr),
    /// { ...v }
    Spread(Expr),
    Getter(Rc<FunctionDef>),
    Setter(Rc<FunctionDef>),
    Method(Rc<FunctionDef>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Pos,
    Not,
    BNot,
    TypeOf,
    Void,
    Delete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Shl,
    Shr,
    Ushr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    Seq,
    SNe,
    BitAnd,
    BitXor,
    BitOr,
    In,
    InstanceOf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Or,
    Coalesce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Shl,
    Shr,
    Ushr,
    BitAnd,
    BitXor,
    BitOr,
    And,
    Or,
    Coalesce,
}

#[derive(Clone, Debug)]
pub enum AssignTarget {
    Ident(Atom, Loc),
    Member { obj: Box<Expr>, prop: MemberProp, computed: bool, optional: bool, loc: Loc },
    Pattern(Pattern, Loc),
}

#[derive(Clone, Debug)]
pub enum MemberProp {
    Ident(Atom),
    Expr(Box<Expr>),
    Private(Atom),
}

#[derive(Clone, Debug)]
pub enum CallArg {
    Expr(Expr),
    Spread(Expr),
}

// ——— Destructuring ———

#[derive(Clone, Debug)]
pub enum Pattern {
    Ident(Atom),
    /// [a, b=1, ...r]
    Array { items: Vec<PatternItem>, rest: Option<Box<Pattern>> },
    /// {a, b: c = 2, ...r}
    Object { props: Vec<ObjectPatProp>, rest: Option<Box<Pattern>> },
    /// a MemberExpression target carried inside a destructuring pattern:
    /// `[o.p] = x`, `{ k: o.p } = x`, `{...o.p} = x` (spec 6.2.3.3
    /// DestructuringAssignmentTarget — a property write, never a binding)
    Target(Expr),
}

#[derive(Clone, Debug)]
pub enum PatternItem {
    Pat(Pattern),
    Default { target: Pattern, default: Expr },
    Hole,
}

#[derive(Clone, Debug)]
pub struct ObjectPatProp {
    pub key: PropKey,
    /// `b` in {a: b}; None for shorthand {a}
    pub value: Option<Expr>,
    pub default: Option<Expr>,
}

// ——— Functions / classes ———

#[derive(Clone, Debug)]
pub struct FunctionDef {
    pub name: Option<Atom>,
    pub params: Vec<FormalParam>,
    pub body: Block,
    pub is_arrow: bool,
    pub is_async: bool,
    pub is_generator: bool,
    /// arrow with expression body: `x => x + 1`
    pub is_expr_body: bool,
    pub is_strict: bool,
    pub scope: Rc<FunctionScope>,
    pub loc: Loc,
    /// byte span of the whole definition in its source (start of `function`/
    /// first param token .. end of the closing `}` or body expression).
    /// `(0, 0)` means no source span (synthesized functions).
    pub span: (u32, u32),
    /// conservative parse-time scan: the body text (Debug-rendered) never
    /// mentions `arguments` or `eval` (whose eval'd text could). Non-arrow
    /// calls then skip materializing the per-call `arguments` array — the
    /// profile's #1 hot spot in `func_call` (~11% of total CPU). Over-true
    /// is safe (bind as before); under-true would break code, and a
    /// whole-AST Debug render cannot miss an identifier mention.
    pub needs_arguments: bool,
}

#[derive(Clone, Debug)]
pub struct FormalParam {
    pub pattern: ParamPattern,
    pub default: Option<Expr>,
    /// `...rest`
    pub rest: bool,
}

#[derive(Clone, Debug)]
pub enum ParamPattern {
    Ident(Atom),
    Destruct(Pattern),
}

#[derive(Clone, Debug)]
pub struct ClassDecl {
    pub name: Option<Atom>,
    pub super_class: Option<Expr>,
    pub elements: Vec<ClassElement>,
    pub scope: Rc<FunctionScope>,
    pub loc: Loc,
    /// byte span of the whole class definition; `(0, 0)` when synthesized.
    pub span: (u32, u32),
}

#[derive(Clone, Debug)]
pub struct ClassElement {
    pub key: PropKey,
    pub kind: ClassElementKind,
    pub is_static: bool,
}

#[derive(Clone, Debug)]
pub enum ClassElementKind {
    Method(Rc<FunctionDef>),
    Getter(Rc<FunctionDef>),
    Setter(Rc<FunctionDef>),
    Field(ClassField),
    StaticInit(Block),
}

#[derive(Clone, Debug)]
pub struct ClassField {
    pub init: Option<Expr>,
}

// ——— Statements ———

#[derive(Clone, Debug)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub loc: Loc,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Expr { expr: Expr, loc: Loc },
    Block(Block),
    Empty(Loc),
    Debugger(Loc),
    Var { decls: Vec<VarDeclarator>, kind: VarKind, loc: Loc },
    If { cond: Box<Expr>, then: Box<Stmt>, els: Option<Box<Stmt>>, loc: Loc },
    DoWhile { body: Box<Stmt>, cond: Box<Expr>, loc: Loc },
    While { cond: Box<Expr>, body: Box<Stmt>, loc: Loc },
    For(Box<ForStmt>),
    Continue { label: Option<Atom>, loc: Loc },
    Break { label: Option<Atom>, loc: Loc },
    Return { arg: Option<Expr>, loc: Loc },
    Throw { arg: Box<Expr>, loc: Loc },
    Switch { disc: Box<Expr>, cases: Vec<SwitchCase>, loc: Loc },
    Try { body: Block, catch: Option<CatchClause>, finally: Option<Block>, loc: Loc },
    Labeled { label: Atom, body: Box<Stmt>, loc: Loc },
    FunctionDef(Rc<FunctionDef>),
    ClassDef(Rc<ClassDecl>),
    With { obj: Box<Expr>, body: Box<Stmt>, loc: Loc },
    Import { decl: ImportDecl, loc: Loc },
    Export { decl: ExportDecl, loc: Loc },
}

#[derive(Clone, Debug)]
pub struct ForStmt {
    pub init: Option<ForInit>,
    pub test: Option<Expr>,
    pub update: Option<Expr>,
    pub body: Box<Stmt>,
    /// for-in/of: pattern/target, iterable
    pub enumerate: Option<(AssignTarget, Expr)>,
    /// for-in/of head declaration kind (None ⇒ assignment target, no binding)
    pub enum_kind: Option<VarKind>,
    pub is_of: bool,
    pub is_await: bool,
    pub loc: Loc,
}

#[derive(Clone, Debug)]
pub enum ForInit {
    Var { decls: Vec<VarDeclarator>, kind: VarKind },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct VarDeclarator {
    pub target: AssignTarget,
    pub init: Option<Expr>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarKind {
    Var,
    Let,
    Const,
    Using,
    AwaitUsing,
}

#[derive(Clone, Debug)]
pub struct SwitchCase {
    pub test: Option<Expr>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub struct CatchClause {
    pub target: Option<AssignTarget>,
    pub body: Block,
}

// ——— Modules ———

#[derive(Clone, Debug)]
pub struct ImportDecl {
    pub default_local: Option<Atom>,
    pub namespace_local: Option<Atom>,
    pub named: Vec<(Atom, Atom)>, // (imported, local)
    pub source: Rc<str>,
}

#[derive(Clone, Debug)]
pub enum ExportDecl {
    DefaultExpr(Expr),
    DefaultFunc(Rc<FunctionDef>),
    DefaultClass(Rc<ClassDecl>),
    /// (local, exported); `source: Some` marks a re-export (`export {a as b}
    /// from "./m"`) — the names resolve against the SOURCE module namespace,
    /// never this module's own bindings
    Named { names: Vec<(Atom, Atom)>, source: Option<Rc<str>> },
    /// `export * from "./m"` — `alias: Some` marks `export * as ns from`
    All { source: Rc<str>, alias: Option<Atom> },
    Var { decls: Vec<VarDeclarator>, kind: VarKind },
    Func(Rc<FunctionDef>),
    Class(Rc<ClassDecl>),
}

// ——— Scope model ———

/// A function/module var scope. The evaluator binds hoisted vars here before
/// running the body. Block scopes are transient at runtime (Env chain); this
/// static model covers function-level resolution.
#[derive(Clone, Debug)]
pub struct FunctionScope {
    pub vars: Vec<ScopeVar>,
    pub is_strict: bool,
    pub has_with: bool,
    pub param_count: usize,
}

#[derive(Clone, Debug)]
pub struct ScopeVar {
    pub name: Atom,
    pub kind: VarKind,
}

pub fn ident_name(e: &Expr) -> Option<&Atom> {
    match e {
        Expr::Ident(a, _) => Some(a),
        _ => None,
    }
}
