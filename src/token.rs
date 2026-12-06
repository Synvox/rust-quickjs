//! Tokens. Lexically significant kinds + payloads; mirrors quickjs.c's TOK_*.

use crate::ast::Loc;
use crate::value::Atom;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BinOpTok {
    /// +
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
    BitOr,
    BitXor,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    // literals/payload tokens
    Number(f64),
    Str(Rc<str>),
    Template { raw: Rc<str>, cooked: Option<Rc<str>>, head: bool, tail: bool },
    Ident(Atom),
    /// reserved word used as identifier contextually (static, let, yield...)
    Keyword(Keyword),
    PrivateName(Atom),
    RegExp(Rc<str>, Rc<str>),
    EOF,

    // punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Dot,
    QuestionMark,
    Arrow,
    Ellipsis,
    OptionalChain, // ?.

    // operators
    Bin(BinOpTok),
    Assign, // =
    OpAssign(crate::ast::AssignOp),
    Inc,
    Dec,
    And,
    Or,
    Coalesce, // ??
    Not,
    Tilde,
}

impl TokenKind {
    pub fn is_punct(self, p: TokenKind) -> bool {
        self == p
    }

    pub fn is_keyword(self, kw: Keyword) -> bool {
        matches!(self, TokenKind::Keyword(k) if k == kw)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keyword {
    Null,
    False,
    True,
    If,
    Else,
    Return,
    Var,
    This,
    Delete,
    Void,
    TypeOf,
    New,
    In,
    InstanceOf,
    Do,
    While,
    For,
    Break,
    Continue,
    Switch,
    Case,
    Default,
    Throw,
    Try,
    Catch,
    Finally,
    Function,
    Debugger,
    With,
    Class,
    Const,
    Extends,
    Import,
    Super,
    Let,
    Yield,
    Await,
    Of,
    Static,
    Async,
    Get,
    Set,
    // future reserved (always reserved in strict mode)
    Implements,
    Interface,
    Package,
    Private,
    Protected,
    Public,
    Enum,
    Export,
    Using,
}

impl Keyword {
    /// reserved words that cannot be identifiers in strict mode.
    pub fn is_strict_reserved(self) -> bool {
        matches!(
            self,
            Keyword::Implements
                | Keyword::Interface
                | Keyword::Package
                | Keyword::Private
                | Keyword::Protected
                | Keyword::Public
                | Keyword::Enum
                | Keyword::Static
        )
    }

    /// always reserved, never contextual.
    pub fn is_reserved(self) -> bool {
        matches!(
            self,
            Keyword::Null
                | Keyword::False
                | Keyword::True
                | Keyword::If
                | Keyword::Else
                | Keyword::Return
                | Keyword::Var
                | Keyword::This
                | Keyword::Delete
                | Keyword::Void
                | Keyword::TypeOf
                | Keyword::New
                | Keyword::In
                | Keyword::InstanceOf
                | Keyword::Do
                | Keyword::While
                | Keyword::For
                | Keyword::Break
                | Keyword::Continue
                | Keyword::Switch
                | Keyword::Case
                | Keyword::Default
                | Keyword::Throw
                | Keyword::Try
                | Keyword::Catch
                | Keyword::Finally
                | Keyword::Function
                | Keyword::Debugger
                | Keyword::With
                | Keyword::Class
                | Keyword::Const
                | Keyword::Extends
                | Keyword::Import
                | Keyword::Super
                | Keyword::Let
                | Keyword::Yield
                | Keyword::Await
        )
    }

    pub fn from_ident(s: &str) -> Option<Keyword> {
        Some(match s {
            "null" => Keyword::Null,
            "false" => Keyword::False,
            "true" => Keyword::True,
            "if" => Keyword::If,
            "else" => Keyword::Else,
            "return" => Keyword::Return,
            "var" => Keyword::Var,
            "this" => Keyword::This,
            "delete" => Keyword::Delete,
            "void" => Keyword::Void,
            "typeof" => Keyword::TypeOf,
            "new" => Keyword::New,
            "in" => Keyword::In,
            "instanceof" => Keyword::InstanceOf,
            "do" => Keyword::Do,
            "while" => Keyword::While,
            "for" => Keyword::For,
            "break" => Keyword::Break,
            "continue" => Keyword::Continue,
            "switch" => Keyword::Switch,
            "case" => Keyword::Case,
            "default" => Keyword::Default,
            "throw" => Keyword::Throw,
            "try" => Keyword::Try,
            "catch" => Keyword::Catch,
            "finally" => Keyword::Finally,
            "function" => Keyword::Function,
            "debugger" => Keyword::Debugger,
            "with" => Keyword::With,
            "class" => Keyword::Class,
            "const" => Keyword::Const,
            "extends" => Keyword::Extends,
            "import" => Keyword::Import,
            "super" => Keyword::Super,
            "let" => Keyword::Let,
            "yield" => Keyword::Yield,
            "await" => Keyword::Await,
            "of" => Keyword::Of,
            "static" => Keyword::Static,
            "async" => Keyword::Async,
            "get" => Keyword::Get,
            "set" => Keyword::Set,
            "implements" => Keyword::Implements,
            "interface" => Keyword::Interface,
            "package" => Keyword::Package,
            "private" => Keyword::Private,
            "protected" => Keyword::Protected,
            "public" => Keyword::Public,
            "enum" => Keyword::Enum,
            "export" => Keyword::Export,
            "using" => Keyword::Using,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Keyword::Null => "null",
            Keyword::False => "false",
            Keyword::True => "true",
            Keyword::If => "if",
            Keyword::Else => "else",
            Keyword::Return => "return",
            Keyword::Var => "var",
            Keyword::This => "this",
            Keyword::Delete => "delete",
            Keyword::Void => "void",
            Keyword::TypeOf => "typeof",
            Keyword::New => "new",
            Keyword::In => "in",
            Keyword::InstanceOf => "instanceof",
            Keyword::Do => "do",
            Keyword::While => "while",
            Keyword::For => "for",
            Keyword::Break => "break",
            Keyword::Continue => "continue",
            Keyword::Switch => "switch",
            Keyword::Case => "case",
            Keyword::Default => "default",
            Keyword::Throw => "throw",
            Keyword::Try => "try",
            Keyword::Catch => "catch",
            Keyword::Finally => "finally",
            Keyword::Function => "function",
            Keyword::Debugger => "debugger",
            Keyword::With => "with",
            Keyword::Class => "class",
            Keyword::Const => "const",
            Keyword::Extends => "extends",
            Keyword::Import => "import",
            Keyword::Super => "super",
            Keyword::Let => "let",
            Keyword::Yield => "yield",
            Keyword::Await => "await",
            Keyword::Of => "of",
            Keyword::Static => "static",
            Keyword::Async => "async",
            Keyword::Get => "get",
            Keyword::Set => "set",
            Keyword::Implements => "implements",
            Keyword::Interface => "interface",
            Keyword::Package => "package",
            Keyword::Private => "private",
            Keyword::Protected => "protected",
            Keyword::Public => "public",
            Keyword::Enum => "enum",
            Keyword::Export => "export",
            Keyword::Using => "using",
        }
    }
}

/// A token with its source location and byte span.
#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub loc: Loc,
    /// `on new line` flag for ASI.
    pub lf: bool,
    /// token text contains a `\u` escape (spec 12.6.2.1)
    pub escaped: bool,
    /// zero-led integer literal (Annex B LegacyOctalIntegerLiteral or the
    /// nonoctal `0`-prefixed decimal): legal sloppy, SyntaxError strict
    pub octal: bool,
    /// string literal whose escapes include a StrictNumericEscape (`\1`..
    /// `\7`, `\0`+digit) or StrictNonEscapeCharacter (`\8`/`\9`): legal
    /// sloppy (Annex B), SyntaxError once the enclosing code is strict —
    /// the parser enforces at directive-prologue / strict-consume time
    pub str_strict_bad: bool,
    /// first byte offset of the token in its source (inclusive).
    pub start: u32,
    /// one past the last byte of the token (exclusive).
    pub end: u32,
}
