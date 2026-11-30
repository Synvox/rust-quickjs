//! qjs: minimal QuickJS-style CLI.

use quickjs::{Context, JsError};
use std::io::Write;

/// The tree-walking evaluator consumes native stack per JS call. macOS
/// fixes the main-thread stack at exec (8 MB); run the program on a worker
/// with a 512 MB stack so the engine's own recursion guard reports
/// "Maximum call stack size exceeded" instead of an OS abort, and deep
/// recursion works.
const STACK: usize = 512 * 1024 * 1024;

fn main() {
    let worker = std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(real_main)
        .expect("spawn worker");
    let code = worker.join().unwrap_or(1);
    std::io::Write::flush(&mut std::io::stdout()).ok();
    std::process::exit(code);
}

fn real_main() -> i32 {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cx = Context::new();
    let mut files: Vec<String> = Vec::new();
    let mut had_eval = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-e" => {
                had_eval = true;
                i += 1;
                let src = args.get(i).cloned().unwrap_or_default();
                if let Err(e) = run(&mut cx, &src, "<input>") {
                    eprintln!("{}", report(&mut cx, e, "<input>"));
                    return 1;
                }
            }
            "-h" | "--help" => {
                println!("usage: qjs [file.js ...] | qjs -e 'expr'");
                return 0;
            }
            other => files.push(other.to_string()),
        }
        i += 1;
    }
    if files.is_empty() {
        if had_eval {
            return 0;
        }
        // REPL
        let mut line = String::new();
        loop {
            print!("> ");
            let _ = std::io::stdout().flush();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let src = line.trim().to_string();
                    line.clear();
                    if src.is_empty() {
                        continue;
                    }
                    match quickjs::eval_source(&mut cx, &src, "<stdin>") {
                        Ok(v) => println!("{}", format_value(&mut cx, v)),
                        Err(e) => eprintln!("ERROR: {e}"),
                    }
                }
                Err(_) => break,
            }
        }
        return 0;
    }
    for f in files {
        match std::fs::read_to_string(&f) {
            Ok(src) => {
                if let Err(e) = run(&mut cx, &src, &f) {
                    eprintln!("{}", report(&mut cx, e, &f));
                    return 1;
                }
            }
            Err(e) => {
                eprintln!("cannot open {f}: {e}");
                return 1;
            }
        }
    }
    0
}

fn run(cx: &mut Context, src: &str, name: &str) -> Result<(), JsError> {
    let v = quickjs::eval_source(cx, src, name)?;
    if !v.is_undefined() {
        println!("{}", format_value(cx, v));
    }
    Ok(())
}

/// CLI-facing error rendering: thrown JS values format via the engine.
pub fn report(cx: &mut Context, e: JsError, file: &str) -> String {
    match &e {
        JsError::Throw(t) => {
            let m = cx.format_uncaught(&t.0);
            format!("{file}: {m}")
        }
        other => format!("{file}: {other}"),
    }
}

fn format_value(cx: &mut Context, v: quickjs::JSValue) -> String {
    match &v {
        quickjs::JSValue::Str(s) => s.to_string(),
        _ => match cx.to_string_value(v) {
            Ok(quickjs::JSValue::Str(s)) => s.to_string(),
            _ => "<string conversion failed>".to_string(),
        },
    }
}
