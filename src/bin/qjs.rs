//! qjs: minimal QuickJS-style CLI.

use quickjs::{Context, JsError};
use std::io::Write;

fn main() {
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
                if let Err(e) = run(&mut cx, &src, "<cmd>") {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
            }
            "-h" | "--help" => {
                println!("usage: qjs [file.js ...] | qjs -e 'expr'");
                return;
            }
            other => files.push(other.to_string()),
        }
        i += 1;
    }
    if files.is_empty() {
        if had_eval {
            return;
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
        return;
    }
    for f in files {
        match std::fs::read_to_string(&f) {
            Ok(src) => {
                if let Err(e) = run(&mut cx, &src, &f) {
                    eprintln!("{f}: {e}");
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("cannot open {f}: {e}");
                std::process::exit(1);
            }
        }
    }
}

fn run(cx: &mut Context, src: &str, name: &str) -> Result<(), JsError> {
    let v = quickjs::eval_source(cx, src, name)?;
    if !v.is_undefined() {
        println!("{}", format_value(cx, v));
    }
    Ok(())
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
