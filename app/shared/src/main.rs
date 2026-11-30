use std::io::{self, BufRead, Write};
use agents_core_lib::{handle_request, CoreRequest, CoreResponse};

fn main() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };

        if line.trim().is_empty() {
            continue;
        }

        let resp = match serde_json::from_str::<CoreRequest>(&line) {
            Ok(req) => handle_request(req),
            Err(e) => CoreResponse::Error(format!("Invalid request format: {}", e)),
        };

        let out = serde_json::to_string(&resp).unwrap();
        let _ = writeln!(stdout, "{}", out);
        let _ = stdout.flush();
    }
}
