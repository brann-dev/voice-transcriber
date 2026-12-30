//! vt-tinyasr: Telegram's TinyASR speech recognizer as a program of its own, for Voice Transcriber.
//!
//! The app starts one of these for a recording and talks to it over stdin and stdout
//! (transcriber/tinyasr.py). A program of its own, so that whatever goes wrong in here ends this
//! program and never the app that is recording.
//!
//!     vt-tinyasr serve <model.tzf> <silero_vad.onnx> <threads>
//!
//! It loads the model, then writes one line:
//!
//!     ready <protocol> <library version> <language>,<language>,...
//!     failed <why>                                   (and ends with code 2)
//!
//! Then it answers requests until `quit` or the end of stdin. A request is one line, followed by
//! exactly the bytes that line announces:
//!
//!     transcribe <language> <beam> <hint bytes> <audio bytes>
//!       hints: UTF-8, one name or term per line (may be empty)
//!       audio: 16 kHz mono, signed 16-bit little-endian
//!
//! and the answer is one line, followed by the bytes it announces and a line end:
//!
//!     ok <language> <text bytes>
//!     no <message bytes>
//!
//! A request line it cannot read ends the program (code 3): after it nobody knows where the
//! next request begins.

use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::process::ExitCode;

const PROTOCOL: u32 = 1;
/// An hour of audio. The app sends pieces of seconds; a figure far beyond this is no request.
const MAX_AUDIO_BYTES: usize = 2 * 16_000 * 60 * 60;
const MAX_HINT_BYTES: usize = 64 * 1024;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--version") => {
            println!("vt-tinyasr {} protocol {PROTOCOL} tinyasr {}", env!("CARGO_PKG_VERSION"), tinyasr::version());
            ExitCode::SUCCESS
        }
        Some("serve") if args.len() == 4 => serve(&args[1], &args[2], args[3].parse().unwrap_or(1)),
        _ => {
            eprintln!("usage: vt-tinyasr serve <model.tzf> <silero_vad.onnx> <threads>");
            ExitCode::from(64)
        }
    }
}

fn serve(model: &str, vad: &str, threads: usize) -> ExitCode {
    let mut out = BufWriter::new(io::stdout().lock());
    let mut models = match tinyasr::Models::load_file(model, vad) {
        Ok(models) => models,
        Err(why) => {
            let _ = writeln!(out, "failed {why}");
            let _ = out.flush();
            return ExitCode::from(2);
        }
    };
    models.set_threads(threads.clamp(1, 16));
    if writeln!(out, "ready {PROTOCOL} {} {}", tinyasr::version(), models.langs().join(",")).is_err() || out.flush().is_err() {
        return ExitCode::from(1);
    }

    let mut input = BufReader::new(io::stdin().lock());
    let mut line = String::new();
    loop {
        line.clear();
        match input.read_line(&mut line) {
            Ok(0) | Err(_) => return ExitCode::SUCCESS, // the app closed the pipe, or is gone
            Ok(_) => {}
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let request = match fields.as_slice() {
            ["quit"] => return ExitCode::SUCCESS,
            ["transcribe", lang, beam, hints, audio] => match (beam.parse::<usize>(), hints.parse::<usize>(), audio.parse::<usize>()) {
                (Ok(beam), Ok(hints), Ok(audio)) if hints <= MAX_HINT_BYTES && audio <= MAX_AUDIO_BYTES => Some((*lang, beam, hints, audio)),
                _ => None,
            },
            _ => None,
        };
        let Some((lang, beam, hint_len, audio_len)) = request else {
            let _ = answer(&mut out, "no", "", "vt-tinyasr could not read the request");
            return ExitCode::from(3);
        };
        let mut hints = vec![0u8; hint_len];
        let mut audio = vec![0u8; audio_len];
        if input.read_exact(&mut hints).is_err() || input.read_exact(&mut audio).is_err() {
            return ExitCode::SUCCESS; // the pipe closed in the middle of a request
        }
        let sent = match transcribe(&models, lang, beam, &String::from_utf8_lossy(&hints), &audio) {
            Ok((code, text)) => answer(&mut out, "ok", &code, &text),
            Err(why) => answer(&mut out, "no", "", &why),
        };
        if sent.is_err() {
            return ExitCode::SUCCESS; // nobody is listening any more
        }
    }
}

fn answer(out: &mut impl Write, kind: &str, lang: &str, body: &str) -> io::Result<()> {
    if lang.is_empty() {
        writeln!(out, "{kind} {}", body.len())?;
    } else {
        writeln!(out, "{kind} {lang} {}", body.len())?;
    }
    out.write_all(body.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

/// One piece of speech, written down: the model's own code for the language, and the text.
fn transcribe(models: &tinyasr::Models, lang: &str, beam: usize, hints: &str, audio: &[u8]) -> Result<(String, String), String> {
    let mut job = tinyasr::Transcription::new(models, lang, beam.clamp(1, 16))?;
    let phrases: Vec<&str> = hints.lines().map(str::trim).filter(|phrase| !phrase.is_empty()).collect();
    if !phrases.is_empty() {
        job.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
    let samples: Vec<f32> = audio.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect();
    job.push(&samples);
    job.finish();
    let code = job.lang().to_string();
    let mut text = String::new();
    for piece in job.by_ref() {
        for word in piece {
            // `join`: written without a space before it (Chinese characters, Khmer syllables).
            if !text.is_empty() && !word.join {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
    }
    Ok((code, text))
}
