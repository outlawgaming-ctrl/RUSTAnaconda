//! `anaconda-scan`: decodes a console executable's code and prints its
//! census. The output describes the player's own file; keep it in the local
//! work folder, never in git (DATA-RULES.md).

use anaconda_loader::Executable;
use anaconda_scan::census::render;
use anaconda_scan::isa::HostIsa;
use anaconda_scan::{scan, Caps};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  anaconda-scan census <executable>
      Decodes the executable's code by recursive descent from the entry
      point, TLS callbacks, exception table and relocated code addresses,
      then sweeps every function range, and prints grouped counts: W+X
      sections, coverage, decode failures, TEB accesses by offset and form,
      instruction-set extensions beyond the baseline (checked against this
      machine's CPU), system, trap and privileged instructions, import call
      sites by DLL, and the DVRT cross-check. Reads only; runs nothing.";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("anaconda-scan: {e}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    let [command, path] = args.as_slice() else {
        return Err("need a command and an executable".into());
    };
    if command != "census" {
        return Err(format!("unknown command {command}"));
    }
    let path = PathBuf::from(path);
    let file = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let exe = Executable::parse(&file).map_err(|e| format!("{}: {e}", path.display()))?;
    let scanned = scan(&exe, &Caps::default()).map_err(|e| format!("{}: {e}", path.display()))?;
    print!("{}", render(&exe, &scanned, &HostIsa::detect()));
    Ok(())
}
