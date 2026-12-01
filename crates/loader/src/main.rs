//! `anaconda-loader`: reads a console executable and prints its census.
//! The output describes the player's own file; keep it in the local work
//! folder, never in git (DATA-RULES.md).

use anaconda_loader::imports::bind;
use anaconda_loader::Executable;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  anaconda-loader census <executable>
      Checks that the executable loads (headers, sections, imports, delay
      imports, relocations, TLS, layout) and prints its sections with their
      page protection, and every import by DLL. Every import is a loud stub
      until the host implements it.";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("anaconda-loader: {e}\n\n{USAGE}");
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
    exe.map(exe.image_base).map_err(|e| e.to_string())?;

    println!(
        "image base {:#x}, size {:#x}, entry {:#x}, {} relocations, TLS {}",
        exe.image_base,
        exe.size_of_image,
        exe.entry_rva,
        exe.relocations.len(),
        exe.tls.as_ref().map_or("none".to_string(), |t| format!(
            "with {} callback(s)",
            t.callbacks.len()
        ))
    );
    println!("{} sections:", exe.sections.len());
    for s in &exe.sections {
        // A W+X section is a census finding first; loading refuses it.
        let protection = s
            .protection()
            .map_or_else(|_| "W+X (load refuses it)".to_string(), |p| p.to_string());
        println!(
            "  {:<8} rva {:#010x} size {:#010x} flags {:#010x} {protection}",
            s.name,
            s.virtual_address,
            s.memory_size(),
            s.characteristics
        );
    }
    // Nothing is implemented yet (step 1): every import is a stub.
    let binding = bind(exe.imports.iter().chain(&exe.delay_imports), &|_| false);
    println!(
        "{} imports from {} DLLs ({} delay-loaded DLLs), {} implemented, {} loud stubs:",
        binding.stub_count() + binding.implemented.len(),
        exe.imports.len() + exe.delay_imports.len(),
        exe.delay_imports.len(),
        binding.implemented.len(),
        binding.stub_count()
    );
    for (dll, names) in &binding.stubbed {
        println!("  {dll} ({})", names.len());
        for n in names {
            println!("    {n}");
        }
    }
    Ok(())
}
