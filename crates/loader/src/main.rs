//! `anaconda-loader`: reads a console executable and prints its census.
//! The output describes the player's own file; keep it in the local work
//! folder, never in git (DATA-RULES.md).

use anaconda_loader::imports::{bind, slots, thunk_slot};
use anaconda_loader::loadcfg::{self, dvrt_symbol_name, guard_flag, LoadConfig};
use anaconda_loader::unwind::{self, MAX_CHAIN_DEPTH};
use anaconda_loader::Executable;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage:
  anaconda-loader census <executable>
      Checks that the executable loads (headers, sections, imports, delay
      imports, relocations, TLS, exception table, load config, layout) and
      prints its sections with their page protection, and every import by
      DLL. Every import is a loud stub until the host implements it. Then
      parses every function's unwind info and prints the exception census
      (functions, unwind versions, chains, handlers by RVA) and the load
      config census (size, security cookie, CFG, DVRT records by type).";

/// Handler RVAs listed by the census, most-used first.
const TOP_HANDLERS: usize = 10;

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
    print_exceptions(&exe)?;
    print_load_config(exe.load_config.as_ref());
    Ok(())
}

/// The exception table census: functions, unwind versions, chains, and the
/// handlers named, with the import each handler thunk jumps to.
fn print_exceptions(exe: &Executable) -> Result<(), String> {
    let census = unwind::census(exe, &exe.functions, MAX_CHAIN_DEPTH).map_err(|e| e.to_string())?;
    let versions: Vec<_> = census
        .versions
        .iter()
        .map(|(v, n)| format!("v{v}: {n}"))
        .collect();
    println!(
        "exception table: {} functions, {} distinct unwind infos; unwind versions {}; {} chained ({} to a parent with a handler); {} v2 with epilogs",
        census.functions,
        census.unwind_infos,
        if versions.is_empty() { "none".to_string() } else { versions.join(", ") },
        census.chained,
        census.chained_to_handler,
        census.with_epilogs,
    );
    println!(
        "  {} functions name a handler ({} exception, {} termination) across {} handler RVAs; top {TOP_HANDLERS}:",
        census.with_handler(),
        census.exception_handlers,
        census.termination_handlers,
        census.handlers.len(),
    );
    let slot_names: HashMap<u32, String> = slots(exe.imports.iter().chain(&exe.delay_imports))
        .map(|s| (s.slot_rva, s.name))
        .collect();
    let mut by_use: Vec<_> = census.handlers.iter().collect();
    by_use.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (&rva, &functions) in by_use.into_iter().take(TOP_HANDLERS) {
        let target = match thunk_slot(exe, rva) {
            Some(slot) => slot_names.get(&slot).map_or_else(
                || format!("thunk through {slot:#x}, not an import slot"),
                |n| format!("thunk to {n}"),
            ),
            None => "not an import thunk".to_string(),
        };
        println!("    rva {rva:#010x} {functions:>7} functions  {target}");
    }
    Ok(())
}

/// The load config census: size, cookie, CFG and DVRT counts.
fn print_load_config(config: Option<&LoadConfig>) {
    let Some(lc) = config else {
        println!("load config: none");
        return;
    };
    let rva = |r: Option<u32>| r.map_or("none".to_string(), |r| format!("rva {r:#x}"));
    println!(
        "load config: size {:#x} (directory says {:#x}; newest known layout {:#x}); security cookie {}",
        lc.size,
        lc.directory_size,
        loadcfg::NEWEST_KNOWN_SIZE,
        rva(lc.security_cookie),
    );
    let g = &lc.guard;
    let yes_no = |b: bool| if b { "yes" } else { "no" };
    println!(
        "  CFG: instrumented {}, retpoline flag {}, guard flags {:#x}; check pointer {}, dispatch pointer {}",
        yes_no(g.instrumented()),
        yes_no(g.flags & guard_flag::RETPOLINE_PRESENT != 0),
        g.flags,
        rva(g.check_function_pointer),
        rva(g.dispatch_function_pointer),
    );
    println!(
        "  guard tables: {} functions, {} address-taken import slots, {} long jump targets, {} EH continuations",
        g.functions, g.address_taken_iat_entries, g.long_jump_targets, g.eh_continuations
    );
    let Some(dvrt) = &lc.dvrt else {
        println!("  DVRT: none");
        return;
    };
    println!(
        "  DVRT: version {}, {} symbol(s):",
        dvrt.version,
        dvrt.symbols.len()
    );
    for (&symbol, count) in &dvrt.symbols {
        let entries = count
            .entries
            .map_or("entries not read".to_string(), |n| format!("{n} entries"));
        println!(
            "    {symbol} {}: {} record(s), {entries}",
            dvrt_symbol_name(symbol).unwrap_or("unknown"),
            count.records
        );
    }
}
