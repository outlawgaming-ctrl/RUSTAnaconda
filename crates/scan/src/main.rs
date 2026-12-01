//! `anaconda-scan`: decodes a console executable's code and prints its
//! census, or makes its patch plan. The output describes the player's own
//! file; keep it in the local work folder, never in git (DATA-RULES.md).

use anaconda_loader::Executable;
use anaconda_scan::census::render;
use anaconda_scan::isa::HostIsa;
use anaconda_scan::plan::{self, PatchPlan, PlanError, TlsSlot, TlsSlotRule};
use anaconda_scan::{scan, Caps, Scan};
use anaconda_switch::Switches;
use std::path::{Path, PathBuf};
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
      sites by DLL, and the DVRT cross-check. Reads only; runs nothing.
  anaconda-scan plan <executable> [--tls-slot N] [--out FILE]
      Makes the patch plan for this machine: the TLS rewrite of every
      gs:[0x58] site and an exact replacement for each instruction this
      CPU lacks. Prints the patches by kind, the island size and every
      refused site with its reason. Writes the plan as JSON to FILE, or,
      when ANACONDA_WORK is set, to ANACONDA_WORK/<sha256>/patch-plan.json
      (a refused plan only to FILE). --tls-slot shows where slot N puts
      the TLS sites (N below 64). Exits with 1 when any site is refused.
      Reads only; runs nothing.";

/// Exit status for a plan with refused sites.
const REFUSED: u8 = 1;
/// Exit status for a usage or input error.
const USAGE_ERROR: u8 = 2;

/// How a command failed.
enum Failure {
    /// Bad arguments or an unreadable input: print the usage.
    Usage(String),
    /// The plan refused sites; its text is already printed.
    Refused(String),
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Usage(e)) => {
            eprintln!("anaconda-scan: {e}\n\n{USAGE}");
            ExitCode::from(USAGE_ERROR)
        }
        Err(Failure::Refused(e)) => {
            eprintln!("anaconda-scan: {e}");
            ExitCode::from(REFUSED)
        }
    }
}

fn run(args: Vec<String>) -> Result<(), Failure> {
    let usage = |e: String| Failure::Usage(e);
    let Some((command, rest)) = args.split_first() else {
        return Err(usage("need a command and an executable".into()));
    };
    match command.as_str() {
        "census" => {
            let [path] = rest else {
                return Err(usage("census takes one executable".into()));
            };
            let file = read(path).map_err(usage)?;
            let (exe, scanned) = scanned(&file, path).map_err(usage)?;
            print!("{}", render(&exe, &scanned, &HostIsa::detect()));
            Ok(())
        }
        "plan" => plan_command(rest),
        _ => Err(usage(format!("unknown command {command}"))),
    }
}

/// The arguments of `plan`.
struct PlanArgs {
    exe: PathBuf,
    slot: Option<TlsSlot>,
    out: Option<PathBuf>,
}

fn plan_args(args: &[String]) -> Result<PlanArgs, String> {
    let mut exe = None;
    let mut slot = None;
    let mut out = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--tls-slot" => {
                let n = it.next().ok_or("--tls-slot needs a number")?;
                let index: u32 = n
                    .parse()
                    .map_err(|_| format!("--tls-slot {n:?} is not a whole number"))?;
                slot = Some(
                    TlsSlotRule::TEB_INLINE
                        .slot(index)
                        .map_err(|e| e.to_string())?,
                );
            }
            "--out" => out = Some(PathBuf::from(it.next().ok_or("--out needs a file")?)),
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            path if exe.is_none() => exe = Some(PathBuf::from(path)),
            extra => return Err(format!("unexpected argument {extra}")),
        }
    }
    Ok(PlanArgs {
        exe: exe.ok_or("plan needs an executable")?,
        slot,
        out,
    })
}

fn plan_command(args: &[String]) -> Result<(), Failure> {
    let a = plan_args(args).map_err(Failure::Usage)?;
    let path = a.exe.to_string_lossy().into_owned();
    let file = read(&path).map_err(Failure::Usage)?;
    let (exe, scanned) = scanned(&file, &path).map_err(Failure::Usage)?;
    let (made, refused) = match plan::build(&exe, &scanned, &HostIsa::detect()) {
        Ok(p) => (p, None),
        Err(PlanError::Refused(p)) => {
            let why = PlanError::Refused(p.clone()).to_string();
            (*p, Some(why))
        }
        Err(e @ PlanError::Image(_)) => return Err(Failure::Usage(format!("{path}: {e}"))),
    };
    print!("{}", plan::render(&made, a.slot));
    let target = match (a.out, &refused) {
        (Some(out), _) => Some(out),
        (None, None) => work_file(&made).map_err(Failure::Usage)?,
        // A refused plan goes only where it was asked for.
        (None, Some(_)) => None,
    };
    if let Some(target) = target {
        write_plan(&made, &target).map_err(Failure::Usage)?;
        println!("plan written to {}", target.display());
    }
    match refused {
        Some(why) => Err(Failure::Refused(format!("{path}: {why}"))),
        None => Ok(()),
    }
}

/// `$ANACONDA_WORK/<sha256>/patch-plan.json`, when the work folder is set.
fn work_file(made: &PatchPlan) -> Result<Option<PathBuf>, String> {
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    Ok(switches
        .text("ANACONDA_WORK")
        .map(|work| Path::new(work).join(&made.exe_sha256).join(plan::FILE_NAME)))
}

fn write_plan(made: &PatchPlan, target: &Path) -> Result<(), String> {
    if let Some(dir) = target.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    std::fs::write(target, made.to_json()).map_err(|e| format!("{}: {e}", target.display()))
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{path}: {e}"))
}

fn scanned<'a>(file: &'a [u8], path: &str) -> Result<(Executable<'a>, Scan), String> {
    let exe = Executable::parse(file).map_err(|e| format!("{path}: {e}"))?;
    let scanned = scan(&exe, &Caps::default()).map_err(|e| format!("{path}: {e}"))?;
    Ok((exe, scanned))
}
