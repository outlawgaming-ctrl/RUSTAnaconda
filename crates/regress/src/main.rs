//! `anaconda-regress`: runs game-level regression tests headless.

use anaconda_regress::{find_tests, report, Runner};
use anaconda_switch::Switches;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: anaconda-regress [--program PATH] [--work DIR] [--bless] <test or folder>... [-- program args]
  Runs every test folder (games/<sha256>/tests/<name>, holding test.toml) at
  or below each path.
  --program  the program to test (default: $ANACONDA_REGRESS_PROGRAM)
  --work     the local work folder (default: $ANACONDA_WORK); expected frames
             and results go under <work>/regress/<sha256>/<name>/
  --bless    save the actual frame as expected where none exists yet
  Arguments after -- go to the program before each test's own (for example
  the local game folder). A test fails on any frame outside its tolerance and
  on any escape hatch the run counted. Exits 0 when every test passes, 1
  otherwise, 2 on a usage error.";

/// Exit status for a command line or setup the runner cannot work with.
const USAGE_ERROR: u8 = 2;

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("anaconda-regress: {e}\n\n{USAGE}");
            ExitCode::from(USAGE_ERROR)
        }
    }
}

fn run(args: Vec<String>) -> Result<ExitCode, String> {
    let switches = Switches::from_env().map_err(|e| e.to_string())?;
    let mut program = switches.text("ANACONDA_REGRESS_PROGRAM").map(PathBuf::from);
    let mut work = switches.text("ANACONDA_WORK").map(PathBuf::from);
    let mut bless = false;
    let mut paths = Vec::new();
    let mut program_args = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--program" => program = Some(PathBuf::from(val()?)),
            "--work" => work = Some(PathBuf::from(val()?)),
            "--bless" => bless = true,
            "--" => program_args.extend(it.by_ref()),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(ExitCode::SUCCESS);
            }
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let program = program.ok_or("no program: pass --program or set ANACONDA_REGRESS_PROGRAM")?;
    let work = work.ok_or("no work folder: pass --work or set ANACONDA_WORK")?;
    if paths.is_empty() {
        return Err("name at least one test or folder".into());
    }
    let tests = find_tests(&paths)?;
    if tests.is_empty() {
        return Err("no test.toml found under the given paths".into());
    }
    eprint!("{}", switches.banner());
    let runner = Runner {
        program,
        program_args,
        work,
        bless,
    };
    let mut failed = 0;
    for t in &tests {
        let o = runner.run(t);
        print!("{}", report(&o));
        if !o.passed() {
            failed += 1;
        }
    }
    println!("{} of {} tests passed", tests.len() - failed, tests.len());
    Ok(if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
