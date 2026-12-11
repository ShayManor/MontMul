#[test]
fn bench_cpu_prints_one_result_line() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["bench", "--backend", "cpu", "--bits", "1000", "--slots", "2", "--steps", "20"])
        .output().unwrap();
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success());
    assert!(s.contains("backend=cpu") && s.contains("L=64") && s.contains("bitsteps_per_s="));
}
#[test]
fn prp_t802_is_prp() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--index", "802", "--backend", "cpu"]).output().unwrap();
    assert!(String::from_utf8(out.stdout).unwrap().contains("prp=true"));
}
#[test]
fn bad_options_are_rejected() {
    for args in [
        &["score", "--backend", "cpu", "--slot", "8"][..],
        &["score", "--backend", "cpu", "--label", "--ncu"],
        &["score", "--backend", "cpu", "--bare"],
        &["bench", "--backend", "cpu", "--bits", "1000", "--bits", "2000", "--slots", "1", "--steps", "20"],
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_montmul")).args(args).output().unwrap();
        assert!(!out.status.success(), "{args:?} was accepted");
    }
}
#[test]
fn score_appends_to_csv() {
    let path = std::env::temp_dir().join(format!("montmul-score-{}.csv", std::process::id()));
    let _ = std::fs::remove_file(&path);
    for _ in 0..2 {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
            .args(["score", "--backend", "gmp", "--slots", "1", "--csv", path.to_str().unwrap()])
            .output().unwrap();
        assert!(out.status.success());
    }
    let csv = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 3, "{csv}");
    assert!(lines[0].starts_with("timestamp,label,device") && lines[1].contains(",gmp,1,"));
}

#[test]
fn prp_fibonacci_montgomery_strong_and_guardrails() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--seq", "fibonacci", "--index", "569", "--engine", "montgomery", "--strong", "--gerbicz-li", "100,2", "--backend", "cpu"])
        .output()
        .unwrap();
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(s.contains("F(569)") && s.contains("engine=montgomery") && s.contains("prp=true") && s.contains("gl_retries=0"), "{s}");

    // Tribonacci MUST reject `--engine lbsf`.
    let bad_trib = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--seq", "tribonacci", "--index", "802", "--engine", "lbsf", "--backend", "cpu"])
        .output()
        .unwrap();
    assert!(!bad_trib.status.success());

    // Generic `score` MUST reject non-default --ring / --radix instead of silently ignoring them.
    for args in [
        &["score", "--backend", "cpu", "--slots", "1", "--ring", "shoup4x31"][..],
        &["score", "--backend", "cpu", "--slots", "1", "--radix", "mixed"][..],
    ] {
        let bad = std::process::Command::new(env!("CARGO_BIN_EXE_montmul")).args(args).output().unwrap();
        assert!(!bad.status.success(), "{args:?} unexpectedly succeeded");
    }
}

#[cfg(feature = "lbsf")]
#[test]
fn prp_lbsf_fibonacci_and_lucas_cli() {
    let out_f = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--seq", "fibonacci", "--index", "569", "--engine", "lbsf", "--strong", "--gerbicz-li", "100,2", "--backend", "cpu"])
        .output()
        .unwrap();
    let sf = String::from_utf8(out_f.stdout).unwrap();
    assert!(out_f.status.success(), "stderr: {}", String::from_utf8_lossy(&out_f.stderr));
    assert!(sf.contains("F(569)") && sf.contains("engine=lbsf") && sf.contains("prp=true"), "{sf}");

    let out_l = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--seq", "lucas", "--index", "353", "--engine", "lbsf", "--strong", "--backend", "cpu"])
        .output()
        .unwrap();
    let sl = String::from_utf8(out_l.stdout).unwrap();
    assert!(out_l.status.success(), "stderr: {}", String::from_utf8_lossy(&out_l.stderr));
    assert!(sl.contains("L(353)") && sl.contains("engine=lbsf") && sl.contains("prp=true"), "{sl}");

    let out_lc = std::process::Command::new(env!("CARGO_BIN_EXE_montmul"))
        .args(["prp", "--seq", "lucas", "--index", "997", "--engine", "lbsf", "--strong", "--backend", "cpu"])
        .output()
        .unwrap();
    let slc = String::from_utf8(out_lc.stdout).unwrap();
    assert!(out_lc.status.success());
    assert!(slc.contains("L(997)") && slc.contains("prp=false"), "{slc}");
}
