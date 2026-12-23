//! What Cargo.lock pins, read at build time for `dfd_bench_client --version-info`:
//! `KERNELS_LOCK_SOURCE` - the `source` of genomics-interval-kernels (empty when it has none - a
//! path), `DFD_LOCK_VERSION` - the version of datafusion-distributed.

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let lock = std::fs::read_to_string("Cargo.lock").unwrap_or_default();
    let field = |package: &str, field: &str| {
        lock.split("[[package]]")
            .find(|block| block.contains(&format!("\nname = \"{package}\"\n")))
            .and_then(|block| block.lines().find_map(|line| line.strip_prefix(&format!("{field} = \""))))
            .map(|rest| rest.trim_end_matches('"').to_string())
            .unwrap_or_default()
    };
    println!("cargo:rustc-env=KERNELS_LOCK_SOURCE={}", field("genomics-interval-kernels", "source"));
    println!("cargo:rustc-env=DFD_LOCK_VERSION={}", field("datafusion-distributed", "version"));
}
