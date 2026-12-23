//! A worker process: `dfd_worker --listen <HOST:PORT> [--host <NAME>]`. Runs the tasks coordinators
//! (`dfd_bench_client`) send it, of any number of queries, until it is stopped.
//!
//! In index mode `broadcast` the workers of one host share one received copy of the index. `--host` gives
//! this worker a host name: workers with different names on one machine keep a copy each, as the hosts of
//! a cluster do.
//!
//! Log on stderr (level `info` unless `RUST_LOG` says otherwise): `dfd_task index=K count=N` for
//! every task, `index_build_ms=...` for every index built, `index_receive_ms=...` for every broadcast
//! index written to the file of this host.
//!
//! No authentication and no TLS: listen on the loopback interface or in a private network.
//!
//! Exit codes: 1 - the server failed, 2 - bad arguments.

use std::net::SocketAddr;

use datafusion_distributed_genomics::broadcast::check_host_name;
use datafusion_distributed_genomics::session::{worker, worker_on_host};
use genomics_interval_kernels::distributed::cli::{optional, parse_flags, required};
use tonic::transport::Server;
use tracing_subscriber::EnvFilter;

const USAGE: &str = "usage: dfd_worker --listen <HOST:PORT> [--host <NAME>]";

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (listen, host): (SocketAddr, Option<String>) = parse_flags(&args, &["--listen", "--host"], &[])
        .and_then(|flags| {
            let host = optional(&flags, "--host")?.map(check_host_name).transpose()?;
            Ok((required(&flags, "--listen")?, host))
        })
        .unwrap_or_else(|e| {
            eprintln!("error: {e}\n{USAGE}");
            std::process::exit(2);
        });
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
    tracing::info!("dfd_worker listening on {listen}");
    let worker = host.map_or_else(worker, worker_on_host);
    let served = Server::builder().add_service(worker.into_worker_server()).serve(listen).await;
    if let Err(e) = served {
        eprintln!("dfd_worker: {listen}: {e:?}");
        std::process::exit(1);
    }
}
