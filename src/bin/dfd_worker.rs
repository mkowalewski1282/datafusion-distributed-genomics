//! A worker process: `dfd_worker --listen <HOST:PORT>`. Runs the tasks coordinators
//! (`dfd_bench_client`) send it, of any number of queries, until it is stopped.
//!
//! Log on stderr (level `info` unless `RUST_LOG` says otherwise): `dfd_task index=K count=N` for
//! every task, `index_build_ms=...` for every index built, `index_receive_ms=...` for every broadcast
//! index written to the file of this host.
//!
//! No authentication and no TLS: listen on the loopback interface or in a private network.
//!
//! Exit codes: 1 - the server failed, 2 - bad arguments.

use std::net::SocketAddr;

use datafusion_distributed_genomics::session::worker;
use genomics_interval_kernels::distributed::cli::{parse_flags, required};
use tonic::transport::Server;
use tracing_subscriber::EnvFilter;

const USAGE: &str = "usage: dfd_worker --listen <HOST:PORT>";

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let listen: SocketAddr = parse_flags(&args, &["--listen"], &[])
        .and_then(|flags| required(&flags, "--listen"))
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
    let served = Server::builder().add_service(worker().into_worker_server()).serve(listen).await;
    if let Err(e) = served {
        eprintln!("dfd_worker: {listen}: {e:?}");
        std::process::exit(1);
    }
}
