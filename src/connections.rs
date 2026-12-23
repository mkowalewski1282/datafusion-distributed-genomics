//! The connections of the client to its workers: one per worker, shared by the tasks it runs.
//!
//! The connections datafusion-distributed makes by itself have the default flow control of hyper: 5 MB
//! in flight per connection, 2 MB per stream, a stream being the output of one task. Merge reads the
//! partial results of its tasks in the order of their rows, and the client stops reading a task whose
//! buffer (`worker_connection_buffer_budget_bytes`) is full. Three such tasks hold the whole window of
//! their connection, and a fourth one, whose rows merge is waiting for, cannot send them: the query never
//! ends. Here the window of a connection has room for every task of its worker.

use async_trait::async_trait;
use datafusion::common::{DataFusionError, Result, exec_datafusion_err};
use datafusion_distributed::{ChannelResolver, WorkerChannel, grpc};
use tokio::sync::OnceCell;
use tonic::transport::{Channel, Endpoint};
use url::Url;

/// The window of one stream, and the smallest one of a connection: the defaults of hyper.
const STREAM_WINDOW: u32 = 2 * 1024 * 1024;
const MIN_CONNECTION_WINDOW: u32 = 5 * 1024 * 1024;

pub struct Connections {
    /// A connection is made when its worker gets its first task.
    workers: Vec<(Url, OnceCell<Channel>)>,
    window: u32,
}

impl Connections {
    /// Connections to `workers` for a stage of `tasks` tasks (task k on worker `k mod P`).
    pub fn new(workers: &[Url], tasks: usize) -> Self {
        Self {
            workers: workers.iter().map(|url| (url.clone(), OnceCell::new())).collect(),
            window: connection_window(tasks.div_ceil(workers.len().max(1))),
        }
    }
}

/// The window of a connection that carries the output of `tasks` tasks (HTTP/2 allows 2^31 - 1).
fn connection_window(tasks: usize) -> u32 {
    let streams = u32::try_from(tasks).unwrap_or(u32::MAX).saturating_mul(STREAM_WINDOW);
    streams.clamp(MIN_CONNECTION_WINDOW, i32::MAX as u32)
}

#[async_trait]
impl ChannelResolver for Connections {
    async fn get_worker_client_for_url(&self, url: &Url) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        let (_, connection) = self
            .workers
            .iter()
            .find(|(worker, _)| worker == url)
            .ok_or_else(|| exec_datafusion_err!("{url} is not one of the workers"))?;
        let error = |e: tonic::transport::Error| exec_datafusion_err!("error connecting to the worker on {url}: {e:?}");
        let channel = connection
            .get_or_try_init(|| async {
                Endpoint::from_shared(url.to_string())?
                    .initial_stream_window_size(STREAM_WINDOW)
                    .initial_connection_window_size(self.window)
                    .connect()
                    .await
            })
            .await
            .map_err(error)?;
        Ok(grpc::create_worker_client(grpc::BoxCloneSyncChannel::new(channel.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_has_room_for_the_streams_of_its_tasks() {
        // Up to two tasks per worker, as in the benchmark: the default window.
        assert_eq!([0, 1, 2].map(connection_window), [MIN_CONNECTION_WINDOW; 3]);
        assert_eq!(connection_window(4), 4 * STREAM_WINDOW);
        assert_eq!(connection_window(1_000_000), i32::MAX as u32);
    }
}
