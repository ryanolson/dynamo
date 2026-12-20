// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Mocker and its sidecar share no reader state. Each progress
//! request joins the source's admission order behind the native events.

use dynamo_mocker::services::zmq_events::{ObservedWriter, WriterObservation};
use gdl::{Build, Error, Result};
use gdl_cache::Observation;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio::time::Instant;

use crate::{node_error, transfer::Mirror};

/// Worker-local progress shared by one Mocker and its Sidecar.
#[derive(Default, gdl::Node)]
pub struct WriterProgress(OnceLock<Arc<Mirror>>);

impl Build for WriterProgress {
    type Config = Settings;
    type Metrics = ();
    async fn build(_: Settings, _: ()) -> Result<Self> {
        Ok(Self::default())
    }
}

impl gdl::Resource for WriterProgress {}

impl WriterProgress {
    pub(super) fn attach(&self, mirror: Arc<Mirror>) -> Result<()> {
        self.0
            .set(mirror)
            .map_err(|_| Error::node("duplicate KV writer"))
    }
    pub(super) fn mirror(&self) -> Result<Arc<Mirror>> {
        self.0
            .get()
            .cloned()
            .ok_or_else(|| Error::node("no local KV writer"))
    }
}

/// The local writer owns the progress queue.
#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {}

pub(super) struct Progress {
    sender: mpsc::Sender<Barrier>,
    reader: Mutex<Option<mpsc::Receiver<Barrier>>>,
}

impl Default for Progress {
    fn default() -> Self {
        let (sender, reader) = mpsc::channel(8);
        Self {
            sender,
            reader: Mutex::new(Some(reader)),
        }
    }
}

impl Progress {
    pub fn take(&self) -> Result<mpsc::Receiver<Barrier>> {
        self.reader
            .lock()
            .map_err(node_error)?
            .take()
            .ok_or_else(|| Error::node("progress reader already attached"))
    }

    pub fn submit(
        &self,
        writer: &ObservedWriter,
        ack: Option<oneshot::Sender<Observation>>,
    ) -> Result<()> {
        let slot = self.sender.try_reserve().map_err(node_error)?;
        let until = Instant::now() + Duration::from_secs(2);
        let read = writer.observe().map_err(node_error)?;
        slot.send(Barrier { until, read, ack });
        Ok(())
    }
}

pub(super) struct Barrier {
    until: Instant,
    read: oneshot::Receiver<WriterObservation>,
    ack: Option<oneshot::Sender<Observation>>,
}

impl Barrier {
    pub async fn receive(self) -> Pending {
        let source = tokio::time::timeout_at(self.until, self.read)
            .await
            .ok()
            .and_then(|reply| reply.ok());
        Pending {
            until: self.until,
            source,
            ack: self.ack,
        }
    }
}

pub(super) struct Pending {
    pub until: Instant,
    pub source: Option<WriterObservation>,
    pub ack: Option<oneshot::Sender<Observation>>,
}
