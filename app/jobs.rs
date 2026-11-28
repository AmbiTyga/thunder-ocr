//! Local daemon client; all calls run on workers, never the UI thread.
use super::BackendEvent;
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Clone, Debug, Deserialize)]
pub struct Job {
    pub id: String,
    pub pdf: PathBuf,
    pub name: String,
    pub state: String,
    pub message: String,
    pub done: usize,
    pub total: usize,
    pub error: Option<String>,
}

impl Job {
    pub fn active(&self) -> bool {
        matches!(self.state.as_str(), "starting" | "running" | "stopping")
    }
}

#[derive(Deserialize)]
pub struct Update {
    pub job: Job,
    pub events: Vec<BackendEvent>,
    pub cursor: u64,
}

fn socket_path() -> PathBuf {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
                })
                .join("thunder-ocr/runtime")
        });
    base.join("thunder-ocr/daemon.sock")
}

fn request(value: Value) -> Result<Value, String> {
    let mut stream = UnixStream::connect(socket_path()).map_err(|e| {
        format!("Cannot reach the background service: {e}. See README.md for daemon startup instructions.")
    })?;
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut stream, &value).map_err(|e| e.to_string())?;
    stream.write_all(b"\n").map_err(|e| e.to_string())?;
    let mut line = String::new();
    BufReader::new(stream)
        .take(128 * 1024 * 1024)
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    let response: Value =
        serde_json::from_str(&line).map_err(|e| format!("Invalid daemon response: {e}"))?;
    if let Some(error) = response.get("error").and_then(Value::as_str) {
        return Err(error.into());
    }
    Ok(response)
}

pub fn list() -> Result<Vec<Job>, String> {
    let response = request(json!({"operation": "list"}))?;
    serde_json::from_value(response["jobs"].clone()).map_err(|e| e.to_string())
}

pub fn submit(pdf: &Path) -> Result<Job, String> {
    let response = request(json!({"operation": "submit", "pdf": pdf,
        "url": std::env::var("UOCR_URL").unwrap_or_else(|_| "http://127.0.0.1:10000".into())}))?;
    serde_json::from_value(response["job"].clone()).map_err(|e| e.to_string())
}

pub fn cancel(id: &str) -> Result<Job, String> {
    let response = request(json!({"operation": "cancel", "id": id}))?;
    serde_json::from_value(response["job"].clone()).map_err(|e| e.to_string())
}

pub fn events(id: &str, after: u64) -> Result<Update, String> {
    serde_json::from_value(request(
        json!({"operation": "events", "id": id, "after": after}),
    )?)
    .map_err(|e| e.to_string())
}
