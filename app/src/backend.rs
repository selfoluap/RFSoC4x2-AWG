//! Connection to the board's web backend (FastAPI, backend/backend.py).
//!
//! The UI never blocks: requests run on a worker thread, a poller fetches output status and
//! log records twice a second, and the live ADC view reads the /adc/live WebSocket on its own
//! thread. Everything comes back to the UI as `Event`s.

use eframe::egui;
use serde::Deserialize;
use serde_json::Value;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub enum Cmd {
    Get(String),
    Post(String, Value),
    /// Raw int16 samples from a .npy/.bin file as a looping waveform on an output.
    LoadFile { channel: String, path: String },
    /// POST /adc/capture with these settings; the reply is raw samples.
    Capture(Value),
    /// Run in order, stopping at the first error (load, then arm).
    Chain(Vec<Cmd>),
}

pub enum Event {
    /// JSON reply to a Get/Post, tagged with its path.
    Reply(String, Value),
    /// One block of samples per input, in `channels` order.
    Capture { channels: Vec<String>, samples: Vec<Vec<i16>>, triggered: bool, rate: f64 },
    Status(Value),
    Logs { records: Vec<LogRecord>, reset: bool },
    Online(bool),
    LiveInfo(Value),
    Live(Box<LiveFrame>),
    /// The live session with this id ended (a newer one may already be running).
    LiveEnded(u64),
    Error(String),
}

#[derive(Deserialize, Clone)]
pub struct LogRecord {
    pub seq: u64,
    pub time: f64,
    pub level: String,
    pub message: String,
}

/// Header of one live frame (backend/services/live.py `LiveView.frame`); the samples follow
/// in a binary message.
#[derive(Deserialize)]
pub struct LiveHeader {
    pub seq: u64,
    pub adc: String,
    /// Inputs in the frame, one equally long block each; old backends send only `adc`.
    #[serde(default)]
    pub channels: Vec<String>,
    pub sample_rate_hz: f64,
    #[serde(default)]
    pub triggered: Option<bool>,
    #[serde(default)]
    pub trigger: Option<Value>,
    pub capture_ms: f64,
}

pub struct LiveFrame {
    pub header: LiveHeader,
    pub samples: Vec<Vec<i16>>,
}

/// Raw little-endian int16 bytes -> one block per input.
fn blocks(bytes: &[u8], inputs: usize) -> Vec<Vec<i16>> {
    let samples: Vec<i16> = bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let n = samples.len() / inputs.max(1);
    samples.chunks_exact(n.max(1)).map(<[i16]>::to_vec).collect()
}

pub struct Board {
    base: Arc<Mutex<String>>,
    commands: Sender<Cmd>,
    events_tx: Sender<Event>,
    pub events: Receiver<Event>,
    live: Option<(u64, Sender<Value>)>,
    live_sessions: u64,
    ctx: egui::Context,
}

impl Board {
    pub fn new(base: String, ctx: egui::Context) -> Self {
        let base = Arc::new(Mutex::new(base));
        let (commands, command_rx) = mpsc::channel();
        let (events_tx, events) = mpsc::channel();
        {
            let (base, events, ctx) = (base.clone(), events_tx.clone(), ctx.clone());
            std::thread::spawn(move || worker(base, command_rx, events, ctx));
        }
        {
            let (base, events, ctx) = (base.clone(), events_tx.clone(), ctx.clone());
            std::thread::spawn(move || poller(base, events, ctx));
        }
        Self { base, commands, events_tx, events, live: None, live_sessions: 0, ctx }
    }

    pub fn base(&self) -> String {
        self.base.lock().unwrap().clone()
    }

    pub fn set_base(&mut self, base: String) {
        self.live_stop();
        *self.base.lock().unwrap() = base;
    }

    pub fn send(&self, cmd: Cmd) {
        let _ = self.commands.send(cmd);
    }

    /// Stop both outputs now, on its own thread: never queued behind a slow capture or upload.
    pub fn stop_all(&self) {
        let path = "/device/stop_all";
        let (url, events, ctx) = (format!("{}{path}", self.base()), self.events_tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let reply = json(check(agent(Duration::from_secs(5)).post(&url).send_json(serde_json::json!({}))));
            let _ = events.send(reply.map(|v| Event::Reply(path.into(), v)).unwrap_or_else(Event::Error));
            ctx.request_repaint();
        });
    }

    pub fn live_running(&self) -> bool {
        self.live.is_some()
    }

    /// Open the live view with these settings (see the /adc/live docstring).
    pub fn live_start(&mut self, settings: Value) {
        self.live_stop();
        let (tx, rx) = mpsc::channel();
        let _ = tx.send(settings);
        let url = ws_url(&self.base.lock().unwrap());
        let (events, ctx) = (self.events_tx.clone(), self.ctx.clone());
        self.live_sessions += 1;
        let id = self.live_sessions;
        std::thread::spawn(move || live(id, url, rx, events, ctx));
        self.live = Some((id, tx));
    }

    pub fn live_settings(&self, settings: Value) {
        if let Some((_, tx)) = &self.live {
            let _ = tx.send(settings);
        }
    }

    /// Closing the socket stops the captures on the board.
    pub fn live_stop(&mut self) {
        self.live = None;
    }

    /// Forget the session if it is still the current one.
    pub fn live_ended(&mut self, id: u64) {
        if self.live.as_ref().is_some_and(|(current, _)| *current == id) {
            self.live = None;
        }
    }
}

/// "pynq", "pynq:8001" or "http://pynq:8001/" -> "http://pynq:8001".
pub fn normalize(url: &str) -> String {
    let url = url.trim().trim_end_matches('/');
    let url = if url.contains("://") { url.to_string() } else { format!("http://{url}") };
    let host = url.split("://").nth(1).unwrap_or("");
    if host.contains(':') { url } else { format!("{url}:8001") }
}

fn ws_url(base: &str) -> String {
    format!("{}/adc/live", base.replacen("http", "ws", 1))
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into()
}

type Reply = ureq::http::Response<ureq::Body>;

/// Turns an error status into the backend's "detail" message.
fn check(result: Result<Reply, ureq::Error>) -> Result<Reply, String> {
    let mut reply = result.map_err(|e| e.to_string())?;
    if reply.status().is_success() {
        return Ok(reply);
    }
    let text = reply.body_mut().read_to_string().unwrap_or_default();
    let detail = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| v.get("detail").map(|d| d.as_str().map_or_else(|| d.to_string(), str::to_string)))
        .unwrap_or(text);
    Err(format!("{} {detail}", reply.status().as_u16()))
}

fn json(reply: Result<Reply, String>) -> Result<Value, String> {
    reply?.body_mut().read_json().map_err(|e| e.to_string())
}

fn worker(base: Arc<Mutex<String>>, commands: Receiver<Cmd>, events: Sender<Event>, ctx: egui::Context) {
    let agent = agent(Duration::from_secs(30));
    for cmd in commands {
        run(&agent, &base, cmd, &events);
        ctx.request_repaint();
    }
}

/// Runs one command and sends its event; false after an error.
fn run(agent: &ureq::Agent, base: &Mutex<String>, cmd: Cmd, events: &Sender<Event>) -> bool {
    let url = |path: &str| format!("{}{path}", base.lock().unwrap());
    let event = match cmd {
        Cmd::Chain(cmds) => return cmds.into_iter().all(|cmd| run(agent, base, cmd, events)),
        Cmd::Get(path) => json(check(agent.get(&url(&path)).call())).map(|v| Event::Reply(path, v)),
        Cmd::Post(path, body) => json(check(agent.post(&url(&path)).send_json(&body))).map(|v| Event::Reply(path, v)),
        Cmd::LoadFile { channel, path } => crate::dsp::load_samples(&path).and_then(|samples| {
            let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            let target = format!("/device/{channel}/loop");
            let request = agent.post(&url(&target)).header("content-type", "application/octet-stream");
            json(check(request.send(&bytes[..]))).map(|v| Event::Reply(target, v))
        }),
        Cmd::Capture(body) => capture(agent, &url("/adc/capture"), &body),
    };
    let ok = event.is_ok();
    let _ = events.send(event.unwrap_or_else(Event::Error));
    ok
}

fn capture(agent: &ureq::Agent, url: &str, body: &Value) -> Result<Event, String> {
    let mut reply = check(agent.post(url).send_json(body))?;
    let header = |name: &str| reply.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string);
    let triggered = header("x-triggered").as_deref() != Some("0");
    let rate = header("x-sample-rate").and_then(|r| r.parse().ok()).unwrap_or(2.4576e9);
    let adc = body["adc"].as_str().unwrap_or("A").to_string();
    let channels: Vec<String> = header("x-channels").unwrap_or(adc).split(',').map(str::to_string).collect();
    let bytes = reply.body_mut().with_config().limit(64 << 20).read_to_vec().map_err(|e| e.to_string())?;
    let samples = blocks(&bytes, channels.len());
    Ok(Event::Capture { channels, samples, triggered, rate })
}

fn poller(base: Arc<Mutex<String>>, events: Sender<Event>, ctx: egui::Context) {
    let agent = agent(Duration::from_secs(2));
    let (mut after, mut online, mut last_base) = (0u64, None, String::new());
    loop {
        let url = base.lock().unwrap().clone();
        if url != last_base {
            (after, online, last_base) = (0, None, url.clone());
        }
        let status = json(check(agent.get(&format!("{url}/device/status")).call()));
        let ok = status.is_ok();
        if let Ok(status) = status {
            let _ = events.send(Event::Status(status));
        }
        if online != Some(ok) {
            let reset = ok;                        // a (re)started backend counts its logs from 1
            if reset {
                after = 0;
            }
            online = Some(ok);
            let _ = events.send(Event::Online(ok));
            if reset {
                let _ = events.send(Event::Logs { records: Vec::new(), reset: true });
            }
        }
        if ok {
            if let Ok(reply) = json(check(agent.get(&format!("{url}/logs?after={after}")).call())) {
                let records: Vec<LogRecord> =
                    serde_json::from_value(reply["records"].clone()).unwrap_or_default();
                if let Some(last) = records.last() {
                    after = last.seq;
                    let _ = events.send(Event::Logs { records, reset: false });
                }
            }
        }
        ctx.request_repaint();
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn live(id: u64, url: String, settings: Receiver<Value>, events: Sender<Event>, ctx: egui::Context) {
    use tungstenite::{Message, stream::MaybeTlsStream};
    let end = |message: Option<String>| {
        if let Some(message) = message {
            let _ = events.send(Event::Error(message));
        }
        let _ = events.send(Event::LiveEnded(id));
        ctx.request_repaint();
    };
    let mut socket = match tungstenite::connect(url.as_str()) {
        Ok((socket, _)) => socket,
        Err(e) => return end(Some(format!("live view: cannot connect to {url}: {e}"))),
    };
    if let MaybeTlsStream::Plain(stream) = socket.get_mut() {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    }
    let mut header: Option<LiveHeader> = None;
    loop {
        loop {
            match settings.try_recv() {
                Ok(update) => {
                    if socket.send(Message::text(update.to_string())).is_err() {
                        return end(Some("live view: connection lost".into()));
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    let _ = socket.close(None);
                    let _ = socket.flush();
                    return end(None);
                }
            }
        }
        match socket.read() {
            Ok(Message::Text(text)) => {
                let Ok(message) = serde_json::from_str::<Value>(text.as_str()) else { continue };
                let event = match message["type"].as_str() {
                    Some("frame") => match serde_json::from_value::<LiveHeader>(message) {
                        Ok(h) => {
                            header = Some(h);
                            continue;
                        }
                        Err(e) => Event::Error(format!("live view: bad frame: {e}")),
                    },
                    Some("info") => Event::LiveInfo(message),
                    Some("error") => Event::Error(format!("live view: {}", message["message"])),
                    _ => continue,
                };
                let _ = events.send(event);
                ctx.request_repaint();
            }
            Ok(Message::Binary(bytes)) => {
                if let Some(mut header) = header.take() {
                    if header.channels.is_empty() {
                        header.channels = vec![header.adc.clone()];
                    }
                    let samples = blocks(&bytes, header.channels.len());
                    let _ = events.send(Event::Live(Box::new(LiveFrame { header, samples })));
                    ctx.request_repaint();
                }
            }
            Ok(Message::Close(_)) => return end(Some("live view closed by the board".into())),
            Ok(_) => {}
            Err(tungstenite::Error::Io(e))
                if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(e) => return end(Some(format!("live view: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls() {
        assert_eq!(normalize("pynq"), "http://pynq:8001");
        assert_eq!(normalize(" http://10.0.0.5:8080/ "), "http://10.0.0.5:8080");
        assert_eq!(ws_url("http://pynq:8001"), "ws://pynq:8001/adc/live");
    }

    /// Stop all reaches the board while the request queue is stuck on a request that never ends.
    #[test]
    fn stop_all_skips_the_queue() {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (seen_tx, seen) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let seen_tx = seen_tx.clone();
                std::thread::spawn(move || {
                    let mut line = String::new();
                    BufReader::new(&stream).read_line(&mut line).unwrap();
                    let _ = seen_tx.send(line.clone());
                    if line.starts_with("GET /slow") {
                        std::thread::sleep(Duration::from_secs(60));     // a capture waiting for its trigger
                    }
                    let _ = (&stream).write_all(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}");
                });
            }
        });
        let board = Board::new(base, egui::Context::default());
        board.send(Cmd::Get("/slow".into()));
        board.send(Cmd::Post("/device/stop_all".into(), serde_json::json!({})));   // the old way: stuck behind /slow
        std::thread::sleep(Duration::from_millis(200));
        board.stop_all();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let mut posts = 0;
        while std::time::Instant::now() < deadline && posts == 0 {
            if let Ok(line) = seen.recv_timeout(Duration::from_millis(100)) {
                posts += line.starts_with("POST /device/stop_all") as u32;
            }
        }
        assert_eq!(posts, 1, "stop_all must not wait for the queued request");
    }

    /// A chain stops at the first error: a failed load must not arm the old waveform.
    #[test]
    fn chain_stops_at_the_first_error() {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (seen_tx, seen) = mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).unwrap();
                let _ = seen_tx.send(line.clone());
                let reply: &[u8] = if line.contains("/load") {
                    b"HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: 17\r\n\r\n{\"detail\":\"nope\"}"
                } else {
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}"
                };
                let _ = (&stream).write_all(reply);
            }
        });
        let board = Board::new(base, egui::Context::default());
        board.send(Cmd::Chain(vec![
            Cmd::Post("/load".into(), serde_json::json!({})),
            Cmd::Post("/arm".into(), serde_json::json!({})),
        ]));
        let error = loop {
            match board.events.recv_timeout(Duration::from_secs(3)).expect("an event") {
                Event::Error(e) => break e,
                _ => continue, // poller events
            }
        };
        assert_eq!(error, "400 nope");
        std::thread::sleep(Duration::from_millis(200));
        assert!(seen.try_iter().all(|line| !line.contains("/arm")), "arm sent after a failed load");
    }

    #[test]
    fn parses_a_live_header() {
        let header: LiveHeader = serde_json::from_str(
            r#"{"type":"frame","seq":3,"adc":"A","samples":16384,"sample_rate_hz":2457600000.0,
            "triggered":null,"trigger":null,"capture_ms":4.2}"#,
        )
        .unwrap();
        assert_eq!((header.seq, header.adc.as_str()), (3, "A"));
        assert!(header.triggered.is_none() && header.trigger.is_none() && header.channels.is_empty());
        assert_eq!(blocks(&[1, 0, 2, 0, 3, 0, 4, 0], 2), vec![vec![1, 2], vec![3, 4]]);
    }
}
