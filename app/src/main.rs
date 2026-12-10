//! RFSoC Lab: desktop app for the RFSoC 4x2 AWG board, talking to its web backend.
//!
//! Usage: rfsoc-lab [board address]   (default http://pynq:8001, or $RFSOC_URL)

mod backend;
mod dsp;

use backend::{Board, Cmd, Event, LogRecord, normalize};
use eframe::egui::{self, Color32, CornerRadius, RichText, Stroke};
use egui_plot::{HLine, HoverPosition, Legend, Line, Plot, PlotImage, PlotPoint, PlotUi};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

// Light theme after Hallmark's "cobalt" material: one paper, hairline rules, tinted wells,
// ink for primary actions, colour only for data and state.
const PAPER: Color32 = Color32::from_rgb(248, 251, 254);
const WELL: Color32 = Color32::from_rgb(239, 243, 248);
const WELL2: Color32 = Color32::from_rgb(227, 232, 239);
const RULE: Color32 = Color32::from_rgb(218, 222, 228);
const RULE2: Color32 = Color32::from_rgb(194, 200, 207);
const INK: Color32 = Color32::from_rgb(17, 24, 37);
const MUTED: Color32 = Color32::from_rgb(93, 100, 110);
const WASH: Color32 = Color32::from_rgb(227, 240, 255);
const BLUE: Color32 = Color32::from_rgb(4, 98, 211);
const ORANGE: Color32 = Color32::from_rgb(211, 95, 0);
const TEAL: Color32 = Color32::from_rgb(20, 147, 141);
const VIOLET: Color32 = Color32::from_rgb(125, 95, 173);
const GREEN: Color32 = Color32::from_rgb(41, 134, 70);
const AMBER: Color32 = Color32::from_rgb(166, 106, 0);
const RED: Color32 = Color32::from_rgb(201, 48, 41);

/// Firmware channel, connector label and colour, as measured in the loopback tests (dac2 arrives
/// on ADC A, so DAC A and ADC A share a colour).
const OUTPUTS: [(&str, &str, Color32); 2] = [("dac2", "DAC A", BLUE), ("dac0", "DAC B", ORANGE)];
const INPUTS: [(&str, Color32); 4] = [("A", BLUE), ("B", ORANGE), ("C", TEAL), ("D", VIOLET)];
const DAC_RATE: f64 = 9.8304e9;
/// Ramp generator clock: frequencies update at most once per 32 DAC samples.
const RAMP_CLOCK: f64 = DAC_RATE / 32.0;
const CODES: f64 = 32767.0;

fn main() -> eframe::Result {
    let url = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("RFSOC_URL").ok())
        .unwrap_or_else(|| "http://pynq:8001".into());
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 860.0]).with_title("RFSoC Lab"),
        ..Default::default()
    };
    eframe::run_native(
        "RFSoC Lab",
        options,
        Box::new(move |cc| {
            style(&cc.egui_ctx);
            Ok(Box::new(App::new(normalize(&url), cc.egui_ctx.clone())))
        }),
    )
}

fn style(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Light);
    let mut v = egui::Visuals::light();
    v.panel_fill = PAPER;
    v.window_fill = PAPER;
    v.extreme_bg_color = Color32::WHITE; // plots and text fields
    v.faint_bg_color = WELL;
    v.selection.bg_fill = WASH;
    v.selection.stroke = Stroke::new(1.0, BLUE);
    v.hyperlink_color = BLUE;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, RULE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, INK);
    v.widgets.inactive.weak_bg_fill = WELL2;
    v.widgets.inactive.bg_fill = WELL2;
    v.widgets.inactive.bg_stroke = Stroke::NONE;
    v.widgets.hovered.weak_bg_fill = RULE;
    v.widgets.hovered.bg_fill = RULE;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, RULE2);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, INK);
    v.widgets.active.weak_bg_fill = RULE2;
    v.widgets.active.bg_fill = RULE2;
    v.widgets.active.fg_stroke = Stroke::new(1.0, INK);
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = CornerRadius::same(6);
    }
    ctx.set_visuals_of(egui::Theme::Light, v);
    ctx.style_mut_of(egui::Theme::Light, |s| {
        use egui::{FontId, TextStyle};
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(12.0, 6.0);
        s.spacing.interact_size.y = 28.0;
        for (text, size) in [(TextStyle::Body, 14.0), (TextStyle::Button, 14.0), (TextStyle::Small, 12.0), (TextStyle::Heading, 20.0)] {
            s.text_styles.insert(text, FontId::proportional(size));
        }
        s.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.0));
    });
}

#[derive(PartialEq, Clone, Copy)]
enum View {
    Scope,
    Generator,
    Device,
    Log,
}

#[derive(PartialEq, Clone, Copy)]
enum Display {
    Time,
    Spectrum,
    Spectrogram,
}

// ------------------------------------------------------------------------------ generator settings
#[derive(PartialEq, Clone, Copy, Serialize, Deserialize)]
enum Mode {
    Sine,
    /// One serrodyne line.
    Ramp,
    /// Up to four lines sharing each gating period.
    Ramps,
    File,
}

/// What a chirp does when it reaches its final frequencies.
#[derive(PartialEq, Clone, Copy, Serialize, Deserialize)]
enum After {
    Stop,
    Hold,
    /// Hold for `hold_ms`, then chirp again, until stopped.
    Repeat,
}

#[derive(PartialEq, Clone, Copy, Serialize, Deserialize)]
enum Start {
    Immediate,
    Button,
    Pmod,
}

#[derive(PartialEq, Clone, Serialize, Deserialize)]
struct RampLine {
    on: bool,
    mhz: f64,
    share: f64,
    /// Percent of full scale.
    amp: f64,
}

/// One output's settings, as edited; also what was last started, to show unsent edits.
#[derive(PartialEq, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Gen {
    mode: Mode,
    sine_mhz: f64,
    sine_amp: f64,
    file: String,
    /// Line 1 is also the single ramp.
    lines: Vec<RampLine>,
    period: u32,
    chirp: bool,
    chirp_mhz: f64,
    chirp_ms: f64,
    steps: bool,
    step_us: f64,
    after: After,
    hold_ms: f64,
    run_in: bool,
    start: Start,
}

impl Default for Gen {
    fn default() -> Self {
        let line = |on, mhz, share| RampLine { on, mhz, share, amp: 91.6 };
        Self {
            mode: Mode::Sine,
            sine_mhz: 250.0,
            sine_amp: 50.0,
            file: String::new(),
            lines: vec![line(true, -1330.0, 1.0), line(true, 0.0, 5.0), line(true, 870.0, 3.0), line(false, 0.0, 1.0)],
            period: 1952,
            chirp: false,
            chirp_mhz: 604.3,
            chirp_ms: 4.003,
            steps: false,
            step_us: 33.4,
            after: After::Hold,
            hold_ms: 1.0,
            run_in: false,
            start: Start::Immediate,
        }
    }
}

impl Gen {
    fn ramp_lines(&self) -> Vec<&RampLine> {
        match self.mode {
            Mode::Ramp => self.lines.iter().take(1).collect(),
            _ => self.lines.iter().filter(|l| l.on).collect(),
        }
    }

    fn ramp_params(&self) -> Value {
        let single = self.mode == Mode::Ramp;
        let lines: Vec<Value> = self
            .ramp_lines()
            .iter()
            .map(|l| json!({"freq_hz": l.mhz * 1e6, "share": if single { 1.0 } else { l.share }, "amplitude": codes(l.amp)}))
            .collect();
        let end = match (self.chirp, self.after) {
            (false, _) | (true, After::Hold) => "hold",
            (true, After::Stop) => "stop",
            (true, After::Repeat) if self.hold_ms > 0.0 => "repeat",
            (true, After::Repeat) => "loop",
        };
        let mut params = json!({
            "lines": lines,
            "period_samples": self.period,
            "sweep_hz": if self.chirp { self.chirp_mhz * 1e6 } else { 0.0 },
            "sweep_s": if self.chirp { json!(self.chirp_ms * 1e-3) } else { Value::Null },
            "step_s": if self.chirp && self.steps { json!(self.step_us * 1e-6) } else { Value::Null },
            "end": end,
            "run_in": self.run_in,
        });
        if end == "repeat" {
            params["hold_s"] = json!(self.hold_ms * 1e-3);
        }
        params
    }

    /// The request that loads these settings onto `channel` (output off until armed).
    fn load(&self, channel: &str) -> Cmd {
        match self.mode {
            Mode::Sine => Cmd::Post("/waveform/simple/load".into(), json!({
                "channels": [channel], "waveform_type": "sine", "freq_mhz": self.sine_mhz,
                "amp": codes(self.sine_amp).max(1), "duty_cycle": 0.5,
            })),
            Mode::File => Cmd::LoadFile { channel: channel.into(), path: self.file.trim().into() },
            Mode::Ramp | Mode::Ramps => Cmd::Post(format!("/device/{channel}/ramp"), self.ramp_params()),
        }
    }

    fn arm(&self, channel: &str) -> Cmd {
        let trigger = match self.start {
            Start::Immediate => "immediate",
            Start::Button => "software",
            Start::Pmod => "external",
        };
        Cmd::Post(format!("/device/{channel}/arm"), json!({"trigger": trigger}))
    }

    fn summary(&self) -> String {
        let lines = self.ramp_lines();
        let what = match self.mode {
            Mode::Sine => return format!("Sine {}, {:.0} %", si(self.sine_mhz * 1e6, "Hz"), self.sine_amp),
            Mode::File => return format!("File {}", self.file.rsplit('/').next().unwrap_or("")),
            Mode::Ramp => format!("Ramp {}", si(self.lines[0].mhz * 1e6, "Hz")),
            Mode::Ramps => format!("{} ramps", lines.len()),
        };
        if !self.chirp {
            return what;
        }
        let after = match self.after {
            After::Stop => "then stop".into(),
            After::Hold => "then hold".into(),
            After::Repeat => format!("hold {}, repeat", si(self.hold_ms * 1e-3, "s")),
        };
        format!("{what}, chirp {:+} MHz in {}, {after}", self.chirp_mhz, si(self.chirp_ms * 1e-3, "s"))
    }

    /// Frequency over time of each line (seconds, Hz) for the preview, and its caption.
    fn timeline(&self) -> (Vec<Vec<[f64; 2]>>, String) {
        let sweep_clocks = (self.chirp_ms * 1e-3 * RAMP_CLOCK).round().max(1.0);
        let step_clocks = if self.steps { (self.step_us * 1e-6 * RAMP_CLOCK).round().max(1.0) } else { 1.0 };
        let updates = ((sweep_clocks - 1.0) / step_clocks).floor();
        let sweep_s = sweep_clocks / RAMP_CLOCK;
        let hold_s = match self.after {
            After::Repeat => self.hold_ms * 1e-3,
            After::Hold => sweep_s * 0.25, // holds until stopped: show a little of it
            After::Stop => 0.0,
        };
        let cycles = if self.after == After::Repeat { 2 } else { 1 };
        let staircase = self.steps && updates < 2000.0;
        let lines = self
            .ramp_lines()
            .iter()
            .map(|l| {
                let (f0, span) = (l.mhz * 1e6, self.chirp_mhz * 1e6);
                let mut pts = Vec::new();
                for c in 0..cycles {
                    let t0 = c as f64 * (sweep_s + hold_s);
                    if staircase {
                        for i in 0..=updates as u64 {
                            let f = f0 + if updates > 0.0 { span * i as f64 / updates } else { 0.0 };
                            let t = |k: f64| t0 + (k * step_clocks).min(sweep_clocks) / RAMP_CLOCK;
                            pts.extend([[t(i as f64), f], [t(i as f64 + 1.0), f]]);
                        }
                    } else {
                        pts.extend([[t0, f0], [t0 + sweep_s, f0 + span]]);
                    }
                    if hold_s > 0.0 {
                        pts.push([t0 + sweep_s + hold_s, f0 + span]);
                    }
                }
                pts
            })
            .collect();
        let steps = if self.steps { format!("{} steps of {}", updates + 1.0, si(step_clocks / RAMP_CLOCK, "s")) } else { "continuous".into() };
        let cycle = if self.after == After::Repeat { format!(" · repeats every {}", si(sweep_s + hold_s, "s")) } else { String::new() };
        (lines, format!("{steps}{cycle}"))
    }
}

fn codes(percent: f64) -> u32 {
    (percent.clamp(0.0, 100.0) / 100.0 * CODES).round() as u32
}

// ------------------------------------------------------------------------------ app state
/// The record on screen, a live frame or a single capture, and what the app computed from it.
struct Capture {
    /// One per input recorded, all starting on the same sample.
    traces: Vec<Trace>,
    rate: f64,
    triggered: Option<bool>,
    /// Frame number and capture time on the board, for live frames.
    live: Option<(u64, f64)>,
    nfft: usize,
    averaged: u32,
    /// Of the first trace, built when the spectrogram is first shown.
    spectrogram: Option<egui::TextureHandle>,
}

struct Trace {
    input: String,
    samples: Vec<i16>,
    /// Power spectrum (full scale = 1), averaged over `averaged` live frames.
    power: Vec<f64>,
    hold: Option<Vec<f64>>,
    readout: dsp::Readout,
}

/// Plot colour of ADC input "A".."D".
fn input_color(input: &str) -> Color32 {
    INPUTS.iter().find(|(n, _)| *n == input).map_or(MUTED, |(_, c)| *c)
}

struct AnalogTrigger {
    adc: &'static str,
    mode: &'static str,
    /// Percent of full scale; signed in the edge modes.
    level: f64,
    release_ns: f64,
    enabled: bool,
}

struct App {
    board: Board,
    url: String,
    online: bool,
    view: View,
    info: Option<Value>,
    outputs: Vec<Value>,
    logs: Vec<LogRecord>,
    /// Requests sent from this app, as Python.
    commands: Vec<String>,
    show_commands: bool,
    note: Option<(String, Instant)>,
    /// Kept until cleared.
    errors: Vec<String>,
    // scope
    adc: &'static str,
    display: Display,
    samples: u32,
    capacity: u32,
    /// Samples per input when recording all inputs at once; 0 when the bitstream cannot.
    all_capacity: u32,
    nfft: usize,
    averaging: u32,
    fps: f64,
    analog_live: bool,
    max_hold: bool,
    cap_trigger: &'static str,
    cap_delay_us: f64,
    cap_timeout_s: f64,
    cap_auto: bool,
    cap_fire: bool,
    capture: Option<Capture>,
    fit: bool,
    trig: AnalogTrigger,
    trig_status: Option<Value>,
    // generator: index into OUTPUTS
    edit: usize,
    gens: [Gen; 2],
    /// Started but not yet armed on the board, and running on the board.
    sent: [Option<Gen>; 2],
    loaded: [Option<Gen>; 2],
    presets: BTreeMap<String, [Gen; 2]>,
    preset_name: String,
    // device
    clock: &'static str,
    mts: Option<Value>,
}

impl App {
    fn new(url: String, ctx: egui::Context) -> Self {
        let board = Board::new(url.clone(), ctx);
        board.send(Cmd::Get("/device/info".into()));
        board.send(Cmd::Get("/adc/trigger".into()));
        let mut gen_b = Gen::default();
        gen_b.mode = Mode::Ramps;
        Self {
            board,
            url,
            online: false,
            view: View::Scope,
            info: None,
            outputs: Vec::new(),
            logs: Vec::new(),
            commands: Vec::new(),
            show_commands: false,
            note: None,
            errors: Vec::new(),
            adc: "A",
            display: Display::Time,
            samples: 65536,
            capacity: 262144,
            all_capacity: 0,
            nfft: 4096,
            averaging: 4,
            fps: 15.0,
            analog_live: false,
            max_hold: false,
            cap_trigger: "software",
            cap_delay_us: 0.0,
            cap_timeout_s: 1.0,
            cap_auto: true,
            cap_fire: false,
            capture: None,
            fit: false,
            trig: AnalogTrigger { adc: "A", mode: "envelope", level: 6.1, release_ns: 100.0, enabled: true },
            trig_status: None,
            edit: 0,
            gens: [Gen::default(), gen_b],
            sent: [None, None],
            loaded: [None, None],
            presets: read_presets().unwrap_or_default(),
            preset_name: String::new(),
            clock: "internal",
            mts: None,
        }
    }

    /// Every request from the UI goes through here, so the command log is complete.
    fn send(&mut self, cmd: Cmd) {
        self.commands.push(python(&cmd));
        self.board.send(cmd);
    }

    fn stop_all(&mut self) {
        self.commands.push("requests.post(URL + \"/device/stop_all\").json()".into());
        self.board.stop_all();
    }

    fn say(&mut self, text: impl Into<String>) {
        self.note = Some((text.into(), Instant::now()));
    }

    fn output(&self, channel: &str) -> Option<&Value> {
        self.outputs.iter().find(|o| o["channel"] == channel)
    }

    fn capability(&self, name: &str) -> bool {
        self.info.as_ref().is_some_and(|i| i["capabilities"][name].as_bool() == Some(true))
    }

    /// Longest record for the input selection.
    fn record_capacity(&self) -> u32 {
        match (self.adc, self.all_capacity) {
            // the All button shows from /device/info, before the live connection has sent the
            // capacities: the four inputs share the one buffer
            ("all", 0) => self.capacity / 4,
            ("all", n) => n,
            _ => self.capacity,
        }
    }

    fn live_settings(&self) -> Value {
        json!({"adc": self.adc, "samples": self.samples, "fps": self.fps,
               "trigger": if self.analog_live { "analog" } else { "free" }, "running": true})
    }

    /// Load output `i`'s settings and arm it; the arm only goes out if the load worked.
    fn start(&mut self, i: usize) {
        let channel = OUTPUTS[i].0;
        let form = self.gens[i].clone();
        self.send(Cmd::Chain(vec![form.load(channel), form.arm(channel)]));
        self.sent[i] = Some(form);
    }

    fn single(&mut self) {
        self.board.live_stop();
        self.send(Cmd::Capture(json!({
            "adc": self.adc, "samples": self.samples, "trigger": self.cap_trigger,
            "delay_s": self.cap_delay_us * 1e-6, "timeout_s": self.cap_timeout_s,
            "auto": self.cap_auto, "fire": self.cap_fire && self.cap_trigger.starts_with("dac"),
        })));
    }

    fn apply_trigger(&mut self) {
        let level = (self.trig.level / 100.0 * CODES).round() as i32;
        self.send(Cmd::Post("/adc/trigger".into(), json!({
            "adc": self.trig.adc, "mode": self.trig.mode,
            "threshold": if self.trig.mode == "envelope" { level.max(1) } else { level },
            "release_ns": self.trig.release_ns, "enabled": self.trig.enabled,
        })));
    }

    /// Show a new record. `accumulate`: a live frame that joins the running average and max
    /// hold of the previous one; otherwise both start over from this record.
    fn set_record(&mut self, inputs: Vec<(String, Vec<i16>)>, rate: f64, triggered: Option<bool>, live: Option<(u64, f64)>, accumulate: bool) {
        let nfft = dsp::fit_nfft(self.nfft, inputs.first().map_or(0, |(_, s)| s.len()));
        let previous = self.capture.take().filter(|c| {
            let same: Vec<&str> = c.traces.iter().map(|t| t.input.as_str()).collect();
            accumulate && live.is_some() && c.live.is_some() && c.nfft == nfft && same == inputs.iter().map(|(i, _)| i.as_str()).collect::<Vec<_>>()
        });
        let averaged = previous.as_ref().map_or(1, |c| (c.averaged + 1).min(self.averaging));
        let mut old = previous.map(|c| c.traces).unwrap_or_default().into_iter();
        let traces = inputs
            .into_iter()
            .map(|(input, samples)| {
                let fresh = dsp::power_spectrum(&samples, nfft);
                let (power, hold) = match old.next() {
                    Some(t) => (
                        t.power.iter().zip(&fresh).map(|(a, p)| a + (p - a) / averaged as f64).collect(),
                        t.hold.map(|h| h.iter().zip(&fresh).map(|(a, b)| a.max(*b)).collect()),
                    ),
                    None => (fresh.clone(), None),
                };
                let hold = if self.max_hold { Some(hold.unwrap_or(fresh)) } else { None };
                let readout = dsp::readout(&samples, rate, nfft, &power);
                Trace { input, samples, power, hold, readout }
            })
            .collect();
        self.capture = Some(Capture { traces, rate, triggered, live, nfft, averaged, spectrogram: None });
    }

    /// Recompute after a setting changed (FFT size, input): averaging and hold start over.
    fn reanalyse(&mut self) {
        if let Some(c) = self.capture.take() {
            let inputs = c.traces.into_iter().map(|t| (t.input, t.samples)).collect();
            self.set_record(inputs, c.rate, c.triggered, c.live, false);
        }
    }

    /// Writes the record on screen as .npy, with the settings in a .json next to it.
    fn save_capture(&mut self) -> Result<PathBuf, String> {
        let c = self.capture.as_ref().ok_or("nothing captured yet")?;
        let dir = home().join("rfsoc-captures");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let path = dir.join(format!("capture-{}-adc{}.npy", now.as_millis(), self.adc));
        let blocks: Vec<&[i16]> = c.traces.iter().map(|t| t.samples.as_slice()).collect();
        dsp::save_npy(&path, &blocks).map_err(|e| format!("{}: {e}", path.display()))?;
        let generators: BTreeMap<&str, Option<&Gen>> = OUTPUTS.iter().zip(&self.loaded).map(|((_, name, _), g)| (*name, g.as_ref())).collect();
        let meta = json!({
            "inputs": c.traces.iter().map(|t| &t.input).collect::<Vec<_>>(), "sample_rate_hz": c.rate,
            "samples": c.traces[0].samples.len(), "triggered": c.triggered,
            "live_frame": c.live.map(|(seq, _)| seq), "unix_time": now.as_secs_f64(), "board": self.board.base(),
            "outputs": self.outputs, "generators": generators,
        });
        let text = serde_json::to_string_pretty(&meta).unwrap_or_default();
        std::fs::write(path.with_extension("json"), text).map_err(|e| e.to_string())?;
        Ok(path)
    }

    fn drain_events(&mut self) {
        while let Ok(event) = self.board.events.try_recv() {
            match event {
                Event::Reply(path, value) => self.on_reply(&path, value),
                Event::Capture { channels, samples, triggered, rate } => {
                    self.set_record(channels.into_iter().zip(samples).collect(), rate, Some(triggered), None, false)
                }
                Event::Status(status) => {
                    self.outputs = status["outputs"].as_array().cloned().unwrap_or_default();
                    for (i, (channel, ..)) in OUTPUTS.iter().enumerate() {
                        if self.output(channel).is_some_and(|o| o["mode"] == "none") {
                            self.loaded[i] = None; // backend restarted: nothing loaded any more
                        }
                    }
                }
                Event::Logs { records, reset } => {
                    if reset {
                        self.logs.clear();
                    }
                    self.logs.extend(records);
                    let excess = self.logs.len().saturating_sub(2000);
                    self.logs.drain(..excess);
                }
                Event::Online(online) => {
                    self.online = online;
                    if online {
                        self.board.send(Cmd::Get("/device/info".into()));
                    }
                }
                Event::LiveInfo(info) => {
                    if let Some(capacity) = info["capacity_samples"].as_u64() {
                        self.capacity = capacity as u32;
                    }
                    self.all_capacity = info["capacity_all_samples"].as_u64().unwrap_or(0) as u32;
                    self.samples = self.samples.min(self.record_capacity());
                }
                Event::Live(frame) => {
                    let h = frame.header;
                    if h.adc != self.adc || !self.board.live_running() {
                        continue; // still in flight from before a switch
                    }
                    if let Some(trigger) = h.trigger {
                        self.trig_status = Some(trigger);
                    }
                    self.set_record(h.channels.into_iter().zip(frame.samples).collect(), h.sample_rate_hz, h.triggered, Some((h.seq, h.capture_ms)), true);
                }
                Event::LiveEnded(id) => self.board.live_ended(id),
                Event::Error(error) => {
                    self.errors.push(error);
                    let excess = self.errors.len().saturating_sub(50);
                    self.errors.drain(..excess);
                }
            }
        }
    }

    fn on_reply(&mut self, path: &str, value: Value) {
        match path {
            "/device/info" => self.info = Some(value),
            "/adc/trigger" => self.trig_status = Some(value),
            "/device/sync_tiles" => {
                let adc = if value["adc"].is_null() { "ADC tiles not in this bitstream".to_string() }
                          else { format!("ADC latency {}", value["adc"]["latency"]) };
                self.say(format!("Tiles synced: DAC latency {}, {adc}", value["dac"]["latency"]));
                self.mts = Some(value);
            }
            "/device/clock" => {
                self.say(format!("RF clock reference: {}", value["clock_source"]));
                self.board.send(Cmd::Get("/device/info".into()));
            }
            p if p.ends_with("/arm") => {
                if let Some(i) = OUTPUTS.iter().position(|(c, ..)| value["channel"] == *c) {
                    self.loaded[i] = self.sent[i].take();
                }
            }
            _ => {}
        }
    }
}

fn label(channel: &Value) -> &'static str {
    OUTPUTS.iter().find(|(c, ..)| channel == c).map_or("?", |(_, l, _)| l)
}

fn home() -> PathBuf {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn presets_path() -> PathBuf {
    home().join(".config").join("rfsoc-lab").join("presets.json")
}

fn read_presets() -> Option<BTreeMap<String, [Gen; 2]>> {
    serde_json::from_str(&std::fs::read_to_string(presets_path()).ok()?).ok()
}

fn write_presets(presets: &BTreeMap<String, [Gen; 2]>) -> Result<(), String> {
    let path = presets_path();
    std::fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&path, serde_json::to_string_pretty(presets).unwrap_or_default()).map_err(|e| format!("{}: {e}", path.display()))
}

/// A request as a line of Python (requests, numpy), for the command log.
fn python(cmd: &Cmd) -> String {
    match cmd {
        Cmd::Get(path) => format!("requests.get(URL + {path:?}).json()"),
        Cmd::Post(path, body) => format!("requests.post(URL + {path:?}, json={}).json()", py(body)),
        Cmd::LoadFile { channel, path } => {
            let samples = if path.ends_with(".npy") { format!("np.load({path:?})") } else { format!("np.fromfile({path:?}, \"<i2\")") };
            format!("requests.post(URL + \"/device/{channel}/loop\", data={samples}.astype(\"<i2\").tobytes()).json()")
        }
        Cmd::Capture(body) => format!("samples = np.frombuffer(requests.post(URL + \"/adc/capture\", json={}).content, \"<i2\")", py(body)),
        Cmd::Chain(cmds) => cmds.iter().map(python).collect::<Vec<_>>().join("\n"),
    }
}

fn py(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Array(a) => format!("[{}]", a.iter().map(py).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{k:?}: {}", py(v))).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

/// 0.000012 "s" -> "12 µs": four significant digits at most, trailing zeros dropped.
fn si(value: f64, unit: &str) -> String {
    const PREFIXES: [(f64, &str); 8] = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")];
    if value == 0.0 || !value.is_finite() {
        return format!("0 {unit}");
    }
    let (scale, prefix) = PREFIXES.iter().find(|(s, _)| value.abs() >= s * 0.999_999_5).unwrap_or(&PREFIXES[7]);
    let x = value / scale;
    let decimals = 3usize.saturating_sub(x.abs().log10().floor().max(0.0) as usize);
    let text = format!("{x:.decimals$}");
    let text = if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.') } else { &text };
    format!("{text} {prefix}{unit}")
}

/// Typed entry for a field shown in units of `scale` (1e6 for MHz, 1e-3 for ms): a bare number
/// is in those units, a number with a prefix or unit is absolute ("870M", "1.2 GHz", "500 us").
fn parse_si(text: &str, scale: f64) -> Option<f64> {
    let t = text.trim();
    let split = t.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(t.len());
    // "5e" / "5E" would be read as an exponent: only a digit or sign may follow e
    let (number, rest) = t.split_at(split);
    let value: f64 = number.trim().parse().ok()?;
    let mut rest = rest.trim();
    if rest.is_empty() {
        return Some(value);
    }
    for unit in ["Hz", "hz", "HZ", "s"] {
        if let Some(r) = rest.strip_suffix(unit) {
            rest = r.trim();
            break;
        }
    }
    let factor = match rest {
        "" => 1.0,
        "G" => 1e9,
        "M" => 1e6,
        "k" | "K" => 1e3,
        "m" => 1e-3,
        "u" | "µ" => 1e-6,
        "n" => 1e-9,
        _ => return None,
    };
    Some(value * factor / scale)
}

/// Segment spectra as an image, frequency across (at most `columns`, keeping the peak of each
/// group of bins), the first segment at the bottom. -120 dBFS white, -60 blue, 0 ink.
fn spectrogram_image(rows: &[Vec<f64>], columns: usize) -> egui::ColorImage {
    let bins = rows.first().map_or(1, Vec::len).max(1);
    let group = bins.div_ceil(columns.max(1));
    let width = bins.div_ceil(group);
    let mix = |a: Color32, b: Color32, t: f64| {
        let m = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t).round() as u8;
        Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
    };
    let pixels = rows
        .iter()
        .rev()
        .flat_map(|row| row.chunks(group).map(|g| g.iter().cloned().fold(0.0, f64::max)))
        .map(|p| {
            let t = ((dsp::db(p) + 120.0) / 120.0).clamp(0.0, 1.0);
            if t < 0.5 { mix(Color32::WHITE, BLUE, t * 2.0) } else { mix(BLUE, INK, t * 2.0 - 1.0) }
        })
        .collect();
    egui::ColorImage::new([width, rows.len().max(1)], if rows.is_empty() { vec![Color32::WHITE; width] } else { pixels })
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.drain_events();
        let bar = egui::Frame::new().fill(PAPER).inner_margin(egui::Margin::symmetric(16, 8));
        egui::Panel::top("top").frame(bar).show(ui, |ui| self.top_bar(ui));
        egui::Panel::top("outputs").frame(bar).show(ui, |ui| self.output_cards(ui));
        egui::Panel::bottom("message").frame(bar).show(ui, |ui| self.message_line(ui));
        match self.view {
            View::Scope => self.scope(ui),
            View::Generator => self.generator(ui),
            View::Device => self.device(ui),
            View::Log => self.log_view(ui),
        }
        ui.ctx().request_repaint_after(Duration::from_millis(500));
    }
}

// ------------------------------------------------------------------------------ small widgets
fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(text).size(12.0).color(MUTED));
}

fn swatch(ui: &mut egui::Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 2.0, color);
}

fn primary(text: &str) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).color(Color32::WHITE).strong()).fill(INK).min_size(egui::vec2(80.0, 30.0))
}

fn secondary(text: &str) -> egui::Button<'static> {
    egui::Button::new(text).min_size(egui::vec2(80.0, 30.0))
}

fn combo(ui: &mut egui::Ui, id: &str, value: &mut &'static str, options: &[(&'static str, &str)]) -> bool {
    let before = *value;
    let shown = options.iter().find(|(v, _)| v == value).map_or(*value, |(_, t)| *t);
    egui::ComboBox::from_id_salt(id).selected_text(shown).width(150.0).show_ui(ui, |ui| {
        for (v, t) in options {
            ui.selectable_value(value, *v, *t);
        }
    });
    before != *value
}

/// Number field shown in units of `scale` (see `parse_si`); click to type, drag to change.
fn quantity<'a>(value: &'a mut f64, unit: &str, scale: f64, range: std::ops::RangeInclusive<f64>, speed: f64) -> egui::DragValue<'a> {
    egui::DragValue::new(value).range(range).speed(speed).suffix(format!(" {unit}")).custom_parser(move |t| parse_si(t, scale))
}

fn percent(value: &mut f64) -> egui::DragValue<'_> {
    egui::DragValue::new(value).range(0.0..=100.0).speed(0.2).max_decimals(1).suffix(" %")
}

fn state_color(state: &str) -> Color32 {
    match state {
        "running" | "holding" => GREEN,
        "armed" => AMBER,
        _ => MUTED,
    }
}

fn pill(ui: &mut egui::Ui, text: &str, color: Color32) {
    egui::Frame::new()
        .fill(color.gamma_multiply(0.12))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(8, 2))
        .show(ui, |ui| ui.label(RichText::new(text).size(12.0).color(color)));
}

fn side(id: &str, width: f32) -> egui::Panel {
    let frame = egui::Frame::new().fill(PAPER).inner_margin(egui::Margin::same(16));
    egui::Panel::right(id).exact_size(width).resizable(false).frame(frame)
}

fn central() -> egui::CentralPanel {
    egui::CentralPanel::no_frame().frame(egui::Frame::new().fill(PAPER).inner_margin(egui::Margin::same(16)))
}

/// Scope-style navigation; egui_plot's own wheel handling is off. Wheel zooms time around the
/// pointer, Ctrl+wheel or pinch zooms the vertical axis, Shift+wheel pans. Drag pans, right-drag
/// zooms to a box and double-click fits (egui_plot).
fn navigate(p: &mut PlotUi) {
    if !p.response().hovered() {
        return;
    }
    let (scroll, zoom) = p.ctx().input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
    if scroll.y != 0.0 {
        p.zoom_bounds_around_hovered(egui::vec2((scroll.y / 200.0).exp(), 1.0));
    }
    if scroll.x != 0.0 {
        p.translate_bounds(egui::vec2(-scroll.x, 0.0));
    }
    if zoom != 1.0 {
        p.zoom_bounds_around_hovered(egui::vec2(1.0, zoom));
    }
}

const NAVIGATION: &str = "Wheel: zoom time · Ctrl+wheel: zoom vertically · Shift+wheel: pan\nDrag: pan · Right-drag: zoom to a box · Double-click: fit";

// ------------------------------------------------------------------------------ views
impl App {
    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("RFSoC Lab").strong().size(15.0).color(INK));
            ui.add_space(24.0);
            for (view, name) in [(View::Scope, "Scope"), (View::Generator, "Generator"), (View::Device, "Device"), (View::Log, "Log")] {
                ui.selectable_value(&mut self.view, view, name);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(primary("Stop all")).on_hover_text("Stop both outputs now").clicked() {
                    self.stop_all();
                }
                ui.add_space(12.0);
                let (color, text) = if self.online { (GREEN, "connected") } else { (RED, "offline") };
                ui.label(RichText::new(text).color(color));
                let edit = ui.add(egui::TextEdit::singleline(&mut self.url).desired_width(180.0));
                if edit.lost_focus() {
                    self.url = normalize(&self.url);
                    if self.url != self.board.base() {
                        self.board.set_base(self.url.clone());
                        (self.info, self.capture, self.outputs, self.loaded) = (None, None, Vec::new(), [None, None]);
                    }
                }
            });
        });
    }

    /// One card per output on every view: state, what it plays, and its controls.
    fn output_cards(&mut self, ui: &mut egui::Ui) {
        ui.columns(2, |cols| {
            for (i, ui) in cols.iter_mut().enumerate() {
                self.output_card(ui, i);
            }
        });
    }

    fn output_card(&mut self, ui: &mut egui::Ui, i: usize) {
        let (channel, name, color) = OUTPUTS[i];
        let status = self.output(channel).cloned().unwrap_or(Value::Null);
        let state = status["state"].as_str().unwrap_or("–").to_string();
        let editing = self.view == View::Generator && self.edit == i;
        let frame = egui::Frame::new()
            .fill(WELL)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(12, 8))
            .stroke(if editing { Stroke::new(1.0, color) } else { Stroke::NONE });
        frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                swatch(ui, color);
                let title = ui.add(egui::Label::new(RichText::new(name).strong().size(15.0)).sense(egui::Sense::click()));
                if title.on_hover_text("Edit in Generator").clicked() {
                    (self.view, self.edit) = (View::Generator, i);
                }
                pill(ui, &state, state_color(&state));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(secondary("Stop")).clicked() {
                        self.send(Cmd::Post(format!("/device/{channel}/stop"), json!({})));
                    }
                    if state == "armed" && ui.add(secondary("Trigger")).clicked() {
                        self.send(Cmd::Post(format!("/device/{channel}/trigger"), json!({})));
                    }
                    if ui.add(primary("Start")).on_hover_text("Load these settings and arm").clicked() {
                        self.start(i);
                    }
                });
            });
            let (text, edited) = match &self.loaded[i] {
                Some(g) => (g.summary(), *g != self.gens[i]),
                None => (format!("Not started from here · next: {}", self.gens[i].summary()), false),
            };
            ui.horizontal(|ui| {
                ui.add(egui::Label::new(RichText::new(text).color(MUTED)).truncate());
            });
            if edited {
                ui.label(RichText::new(format!("Edited · Start plays: {}", self.gens[i].summary())).color(AMBER));
            }
            for warning in status["warnings"].as_array().into_iter().flatten() {
                ui.label(RichText::new(warning.as_str().unwrap_or("")).color(RED));
            }
        });
    }

    fn message_line(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(last) = self.errors.last().cloned() {
                let more = self.errors.len() - 1;
                let text = if more > 0 { format!("{last}  (+{more} earlier)") } else { last };
                ui.add(egui::Label::new(RichText::new(text).color(RED)).truncate()).on_hover_text(self.errors.join("\n"));
                if ui.small_button("Clear").clicked() {
                    self.errors.clear();
                }
            } else if let Some((text, _)) = self.note.as_ref().filter(|(_, at)| at.elapsed() < Duration::from_secs(10)) {
                ui.label(RichText::new(text).color(MUTED));
            } else {
                let bitfile = self.info.as_ref().and_then(|i| i["bitfile"].as_str()).unwrap_or("");
                ui.label(RichText::new(bitfile).color(MUTED).size(12.0));
            }
        });
    }

    // -------------------------------------------------------------------------- scope
    fn scope(&mut self, ui: &mut egui::Ui) {
        side("scope_right", 280.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.record_controls(ui);
                ui.separator();
                self.live_controls(ui);
                ui.separator();
                self.single_controls(ui);
                ui.separator();
                self.analog_trigger_controls(ui);
            });
        });
        central().show(ui, |ui| {
            ui.horizontal(|ui| {
                if self.board.live_running() {
                    if ui.add(primary("Stop")).clicked() {
                        self.board.live_stop();
                    }
                } else if ui.add(primary("Run")).on_hover_text("Live view").clicked() {
                    self.capture = None;
                    let settings = self.live_settings();
                    self.board.live_start(settings);
                }
                if ui.add(secondary("Single")).on_hover_text("One capture with the Single capture settings").clicked() {
                    self.single();
                }
                ui.add_space(16.0);
                let all = self.capability("adc_all");
                let mut changed = false;
                for (name, color) in INPUTS {
                    swatch(ui, color);
                    changed |= ui.selectable_value(&mut self.adc, name, format!("ADC {name}")).changed();
                }
                if all || self.adc == "all" {
                    changed |= ui.selectable_value(&mut self.adc, "all", "All").on_hover_text("All four inputs, recorded at the same time").changed();
                }
                if changed {
                    self.samples = self.samples.min(self.record_capacity());
                    self.board.live_settings(json!({"adc": self.adc, "samples": self.samples}));
                    self.capture = None;
                }
                ui.add_space(16.0);
                ui.selectable_value(&mut self.display, Display::Time, "Time");
                ui.selectable_value(&mut self.display, Display::Spectrum, "Spectrum");
                ui.selectable_value(&mut self.display, Display::Spectrogram, "Spectrogram");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add_enabled(self.capture.is_some(), secondary("Save")).on_hover_text("Save as .npy and .json in ~/rfsoc-captures").clicked() {
                        match self.save_capture() {
                            Ok(path) => self.say(format!("Saved {}", path.display())),
                            Err(e) => self.errors.push(e),
                        }
                    }
                    self.fit |= ui.add(secondary("Fit")).on_hover_text(NAVIGATION).clicked();
                });
            });
            ui.label(RichText::new(self.scope_state()).color(MUTED).size(12.0));
            let height = (ui.available_height() - 72.0).max(200.0);
            if self.display == Display::Spectrogram {
                self.build_spectrogram(ui.ctx());
            }
            self.scope_plot(ui, height);
            ui.add_space(8.0);
            self.readouts(ui);
        });
    }

    /// Peak, level and clipping per recorded input.
    fn readouts(&self, ui: &mut egui::Ui) {
        let traces = self.capture.as_ref().map_or(&[][..], |c| &c.traces[..]);
        egui::Grid::new("readouts").num_columns(5).spacing([40.0, 4.0]).show(ui, |ui| {
            for title in ["Input", "Peak frequency", "Peak level", "RMS", "Clipping"] {
                ui.label(RichText::new(title).size(12.0).color(MUTED));
            }
            ui.end_row();
            if traces.is_empty() {
                for _ in 0..5 {
                    ui.label(RichText::new("–").size(16.0));
                }
                ui.end_row();
            }
            for t in traces {
                let r = &t.readout;
                ui.horizontal(|ui| {
                    swatch(ui, input_color(&t.input));
                    ui.label(RichText::new(format!("ADC {}", t.input)).size(16.0));
                });
                for value in [si(r.peak_hz, "Hz"), format!("{:.1} dBFS", r.peak_db), format!("{:.1} dBFS", r.rms_db)] {
                    ui.label(RichText::new(value).size(16.0));
                }
                ui.label(RichText::new(if r.clipping { "yes" } else { "no" }).size(16.0).color(if r.clipping { RED } else { INK }));
                ui.end_row();
            }
        });
    }

    fn scope_state(&self) -> String {
        let trig = |t: Option<bool>| match t {
            Some(true) => " · triggered",
            Some(false) => " · no trigger",
            None => "",
        };
        let running = self.board.live_running();
        match &self.capture {
            None if running => "Live · connecting…".into(),
            None => "Stopped · press Run for the live view or Single for one capture".into(),
            Some(c) => {
                let avg = if c.averaged > 1 { format!(" · {} averaged", c.averaged) } else { String::new() };
                match c.live {
                    Some((seq, ms)) if running => format!("Live · frame {seq} · capture {ms:.1} ms{avg}{}", trig(c.triggered)),
                    Some((seq, _)) => format!("Stopped · last frame {seq}{avg}{}", trig(c.triggered)),
                    None => format!("Single capture · {} samples{}", c.traces[0].samples.len(), trig(c.triggered)),
                }
            }
        }
    }

    fn build_spectrogram(&mut self, ctx: &egui::Context) {
        if let Some(c) = self.capture.as_mut().filter(|c| c.spectrogram.is_none()) {
            let image = spectrogram_image(&dsp::segment_powers(&c.traces[0].samples, c.nfft), 1024);
            c.spectrogram = Some(ctx.load_texture("spectrogram", image, egui::TextureOptions::NEAREST));
        }
    }

    fn scope_plot(&mut self, ui: &mut egui::Ui, height: f32) {
        // (name, xs, ys, colour, width): decimated inside the plot, for the part that is on screen;
        // the legend hides an input when its name is clicked
        let mut series: Vec<(String, Vec<f64>, Vec<f64>, Color32, f32)> = Vec::new();
        let mut image = None;
        if let Some(c) = &self.capture {
            for t in &c.traces {
                let (name, color) = (format!("ADC {}", t.input), input_color(&t.input));
                match self.display {
                    Display::Time => {
                        let xs: Vec<f64> = (0..t.samples.len()).map(|i| i as f64 / c.rate).collect();
                        let ys: Vec<f64> = t.samples.iter().map(|&s| s as f64 / CODES * 100.0).collect();
                        series.push((name, xs, ys, color, 1.5));
                    }
                    Display::Spectrum => {
                        let xs: Vec<f64> = (1..t.power.len()).map(|k| k as f64 * c.rate / c.nfft as f64).collect();
                        let level = |p: &[f64]| -> Vec<f64> { p[1..].iter().map(|&p| dsp::db(p)).collect() };
                        series.push((name.clone(), xs.clone(), level(&t.power), color, 1.5));
                        if let Some(hold) = &t.hold {
                            series.push((format!("{name} max hold"), xs, level(hold), color.gamma_multiply(0.45), 1.0));
                        }
                    }
                    Display::Spectrogram => {}
                }
            }
            if self.display == Display::Spectrogram {
                    if let Some(texture) = &c.spectrogram {
                        // frequency across, time up: the first segment is the bottom row
                        let n = c.traces[0].samples.len();
                        let (width_hz, length_s) = (c.rate / 2.0, (n / c.nfft.max(1) * c.nfft) as f64 / c.rate);
                        let center = PlotPoint::new(width_hz / 2.0, length_s / 2.0);
                        image = Some(PlotImage::new("spectrogram", texture.id(), center, egui::vec2(width_hz as f32, length_s as f32)));
                    }
            }
        }
        // the trigger level on the input it watches
        let mut levels = Vec::new();
        if self.display == Display::Time && self.trig.enabled && (self.trig.adc == self.adc || self.adc == "all") && self.capability("analog_trigger") {
            levels.push(self.trig.level);
            if self.trig.mode == "envelope" {
                levels.push(-self.trig.level);
            }
        }
        let (id, x_unit, y_unit) = match self.display {
            Display::Time => ("time", "s", "%"),
            Display::Spectrum => ("spectrum", "Hz", "dBFS"),
            Display::Spectrogram => ("spectrogram", "Hz", "s"),
        };
        let several = self.capture.as_ref().is_some_and(|c| c.traces.len() > 1);
        let mut plot = Plot::new(id)
            .height(height)
            .allow_scroll(false)
            .allow_zoom(false)
            .x_axis_formatter(move |m, _| si(m.value, x_unit))
            .label_formatter(move |pos| {
                let (p, name) = match pos {
                    HoverPosition::NearDataPoint { position, plot_name, .. } => (position, *plot_name),
                    HoverPosition::Elsewhere { position } => (position, ""),
                };
                let name = if name.is_empty() { String::new() } else { format!("{name}\n") };
                Some(name + &match y_unit {
                    "s" => format!("{}\n{}", si(p.x, x_unit), si(p.y, "s")),
                    "%" => format!("{}\n{:.2} % of full scale", si(p.x, x_unit), p.y),
                    _ => format!("{}\n{:.1} {y_unit}", si(p.x, x_unit), p.y),
                })
            });
        plot = match self.display {
            Display::Time => plot.default_y_bounds(-100.0, 100.0).y_axis_formatter(|m, _| format!("{} %", m.value)),
            Display::Spectrum => plot.default_y_bounds(-120.0, 0.0).y_axis_formatter(|m, _| format!("{} dB", m.value)),
            Display::Spectrogram => plot.y_axis_formatter(|m, _| si(m.value, "s")),
        };
        if several && self.display != Display::Spectrogram {
            plot = plot.legend(Legend::default());
        }
        let fit = std::mem::take(&mut self.fit);
        if fit {
            plot = plot.reset();
        }
        plot.show(ui, |p| {
            navigate(p);
            // plot_bounds() is the last frame's: while the plot fits itself to the data (after Fit,
            // or before any zoom) all of it goes in, or the fit only sees what was on screen
            let b = p.plot_bounds();
            let (x0, x1) = if fit || p.auto_bounds().x { (f64::NEG_INFINITY, f64::INFINITY) } else { (b.min()[0], b.max()[0]) };
            for (name, xs, ys, color, width) in &series {
                p.line(Line::new(name.clone(), dsp::decimate_visible(xs, ys, x0, x1, 4000)).color(*color).width(*width));
            }
            if let Some(image) = image {
                p.image(image);
            }
            for level in levels {
                p.hline(HLine::new("trigger level", level).color(AMBER).width(1.0));
            }
        });
    }

    /// Record length and FFT size, shared by live and single.
    fn record_controls(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Record");
        // self.nfft stays what the user picked; short records use the largest size that fits
        let nfft = dsp::fit_nfft(self.nfft, self.samples as usize);
        let (mut resend, mut redo) = (false, false);
        egui::Grid::new("record").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Samples");
            let most = self.record_capacity();
            resend |= ui.add(egui::DragValue::new(&mut self.samples).range(1024..=most).speed(1024)).changed();
            ui.end_row();
            ui.label("FFT size");
            egui::ComboBox::from_id_salt("nfft").selected_text(nfft.to_string()).show_ui(ui, |ui| {
                for n in dsp::FFT_SIZES.into_iter().filter(|&n| n <= self.samples as usize) {
                    redo |= ui.selectable_value(&mut self.nfft, n, n.to_string()).changed();
                }
            });
            ui.end_row();
        });
        let rate = 2.4576e9;
        ui.label(RichText::new(format!("{} · {} bins", si(self.samples as f64 / rate, "s"), si(rate / nfft as f64, "Hz"))).size(12.0).color(MUTED));
        if resend {
            self.board.live_settings(json!({"samples": self.samples}));
        }
        if redo || resend {
            self.reanalyse();
        }
    }

    fn live_controls(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Live view");
        let mut changed = false;
        egui::Grid::new("live").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Averaging");
            ui.add(egui::DragValue::new(&mut self.averaging).range(1..=256));
            ui.end_row();
            ui.label("Frame rate");
            changed |= ui.add(egui::DragValue::new(&mut self.fps).range(0.5..=30.0).speed(0.5).suffix(" fps")).changed();
            ui.end_row();
            ui.label("Trigger");
            ui.horizontal(|ui| {
                changed |= ui.selectable_value(&mut self.analog_live, false, "free").changed();
                changed |= ui.selectable_value(&mut self.analog_live, true, "analog").changed();
            });
            ui.end_row();
            ui.label("Max hold");
            ui.horizontal(|ui| {
                let toggled = ui.checkbox(&mut self.max_hold, "").changed();
                if (toggled || ui.small_button("Reset").clicked()) && let Some(c) = &mut self.capture {
                    c.traces.iter_mut().for_each(|t| t.hold = None);
                }
            });
            ui.end_row();
        });
        if changed {
            self.board.live_settings(self.live_settings());
        }
    }

    fn single_controls(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Single capture");
        egui::Grid::new("single").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Trigger");
            combo(ui, "cap_trigger", &mut self.cap_trigger, &[
                ("software", "now"),
                ("external", "PMOD0 pin 0"),
                ("dac2", "DAC A start"),
                ("dac0", "DAC B start"),
                ("analog", "analog trigger"),
            ]);
            ui.end_row();
            ui.label("Delay");
            ui.add(quantity(&mut self.cap_delay_us, "µs", 1e-6, 0.0..=1e6, 0.1));
            ui.end_row();
            ui.label("Timeout");
            ui.add(quantity(&mut self.cap_timeout_s, "s", 1.0, 0.01..=30.0, 0.05));
            ui.end_row();
            ui.label("");
            // short label: a wider row makes the 280 px side panel grow under the plot
            ui.checkbox(&mut self.cap_auto, "capture on timeout").on_hover_text("Capture anyway when no trigger comes within the timeout");
            ui.end_row();
            if self.cap_trigger.starts_with("dac") {
                ui.label("");
                ui.checkbox(&mut self.cap_fire, "start that output");
                ui.end_row();
            }
        });
    }

    /// Settings go to the board as soon as they change (at the end of a drag).
    fn analog_trigger_controls(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Analog trigger");
        if !self.capability("analog_trigger") && self.info.is_some() {
            ui.label(RichText::new("Not in this bitstream").color(MUTED));
            return;
        }
        let mut apply = false;
        let done = |r: egui::Response| (r.changed() && !r.dragged()) || r.drag_stopped();
        egui::Grid::new("analog").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Input");
            apply |= combo(ui, "trig_adc", &mut self.trig.adc, &[("A", "ADC A"), ("B", "ADC B"), ("C", "ADC C"), ("D", "ADC D")]);
            ui.end_row();
            ui.label("Mode");
            apply |= combo(ui, "trig_mode", &mut self.trig.mode, &[("envelope", "envelope"), ("rising", "rising edge"), ("falling", "falling edge")]);
            ui.end_row();
            ui.label("Level");
            let lowest = if self.trig.mode == "envelope" { 0.01 } else { -100.0 };
            apply |= done(ui.add(egui::DragValue::new(&mut self.trig.level).range(lowest..=100.0).speed(0.1).max_decimals(2).suffix(" %")));
            ui.end_row();
            ui.label("Release");
            apply |= done(ui.add(quantity(&mut self.trig.release_ns, "ns", 1e-9, 0.0..=1e6, 1.0)));
            ui.end_row();
            ui.label("");
            apply |= ui.checkbox(&mut self.trig.enabled, "enabled").changed();
            ui.end_row();
        });
        if apply {
            self.apply_trigger();
        }
        if let Some(s) = self.trig_status.clone() {
            // the board's state, not the checkbox: a backend restart turns the trigger off
            let off = s["enabled"].as_bool() == Some(false) && self.trig.enabled;
            let text = format!(
                "{} · peak {} dBFS · {} events",
                if off { "off on the board" } else if s["active"].as_bool() == Some(true) { "active" } else { "idle" },
                s["peak_dbfs"].as_f64().map_or("–".into(), |p| format!("{p:.1}")),
                s["events"].as_u64().map_or("–".into(), |e| e.to_string()),
            );
            // wrapped, with the button below: on one line the status could be wider than the side
            // panel, which then grew to the left over the plot
            ui.add(egui::Label::new(RichText::new(text).size(12.0).color(if off { AMBER } else { MUTED })).wrap());
            if off && ui.small_button("Send").clicked() {
                self.apply_trigger();
            }
        }
    }

    // -------------------------------------------------------------------------- generator
    fn generator(&mut self, ui: &mut egui::Ui) {
        let (ramp, repeat) = (self.capability("ramp") || self.info.is_none(), self.capability("ramp_repeat") || self.info.is_none());
        central().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (i, (_, name, color)) in OUTPUTS.iter().enumerate() {
                        swatch(ui, *color);
                        ui.selectable_value(&mut self.edit, i, RichText::new(*name).size(16.0));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.preset_controls(ui));
                });
                ui.add_space(8.0);
                let i = self.edit;
                let capacity = self.info.as_ref().and_then(|info| {
                    info["channels"].as_array()?.iter().find(|c| c["channel"] == OUTPUTS[i].0)?["loop_samples"].as_u64()
                });
                let form = &mut self.gens[i];
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut form.mode, Mode::Sine, "Sine");
                    ui.add_enabled_ui(ramp, |ui| {
                        ui.selectable_value(&mut form.mode, Mode::Ramp, "Ramp");
                        ui.selectable_value(&mut form.mode, Mode::Ramps, "Concatenated ramps");
                    });
                    ui.selectable_value(&mut form.mode, Mode::File, "File");
                });
                ui.add_space(8.0);
                gen_form(ui, form, repeat, capacity);
            });
        });
    }

    fn preset_controls(&mut self, ui: &mut egui::Ui) {
        let save = ui.add_enabled(!self.preset_name.trim().is_empty(), secondary("Save preset"));
        if save.on_hover_text(format!("Both outputs' settings, in {}", presets_path().display())).clicked() {
            self.presets.insert(self.preset_name.trim().to_string(), self.gens.clone());
            if let Err(e) = write_presets(&self.presets) {
                self.errors.push(e);
            }
        }
        ui.add(egui::TextEdit::singleline(&mut self.preset_name).hint_text("preset name").desired_width(140.0));
        let mut chosen = None;
        egui::ComboBox::from_id_salt("presets").selected_text("Load preset").width(140.0).show_ui(ui, |ui| {
            for name in self.presets.keys() {
                if ui.selectable_label(false, name).clicked() {
                    chosen = Some(name.clone());
                }
            }
        });
        if let Some(name) = chosen {
            self.gens = self.presets[&name].clone();
            self.preset_name = name;
        }
    }

    // -------------------------------------------------------------------------- device
    fn device(&mut self, ui: &mut egui::Ui) {
        central().show(ui, |ui| {
            let Some(info) = self.info.clone() else {
                ui.label(RichText::new("No answer from the board yet.").color(MUTED));
                return;
            };
            egui::Grid::new("info").num_columns(2).spacing([24.0, 8.0]).show(ui, |ui| {
                let caps: Vec<&str> = ["loop", "sequence", "long", "ramp", "ramp_repeat", "external_trigger", "adc", "adc_all", "analog_trigger"]
                    .into_iter()
                    .filter(|c| info["capabilities"][*c].as_bool() == Some(true))
                    .collect();
                for (name, value) in [
                    ("Bitstream", info["bitfile"].as_str().unwrap_or("").to_string()),
                    ("DAC sample rate", si(info["dac_sample_rate_hz"].as_f64().unwrap_or(0.0), "S/s")),
                    ("RF clock reference", info["clock_source"].as_str().unwrap_or("").to_string()),
                    ("Features", caps.join(", ")),
                ] {
                    ui.label(RichText::new(name).color(MUTED));
                    ui.label(value);
                    ui.end_row();
                }
                for channel in info["channels"].as_array().into_iter().flatten() {
                    ui.label(RichText::new(label(&channel["channel"])).color(MUTED));
                    let mut parts = vec![format!("loop {} samples", channel["loop_samples"])];
                    if let Some(s) = channel["sequence_samples"].as_u64() {
                        parts.push(format!("sequence {s} samples"));
                    }
                    if let Some(b) = channel["long_bytes"].as_u64() {
                        parts.push(format!("DDR4 {:.2} GiB", b as f64 / (1u64 << 30) as f64));
                    }
                    ui.label(parts.join(" · "));
                    ui.end_row();
                }
            });
            ui.add_space(16.0);
            ui.separator();
            ui.label(RichText::new("Both actions below stop the outputs.").color(MUTED));
            heading(ui, "RF clock reference");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.clock, "internal", "internal");
                ui.selectable_value(&mut self.clock, "external", "external 10 MHz on CLK IN")
                    .on_hover_text("Without 10 MHz on CLK IN the clocks lose lock");
                if ui.add(secondary("Apply")).clicked() {
                    self.send(Cmd::Post("/device/clock".into(), json!({"source": self.clock})));
                }
            });
            heading(ui, "Multi-tile sync");
            ui.horizontal(|ui| {
                let sync = ui.add(secondary("Sync tiles")).on_hover_text(
                    "DAC tiles 0 and 2, and ADC tiles 0 and 2 when the bitstream has it. Equal latency does not prove alignment: check with a loopback capture.",
                );
                if sync.clicked() {
                    self.send(Cmd::Post("/device/sync_tiles".into(), json!({})));
                }
                if let Some(m) = &self.mts {
                    let tiles = |v: &Value| if v.is_null() { "not in this bitstream".to_string() }
                                            else { format!("latency {} · offset {}", v["latency"], v["offset"]) };
                    ui.vertical(|ui| {
                        ui.label(format!("DAC {}", tiles(&m["dac"])));
                        ui.label(format!("ADC {}", tiles(&m["adc"])));
                    });
                }
            });
        });
    }

    // -------------------------------------------------------------------------- log
    fn log_view(&mut self, ui: &mut egui::Ui) {
        central().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.show_commands, false, "Board log");
                ui.selectable_value(&mut self.show_commands, true, "Sent from this app");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.show_commands {
                        if ui.add(secondary("Copy as Python")).clicked() {
                            let script = format!("import numpy as np, requests\nURL = {:?}\n{}\n", self.board.base(), self.commands.join("\n"));
                            ui.ctx().copy_text(script);
                        }
                    } else {
                        ui.label(RichText::new("web backend process · times in UTC").color(MUTED));
                    }
                });
            });
            ui.add_space(8.0);
            egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                if self.show_commands {
                    for line in &self.commands {
                        ui.label(RichText::new(line).monospace());
                    }
                    return;
                }
                for record in &self.logs {
                    let seconds = record.time.rem_euclid(86400.0) as u64;
                    let time = format!("{:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
                    let color = if record.level == "INFO" { INK } else { RED };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(time).monospace().color(MUTED));
                        ui.label(RichText::new(&record.message).monospace().color(color));
                    });
                }
            });
        });
    }
}

/// The settings form of one output. `repeat`: the bitstream can hold and repeat a chirp.
fn gen_form(ui: &mut egui::Ui, form: &mut Gen, repeat: bool, capacity: Option<u64>) {
    let freq = |v| quantity(v, "MHz", 1e6, -4915.0..=4915.0, 1.0);
    egui::Grid::new("form").num_columns(2).spacing([16.0, 10.0]).show(ui, |ui| {
        match form.mode {
            Mode::Sine => {
                ui.label("Frequency");
                ui.add(quantity(&mut form.sine_mhz, "MHz", 1e6, 0.0..=4915.0, 1.0));
                ui.end_row();
                ui.label("Amplitude");
                ui.add(percent(&mut form.sine_amp));
                ui.end_row();
            }
            Mode::Ramp => {
                let line = &mut form.lines[0];
                ui.label("Frequency");
                ui.add(freq(&mut line.mhz)).on_hover_text("Sawtooth repetition rate; negative ramps down");
                ui.end_row();
                ui.label("Amplitude");
                ui.add(percent(&mut line.amp));
                ui.end_row();
            }
            Mode::Ramps => {
                ui.label("Lines");
                egui::Grid::new("lines").num_columns(5).spacing([12.0, 6.0]).show(ui, |ui| {
                    for title in ["", "", "Frequency", "Share", "Amplitude"] {
                        ui.label(RichText::new(title).size(12.0).color(MUTED));
                    }
                    ui.end_row();
                    for (k, line) in form.lines.iter_mut().enumerate() {
                        ui.checkbox(&mut line.on, "");
                        ui.label(format!("{}", k + 1));
                        ui.add_enabled(line.on, freq(&mut line.mhz));
                        ui.add_enabled(line.on, egui::DragValue::new(&mut line.share).range(0.0..=100.0).speed(0.1));
                        ui.add_enabled(line.on, percent(&mut line.amp));
                        ui.end_row();
                    }
                });
                ui.end_row();
                ui.label("Gating period");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut form.period).range(32..=65535).suffix(" samples"));
                    ui.label(RichText::new(format!("line spacing {}", si(DAC_RATE / form.period as f64, "Hz"))).color(MUTED));
                });
                ui.end_row();
            }
            Mode::File => {
                ui.label("Path");
                ui.add(egui::TextEdit::singleline(&mut form.file).desired_width(420.0).hint_text("/home/…/waveform.npy"));
                ui.end_row();
                ui.label("");
                let fits = capacity.map_or(String::new(), |c| format!(", up to {c} samples ({})", si(c as f64 / DAC_RATE, "s")));
                ui.label(RichText::new(format!("1-D int16 .npy or raw .bin at 9.8304 GS/s, repeated{fits}")).size(12.0).color(MUTED));
                ui.end_row();
            }
        }
        if matches!(form.mode, Mode::Ramp | Mode::Ramps) {
            ui.label("Chirp");
            let hint = if form.chirp { "" } else { "off: plays the frequencies above until stopped" };
            ui.checkbox(&mut form.chirp, hint);
            ui.end_row();
            if form.chirp {
                ui.label("Span");
                ui.add(quantity(&mut form.chirp_mhz, "MHz", 1e6, -9830.0..=9830.0, 1.0)).on_hover_text("Added to every line's frequency over the chirp");
                ui.end_row();
                ui.label("Chirp time");
                ui.add(quantity(&mut form.chirp_ms, "ms", 1e-3, 0.0001..=13_000.0, 0.01));
                ui.end_row();
                ui.label("Steps");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut form.steps, "staircase");
                    if form.steps {
                        ui.add(quantity(&mut form.step_us, "µs", 1e-6, 0.0033..=1e7, 0.1)).on_hover_text("Time per step");
                    }
                });
                ui.end_row();
                ui.label("Afterwards");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut form.after, After::Stop, "Stop");
                    ui.selectable_value(&mut form.after, After::Hold, "Hold");
                    ui.add_enabled_ui(repeat, |ui| ui.selectable_value(&mut form.after, After::Repeat, "Hold, then repeat"))
                        .response
                        .on_disabled_hover_text("Needs a bitstream with the hold-and-repeat ramp generator");
                });
                ui.end_row();
                if form.after == After::Repeat {
                    ui.label("Hold time");
                    ui.add(quantity(&mut form.hold_ms, "ms", 1e-3, 0.0..=13_000.0, 0.01)).on_hover_text("At the final frequencies; 0 repeats at once");
                    ui.end_row();
                }
            }
            ui.label("Run-in");
            ui.checkbox(&mut form.run_in, "play the start frequencies while waiting for the trigger");
            ui.end_row();
        }
        ui.label("Start");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut form.start, Start::Immediate, "immediately");
            ui.selectable_value(&mut form.start, Start::Button, "on Trigger");
            ui.selectable_value(&mut form.start, Start::Pmod, "on PMOD0 pin 0");
        });
        ui.end_row();
    });
    if matches!(form.mode, Mode::Ramp | Mode::Ramps) && form.chirp {
        ui.add_space(12.0);
        ramp_preview(ui, form);
    }
}

/// Frequency over time, drawn from the form as it is edited.
fn ramp_preview(ui: &mut egui::Ui, form: &Gen) {
    let (lines, caption) = form.timeline();
    ui.label(RichText::new(caption).color(MUTED));
    let colors = [BLUE, ORANGE, TEAL, VIOLET];
    Plot::new("ramp_preview")
        .height(240.0)
        .allow_scroll(false)
        .allow_zoom(false)
        .x_axis_formatter(|m, _| si(m.value, "s"))
        .y_axis_formatter(|m, _| si(m.value, "Hz"))
        .label_formatter(|pos| {
            let p = match pos {
                HoverPosition::NearDataPoint { position, .. } | HoverPosition::Elsewhere { position } => position,
            };
            Some(format!("{}\n{}", si(p.x, "s"), si(p.y, "Hz")))
        })
        .show(ui, |p| {
            navigate(p);
            for (k, pts) in lines.into_iter().enumerate() {
                p.line(Line::new(format!("line {}", k + 1), pts).color(colors[k % 4]).width(1.5));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_formats_and_parses() {
        assert_eq!(si(870e6, "Hz"), "870 MHz");
        assert_eq!(si(-1.33e9, "Hz"), "-1.33 GHz");
        assert_eq!(si(4.003e-3, "s"), "4.003 ms");
        assert_eq!(si(12e-6, "s"), "12 µs");
        assert_eq!(si(0.0, "s"), "0 s");
        assert_eq!(parse_si("870", 1e6), Some(870.0));
        assert_eq!(parse_si("870M", 1e6), Some(870.0));
        assert_eq!(parse_si("1.2 GHz", 1e6), Some(1200.0));
        assert_eq!(parse_si("-50k", 1e6), Some(-0.05));
        assert_eq!(parse_si("500 us", 1e-3), Some(0.5));
        assert_eq!(parse_si("2s", 1e-3), Some(2000.0));
        assert_eq!(parse_si("4 ms", 1e-3), Some(4.0));
        assert_eq!(parse_si("1e3", 1.0), Some(1000.0));
        assert_eq!(parse_si("12 parsecs", 1.0), None);
    }

    #[test]
    fn ramp_requests_follow_the_mode() {
        let mut g = Gen { mode: Mode::Ramps, after: After::Repeat, ..Gen::default() };
        let p = g.ramp_params();
        assert_eq!(p["lines"].as_array().unwrap().len(), 3);
        assert_eq!((p["end"].as_str(), p["sweep_s"].is_null()), (Some("hold"), true), "no chirp: static, held");
        g.mode = Mode::Ramp;
        let p = g.ramp_params();
        assert_eq!((p["lines"].as_array().unwrap().len(), p["lines"][0]["share"].as_f64()), (1, Some(1.0)));
        assert_eq!(p["lines"][0]["amplitude"], 30015);
        g.chirp = true;
        let p = g.ramp_params();
        assert_eq!((p["end"].as_str(), p["hold_s"].as_f64()), (Some("repeat"), Some(1e-3)));
        assert!((p["sweep_s"].as_f64().unwrap() - 4.003e-3).abs() < 1e-12 && p["step_s"].is_null());
        g.hold_ms = 0.0;
        assert_eq!((g.ramp_params()["end"].as_str(), g.ramp_params().get("hold_s")), (Some("loop"), None));
        g.after = After::Stop;
        assert_eq!(g.ramp_params()["end"], "stop");
        assert!(matches!(g.arm("dac2"), Cmd::Post(path, body) if path == "/device/dac2/arm" && body["trigger"] == "immediate"));
    }

    #[test]
    fn preview_repeats_after_the_hold() {
        let g = Gen { mode: Mode::Ramp, chirp: true, chirp_mhz: 100.0, chirp_ms: 2.0, after: After::Repeat, hold_ms: 1.0, ..Gen::default() };
        let (lines, caption) = g.timeline();
        let l = &lines[0];
        let (f0, f1) = (-1330e6, -1230e6);
        assert_eq!(l.len(), 6, "two cycles of sweep and hold");
        assert!((l[0][1] - f0).abs() < 1.0 && (l[1][1] - f1).abs() < 1.0 && (l[2][1] - f1).abs() < 1.0);
        assert!((l[2][0] - 3e-3).abs() < 1e-8 && (l[3][0] - 3e-3).abs() < 1e-8 && (l[3][1] - f0).abs() < 1.0);
        assert!(caption.contains("repeats every 3 ms"), "{caption}");
        let stairs = Gen { steps: true, step_us: 500.0, ..g.clone() }.timeline().0;
        assert_eq!(stairs[0].len(), 2 * (2 * 4 + 1), "4 steps of 500 µs, then the hold, twice");
    }

    #[test]
    fn python_log_lines() {
        let cmd = Cmd::Chain(vec![
            Cmd::Post("/device/dac2/ramp".into(), json!({"run_in": false, "step_s": null, "lines": [1, 2.5]})),
            Cmd::LoadFile { channel: "dac0".into(), path: "/tmp/w.bin".into() },
        ]);
        let text = python(&cmd);
        assert!(text.contains("json={\"lines\": [1, 2.5], \"run_in\": False, \"step_s\": None}"), "{text}");
        assert!(text.contains("np.fromfile(\"/tmp/w.bin\", \"<i2\")"), "{text}");
    }

    /// Draws every view with typical data, headless, to catch panics in the UI code.
    #[test]
    fn every_view_draws() {
        let ctx = egui::Context::default();
        style(&ctx);
        let mut app = App::new("http://127.0.0.1:9".into(), ctx.clone());
        app.info = Some(json!({
            "dac_sample_rate_hz": 9.8304e9, "bitfile": "/home/xilinx/rfsocawg.bit", "clock_source": "internal",
            "capabilities": {"loop": true, "sequence": true, "long": true, "ramp": true, "adc": true,
                             "analog_trigger": true, "external_trigger": true},
            "channels": [{"channel": "dac0", "loop_samples": 262144, "sequence_samples": 262144, "long_bytes": 2147483648u64},
                         {"channel": "dac2", "loop_samples": 262144}]}));
        app.outputs = vec![json!({"channel": "dac2", "mode": "ramp", "state": "armed", "loaded_samples": 0,
                                  "warnings": ["output stream stalled during playback"]})];
        app.loaded[0] = Some(Gen::default());
        app.gens[0].sine_mhz = 300.0; // edited since
        app.errors = vec!["422 bad".into(), "live view: closed".into()];
        let samples: Vec<i16> = (0..65536).map(|i| ((i % 97) as i16 - 48) * 300).collect();
        let one = |s: &Vec<i16>| vec![("A".to_string(), s.clone())];
        app.set_record(one(&samples), 2.4576e9, Some(false), None, false);
        app.logs = vec![LogRecord { seq: 1, time: 1.7e9, level: "WARNING".into(), message: "dac0: armed".into() }];
        app.commands = vec![python(&Cmd::Get("/device/info".into()))];
        app.mts = Some(json!({"dac": {"latency": [272, 0, 272, 0], "offset": [0, 0, 0, 0]}, "adc": null}));
        let mut frame = eframe::Frame::_new_kittest();
        let input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1360.0, 860.0))),
            ..Default::default()
        };
        let mut draw = |app: &mut App| {
            for _ in 0..2 {
                let mut out = ctx.run_ui(input(), |ui| eframe::App::ui(app, ui, &mut frame));
                out.textures_delta.clear(); // no renderer here
            }
        };
        for view in [View::Scope, View::Generator, View::Device, View::Log] {
            app.view = view;
            draw(&mut app);
        }
        app.show_commands = true;
        draw(&mut app);
        app.view = View::Scope;
        app.fit = true;
        for display in [Display::Time, Display::Spectrum, Display::Spectrogram] {
            app.display = display;
            draw(&mut app);
        }
        assert!(!app.fit);
        assert!(app.capture.as_ref().unwrap().spectrogram.is_some());

        // live frames: averaged up to the setting, max hold kept, a single capture starts over
        (app.averaging, app.max_hold) = (3, true);
        for seq in 1..=5 {
            app.set_record(one(&samples), 2.4576e9, None, Some((seq, 4.2)), true);
        }
        let c = app.capture.as_ref().unwrap();
        assert_eq!((c.averaged, c.traces[0].hold.is_some(), c.spectrogram.is_none()), (3, true, true));
        app.set_record(one(&samples), 2.4576e9, Some(true), None, true);
        assert_eq!(app.capture.as_ref().unwrap().averaged, 1);

        // all four inputs: one trace each, averaging starts over when the inputs change
        let four: Vec<(String, Vec<i16>)> = ["A", "B", "C", "D"].iter().map(|i| (i.to_string(), samples[..16384].to_vec())).collect();
        app.info.as_mut().unwrap()["capabilities"]["adc_all"] = json!(true);
        (app.adc, app.all_capacity, app.samples) = ("all", 0, 262144);
        assert_eq!(app.record_capacity(), 65536, "before the live info arrives");
        app.all_capacity = 65536;
        assert_eq!(app.record_capacity(), 65536);
        for seq in 6..=7 {
            app.set_record(four.clone(), 2.4576e9, None, Some((seq, 4.2)), true);
        }
        let c = app.capture.as_ref().unwrap();
        assert_eq!((c.traces.len(), c.averaged, c.traces[3].input.as_str()), (4, 2, "D"));
        app.view = View::Scope;
        for display in [Display::Time, Display::Spectrum, Display::Spectrogram] {
            app.display = display;
            draw(&mut app);
        }
        let saved = app.save_capture().unwrap();
        assert!(String::from_utf8_lossy(&std::fs::read(&saved).unwrap()).contains("'shape': (4, 16384)"));
        std::fs::remove_file(saved.with_extension("json")).unwrap();
        std::fs::remove_file(saved).unwrap();

        app.view = View::Generator;
        for mode in [Mode::Sine, Mode::Ramp, Mode::Ramps, Mode::File] {
            for chirp in [false, true] {
                for after in [After::Stop, After::Hold, After::Repeat] {
                    let g = &mut app.gens[0];
                    (g.mode, g.chirp, g.after, g.steps) = (mode, chirp, after, chirp);
                    draw(&mut app);
                }
            }
        }

        // a start is "loaded" only once the board confirms the arm
        app.start(1);
        assert!(app.sent[1].is_some() && app.loaded[1].is_none());
        app.on_reply("/device/dac0/arm", json!({"channel": "dac0", "state": "running"}));
        assert!(app.sent[1].is_none() && app.loaded[1].as_ref() == Some(&app.gens[1]));
        assert!(app.commands.last().unwrap().contains("/device/dac0/arm"));
    }
}
