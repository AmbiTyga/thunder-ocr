#![forbid(unsafe_code)]

mod jobs;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};

use pulldown_cmark::{Event, Options, Parser, TagEnd};
use rune::{
    App, AppSpec, CloseResponse, Cx, El, FileDialogOptions, Icon, Image, ImageCache, Latest,
    Orientation, ScrollPos, ScrollSpec, SurfaceFit, Tx, Waker, col, el, row, text,
};
use rune_kit::{
    Button, ButtonVariant, ControlSize, Dialog, IconButton, IconButtonVariant, Kit, Loader,
    Markdown, PaneState, Progress, SegmentedControl, glyphs, math,
};
use serde::Deserialize;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const DEMO: &str = "# A clearer view of your documents\n\nThunder OCR turns complex pages into text you can work with.\n\n## Research, without the retyping\n\nPreserve **headings**, tables, and equations in a single workspace.\n\n| Method | Accuracy |\n|---|---|\n| Baseline | 92.4% |\n| Thunder OCR | **98.7%** |\n\n## Mathematics, preserved\n\nThe Gaussian integral is\n\n$$\n\\int_{-\\infty}^{\\infty} e^{-x^2} dx = \\sqrt{\\pi}\n$$\n\n- Review the original page alongside its extraction\n- Copy the text or save a Markdown document\n";

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum BackendEvent {
    Status {
        message: String,
    },
    Progress {
        message: String,
        completed: usize,
        total: usize,
    },
    Preview {
        path: PathBuf,
        pages: usize,
        page: usize,
        width: u32,
        height: u32,
    },
    Output {
        text: String,
    },
    Result {
        markdown: String,
        raw: String,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expanded {
    Pdf,
    Text,
}

enum Message {
    JobUpdate(u64, Result<jobs::Update, String>),
    PageEvent(u64, BackendEvent),
    PageFinished(u64, usize, Result<(), String>),
    Event(u64, BackendEvent),
    Finished(u64, Result<(), String>),
}

#[derive(Default)]
struct Process {
    cancelled: AtomicBool,
    done: AtomicBool,
    child: Mutex<Option<Child>>,
}

impl Process {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Some(child) = self.child.lock().unwrap().as_mut() {
            let _ = child.kill();
        }
    }
}

struct State {
    pdf: Option<PathBuf>,
    page: usize,
    pages: usize,
    dimensions: (u32, u32),
    pdf_pages: BTreeMap<usize, (Image, f32)>,
    loading_pages: HashSet<usize>,
    visible_pages: BTreeSet<usize>,
    doc_epoch: u64,
    reader_width: f32,
    reader_height: f32,
    reader_scroll: Rc<Cell<ScrollPos>>,
    scroll_position: ScrollPos,
    window_size: [f32; 2],
    zoom: f32,
    expanded: Option<Expanded>,
    confirm_stop: bool,
    confirm_close: bool,
    close_after_stop: bool,
    stop_pending: bool,
    job_id: Option<String>,
    active_job: Option<String>,
    job_watch: Option<Arc<AtomicBool>>,
    job_action: Latest<Result<jobs::Job, String>>,
    history_task: Latest<Result<Vec<jobs::Job>, String>>,
    history: Vec<jobs::Job>,
    show_history: bool,
    history_loading: bool,
    reconnect: bool,
    completed: bool,
    progress: Option<(usize, usize)>,
    images: Option<ImageCache>,
    pane: PaneState,
    mode: usize,
    markdown: String,
    raw: String,
    plain: String,
    status: String,
    error: Option<String>,
    busy: bool,
    extracting: bool,
    over: bool,
    generation: u64,
    process: Option<Arc<Process>>,
    workers: Vec<Arc<Process>>,
    cache: PathBuf,
    sender: mpsc::Sender<Message>,
    receiver: mpsc::Receiver<Message>,
    wake: Waker,
    math: math::Client,
    save: Latest<Result<(), String>>,
    saving: bool,
    demo: bool,
}

impl Default for State {
    fn default() -> Self {
        let (sender, receiver) = mpsc::channel();
        Self {
            pdf: None,
            page: 1,
            pages: 0,
            dimensions: (0, 0),
            pdf_pages: BTreeMap::new(),
            loading_pages: HashSet::new(),
            visible_pages: BTreeSet::new(),
            doc_epoch: 0,
            reader_width: 440.0,
            reader_height: 700.0,
            reader_scroll: Rc::new(Cell::new(ScrollPos::default())),
            scroll_position: ScrollPos::default(),
            window_size: [1280.0, 850.0],
            zoom: 1.0,
            expanded: None,
            confirm_stop: false,
            confirm_close: false,
            close_after_stop: false,
            stop_pending: false,
            job_id: None,
            active_job: None,
            job_watch: None,
            job_action: Latest::default(),
            history_task: Latest::default(),
            history: Vec::new(),
            show_history: false,
            history_loading: false,
            reconnect: false,
            completed: false,
            progress: None,
            images: None,
            pane: PaneState::new(440.0).range(280.0, 800.0),
            mode: 0,
            markdown: String::new(),
            raw: String::new(),
            plain: String::new(),
            status: "Choose a PDF to begin".into(),
            error: None,
            busy: false,
            extracting: false,
            over: false,
            generation: 0,
            process: None,
            workers: Vec::new(),
            cache: std::env::temp_dir().join(format!(
                "thunder-ocr-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            )),
            sender,
            receiver,
            wake: Arc::new(|| {}),
            math: math::Client::default(),
            save: Latest::default(),
            saving: false,
            demo: false,
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(watch) = &self.job_watch {
            watch.store(true, Ordering::SeqCst);
        }
        for worker in &self.workers {
            worker.cancel();
        }
        // Finish local process cleanup before the app exits and its threads are stopped.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while self
            .workers
            .iter()
            .any(|worker| !worker.done.load(Ordering::SeqCst))
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = std::fs::remove_dir_all(&self.cache);
    }
}

fn plain_text(markdown: &str) -> String {
    let mut out = String::new();
    for event in Parser::new_ext(
        markdown,
        Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_MATH,
    ) {
        match event {
            Event::Text(s) | Event::Code(s) | Event::InlineMath(s) | Event::DisplayMath(s) => {
                out.push_str(&s)
            }
            Event::SoftBreak | Event::HardBreak => out.push('\n'),
            Event::End(
                TagEnd::Paragraph
                | TagEnd::Heading(_)
                | TagEnd::Item
                | TagEnd::TableHead
                | TagEnd::TableRow
                | TagEnd::CodeBlock,
            ) => out.push('\n'),
            Event::End(TagEnd::TableCell) => out.push('\t'),
            _ => {}
        }
    }
    out.trim().to_owned()
}

fn cancel(s: &mut State) {
    s.confirm_stop = false;
    if let Some(id) = s.active_job.clone() {
        s.job_action.request(id, |id| jobs::cancel(&id));
        s.status = "Stopping extraction…".into();
    } else if s.extracting && s.job_id.is_none() && !s.demo {
        s.stop_pending = true;
        s.status = "Stopping after the job is registered…".into();
    } else {
        cancel_local(s);
    }
}

fn cancel_local(s: &mut State) {
    if let Some(watch) = s.job_watch.take() {
        watch.store(true, Ordering::SeqCst);
    }
    s.job_id = None;
    s.confirm_stop = false;
    s.completed = false;
    if let Some(process) = s.process.take() {
        process.cancel();
    }
    s.generation = s.generation.wrapping_add(1);
    s.busy = false;
    s.extracting = false;
    s.status = "Cancelled · your extracted text is still available".into();
}

fn select_pdf(s: &mut State, path: PathBuf) {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
    {
        s.error = Some("Choose a PDF document.".into());
        return;
    }
    cancel_local(s);
    for worker in &s.workers {
        worker.cancel();
    }
    s.doc_epoch = s.doc_epoch.wrapping_add(1);
    s.pdf_pages.clear();
    s.loading_pages.clear();
    s.visible_pages.clear();
    s.zoom = 1.0;
    s.reader_scroll.set(ScrollPos::default());
    s.scroll_position = ScrollPos::default();
    s.pdf = Some(path);
    s.page = 1;
    s.pages = 0;
    s.markdown.clear();
    s.raw.clear();
    s.plain.clear();
    s.demo = false;
    start(s, false);
}

fn start(s: &mut State, extract: bool) {
    let Some(pdf) = s.pdf.clone() else { return };
    if extract {
        s.busy = true;
        s.extracting = true;
        s.completed = false;
        s.progress = None;
        s.error = None;
        s.stop_pending = false;
        s.status = "Registering autosaved extraction…".into();
        s.job_action.request(pdf, |pdf| jobs::submit(&pdf));
        return;
    }
    if let Some(process) = s.process.take() {
        process.cancel();
    }
    s.generation = s.generation.wrapping_add(1);
    let generation = s.generation;
    let process = Arc::new(Process::default());
    s.workers
        .retain(|worker| !worker.done.load(Ordering::SeqCst));
    s.workers.push(process.clone());
    s.process = Some(process.clone());
    s.busy = true;
    s.extracting = extract;
    s.confirm_stop = false;
    if extract {
        s.progress = None;
        s.completed = false;
    }
    s.error = None;
    s.status = if extract {
        "Extracting document…"
    } else {
        "Opening page…"
    }
    .into();
    let (sender, wake, page) = (s.sender.clone(), s.wake.clone(), s.page);
    let epoch = s.doc_epoch;
    let cache = s.cache.join(format!("doc-{epoch}"));
    std::thread::spawn(move || {
        let result = run_backend(
            &process,
            if extract { generation } else { epoch },
            &sender,
            &wake,
            pdf,
            page,
            extract,
            cache,
        );
        process.done.store(true, Ordering::SeqCst);
        let _ = sender.send(Message::Finished(generation, result));
        wake();
    });
}

fn run_backend(
    process: &Process,
    generation: u64,
    sender: &mpsc::Sender<Message>,
    wake: &Waker,
    pdf: PathBuf,
    page: usize,
    extract: bool,
    cache: PathBuf,
) -> Result<(), String> {
    let mut directories = std::fs::DirBuilder::new();
    directories.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        directories.mode(0o700);
    }
    directories
        .create(&cache)
        .map_err(|e| format!("Could not create private preview cache: {e}"))?;
    let python = std::env::var_os("UOCR_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(ROOT).join(".venv/bin/python"));
    let mut command = Command::new(&python);
    command
        .arg(Path::new(ROOT).join("app/backend.py"))
        .arg(if extract { "extract" } else { "inspect" })
        .arg(pdf)
        .arg("--page")
        .arg(page.to_string())
        .arg("--cache")
        .arg(cache)
        .arg("--url")
        .arg(std::env::var("UOCR_URL").unwrap_or_else(|_| "http://127.0.0.1:10000".into()))
        .current_dir(ROOT)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not start {}: {e}", python.display()))?;
    let stdout = child.stdout.take().ok_or("Backend stdout is unavailable")?;
    let stderr = child.stderr.take().ok_or("Backend stderr is unavailable")?;
    {
        let mut slot = process.child.lock().unwrap();
        if process.cancelled.load(Ordering::SeqCst) {
            let _ = child.kill();
        }
        *slot = Some(child);
    }
    let errors = std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut tail = Vec::new();
        let mut chunk = [0u8; 4096];
        while let Ok(n) = reader.read(&mut chunk) {
            if n == 0 {
                break;
            }
            tail.extend_from_slice(&chunk[..n]);
            if tail.len() > 8192 {
                tail.drain(..tail.len() - 8192);
            }
        }
        String::from_utf8_lossy(&tail).into_owned()
    });
    let mut protocol_error = None;
    for line in BufReader::new(stdout).lines() {
        if process.cancelled.load(Ordering::SeqCst) {
            break;
        }
        match line.map_err(|e| e.to_string()).and_then(|line| {
            serde_json::from_str::<BackendEvent>(&line)
                .map_err(|e| format!("Invalid backend response: {e}"))
        }) {
            Ok(event) => {
                let _ = sender.send(if extract {
                    Message::Event(generation, event)
                } else {
                    Message::PageEvent(generation, event)
                });
                wake();
            }
            Err(error) => {
                protocol_error = Some(error);
                process.cancel();
                break;
            }
        }
    }
    // Only the worker waits: cancellation never waits for a subprocess on the UI thread.
    let status = loop {
        let result = process.child.lock().unwrap().as_mut().unwrap().try_wait();
        match result {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(e) => break Err(e.to_string()),
        }
    };
    let stderr = errors.join().unwrap_or_default();
    process.child.lock().unwrap().take();
    if let Some(error) = protocol_error {
        return Err(error);
    }
    if process.cancelled.load(Ordering::SeqCst) {
        return Ok(());
    }
    let status = status?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("Backend exited {status}: {}", stderr.trim()))
    }
}

fn apply_event(s: &mut State, event: BackendEvent) {
    match event {
        BackendEvent::Status { message } => {
            s.status = message;
            s.progress = None;
        }
        BackendEvent::Progress {
            message,
            completed,
            total,
        } => {
            if total > 0 {
                s.progress = Some((completed.min(total), total));
                s.status = message;
            }
        }
        BackendEvent::Error { message } => {
            s.error = Some(message);
            s.completed = false;
        }
        BackendEvent::Preview {
            path,
            pages,
            page,
            width,
            height,
        } => {
            s.pages = pages;
            s.page = s.visible_pages.first().copied().unwrap_or(page);
            s.dimensions = (width, height);
            if let Some(cache) = &s.images {
                let image = cache.file(path, 2400.0, 1.0);
                s.pdf_pages
                    .insert(page, (image.clone(), width as f32 / height.max(1) as f32));
                s.loading_pages.remove(&page);
            }
        }
        BackendEvent::Output { text } => {
            s.raw.push_str(&text);
        }
        BackendEvent::Result { markdown, raw } => {
            s.plain = plain_text(&markdown);
            s.markdown = markdown;
            s.raw = raw;
            s.status = "Extraction ready".into();
            s.completed = true;
        }
    }
}

fn refresh_history(s: &mut State) {
    s.history_loading = true;
    s.history_task.request((), |_| jobs::list());
}

fn watch_job(s: &mut State, job: jobs::Job) {
    if let Some(watch) = s.job_watch.take() {
        watch.store(true, Ordering::SeqCst);
    }
    if s.pdf.as_ref() != Some(&job.pdf) {
        s.doc_epoch = s.doc_epoch.wrapping_add(1);
        s.pdf_pages.clear();
        s.loading_pages.clear();
        s.visible_pages.clear();
        s.page = 1;
        s.zoom = 1.0;
        s.pdf = Some(job.pdf.clone());
    }
    s.demo = false;
    s.pages = job.total;
    s.markdown.clear();
    s.raw.clear();
    s.plain.clear();
    s.progress = None;
    s.error = None;
    s.job_id = Some(job.id.clone());
    if job.active() {
        s.active_job = Some(job.id.clone());
    }
    s.extracting = job.active();
    s.busy = job.active();
    s.status = job.message.clone();
    s.show_history = false;
    s.generation = s.generation.wrapping_add(1);
    let generation = s.generation;
    let stopped = Arc::new(AtomicBool::new(false));
    s.job_watch = Some(stopped.clone());
    let (sender, wake) = (s.sender.clone(), s.wake.clone());
    std::thread::spawn(move || {
        let mut cursor = 0;
        while !stopped.load(Ordering::SeqCst) {
            let update = jobs::events(&job.id, cursor);
            let finished = match &update {
                Ok(update) => {
                    cursor = update.cursor;
                    !update.job.active()
                }
                Err(_) => true,
            };
            let _ = sender.send(Message::JobUpdate(generation, update));
            wake();
            if finished {
                break;
            }
        }
    });
}

fn request_close(s: &mut State, _: &mut Tx) -> CloseResponse {
    if s.extracting || s.active_job.is_some() {
        s.confirm_close = true;
        CloseResponse::Defer
    } else {
        CloseResponse::Close
    }
}

fn continue_background(s: &mut State, tx: &mut Tx) {
    s.confirm_close = false;
    tx.close_window();
}

fn stop_and_close(s: &mut State, tx: &mut Tx) {
    s.confirm_close = false;
    s.close_after_stop = true;
    if s.active_job.is_some() || s.extracting {
        cancel(s);
    } else {
        tx.close_window();
    }
}

fn poll(s: &mut State, _: f64, tx: &mut Tx) -> bool {
    let mut changed = s.math.changed();
    if let Some(result) = s.job_action.take() {
        match result {
            Ok(job) => {
                watch_job(s, job);
                if s.stop_pending {
                    s.stop_pending = false;
                    cancel(s);
                }
            }
            Err(error) => {
                s.error = Some(error);
                s.close_after_stop = false;
                s.busy = false;
                s.extracting = false;
            }
        }
        changed = true;
    }
    if let Some(result) = s.history_task.take() {
        s.history_loading = false;
        match result {
            Ok(history) => {
                s.active_job = history
                    .iter()
                    .find(|job| job.active())
                    .map(|job| job.id.clone());
                let reconnect = if s.reconnect {
                    history.iter().find(|job| job.active()).cloned()
                } else {
                    None
                };
                s.history = history;
                if let Some(job) = reconnect {
                    watch_job(s, job);
                }
            }
            Err(error) => s.error = Some(error),
        }
        s.reconnect = false;
        changed = true;
    }
    let position = s.reader_scroll.get();
    if position != s.scroll_position {
        s.scroll_position = position;
        changed = true;
    }
    while let Ok(message) = s.receiver.try_recv() {
        match message {
            Message::JobUpdate(id, result) if id == s.generation => {
                match result {
                    Ok(update) => {
                        for event in update.events {
                            apply_event(s, event);
                        }
                        let job = update.job;
                        if let Some(row) = s.history.iter_mut().find(|row| row.id == job.id) {
                            *row = job.clone();
                        } else {
                            s.history.insert(0, job.clone());
                        }
                        s.extracting = job.active();
                        s.busy = job.active();
                        s.completed = job.state == "completed";
                        s.status = if job.state == "completed" {
                            "Extraction complete · autosaved".into()
                        } else {
                            job.message.clone()
                        };
                        if job.error.is_some() {
                            s.error = job.error.clone();
                        }
                        if !job.active() && s.active_job.as_ref() == Some(&job.id) {
                            s.active_job = None;
                        }
                        if s.close_after_stop && s.active_job.is_none() {
                            tx.close_window();
                        }
                    }
                    Err(error) => {
                        s.error = Some(error);
                        s.busy = false;
                        s.extracting = false;
                        s.close_after_stop = false;
                    }
                }
                changed = true;
            }
            Message::PageEvent(epoch, event) if epoch == s.doc_epoch => {
                apply_event(s, event);
                changed = true;
            }
            Message::PageFinished(epoch, page, result) if epoch == s.doc_epoch => {
                s.loading_pages.remove(&page);
                if let Err(error) = result {
                    s.error = Some(error);
                }
                changed = true;
            }
            Message::Event(id, event) if id == s.generation => {
                apply_event(s, event);
                changed = true;
            }
            Message::Finished(id, result) if id == s.generation => {
                s.busy = false;
                s.extracting = false;
                s.confirm_stop = false;
                s.process = None;
                if let Err(error) = result {
                    s.completed = false;
                    if s.error.is_none() {
                        s.error = Some(error);
                    }
                } else if s.markdown.is_empty() && s.error.is_none() {
                    s.status = "Ready to extract".into();
                }
                changed = true;
            }
            _ => {}
        }
    }
    if let Some(result) = s.save.take() {
        s.saving = false;
        match result {
            Ok(()) => s.status = "Exported copy · autosaved original kept in History".into(),
            Err(e) => s.error = Some(e),
        }
        changed = true;
    }
    changed
}

fn setup(s: &mut State, wake: Waker) {
    s.wake = wake.clone();
    s.math.set_waker(wake.clone());
    s.save.set_waker(wake.clone());
    s.job_action.set_waker(wake.clone());
    s.history_task.set_waker(wake.clone());
    s.images = Some(ImageCache::new(wake));
    if s.demo {
        let mut pixels = vec![248u8; 600 * 800 * 4];
        for pixel in pixels.chunks_exact_mut(4) {
            pixel[3] = 255;
        }
        for (x, y, width, height) in [
            (55, 65, 360, 18),
            (55, 100, 260, 10),
            (55, 175, 180, 12),
            (55, 390, 205, 12),
            (55, 580, 250, 12),
        ] {
            paint_rect(&mut pixels, x, y, width, height, [30, 42, 56, 255]);
        }
        for y in (215..350)
            .step_by(22)
            .chain((425..535).step_by(22))
            .chain((620..710).step_by(22))
        {
            paint_rect(
                &mut pixels,
                55,
                y,
                if y % 3 == 0 { 350 } else { 475 },
                5,
                [120, 130, 140, 255],
            );
        }
        let image = s.images.as_ref().unwrap().rgba(600, 800, pixels);
        for page in 1..=s.pages {
            s.pdf_pages.insert(page, (image.clone(), 0.75));
        }
    }
}

fn paint_rect(pixels: &mut [u8], x: usize, y: usize, w: usize, h: usize, color: [u8; 4]) {
    for yy in y..y + h {
        for xx in x..x + w {
            pixels[(yy * 600 + xx) * 4..(yy * 600 + xx) * 4 + 4].copy_from_slice(&color);
        }
    }
}

fn choose(_: &mut State, tx: &mut Tx) {
    tx.open_file(
        FileDialogOptions {
            title: "Choose a PDF".into(),
            ..Default::default()
        }
        .filter("PDF documents", &["pdf"]),
        |s: &mut State, answer, _| match answer {
            Ok(Some(path)) => select_pdf(s, path),
            Ok(None) => {}
            Err(e) => s.error = Some(e.to_string()),
        },
    );
}

fn output(s: &State) -> &str {
    if s.mode == 2 { &s.plain } else { &s.markdown }
}

fn save_file(s: &mut State, tx: &mut Tx) {
    let filename = match s.mode {
        1 => "extracted.ltx",
        2 => "extracted.txt",
        _ => "extracted.md",
    };
    tx.save_file(
        FileDialogOptions {
            title: "Save extracted text".into(),
            file_name: Some(filename.into()),
            ..Default::default()
        },
        |s: &mut State, result, _| match result {
            Ok(Some(path)) => {
                let content = output(s).to_owned();
                s.saving = true;
                s.save.request((path, content), |(path, content)| {
                    atomic_save(&path, &content)
                });
            }
            Ok(None) => {}
            Err(e) => s.error = Some(e.to_string()),
        },
    );
}

fn atomic_save(path: &Path, content: &str) -> Result<(), String> {
    let name = path
        .file_name()
        .ok_or("Choose a file name")?
        .to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| format!("Could not save: {e}"))?;
    let result = (|| {
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(&temporary);
        return Err(format!("Could not save: {e}"));
    }
    Ok(())
}

fn label(value: impl Into<String>, k: &Kit) -> El {
    text(value).font(k.ty.ui).color(k.c.text_muted)
}

static SAVE: Icon = Icon {
    name: "save",
    view: 16.0,
    body: r#"<path d="M3 2h8l2 2v10H3V2Zm2 0v4h5V2M5 14V9h6v5" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/>"#,
};
static EXPAND: Icon = Icon {
    name: "expand",
    view: 16.0,
    body: r#"<path d="M6 2H2v4m8-4h4v4M2 10v4h4m8-4v4h-4" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>"#,
};
static STOP: Icon = Icon {
    name: "stop",
    view: 16.0,
    body: r#"<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor"/>"#,
};
static EMPTY: Icon = Icon {
    name: "processing",
    view: 16.0,
    body: "",
};

fn icon_action(icon: &'static Icon, title: &str) -> IconButton {
    IconButton::new(icon)
        .variant(IconButtonVariant::Ghost)
        .label(title)
        .help(title)
}

fn extract_action(s: &mut State) {
    if s.extracting {
        s.confirm_stop = true;
    } else if s.pdf.is_some() && !s.busy {
        start(s, true);
    }
}

fn request_page(s: &mut State, page: usize) {
    if s.demo || s.pdf_pages.contains_key(&page) || !s.loading_pages.insert(page) {
        return;
    }
    let Some(pdf) = s.pdf.clone() else {
        s.loading_pages.remove(&page);
        return;
    };
    let (sender, wake, epoch) = (s.sender.clone(), s.wake.clone(), s.doc_epoch);
    let process = Arc::new(Process::default());
    s.workers
        .retain(|worker| !worker.done.load(Ordering::SeqCst));
    s.workers.push(process.clone());
    let cache = s.cache.join(format!("doc-{epoch}"));
    std::thread::spawn(move || {
        let result = run_backend(&process, epoch, &sender, &wake, pdf, page, false, cache);
        process.done.store(true, Ordering::SeqCst);
        let _ = sender.send(Message::PageFinished(epoch, page, result));
        wake();
    });
}

fn extract_control(s: &State, k: &Kit) -> El {
    let red = rune::color::hex("#f1767b").unwrap();
    let accent = rune::color::hex(if s.completed { "#8fdab0" } else { "#b4baff" }).unwrap();
    let (glyph, title) = if s.confirm_stop {
        (&STOP, "Stop extraction")
    } else if s.extracting {
        (&EMPTY, "Extracting — click to stop")
    } else if s.completed {
        (&glyphs::CHECK, "Extraction complete — extract again")
    } else {
        (&glyphs::SPARKLE, "Extract text")
    };
    let color = if s.confirm_stop { red } else { accent };
    let mut button = IconButton::new(glyph)
        .label(title)
        .help(title)
        .control_size(ControlSize::Large)
        .disabled(s.pdf.is_none() || (s.busy && !s.extracting))
        .on_press(extract_action)
        .build(k)
        .key("extract")
        .size(42.0, 42.0)
        .radius(21.0)
        .fill(color.alpha(0.16))
        .border(1.0, color.alpha(0.38))
        .clip_rounded(21.0);
    if s.extracting && !s.confirm_stop {
        button = button.child(
            Loader::new()
                .size(18.0)
                .color(color)
                .build(k)
                .absolute(12.0, 12.0),
        );
        // Renderer-owned rising particles; Rune holds a still pose under reduced motion.
        for i in 0..5 {
            button = button.child(
                el().key(format!("vapor-{i}"))
                    .size(2.0, 2.0)
                    .radius(1.0)
                    .fill(color.alpha(0.5))
                    .absolute(6.0 + i as f32 * 7.0, 40.0)
                    .a11y_hidden()
                    .looping(
                        rune::LoopSpec::slide(1.6 + i as f64 * 0.12, [0.0, 0.0], [0.0, -48.0])
                            .easing(rune::Easing::LINEAR),
                    ),
            );
        }
    }
    button
}

fn slider_fraction(s: &State, zoom: bool) -> f32 {
    if zoom {
        (2.0 - s.zoom) / 1.25
    } else {
        let pos = s.reader_scroll.get();
        if pos.max[1] > 0.0 {
            pos.offset[1] / pos.max[1]
        } else {
            0.0
        }
    }
    .clamp(0.0, 1.0)
}

fn set_pdf_slider(s: &mut State, zoom: bool, fraction: f32, tx: &mut Tx) {
    if s.pages == 0 || !fraction.is_finite() {
        return;
    }
    let fraction = fraction.clamp(0.0, 1.0);
    // Direct manipulation follows the pointer linearly, without a trailing spring.
    tx.instant();
    if zoom {
        s.zoom = 2.0 - fraction * 1.25;
    } else {
        let pos = s.reader_scroll.get();
        tx.scroll_to_y("pdf-scroll", fraction * pos.max[1]);
    }
}

fn pdf_slider(s: &State, k: &Kit, zoom: bool) -> El {
    let fraction = slider_fraction(s, zoom);
    let height = (s.reader_height - 24.0).max(36.0);
    let title = if zoom { "PDF zoom" } else { "PDF pages" };
    let value = if zoom { s.zoom * 100.0 } else { s.page as f32 };
    let (min, max, step) = if zoom {
        (75.0, 200.0, 5.0)
    } else {
        (1.0, s.pages.max(1) as f32, 1.0)
    };
    let disabled = s.pages == 0 || (!zoom && s.pages <= 1);
    let mut control = el()
        .key(if zoom { "zoom-slider" } else { "page-slider" })
        .size(24.0, height)
        .role("slider")
        .orientation(Orientation::Vertical)
        .label(title)
        .help(if zoom {
            "Drag up to zoom in"
        } else {
            "Drag down to move through pages"
        })
        .range_value(value as f64, min as f64, max as f64)
        .range_step(step as f64)
        .a11y_value(if zoom {
            format!("{value:.0}%")
        } else {
            format!("{} of {}", s.page, s.pages)
        })
        .focusable(!disabled)
        .disabled(disabled)
        .touch_drags_at_once()
        .radius(6.0)
        .focus_ring(1.5, 0.0, k.c.border_focus)
        .child(
            el().w(3.0)
                .h(height - 12.0)
                .absolute(10.5, 6.0)
                .radius(1.5)
                .fill(k.c.border_muted)
                .a11y_hidden(),
        )
        .child(
            el().key(if zoom { "zoom-thumb" } else { "page-thumb" })
                .size(12.0, 12.0)
                .absolute(6.0, fraction * (height - 12.0))
                .radius(6.0)
                .fill(if disabled {
                    k.c.border_weak
                } else {
                    k.c.text_muted
                })
                .a11y_hidden(),
        );
    if !disabled {
        control = control
            .on_drag(move |s: &mut State, d, tx| {
                if d.phase == rune::Phase::Down {
                    d.data = slider_fraction(s, zoom);
                }
                let travel = (d.h - 12.0).max(1.0);
                let center = 6.0 + d.data * travel;
                let grab = if (d.start_y - center).abs() <= 8.0 {
                    d.start_y - center
                } else {
                    0.0
                };
                let fraction = if d.cancelled() {
                    d.data
                } else {
                    (d.y - grab - 6.0) / travel
                };
                set_pdf_slider(s, zoom, fraction, tx);
            })
            .on_step(move |s: &mut State, delta, tx| {
                if zoom {
                    set_pdf_slider(s, true, slider_fraction(s, true) - delta as f32 * 0.04, tx);
                } else {
                    s.page = (s.page as i64 + delta as i64).clamp(1, s.pages as i64) as usize;
                    tx.instant();
                    tx.scroll_into_view(format!("pdf-page-{}", s.page));
                }
            })
            .on_step_limit(move |s: &mut State, to_max, tx| {
                set_pdf_slider(s, zoom, if to_max == zoom { 0.0 } else { 1.0 }, tx);
            })
            .on_set_value(move |s: &mut State, value, tx| {
                if zoom {
                    set_pdf_slider(s, true, (200.0 - value as f32) / 125.0, tx);
                } else {
                    s.page = (value.round() as usize).clamp(1, s.pages);
                    tx.instant();
                    tx.scroll_into_view(format!("pdf-page-{}", s.page));
                }
            });
    }
    control.pin(
        if zoom { None } else { Some(0.0) },
        Some(12.0),
        if zoom { Some(0.0) } else { None },
        None,
    )
}

fn pdf_reader(s: &State, k: &Kit, expanded: bool) -> El {
    let active = expanded || s.expanded != Some(Expanded::Pdf);
    if !active {
        return el().w_full().grow(1.0).min_h(0.0);
    }
    let scroll = s.reader_scroll.clone();
    let mut pages = col()
        .key("pdf-pages")
        .w((s.reader_width - 16.0).max(180.0) * s.zoom)
        .gap(18.0)
        .padding(8.0);
    let default_ratio = if s.dimensions.1 > 0 {
        s.dimensions.0 as f32 / s.dimensions.1 as f32
    } else {
        0.707
    };
    for page in 1..=s.pages {
        let entry = s.pdf_pages.get(&page);
        let ratio = entry.map_or(default_ratio, |(_, ratio)| *ratio);
        let mut sheet = el()
            .key(format!("pdf-page-{page}"))
            .w_full()
            .aspect_ratio(ratio)
            .fill(rune::color::hex("#f7f7f6").unwrap())
            .radius(2.0)
            .on_visible(move |s: &mut State, visible, _| {
                if active {
                    if visible {
                        s.visible_pages.insert(page);
                    } else {
                        s.visible_pages.remove(&page);
                    }
                    if let Some(first) = s.visible_pages.first() {
                        s.page = *first;
                    }
                    if visible {
                        if !s.demo {
                            s.pdf_pages.retain(|number, _| number.abs_diff(s.page) <= 4);
                        }
                        request_page(s, page);
                    }
                }
            });
        if let Some((image, _)) = entry {
            sheet = sheet.pixels_fit(image.pixels(), SurfaceFit::Fit);
        } else {
            sheet = sheet.child(
                col()
                    .w_full()
                    .h_full()
                    .center()
                    .child(label(format!("Page {page}"), k)),
            );
        }
        pages = pages.child(sheet).child(label(format!("{page}"), k));
    }
    if s.pages == 0 {
        return col()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .center()
            .gap(12.0)
            .child(rune::icon(&glyphs::FILE, 30.0).color(k.c.icon_muted))
            .child(label("Drop a PDF here", k))
            .child(
                Button::new("Choose PDF")
                    .on_press_tx(choose)
                    .build(k)
                    .key("choose-pdf"),
            );
    }
    col()
        .key("pdf-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll_xy()
        .on_scroll_offset(move |pos| scroll.set(pos))
        .on_layout(move |s: &mut State, rect| {
            if active {
                s.reader_width = rect[2];
            }
        })
        .child(pages)
}

fn pdf_panel(s: &State, k: &Kit, expanded: bool) -> El {
    let filename = s
        .pdf
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "PDF document".into());
    let toolbar = row()
        .w_full()
        .items_center()
        .gap(8.0)
        .h(44.0)
        .child(
            text(filename)
                .font(k.ty.ui_medium)
                .color(k.c.text_strong)
                .truncate()
                .grow(1.0),
        )
        .child(label(
            if s.pages == 0 {
                "".into()
            } else {
                format!("{}/{} · {:.0}%", s.page, s.pages, s.zoom * 100.0)
            },
            k,
        ))
        .child(
            icon_action(&glyphs::FOLDER_OPEN, "Choose PDF")
                .on_press_tx(choose)
                .build(k)
                .key("choose-pdf"),
        )
        .child(
            icon_action(
                &EXPAND,
                if expanded {
                    "Restore PDF"
                } else {
                    "Expand PDF"
                },
            )
            .on_press(move |s: &mut State| {
                s.visible_pages.clear();
                s.expanded = if expanded { None } else { Some(Expanded::Pdf) };
            })
            .build(k)
            .key("expand-pdf"),
        );
    let toolbar = toolbar.child(extract_control(s, k));
    let reader = el()
        .key("pdf-drop")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .fill(k.c.surface_weak)
        .radius(12.0)
        .clip_rounded(12.0)
        .border(
            1.0,
            if s.over {
                k.c.border_muted
            } else {
                k.c.border_weak
            },
        )
        .accepts_extensions(&["pdf"])
        .accepts_drag(|_: &State, files| files.len() == 1)
        .on_drop_hover(|s: &mut State, over, _| s.over = over)
        .on_drop_rejected(|s: &mut State, _, _| {
            s.error = Some("Drop one PDF document at a time.".into())
        })
        .on_drop_files(|s: &mut State, files, _| {
            if let Some(path) = files.first() {
                select_pdf(s, path.clone());
            }
        })
        .on_layout(move |s: &mut State, rect| {
            if expanded || s.expanded != Some(Expanded::Pdf) {
                s.reader_height = rect[3];
            }
        })
        .child(
            row()
                .w_full()
                .h_full()
                .px(24.0)
                .child(pdf_reader(s, k, expanded)),
        )
        .child(pdf_slider(s, k, false))
        .child(pdf_slider(s, k, true));
    col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(8.0)
        .gap(6.0)
        .child(toolbar)
        .child(reader)
}

fn text_panel(s: &State, k: &Kit, expanded: bool) -> El {
    let modes = SegmentedControl::new(&[".md", ".ltx", ".txt"], Some(s.mode))
        .width(Some(174.0))
        .label("Output format")
        .on_pick(|s: &mut State, mode, _| s.mode = mode)
        .build(k)
        .key("view-mode");
    let toolbar = row()
        .w_full()
        .h(44.0)
        .items_center()
        .gap(8.0)
        .child(label("Extracted text", k))
        .child(el().grow(1.0))
        .child(modes)
        .child(
            icon_action(&glyphs::COPY, "Copy text")
                .disabled(s.markdown.is_empty())
                .on_press_tx(|s: &mut State, tx| {
                    tx.copy(output(s));
                    s.status = "Copied to clipboard".into();
                })
                .build(k)
                .key("copy"),
        )
        .child(
            icon_action(&SAVE, if s.saving { "Saving…" } else { "Save text" })
                .disabled(s.markdown.is_empty() || s.saving)
                .on_press_tx(save_file)
                .build(k)
                .key("save"),
        )
        .child(
            icon_action(
                &EXPAND,
                if expanded {
                    "Restore text"
                } else {
                    "Expand text"
                },
            )
            .on_press(move |s: &mut State| {
                s.expanded = if expanded { None } else { Some(Expanded::Text) }
            })
            .build(k)
            .key("expand-text"),
        );
    let content = if s.markdown.is_empty() {
        col()
            .w_full()
            .grow(1.0)
            .center()
            .gap(10.0)
            .child(rune::icon(&glyphs::FILE_TEXT, 28.0).color(k.c.icon_muted))
            .child(label("Extract a PDF to view its text", k))
    } else if s.mode == 2 {
        text(&s.plain)
            .font(k.ty.body.mono())
            .color(k.c.text_strong)
            .selectable(true)
            .w_full()
    } else {
        Markdown::new(&s.markdown)
            .selectable(true)
            .wrap_code(true)
            .build(k)
    };
    col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(toolbar)
        .child(
            col()
                .key("extracted-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .padding(12.0)
                .scroll(ScrollSpec {
                    stick_bottom: false,
                })
                .child(content),
        )
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let k = Kit::neutral(true);
    let max_width = (s.window_size[0] - 420.0).max(280.0);
    let divider = el()
        .key("divider")
        .w(5.0)
        .h_full()
        .fill(k.c.border_weak)
        .role("separator")
        .label("Resize PDF pane")
        .focusable(true)
        .on_double_press(|s: &mut State| s.pane.reset_width())
        .on_step(|s: &mut State, steps, _| {
            s.pane.set_width(
                (s.pane.width() + steps as f32 * 16.0).min((s.window_size[0] - 420.0).max(280.0)),
            )
        })
        .on_drag(|s: &mut State, drag, tx| match drag.phase {
            rune::Phase::Down => drag.data = s.pane.width(),
            rune::Phase::Move => {
                s.pane
                    .set_width((drag.data + drag.dx).min((s.window_size[0] - 420.0).max(280.0)));
                tx.instant();
            }
            rune::Phase::Up => {}
        });
    let workspace = row()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(
            el().w(s.pane.width().min(max_width))
                .h_full()
                .child(pdf_panel(s, &k, false)),
        )
        .child(divider)
        .child(
            el().grow(1.0)
                .min_w(0.0)
                .h_full()
                .child(text_panel(s, &k, false)),
        );
    let mut main = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(k.c.page)
        .child(
            row()
                .w_full()
                .h(36.0)
                .px(12.0)
                .items_center()
                .child(label("Thunder OCR", &k))
                .child(el().grow(1.0))
                .child(
                    Button::new("History")
                        .on_press(|s: &mut State| {
                            s.show_history = true;
                            refresh_history(s);
                        })
                        .build(&k)
                        .key("history"),
                ),
        )
        .child(workspace);
    if let Some(error) = &s.error {
        main = main.child(
            text(error)
                .key("error")
                .role("alert")
                .font(k.ty.ui)
                .color(rune::color::hex("#ffa49c").unwrap())
                .w_full()
                .px(20.0)
                .py(8.0),
        );
    }
    if s.extracting {
        let value = s.progress.map(|(done, total)| done as f32 / total as f32);
        main = main.child(
            Progress::new(value)
                .build(&k)
                .key("extraction-progress")
                .px(20.0),
        );
    }
    main = main.child(
        row()
            .w_full()
            .h(30.0)
            .px(20.0)
            .items_center()
            .child(label(&s.status, &k)),
    );
    let mut overlays = Vec::new();
    if s.show_history {
        let mut rows = col().w_full().gap(10.0).padding(16.0);
        if s.history_loading {
            rows = rows.child(label("Loading history…", &k));
        } else if s.history.is_empty() {
            rows = rows.child(label("Processed documents are autosaved here.", &k));
        }
        for job in &s.history {
            let selected = job.clone();
            rows = rows.child(
                col()
                    .w_full()
                    .gap(4.0)
                    .child(
                        Button::new(&job.name)
                            .on_press(move |s: &mut State| watch_job(s, selected.clone()))
                            .build(&k),
                    )
                    .child(label(
                        format!("{} · {}/{} pages", job.state, job.done, job.total),
                        &k,
                    )),
            );
        }
        Dialog::new("history", "History")
            .open(true)
            .fit()
            .width(600.0)
            .description("Autosaved documents and extraction results")
            .on_close(|s: &mut State| s.show_history = false)
            .child(
                col()
                    .w_full()
                    .h(380.0)
                    .scroll(ScrollSpec {
                        stick_bottom: false,
                    })
                    .child(rows),
            )
            .build(&k, &mut overlays);
    }

    if let Some(expanded) = s.expanded {
        let is_pdf = expanded == Expanded::Pdf;
        let title = if is_pdf {
            "PDF reader"
        } else {
            "Extracted text"
        };
        let panel = if is_pdf {
            pdf_panel(s, &k, true)
        } else {
            text_panel(s, &k, true)
        };
        Dialog::new("expanded", title)
            .open(true)
            .fit()
            .width((s.window_size[0] - 48.0).max(500.0))
            .on_close(|s: &mut State| {
                s.expanded = None;
                s.visible_pages.clear();
            })
            .child(panel.h((s.window_size[1] - 130.0).max(320.0)))
            .build(&k, &mut overlays);
    }
    Dialog::new("stop", "Stop extraction?")
        .open(s.confirm_stop)
        .fit()
        .width(380.0)
        .click_outside(false)
        .description("The current extraction will stop. Any text already available will be kept.")
        .on_close(|s: &mut State| s.confirm_stop = false)
        .child(
            row()
                .w_full()
                .padding(20.0)
                .gap(12.0)
                .justify_end()
                .child(
                    Button::new("Keep extracting")
                        .on_press(|s: &mut State| s.confirm_stop = false)
                        .build(&k)
                        .key("keep-extracting"),
                )
                .child(
                    Button::new("Stop extraction")
                        .variant(ButtonVariant::Danger)
                        .on_press(cancel)
                        .build(&k)
                        .key("confirm-stop"),
                ),
        )
        .build(&k, &mut overlays);
    Dialog::new("close-job", "An extraction is still running").open(s.confirm_close).fit().width(540.0)
        .click_outside(false).description("Progress and output are autosaved. Keep the job running in the background, or stop it before closing.")
        .on_close(|s: &mut State| s.confirm_close = false)
        .child(row().w_full().padding(20.0).gap(10.0).justify_end()
            .child(Button::new("Cancel").on_press(|s: &mut State| s.confirm_close = false).build(&k).key("close-cancel"))
            .child(Button::new("Stop and close").variant(ButtonVariant::Danger).on_press_tx(stop_and_close).build(&k).key("close-stop"))
            .child(Button::new("Continue in background").disabled(s.active_job.is_none()).on_press_tx(continue_background).build(&k).key("close-background")))
        .build(&k, &mut overlays);
    el().w_full()
        .h_full()
        .on_layout(|s: &mut State, rect| s.window_size = [rect[2], rect[3]])
        .child(main)
        .children(overlays)
}

fn demo(s: &mut State) {
    s.demo = true;
    s.pdf = Some("Research notes.pdf".into());
    s.pages = 8;
    s.dimensions = (600, 800);
    s.markdown = DEMO.into();
    s.raw = DEMO.into();
    s.plain = plain_text(DEMO);
    s.status = "Extraction ready · demo document".into();
    s.completed = true;
}

fn processing_demo(s: &mut State) {
    demo(s);
    s.extracting = true;
    s.busy = true;
    s.completed = false;
    s.status = "Extracting document…".into();
}

fn main() {
    rune::set_app_id("thunder-ocr");
    if let Err(error) = rune::set_app_icon(include_bytes!("assets/pixel-pikachu.jpg").to_vec()) {
        eprintln!("Could not load application icon: {error}");
    }
    let app = App::new(AppSpec {
        setup: Some(setup),
        poll: Some(poll),
        scenes: &[("demo", demo), ("processing", processing_demo)],
        min_size: Some((900.0, 620.0)),
        ..AppSpec::new("Thunder OCR", (1280.0, 850.0), State::default, view)
    })
    .on_close_request(request_close)
    .on_quit_request(|s, tx| match request_close(s, tx) {
        CloseResponse::Defer => rune::QuitResponse::Defer,
        CloseResponse::Close => rune::QuitResponse::Quit,
    });
    let handle = app.handle();
    app.on_ready(move |_| {
        handle.update(|s, _| {
            if !s.demo {
                s.reconnect = true;
                refresh_history(s);
            }
        })
    })
    .run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};

    fn runtime() -> Runtime<State> {
        let mut state = State::default();
        demo(&mut state);
        let mut rt = Runtime::new(
            state,
            view,
            (1280.0, 850.0),
            Env {
                system_dark: true,
                scale: 1.0,
            },
        );
        rt.frame(0.0);
        rt
    }

    #[test]
    fn plain_removes_markup_but_retains_table_contents_and_links() {
        let plain = plain_text(
            "# Title\n\n**Bold** [site](https://example.org)\n\n| A | B |\n|---|---|\n| one | two |",
        );
        assert!(plain.contains("Title"));
        assert!(plain.contains("Bold site"));
        assert!(plain.contains("one\ttwo"));
        assert!(!plain.contains("https://"));
        assert!(!plain.contains("**"));
    }

    #[test]
    fn result_survives_backend_warning_and_cancel() {
        let mut s = State::default();
        apply_event(
            &mut s,
            BackendEvent::Result {
                markdown: "# Useful".into(),
                raw: "raw".into(),
            },
        );
        apply_event(
            &mut s,
            BackendEvent::Error {
                message: "Token limit reached".into(),
            },
        );
        cancel(&mut s);
        assert_eq!(s.markdown, "# Useful");
        assert_eq!(s.raw, "raw");
        assert_eq!(s.error.as_deref(), Some("Token limit reached"));
    }

    #[test]
    fn stale_backend_messages_do_not_replace_current_document() {
        let mut s = State::default();
        s.generation = 2;
        s.sender
            .send(Message::Event(
                1,
                BackendEvent::Result {
                    markdown: "wrong".into(),
                    raw: String::new(),
                },
            ))
            .unwrap();
        let mut rt = Runtime::new(
            s,
            view,
            (1280.0, 850.0),
            Env {
                system_dark: true,
                scale: 1.0,
            },
        );
        rt.poll = Some(poll);
        rt.frame(0.0);
        assert!(rt.state.markdown.is_empty());
    }

    fn tap(rt: &mut Runtime<State>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("missing control {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(0.1);
    }

    fn control_rect(rt: &Runtime<State>, key: &str) -> [f32; 4] {
        rt.elements()
            .into_iter()
            .find(|e| e.key.as_deref() == Some(key))
            .unwrap()
            .rect
    }

    #[test]
    fn vertical_sliders_scrub_continuously_and_replace_bottom_buttons() {
        let mut rt = runtime();
        rt.poll = Some(poll);
        rt.settle_all();
        rt.frame(0.1);
        assert!(rt.find("previous").is_none());
        assert!(rt.find("zoom-in").is_none());
        let r = control_rect(&rt, "zoom-slider");
        let x = r[0] + r[2] / 2.0;
        let y = r[1] + 6.0 + (r[3] - 12.0) * 0.25;
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(0.2);
        assert!((rt.state.zoom - 1.6875).abs() < 0.001);
        let r = control_rect(&rt, "page-slider");
        let x = r[0] + r[2] / 2.0;
        let mid = r[1] + r[3] * 0.5;
        rt.pointer_down(x, mid);
        rt.pointer_up(x, mid);
        rt.frame(0.3);
        rt.frame(0.4);
        let middle = rt.state.reader_scroll.get();
        assert!(
            (middle.offset[1] - middle.max[1] * 0.5).abs() < 1.0,
            "{middle:?}"
        );
        let y = r[1] + r[3] - 6.0;
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(0.5);
        rt.frame(0.6);
        let pos = rt.state.reader_scroll.get();
        assert!(pos.max[1] > 0.0);
        assert!((pos.offset[1] - pos.max[1]).abs() < 1.0, "{pos:?}");
        assert_eq!(rt.state.page, rt.state.pages);
    }

    #[test]
    fn zoom_slider_supports_keyboard_cancel_and_expanded_view() {
        use rune::{Key, KeyEvent, Mods};
        let mut rt = runtime();
        rt.set_system_reduced_motion(true);
        rt.frame(0.1);
        tap(&mut rt, "zoom-slider");
        rt.key(KeyEvent {
            key: Key::End,
            mods: Mods::default(),
        });
        rt.frame(0.2);
        assert_eq!(rt.state.zoom, 2.0);
        rt.key(KeyEvent {
            key: Key::Home,
            mods: Mods::default(),
        });
        rt.frame(0.3);
        assert_eq!(rt.state.zoom, 0.75);
        rt.settle_all();
        rt.frame(0.35);
        let r = control_rect(&rt, "zoom-slider");
        rt.pointer_down(r[0] + 12.0, r[1] + 6.0);
        rt.frame(0.36);
        assert_eq!(rt.state.zoom, 2.0);
        rt.cancel_pointer();
        rt.frame(0.4);
        assert_eq!(rt.state.zoom, 0.75);
        tap(&mut rt, "expand-pdf");
        assert!(rt.find("page-slider").is_some());
        assert!(rt.find("zoom-slider").is_some());
    }

    #[test]
    fn progress_events_update_bar_and_waiting_clears_percentage() {
        let mut rt = runtime();
        rt.state.extracting = true;
        apply_event(
            &mut rt.state,
            BackendEvent::Progress {
                message: "Extracting page 3 of 8…".into(),
                completed: 2,
                total: 8,
            },
        );
        rt.frame(0.1);
        assert_eq!(rt.state.progress, Some((2, 8)));
        assert!(rt.find("extraction-progress").is_some());
        apply_event(
            &mut rt.state,
            BackendEvent::Status {
                message: "Waiting…".into(),
            },
        );
        assert!(rt.state.progress.is_none());
        rt.state.extracting = false;
        rt.frame(0.2);
        assert!(rt.find("extraction-progress").is_none());
    }

    #[test]
    fn closing_active_job_offers_background_without_cancelling_it() {
        let mut rt = runtime();
        let process = Arc::new(Process::default());
        rt.state.process = Some(process.clone());
        rt.state.active_job = Some("saved-job".into());
        rt.update(|s, tx| assert_eq!(request_close(s, tx), CloseResponse::Defer));
        rt.frame(0.1);
        assert!(rt.find("close-job-dialog").is_some());
        tap(&mut rt, "close-cancel");
        assert!(!rt.state.confirm_close);
        rt.update(|s, tx| {
            request_close(s, tx);
        });
        rt.frame(0.2);
        tap(&mut rt, "close-background");
        assert_eq!(rt.state.active_job.as_deref(), Some("saved-job"));
        assert!(!process.cancelled.load(Ordering::SeqCst));
        assert_eq!(rt.state.markdown, DEMO);
    }

    #[test]
    fn history_update_restores_autosaved_partial_result_and_failure() {
        let mut rt = runtime();
        rt.poll = Some(poll);
        rt.state.generation = 5;
        rt.state.active_job = Some("job".into());
        let job = jobs::Job {
            id: "job".into(),
            pdf: "saved.pdf".into(),
            name: "source.pdf".into(),
            state: "failed".into(),
            message: "Output limit".into(),
            done: 2,
            total: 3,
            error: Some("Output limit".into()),
        };
        rt.state
            .sender
            .send(Message::JobUpdate(
                5,
                Ok(jobs::Update {
                    job,
                    cursor: 4,
                    events: vec![
                        BackendEvent::Result {
                            markdown: "# Autosaved".into(),
                            raw: "raw output".into(),
                        },
                        BackendEvent::Error {
                            message: "Output limit".into(),
                        },
                    ],
                }),
            ))
            .unwrap();
        rt.frame(0.1);
        assert_eq!(rt.state.markdown, "# Autosaved");
        assert_eq!(rt.state.raw, "raw output");
        assert_eq!(rt.state.history.len(), 1);
        assert!(rt.state.active_job.is_none());
        assert!(!rt.state.completed);
        assert_eq!(rt.state.error.as_deref(), Some("Output limit"));
        assert!(rt.find("history").is_some());
    }

    #[test]
    fn stopping_requires_confirmation_and_preserves_text() {
        let mut rt = runtime();
        let process = Arc::new(Process::default());
        rt.state.process = Some(process.clone());
        rt.state.busy = true;
        rt.state.extracting = true;
        rt.frame(0.0);
        tap(&mut rt, "extract");
        assert!(rt.state.confirm_stop);
        assert!(rt.state.extracting);
        assert!(!process.cancelled.load(Ordering::SeqCst));
        assert!(rt.find("stop-dialog").is_some());
        tap(&mut rt, "keep-extracting");
        assert!(!rt.state.confirm_stop);
        assert!(rt.state.extracting);
        tap(&mut rt, "extract");
        tap(&mut rt, "confirm-stop");
        assert!(process.cancelled.load(Ordering::SeqCst));
        assert!(!rt.state.busy);
        assert_eq!(rt.state.markdown, DEMO);
    }

    #[test]
    fn both_viewers_expand_and_close_without_losing_content() {
        let mut rt = runtime();
        tap(&mut rt, "expand-text");
        assert_eq!(rt.state.expanded, Some(Expanded::Text));
        assert!(rt.find("expanded-dialog").is_some());
        tap(&mut rt, "close");
        assert!(rt.state.expanded.is_none());
        tap(&mut rt, "expand-pdf");
        assert_eq!(rt.state.expanded, Some(Expanded::Pdf));
        assert!(rt.find("pdf-scroll").is_some());
        tap(&mut rt, "close");
        assert!(rt.state.expanded.is_none());
        assert_eq!(rt.state.markdown, DEMO);
    }

    #[test]
    fn processing_particles_hold_still_under_reduced_motion() {
        let mut rt = runtime();
        rt.set_system_reduced_motion(true);
        rt.state.extracting = true;
        rt.state.busy = true;
        rt.state.completed = false;
        rt.frame(0.2);
        rt.frame(0.3);
        let pose = rt.presented("vapor-0").unwrap();
        rt.frame(1.0);
        assert_eq!(pose, rt.presented("vapor-0").unwrap());
        assert!(rt.find("extract").is_some());
    }

    #[test]
    fn stale_lazy_previews_are_ignored() {
        let mut rt = runtime();
        rt.state.doc_epoch = 2;
        rt.state
            .sender
            .send(Message::PageEvent(
                1,
                BackendEvent::Preview {
                    path: "old.png".into(),
                    pages: 99,
                    page: 90,
                    width: 100,
                    height: 100,
                },
            ))
            .unwrap();
        rt.poll = Some(poll);
        rt.frame(0.0);
        assert_eq!(rt.state.pages, 8);
        assert!(rt.state.loading_pages.is_empty());
    }

    #[test]
    fn workspace_buttons_and_invalid_drop_are_routed() {
        let mut rt = runtime();
        assert!(rt.find("extract").is_some());
        assert!(rt.find("copy").is_some());
        assert!(rt.find("save").is_some());
        let at = rt.find("pdf-drop");
        rt.drop_files(vec!["notes.txt".into()], at);
        rt.frame(0.1);
        assert!(rt.state.error.is_some());
        assert_eq!(rt.state.markdown, DEMO);
    }

    #[cfg(unix)]
    #[test]
    fn backend_creates_private_cache_directories() {
        use std::os::unix::fs::PermissionsExt;
        let s = State::default();
        let cache = s.cache.join("1");
        let _ = run_backend(
            &Process::default(),
            1,
            &s.sender,
            &s.wake,
            s.cache.join("missing.pdf"),
            1,
            false,
            cache.clone(),
        );
        for path in [&s.cache, &cache] {
            assert_eq!(
                std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }
    }

    #[test]
    fn preview_cache_is_removed_on_exit() {
        let s = State::default();
        std::fs::create_dir_all(&s.cache).unwrap();
        std::fs::write(s.cache.join("page.png"), b"private preview").unwrap();
        let path = s.cache.clone();
        drop(s);
        assert!(!path.exists());
    }

    #[test]
    fn save_failure_keeps_existing_destination_and_result() {
        let dir = std::env::temp_dir().join(format!("uocr-save-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("saved.md");
        std::fs::write(&path, "original").unwrap();
        let temporary = dir.join(format!(".saved.md.{}.tmp", std::process::id()));
        std::fs::write(&temporary, "occupied").unwrap();
        assert!(atomic_save(&path, "replacement").is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "original");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
