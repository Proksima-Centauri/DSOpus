//! Altair: a chat assistant in the right-hand panel, laid out like a coding-agent app.
//! The conversation is an OpenAI-style message list sent to OpenRouter with tool definitions.
//! Network I/O runs on a worker thread and streams events back over a channel; tools run on the
//! UI thread (see `altair_tools`). Tool calls that overwrite something ask for approval first.
use crate::{altair_tools as tools, i18n::tr, App};
use adw::prelude::*;
use gtk::{gdk, glib};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    io::BufRead,
    path::PathBuf,
    rc::Rc,
    sync::mpsc,
    time::Duration,
};

const ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";
const DEFAULT_MODEL: &str = "anthropic/claude-sonnet-4.5";
/// Model round trips allowed for one user message.
const MAX_STEPS: usize = 25;
const RESULT_LIMIT: usize = 24_000;

const SYSTEM: &str = "You are Altair, the built-in assistant of DSOpus, a Linux astrophotography processing app \
(FITS / TIFF / PNG / JPEG; fringe removal, star reduction, Develop adjustments, masks). You work through tools and see the \
app only through them.\n\
\n\
Rules:\n\
- Reply in the language the user writes in. Be brief: say what you did and what you found, not what you are about to do.\n\
- Never invent file paths: use list_images. Call get_app_state / list_masks before editing, and view_image before placing \
mask geometry on specific objects (it returns a picture, auto-stretched, with an optional mask overlay).\n\
- Masks: value 255 = the adjustment is fully applied there. Layers combine top to bottom with add / subtract / intersect. \
Coordinates are normalised 0..1, (0,0) = top-left; brush and radial radii are fractions of the long side, ellipse radii fractions \
of width / height. Colour, saturation, brightness and luminance layers evaluate the image as displayed, i.e. with the display \
auto-stretch if it is on (see get_app_state): unstretched linear data is very dark, so thresholds must be low. After creating or \
changing a mask, check it with view_image(mask_id) and fix it if it is wrong. A mask only has an effect once it is assigned to \
an adjustment slot.\n\
- FITS header: only change what the user asked for. Use standard keywords (OBJECT, EXPTIME, FILTER, TELESCOP, INSTRUME, \
DATE-OBS, GAIN, CCD-TEMP, FOCALLEN, XPIXSZ, RA, DEC, ...), ASCII only, strings up to 68 characters, numbers as numbers. \
Show the user what changed. Edits are written when the image is saved as FITS.\n\
- If a tool returns an error, read it, correct the call and retry once; if it still fails, tell the user plainly.\n\
- You cannot save files, run processing steps or change sliders; say so if asked.";

// ---------------------------------------------------------------- settings

#[derive(Clone, Default)]
struct Settings {
    key: String,
    model: String,
    /// Run tools that overwrite something without asking.
    auto: bool,
}

fn settings_path() -> PathBuf {
    glib::user_config_dir().join("dsopus-altair")
}

fn load_settings() -> Settings {
    let mut s = Settings { model: DEFAULT_MODEL.into(), ..Default::default() };
    for line in std::fs::read_to_string(settings_path()).unwrap_or_default().lines() {
        match line.split_once('=') {
            Some(("api_key", v)) => s.key = v.trim().into(),
            Some(("model", v)) if !v.trim().is_empty() => s.model = v.trim().into(),
            Some(("auto", v)) => s.auto = v.trim() == "1",
            _ => {}
        }
    }
    if s.key.is_empty() {
        s.key = std::env::var("OPENROUTER_API_KEY").unwrap_or_default();
    }
    s
}

fn save_settings(s: &Settings) {
    use std::{io::Write, os::unix::fs::{OpenOptionsExt, PermissionsExt}};
    let path = settings_path();
    let _ = std::fs::create_dir_all(glib::user_config_dir());
    // The file holds an API key: owner only.
    if let Ok(mut f) = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&path) {
        let _ = write!(f, "api_key={}\nmodel={}\nauto={}\n", s.key, s.model, s.auto as u8);
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
}

// ---------------------------------------------------------------- state

struct Stream {
    label: gtk::Label,
    text: String,
}

struct Call {
    id: String,
    name: String,
    args: Result<Value, String>,
}

/// The tool calls of one model reply, run one after another.
struct Turn {
    run: u64,
    calls: Vec<Call>,
    results: RefCell<Vec<Option<String>>>,
    images: RefCell<Vec<String>>,
    flushed: Cell<bool>,
}

pub struct Chat {
    scroll: gtk::ScrolledWindow,
    log: gtk::Box,
    empty: gtk::Widget,
    input: gtk::TextView,
    send: gtk::Button,
    status: gtk::Box,
    status_label: gtk::Label,
    settings_button: gtk::MenuButton,
    messages: RefCell<Vec<Value>>,
    settings: RefCell<Settings>,
    /// Bumped by every new request and by Stop; stale events and callbacks check it.
    run: Cell<u64>,
    busy: Cell<bool>,
    steps: Cell<usize>,
    stream: RefCell<Option<Stream>>,
    turn: RefCell<Option<Rc<Turn>>>,
}

// ---------------------------------------------------------------- markup

fn inline(s: &str) -> String {
    let (mut out, mut bold, mut code) = (String::new(), false, false);
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '`' {
            out += if code { "</tt>" } else { "<tt>" };
            code = !code;
        } else if c == '*' && !code && it.peek() == Some(&'*') {
            it.next();
            out += if bold { "</b>" } else { "<b>" };
            bold = !bold;
        } else {
            out.push(c);
        }
    }
    if code {
        out += "</tt>";
    }
    if bold {
        out += "</b>";
    }
    out
}

/// A small subset of Markdown (headings, bullets, **bold**, `code`, fences) as Pango markup.
fn markup(text: &str) -> String {
    let (mut out, mut fence) = (String::new(), false);
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            fence = !fence;
            continue;
        }
        let esc = glib::markup_escape_text(line);
        if fence {
            out += &format!("<tt>{esc}</tt>\n");
            continue;
        }
        let t = esc.as_str().trim_start();
        if let Some(h) = t.strip_prefix("### ").or_else(|| t.strip_prefix("## ")).or_else(|| t.strip_prefix("# ")) {
            out += &format!("<b>{}</b>\n", inline(h));
        } else if let Some(b) = t.strip_prefix("- ").or_else(|| t.strip_prefix("* ")) {
            out += &format!("•  {}\n", inline(b));
        } else {
            out += &format!("{}\n", inline(t));
        }
    }
    out.trim_end().to_owned()
}

fn text_label(selectable: bool) -> gtk::Label {
    gtk::Label::builder()
        .wrap(true)
        .wrap_mode(gtk::pango::WrapMode::WordChar)
        .xalign(0.0)
        .max_width_chars(40)
        .selectable(selectable)
        .use_markup(true)
        .build()
}

// ---------------------------------------------------------------- transcript

fn scroll_end(chat: &Chat) {
    let adj = chat.scroll.vadjustment();
    glib::timeout_add_local_once(Duration::from_millis(30), move || adj.set_value(adj.upper() - adj.page_size()));
}

fn add_user(chat: &Chat, text: &str) {
    let label = text_label(true);
    label.set_use_markup(false);
    label.set_label(text);
    let bubble = gtk::Box::builder().css_classes(["altair-user"]).halign(gtk::Align::End).margin_start(36).build();
    bubble.append(&label);
    chat.log.append(&bubble);
    scroll_end(chat);
}

fn add_note(chat: &Chat, text: &str, error: bool) {
    let label = text_label(true);
    label.set_label(&glib::markup_escape_text(text));
    label.add_css_class(if error { "error" } else { "dim-label" });
    chat.log.append(&label);
    scroll_end(chat);
}

fn append_text(chat: &Chat, delta: &str) {
    let mut stream = chat.stream.borrow_mut();
    let st = stream.get_or_insert_with(|| {
        let label = text_label(true);
        chat.log.append(&label);
        Stream { label, text: String::new() }
    });
    st.text += delta;
    st.label.set_markup(&markup(&st.text));
    drop(stream);
    scroll_end(chat);
}

fn title_of(name: &str) -> &str {
    match name {
        "get_app_state" => "App state",
        "list_images" => "List images",
        "open_image" => "Open image",
        "image_stats" => "Image statistics",
        "view_image" => "View image",
        "read_fits_header" => "Read FITS header",
        "modify_fits_header" => "Edit FITS header",
        "list_masks" => "List masks",
        "create_mask" => "Create mask",
        "update_mask" => "Update mask",
        "assign_mask" => "Assign mask",
        "preview_mask" => "Preview mask",
        "delete_mask" => "Delete mask",
        other => other,
    }
}

struct Row {
    spinner: gtk::Spinner,
    icon: gtk::Image,
    detail: gtk::Label,
    approval: gtk::Box,
    allow: gtk::Button,
    deny: gtk::Button,
    always: gtk::Button,
    question: gtk::Label,
    args_text: String,
}

fn add_tool_row(chat: &Chat, call: &Call) -> Row {
    let args_text = match &call.args {
        Ok(v) => serde_json::to_string_pretty(v).unwrap_or_default(),
        Err(e) => e.clone(),
    };
    let compact = call.args.as_ref().map(|v| v.to_string()).unwrap_or_default();
    let compact = if compact == "{}" { String::new() } else { compact };
    let spinner = gtk::Spinner::builder().spinning(true).build();
    let icon = gtk::Image::builder().visible(false).build();
    let title = gtk::Label::builder().xalign(0.0).hexpand(true).ellipsize(gtk::pango::EllipsizeMode::End).max_width_chars(34).use_markup(true).build();
    title.set_markup(&format!("<b>{}</b>  <span alpha=\"55%\">{}</span>", glib::markup_escape_text(title_of(&call.name)), glib::markup_escape_text(&compact)));
    let head = gtk::Box::builder().spacing(8).build();
    head.append(&spinner);
    head.append(&icon);
    head.append(&title);
    let detail = gtk::Label::builder().wrap(true).wrap_mode(gtk::pango::WrapMode::Char).xalign(0.0).max_width_chars(40).selectable(true)
        .css_classes(["monospace", "caption"]).label(&args_text).build();
    let scroller = gtk::ScrolledWindow::builder().max_content_height(260).propagate_natural_height(true).hscrollbar_policy(gtk::PolicyType::Never).child(&detail).build();
    let expander = gtk::Expander::builder().label_widget(&head).child(&scroller).build();

    let question = gtk::Label::builder().wrap(true).xalign(0.0).max_width_chars(40).build();
    let (allow, deny, always) = (
        gtk::Button::builder().label(tr("Allow")).css_classes(["suggested-action"]).build(),
        gtk::Button::builder().label(tr("Deny")).build(),
        gtk::Button::builder().label("Always allow").css_classes(["flat"]).tooltip_text("Stop asking for changes like this").build(),
    );
    let buttons = gtk::Box::builder().spacing(6).build();
    buttons.append(&allow);
    buttons.append(&deny);
    buttons.append(&always);
    let approval = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(6).margin_top(6).visible(false).build();
    approval.append(&question);
    approval.append(&buttons);

    let row = gtk::Box::builder().orientation(gtk::Orientation::Vertical).css_classes(["altair-tool"]).build();
    row.append(&expander);
    row.append(&approval);
    chat.log.append(&row);
    scroll_end(chat);
    Row { spinner, icon, detail, approval, allow, deny, always, question, args_text }
}

fn finish_row(row: &Row, result: &str, ok: bool) {
    row.spinner.set_spinning(false);
    row.spinner.set_visible(false);
    row.approval.set_visible(false);
    row.icon.set_icon_name(Some(if ok { "object-select-symbolic" } else { "dialog-error-symbolic" }));
    row.icon.set_visible(true);
    if !ok {
        row.icon.add_css_class("error");
    }
    let shown: String = result.chars().take(3000).collect();
    row.detail.set_label(&format!("{}\n\n→ {}{}", row.args_text, shown, if shown.len() < result.len() { "\n…" } else { "" }));
}

fn set_status(chat: &Chat, text: Option<&str>) {
    chat.status.set_visible(text.is_some());
    if let Some(t) = text {
        chat.status_label.set_label(t);
    }
}

fn set_busy(chat: &Chat, busy: bool) {
    chat.busy.set(busy);
    chat.send.set_icon_name(if busy { "media-playback-stop-symbolic" } else { "go-up-symbolic" });
    chat.send.set_tooltip_text(Some(tr(if busy { "Stop" } else { "Send" })));
    if !busy {
        set_status(chat, None);
    }
}

// ---------------------------------------------------------------- network (worker thread)

enum Ev {
    Text(String),
    Done(String, Vec<(String, String, String)>),
    Fail(String),
}

fn api_error(body: &str) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| body.chars().take(300).collect())
}

fn stream_request(settings: Settings, messages: Vec<Value>, run: u64, tx: mpsc::Sender<(u64, Ev)>) {
    let send = |e: Ev| tx.send((run, e)).is_ok();
    let mut all = vec![json!({"role": "system", "content": SYSTEM})];
    all.extend(messages);
    let body = json!({"model": settings.model, "messages": all, "tools": tools::definitions(), "stream": true});
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(90)).build();
    let response = agent
        .post(ENDPOINT)
        .set("Authorization", &format!("Bearer {}", settings.key))
        .set("HTTP-Referer", "https://github.com/dsopus")
        .set("X-Title", "DSOpus Altair")
        .send_json(body);
    let response = match response {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let msg = api_error(&r.into_string().unwrap_or_default());
            send(Ev::Fail(format!("OpenRouter error {code}: {msg}")));
            return;
        }
        Err(e) => {
            send(Ev::Fail(format!("Network error: {e}")));
            return;
        }
    };
    let (mut content, mut calls): (String, Vec<(String, String, String)>) = (String::new(), vec![]);
    for line in std::io::BufReader::new(response.into_reader()).lines() {
        let Ok(line) = line else {
            send(Ev::Fail("Connection interrupted".into()));
            return;
        };
        let Some(data) = line.strip_prefix("data:").map(str::trim) else { continue };
        if data == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(e) = v.get("error") {
            send(Ev::Fail(format!("OpenRouter: {}", e["message"].as_str().unwrap_or("stream error"))));
            return;
        }
        let delta = &v["choices"][0]["delta"];
        if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
            content += t;
            if !send(Ev::Text(t.to_owned())) {
                return;
            }
        }
        for tc in delta["tool_calls"].as_array().into_iter().flatten() {
            let i = tc["index"].as_u64().unwrap_or(0) as usize;
            while calls.len() <= i {
                calls.push(Default::default());
            }
            if let Some(id) = tc["id"].as_str().filter(|s| !s.is_empty()) {
                calls[i].0 = id.to_owned();
            }
            if let Some(n) = tc["function"]["name"].as_str().filter(|s| !s.is_empty()) {
                if calls[i].1.is_empty() {
                    calls[i].1 = n.to_owned();
                }
            }
            if let Some(a) = tc["function"]["arguments"].as_str() {
                calls[i].2 += a;
            }
        }
    }
    let calls = calls
        .into_iter()
        .enumerate()
        .filter(|(_, c)| !c.1.is_empty())
        .map(|(i, (id, name, args))| (if id.is_empty() { format!("call_{run}_{i}") } else { id }, name, args))
        .collect();
    send(Ev::Done(content, calls));
}

// ---------------------------------------------------------------- the agent loop

fn strip_images(messages: &mut [Value]) {
    for m in messages {
        if let Some(parts) = m["content"].as_array_mut() {
            for p in parts.iter_mut().filter(|p| p["type"] == "image_url") {
                *p = json!({"type": "text", "text": "[earlier image omitted]"});
            }
        }
    }
}

fn request(s: &App, chat: &Rc<Chat>) {
    let run = chat.run.get();
    set_status(chat, Some("Thinking…"));
    let (tx, rx) = mpsc::channel();
    let (settings, messages) = (chat.settings.borrow().clone(), chat.messages.borrow().clone());
    std::thread::spawn(move || stream_request(settings, messages, run, tx));
    let (s, chat) = (s.clone(), chat.clone());
    glib::timeout_add_local(Duration::from_millis(40), move || {
        loop {
            match rx.try_recv() {
                Ok((r, _)) if r != chat.run.get() => return glib::ControlFlow::Break,
                Ok((_, Ev::Text(t))) => append_text(&chat, &t),
                Ok((_, Ev::Done(content, calls))) => {
                    on_reply(&s, &chat, content, calls);
                    return glib::ControlFlow::Break;
                }
                Ok((_, Ev::Fail(e))) => {
                    chat.stream.take();
                    add_note(&chat, &e, true);
                    set_busy(&chat, false);
                    return glib::ControlFlow::Break;
                }
                Err(mpsc::TryRecvError::Empty) => return glib::ControlFlow::Continue,
                Err(mpsc::TryRecvError::Disconnected) => {
                    if chat.run.get() == run && chat.busy.get() {
                        add_note(&chat, "Connection closed unexpectedly", true);
                        set_busy(&chat, false);
                    }
                    return glib::ControlFlow::Break;
                }
            }
        }
    })
    ;
}

fn on_reply(s: &App, chat: &Rc<Chat>, content: String, raw: Vec<(String, String, String)>) {
    chat.stream.take();
    let mut msg = json!({"role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) }});
    if !raw.is_empty() {
        msg["tool_calls"] = raw.iter().map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": if args.is_empty() { "{}" } else { args }}})).collect();
    }
    if !content.is_empty() || !raw.is_empty() {
        chat.messages.borrow_mut().push(msg);
    }
    if raw.is_empty() {
        if content.is_empty() {
            add_note(chat, "The model returned an empty reply.", false);
        }
        return set_busy(chat, false);
    }
    let calls: Vec<Call> = raw
        .into_iter()
        .map(|(id, name, args)| Call { id, name, args: serde_json::from_str(if args.is_empty() { "{}" } else { &args }).map_err(|e| format!("invalid JSON arguments: {e}")) })
        .collect();
    let turn = Rc::new(Turn {
        run: chat.run.get(),
        results: RefCell::new(vec![None; calls.len()]),
        images: RefCell::new(vec![]),
        flushed: Cell::new(false),
        calls,
    });
    *chat.turn.borrow_mut() = Some(turn.clone());
    chat.steps.set(chat.steps.get() + 1);
    run_call(s, chat, &turn, 0);
}

/// Writes the tool results (and any pictures) into the conversation, once.
fn flush(chat: &Chat, turn: &Turn) {
    if turn.flushed.replace(true) {
        return;
    }
    let mut messages = chat.messages.borrow_mut();
    for (call, result) in turn.calls.iter().zip(turn.results.borrow().iter()) {
        let text = result.clone().unwrap_or_else(|| "Cancelled by the user before this tool ran.".into());
        messages.push(json!({"role": "tool", "tool_call_id": call.id, "content": text}));
    }
    let images = turn.images.borrow();
    if !images.is_empty() {
        strip_images(&mut messages);
        let mut parts = vec![json!({"type": "text", "text": "Picture(s) returned by the tool call(s) above."})];
        parts.extend(images.iter().map(|b| json!({"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{b}")}})));
        messages.push(json!({"role": "user", "content": parts}));
    }
}

fn run_call(s: &App, chat: &Rc<Chat>, turn: &Rc<Turn>, i: usize) {
    if chat.run.get() != turn.run {
        return;
    }
    let Some(call) = turn.calls.get(i) else {
        flush(chat, turn);
        chat.turn.take();
        if chat.steps.get() >= MAX_STEPS {
            add_note(chat, "Stopped: too many steps for one request. Ask me to continue if needed.", false);
            return set_busy(chat, false);
        }
        return request(s, chat);
    };
    set_status(chat, Some("Working…"));
    let row = Rc::new(add_tool_row(chat, call));
    let fired = Rc::new(Cell::new(false));
    // Called exactly once per tool call, whatever happens.
    let finish: Rc<dyn Fn(Result<tools::Out, String>)> = {
        let (s, chat, turn, row, fired) = (s.clone(), chat.clone(), turn.clone(), row.clone(), fired.clone());
        Rc::new(move |result| {
            if fired.replace(true) || chat.run.get() != turn.run {
                return;
            }
            let (text, ok) = match result {
                Ok(tools::Out::Text(t)) => (t, true),
                Ok(tools::Out::Image(t, jpeg)) => {
                    turn.images.borrow_mut().push(jpeg);
                    (t, true)
                }
                Err(e) => (format!("Error: {e}"), false),
            };
            let text: String = text.chars().take(RESULT_LIMIT).collect();
            finish_row(&row, &text, ok);
            turn.results.borrow_mut()[i] = Some(text);
            run_call(&s, &chat, &turn, i + 1);
        })
    };
    let args = match &call.args {
        Ok(v) => v.clone(),
        Err(e) => return finish(Err(e.clone())),
    };
    let name = call.name.clone();
    let started = Rc::new(Cell::new(false));
    let go = {
        let (s, chat, turn, finish, started, name, args) = (s.clone(), chat.clone(), turn.clone(), finish.clone(), started, name.clone(), args.clone());
        Rc::new(move || {
            if started.replace(true) || chat.run.get() != turn.run {
                return;
            }
            set_status(&chat, Some("Working…"));
            let f = finish.clone();
            tools::run(&s, &name, args.clone(), Box::new(move |r| f(r)));
        })
    };
    let ask = tools::approval(s, &name, &args).filter(|_| !chat.settings.borrow().auto);
    match ask {
        None => go(),
        Some(question) => {
            row.question.set_label(&question);
            row.approval.set_visible(true);
            row.spinner.set_spinning(false);
            set_status(chat, Some("Waiting for your approval…"));
            let g = go.clone();
            row.allow.connect_clicked(move |_| g());
            let f = finish.clone();
            row.deny.connect_clicked(move |_| f(Err("The user denied this action.".into())));
            let (g, ch) = (go, chat.clone());
            row.always.connect_clicked(move |_| {
                ch.settings.borrow_mut().auto = true;
                save_settings(&ch.settings.borrow());
                g();
            });
        }
    }
}

fn submit(s: &App, chat: &Rc<Chat>, text: &str) {
    let text = text.trim();
    if text.is_empty() || chat.busy.get() {
        return;
    }
    if chat.settings.borrow().key.is_empty() {
        add_note(chat, "Add your OpenRouter API key first (gear icon above).", true);
        chat.settings_button.popup();
        return;
    }
    chat.empty.set_visible(false);
    add_user(chat, text);
    chat.messages.borrow_mut().push(json!({"role": "user", "content": text}));
    chat.run.set(chat.run.get() + 1);
    chat.steps.set(0);
    set_busy(chat, true);
    request(s, chat);
}

fn stop(chat: &Rc<Chat>) {
    chat.run.set(chat.run.get() + 1);
    if let Some(st) = chat.stream.take().filter(|st| !st.text.is_empty()) {
        chat.messages.borrow_mut().push(json!({"role": "assistant", "content": st.text}));
    }
    if let Some(turn) = chat.turn.take() {
        flush(chat, &turn);
    }
    if chat.busy.get() {
        add_note(chat, "Stopped.", false);
    }
    set_busy(chat, false);
}

fn new_chat(chat: &Rc<Chat>) {
    stop(chat);
    chat.messages.borrow_mut().clear();
    while let Some(c) = chat.log.first_child() {
        chat.log.remove(&c);
    }
    chat.log.append(&chat.empty);
    chat.empty.set_visible(true);
}

// ---------------------------------------------------------------- widgets

fn settings_popover(chat_settings: &RefCell<Settings>) -> (gtk::Popover, Vec<gtk::Widget>) {
    let st = chat_settings.borrow().clone();
    let body = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(8).margin_top(10).margin_bottom(10).margin_start(10).margin_end(10).width_request(300).build();
    let key = gtk::PasswordEntry::builder().show_peek_icon(true).placeholder_text("sk-or-…").build();
    key.set_text(&st.key);
    let model = gtk::Entry::builder().text(&st.model).placeholder_text(DEFAULT_MODEL).build();
    let auto = gtk::CheckButton::builder().label("Don’t ask before opening images, editing headers or deleting masks").active(st.auto).build();
    if let Some(l) = auto.child().and_downcast::<gtk::Label>() {
        l.set_wrap(true);
        l.set_max_width_chars(36);
    }
    let heading = |t: &str| gtk::Label::builder().label(t).xalign(0.0).css_classes(["heading"]).build();
    body.append(&heading("OpenRouter API key"));
    body.append(&key);
    body.append(&heading("Model"));
    body.append(&model);
    body.append(&auto);
    body.append(&gtk::LinkButton::with_label("https://openrouter.ai/keys", "Get an API key"));
    let pop = gtk::Popover::builder().child(&body).build();
    (pop, vec![key.upcast(), model.upcast(), auto.upcast()])
}

pub fn build(s: &App) -> gtk::Box {
    // Styles for this card.
    let css = gtk::CssProvider::new();
    css.load_from_string(
        ".altair-user { background: alpha(@accent_bg_color, 0.16); border-radius: 12px; padding: 7px 11px; }\n\
         .altair-tool { background: alpha(currentColor, 0.06); border-radius: 8px; padding: 5px 8px; }\n\
         .altair-input { border-radius: 12px; padding: 6px 8px; background: alpha(currentColor, 0.05); border: 1px solid alpha(currentColor, 0.12); }\n\
         .altair-input:focus-within { border-color: @accent_bg_color; }\n\
         .altair-input textview, .altair-input textview text { background: transparent; }\n",
    );
    if let Some(display) = gdk::Display::default() {
        gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    }

    let settings = RefCell::new(load_settings());
    let (popover, fields) = settings_popover(&settings);
    let settings_button = gtk::MenuButton::builder().icon_name("emblem-system-symbolic").tooltip_text(tr("Settings")).popover(&popover).css_classes(["flat", "circular"]).build();
    let new_button = gtk::Button::builder().icon_name("list-add-symbolic").tooltip_text(tr("New chat")).css_classes(["flat", "circular"]).build();
    let model_label = gtk::Label::builder().label(settings.borrow().model.clone()).css_classes(["dim-label", "caption"]).hexpand(true).xalign(0.0).ellipsize(gtk::pango::EllipsizeMode::Middle).build();
    let top = gtk::Box::builder().spacing(4).build();
    top.append(&gtk::Image::from_icon_name("starred-symbolic"));
    top.append(&model_label);
    top.append(&new_button);
    top.append(&settings_button);

    // Transcript with the empty-state suggestions.
    let log = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(10).margin_top(6).margin_bottom(6).margin_start(4).margin_end(4).build();
    let empty = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(8).margin_top(24).build();
    empty.append(&gtk::Label::builder().label("<big><b>Altair</b></big>").use_markup(true).build());
    empty.append(&gtk::Label::builder().label("I can open images, edit masks and read or change the FITS header.").wrap(true).max_width_chars(36).justify(gtk::Justification::Center).css_classes(["dim-label"]).build());
    let chips: Vec<gtk::Button> = ["What’s in the FITS header?", "Mask the brightest stars", "Mask the nebula and exclude the stars"]
        .iter()
        .map(|t| {
            let b = gtk::Button::builder().label(*t).css_classes(["pill"]).build();
            b.set_halign(gtk::Align::Center);
            empty.append(&b);
            b
        })
        .collect();
    log.append(&empty);
    let scroll = gtk::ScrolledWindow::builder().child(&log).vexpand(true).hscrollbar_policy(gtk::PolicyType::Never).height_request(420).css_classes(["card"]).build();

    let status_label = gtk::Label::builder().label("Thinking…").css_classes(["dim-label", "caption"]).build();
    let status = gtk::Box::builder().spacing(8).visible(false).margin_start(4).build();
    status.append(&gtk::Spinner::builder().spinning(true).build());
    status.append(&status_label);

    // Input: multi-line, Enter sends, Shift+Enter inserts a new line.
    let input = gtk::TextView::builder().wrap_mode(gtk::WrapMode::WordChar).accepts_tab(false).top_margin(4).bottom_margin(4).left_margin(4).right_margin(4).build();
    let hint = gtk::Label::builder().label(tr("Ask Altair…")).css_classes(["dim-label"]).halign(gtk::Align::Start).valign(gtk::Align::Start).margin_top(4).margin_start(8).can_target(false).build();
    let typed = gtk::ScrolledWindow::builder().child(&input).min_content_height(40).max_content_height(150).propagate_natural_height(true).hscrollbar_policy(gtk::PolicyType::Never).build();
    let overlay = gtk::Overlay::builder().child(&typed).build();
    overlay.add_overlay(&hint);
    let buffer = input.buffer();
    let h = hint.clone();
    buffer.connect_changed(move |b| h.set_visible(b.char_count() == 0));
    let send = gtk::Button::builder().icon_name("go-up-symbolic").tooltip_text(tr("Send")).css_classes(["circular", "suggested-action"]).halign(gtk::Align::End).build();
    let bar = gtk::Box::builder().spacing(6).build();
    bar.append(&gtk::Label::builder().label("Enter sends · Shift+Enter new line").css_classes(["dim-label", "caption"]).hexpand(true).xalign(0.0).build());
    bar.append(&send);
    let input_box = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(4).css_classes(["altair-input"]).build();
    input_box.append(&overlay);
    input_box.append(&bar);

    let root = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(8).build();
    root.append(&top);
    root.append(&scroll);
    root.append(&status);
    root.append(&input_box);

    let chat = Rc::new(Chat {
        scroll, log, empty: empty.upcast(), input: input.clone(), send: send.clone(), status, status_label, settings_button,
        messages: Default::default(), settings, run: Cell::new(0), busy: Cell::new(false), steps: Cell::new(0),
        stream: Default::default(), turn: Default::default(),
    });

    // Settings fields write through to the file as they change.
    let (key, model, auto) = (fields[0].clone().downcast::<gtk::PasswordEntry>().unwrap(), fields[1].clone().downcast::<gtk::Entry>().unwrap(), fields[2].clone().downcast::<gtk::CheckButton>().unwrap());
    let update = {
        let (chat, key, model, auto) = (chat.clone(), key.clone(), model.clone(), auto.clone());
        Rc::new(move || {
            let mut st = chat.settings.borrow_mut();
            st.key = key.text().trim().to_owned();
            st.model = if model.text().trim().is_empty() { DEFAULT_MODEL.into() } else { model.text().trim().to_owned() };
            st.auto = auto.is_active();
            save_settings(&st);
            model_label.set_label(&st.model);
        })
    };
    let u = update.clone();
    key.connect_changed(move |_| u());
    let u = update.clone();
    model.connect_changed(move |_| u());
    auto.connect_toggled(move |_| update());

    let (st, ch) = (s.clone(), chat.clone());
    send.connect_clicked(move |_| {
        if ch.busy.get() {
            stop(&ch);
        } else {
            let buf = ch.input.buffer();
            let text = buf.text(&buf.start_iter(), &buf.end_iter(), false).to_string();
            if !text.trim().is_empty() {
                buf.set_text("");
                submit(&st, &ch, &text);
            }
        }
    });
    let (st, ch) = (s.clone(), chat.clone());
    let keys = gtk::EventControllerKey::new();
    keys.connect_key_pressed(move |_, key, _, mods| {
        use gdk::Key as K;
        match key {
            K::Return | K::KP_Enter if !mods.contains(gdk::ModifierType::SHIFT_MASK) => {
                let buf = ch.input.buffer();
                let text = buf.text(&buf.start_iter(), &buf.end_iter(), false).to_string();
                if !ch.busy.get() && !text.trim().is_empty() {
                    buf.set_text("");
                    submit(&st, &ch, &text);
                }
                glib::Propagation::Stop
            }
            K::Escape if ch.busy.get() => {
                stop(&ch);
                glib::Propagation::Stop
            }
            _ => glib::Propagation::Proceed,
        }
    });
    input.add_controller(keys);
    for b in chips {
        let (st, ch) = (s.clone(), chat.clone());
        b.connect_clicked(move |b| submit(&st, &ch, &b.label().unwrap_or_default()));
    }
    let ch = chat.clone();
    new_button.connect_clicked(move |_| new_chat(&ch));

    *s.altair.borrow_mut() = Some(chat);
    root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_subset_is_balanced_markup() {
        let m = markup("## Title\n- one **bold** and `a<b`\n```\nx & y\n```\n**open");
        assert!(m.contains("<b>Title</b>") && m.contains("•  one <b>bold</b> and <tt>a&lt;b</tt>") && m.contains("<tt>x &amp; y</tt>"));
        assert!(m.ends_with("<b>open</b>"));
    }

    #[test]
    fn api_errors_are_readable() {
        assert_eq!(api_error("{\"error\":{\"message\":\"No auth\"}}"), "No auth");
    }
}
