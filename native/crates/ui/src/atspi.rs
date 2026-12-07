//! AT-SPI2, platform-neutral half: the object tree a screen reader (Orca) sees and the answer to
//! every method call it makes, as D-Bus messages (`crate::dbus`). `linux.rs` owns the socket and
//! feeds calls in; actions come back as `a11y::Action`s. Tested on every OS.
//!
//! Objects: the application root (`/org/a11y/atspi/accessible/root`, role APPLICATION), one
//! window under it (`…/window`, role FRAME), and one object per node (`…/n<id>`). Interfaces and
//! members follow at-spi2-core's `xml/*.xml` introspection files.

use crate::a11y::{Action, Node, Role};
use crate::dbus::{Message, Value};
use crate::uia;

pub const ROOT: &str = "/org/a11y/atspi/accessible/root";
pub const WINDOW: &str = "/org/a11y/atspi/accessible/window";
const PREFIX: &str = "/org/a11y/atspi/accessible/n";

const ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const APPLICATION: &str = "org.a11y.atspi.Application";
const COMPONENT: &str = "org.a11y.atspi.Component";
const ACTION: &str = "org.a11y.atspi.Action";
const VALUE: &str = "org.a11y.atspi.Value";
const TEXT: &str = "org.a11y.atspi.Text";
const PROPS: &str = "org.freedesktop.DBus.Properties";
const EVENT_OBJECT: &str = "org.a11y.atspi.Event.Object";
const EVENT_FOCUS: &str = "org.a11y.atspi.Event.Focus";
const EVENT_WINDOW: &str = "org.a11y.atspi.Event.Window";

/// Current process locale from `LC_ALL` / `LC_MESSAGES` / `LANG`, falling back to `en_US.UTF-8`.
fn system_locale() -> String {
    for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(v) = std::env::var(var) {
            let v = v.trim();
            if !v.is_empty() && v != "C" && v != "POSIX" {
                return v.to_string();
            }
        }
    }
    "en_US.UTF-8".to_string()
}

// AtspiStateType bits.
pub const STATE_ACTIVE: u32 = 1;
pub const STATE_CHECKED: u32 = 4;
pub const STATE_EDITABLE: u32 = 7;
pub const STATE_ENABLED: u32 = 8;
pub const STATE_FOCUSABLE: u32 = 11;
pub const STATE_FOCUSED: u32 = 12;
pub const STATE_MULTI_LINE: u32 = 17;
pub const STATE_SELECTABLE: u32 = 22;
pub const STATE_SELECTED: u32 = 23;
pub const STATE_SENSITIVE: u32 = 24;
pub const STATE_SHOWING: u32 = 25;
pub const STATE_SINGLE_LINE: u32 = 26;
pub const STATE_VISIBLE: u32 = 30;

/// Which object a path names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Obj {
    App,
    Window,
    Node(u64),
}

pub fn path_of(o: Obj) -> String {
    match o {
        Obj::App => ROOT.into(),
        Obj::Window => WINDOW.into(),
        Obj::Node(id) => format!("{PREFIX}{id}"),
    }
}

pub fn obj_of(path: &str) -> Option<Obj> {
    match path {
        ROOT => Some(Obj::App),
        WINDOW => Some(Obj::Window),
        p => p.strip_prefix(PREFIX)?.parse().ok().map(Obj::Node),
    }
}

/// One frame's view of the app, for answering calls.
pub struct Tree<'a> {
    pub nodes: &'a [Node],
    pub focus: Option<u64>,
    /// Our unique bus name (":1.42").
    pub bus: &'a str,
    pub title: &'a str,
    /// The desktop object the registry gave back from `Embed`.
    pub desktop: (&'a str, &'a str),
    /// The window's top-left on screen (pixels) and its scale.
    pub origin: (i32, i32),
    pub scale: f32,
    /// The window's size in logical points.
    pub size: (f32, f32),
    pub app_id: i32,
}

/// The state set (`au`, two words) of a node.
pub fn states(n: &Node, focus: Option<u64>) -> [u32; 2] {
    let mut bits = 0u64;
    let mut set = |b: u32| bits |= 1 << b;
    set(STATE_VISIBLE);
    set(STATE_SHOWING);
    if n.enabled {
        set(STATE_ENABLED);
        set(STATE_SENSITIVE);
    }
    if n.role.focusable() {
        set(STATE_FOCUSABLE);
    }
    if n.focused || focus == Some(n.id) {
        set(STATE_FOCUSED);
    }
    if matches!(n.role, Role::Tab | Role::ListItem) {
        set(STATE_SELECTABLE);
    }
    if n.selected {
        set(STATE_SELECTED);
    }
    if n.role == Role::CheckBox && n.value.as_deref() == Some("1") {
        set(STATE_CHECKED);
    }
    if n.role.editable() {
        set(STATE_EDITABLE);
        set(if n.role == Role::TextArea { STATE_MULTI_LINE } else { STATE_SINGLE_LINE });
    }
    [bits as u32, (bits >> 32) as u32]
}

fn has_text(n: &Node) -> bool {
    n.role.editable() || n.role == Role::StaticText
}

/// The interfaces an object implements.
pub fn interfaces(o: Obj, n: Option<&Node>) -> Vec<&'static str> {
    let mut v = vec![ACCESSIBLE];
    match (o, n) {
        (Obj::App, _) => v.push(APPLICATION),
        (Obj::Window, _) => v.push(COMPONENT),
        (Obj::Node(_), Some(n)) => {
            v.push(COMPONENT);
            if !actions(n).is_empty() {
                v.push(ACTION);
            }
            if n.role == Role::Slider {
                v.push(VALUE);
            }
            if has_text(n) {
                v.push(TEXT);
            }
        }
        _ => {}
    }
    v
}

/// The Action interface's actions of a node: (name, what it does).
pub fn actions(n: &Node) -> Vec<(&'static str, Action)> {
    match n.role {
        Role::Button | Role::PopUpButton => vec![("click", Action::Press)],
        Role::CheckBox => vec![("toggle", Action::Press)],
        Role::Tab | Role::ListItem => vec![("select", Action::Press)],
        Role::Slider => vec![("increment", Action::Increment), ("decrement", Action::Decrement)],
        _ => vec![],
    }
}

fn text_of(n: &Node) -> String {
    let t = if n.role == Role::StaticText { n.value.clone().unwrap_or_else(|| n.label.clone()) } else { n.value.clone().unwrap_or_default() };
    if n.role == Role::SecureTextField {
        "\u{2022}".repeat(t.chars().count())
    } else {
        t
    }
}

fn entry(k: &str, v: Value) -> Value {
    Value::Entry(Box::new(Value::str(k)), Box::new(v))
}

impl Tree<'_> {
    fn node(&self, id: u64) -> Option<&Node> {
        uia::find(self.nodes, id)
    }
    fn r(&self, o: Obj) -> Value {
        Value::obj_ref(self.bus, &path_of(o))
    }
    fn null_ref(&self) -> Value {
        Value::obj_ref("", "/org/a11y/atspi/null")
    }
    fn parent(&self, o: Obj) -> Value {
        match o {
            Obj::App => Value::obj_ref(self.desktop.0, self.desktop.1),
            Obj::Window => self.r(Obj::App),
            Obj::Node(id) => match self.node(id).and_then(|n| uia::parent_of(self.nodes, n)) {
                Some(p) => self.r(Obj::Node(p)),
                None => self.r(Obj::Window),
            },
        }
    }
    pub fn children(&self, o: Obj) -> Vec<Obj> {
        match o {
            Obj::App => vec![Obj::Window],
            Obj::Window => uia::children(self.nodes, None).into_iter().map(Obj::Node).collect(),
            Obj::Node(id) => uia::children(self.nodes, Some(id)).into_iter().map(Obj::Node).collect(),
        }
    }
    fn index_in_parent(&self, o: Obj) -> i32 {
        let parent = match o {
            Obj::App => return -1,
            Obj::Window => Obj::App,
            Obj::Node(id) => match self.node(id).and_then(|n| uia::parent_of(self.nodes, n)) {
                Some(p) => Obj::Node(p),
                None => Obj::Window,
            },
        };
        self.children(parent).iter().position(|c| *c == o).map(|i| i as i32).unwrap_or(-1)
    }
    fn role(&self, o: Obj) -> (u32, &'static str) {
        match o {
            Obj::App => (75, "application"),
            Obj::Window => (23, "frame"),
            Obj::Node(id) => self.node(id).map(|n| (n.role.atspi_role_id(), n.role.atspi_role())).unwrap_or((0, "invalid")),
        }
    }
    fn name(&self, o: Obj) -> String {
        match o {
            Obj::App | Obj::Window => self.title.to_string(),
            Obj::Node(id) => self.node(id).map(|n| n.label.clone()).unwrap_or_default(),
        }
    }
    fn description(&self, o: Obj) -> String {
        match o {
            Obj::Node(id) => self.node(id).filter(|n| n.role == Role::Image).and_then(|n| n.value.clone()).unwrap_or_default(),
            _ => String::new(),
        }
    }
    fn state(&self, o: Obj) -> [u32; 2] {
        match o {
            Obj::App => [0, 0],
            Obj::Window => {
                let b = (1u64 << STATE_ACTIVE) | (1 << STATE_VISIBLE) | (1 << STATE_SHOWING) | (1 << STATE_ENABLED) | (1 << STATE_SENSITIVE);
                [b as u32, (b >> 32) as u32]
            }
            Obj::Node(id) => self.node(id).map(|n| states(n, self.focus)).unwrap_or([1 << 6, 0]), // DEFUNCT
        }
    }
    /// Extents (x, y, w, h) in screen (coord 0) or window (1, 2) pixels.
    pub fn extents(&self, o: Obj, coord: u32) -> (i32, i32, i32, i32) {
        let s = self.scale;
        let (x, y, w, h) = match o {
            Obj::App => (0.0, 0.0, 0.0, 0.0),
            Obj::Window => (0.0, 0.0, self.size.0 * s, self.size.1 * s),
            Obj::Node(id) => self.node(id).map(|n| (n.rect.x * s, n.rect.y * s, n.rect.w * s, n.rect.h * s)).unwrap_or_default(),
        };
        let (ox, oy) = if coord == 0 { self.origin } else { (0, 0) };
        (ox + x.round() as i32, oy + y.round() as i32, w.round() as i32, h.round() as i32)
    }
    fn at_point(&self, x: i32, y: i32, coord: u32) -> Value {
        let (ox, oy) = if coord == 0 { self.origin } else { (0, 0) };
        let (lx, ly) = ((x - ox) as f32 / self.scale, (y - oy) as f32 / self.scale);
        match uia::at_point(self.nodes, lx, ly) {
            Some(id) => self.r(Obj::Node(id)),
            None => self.null_ref(),
        }
    }

    fn property(&self, o: Obj, iface: &str, prop: &str) -> Option<Value> {
        let n = match o {
            Obj::Node(id) => self.node(id),
            _ => None,
        };
        Some(match (iface, prop) {
            (ACCESSIBLE, "Name") => Value::str(self.name(o)),
            (ACCESSIBLE, "Description") => Value::str(self.description(o)),
            (ACCESSIBLE, "Parent") => self.parent(o),
            (ACCESSIBLE, "ChildCount") => Value::I32(self.children(o).len() as i32),
            (ACCESSIBLE, "Locale") => Value::str(system_locale()),
            (ACCESSIBLE, "AccessibleId") => Value::str(match o {
                Obj::Node(id) => format!("md-{id}"),
                Obj::Window => "md-window".into(),
                Obj::App => "md-app".into(),
            }),
            (ACCESSIBLE, "HelpText") => Value::str(""),
            (APPLICATION, "ToolkitName") if o == Obj::App => Value::str("ModelDive"),
            (APPLICATION, "Version") if o == Obj::App => Value::str(env!("CARGO_PKG_VERSION")),
            (APPLICATION, "AtspiVersion") if o == Obj::App => Value::str("2.1"),
            (APPLICATION, "Id") if o == Obj::App => Value::I32(self.app_id),
            (ACTION, "NActions") => Value::I32(n.map(|n| actions(n).len()).unwrap_or(0) as i32),
            (VALUE, p) => {
                let n = n.filter(|n| n.role == Role::Slider)?;
                let (v, lo, hi, step, _) = uia::range_value(n);
                match p {
                    "MinimumValue" => Value::F64(lo),
                    "MaximumValue" => Value::F64(hi),
                    "MinimumIncrement" => Value::F64(step),
                    "CurrentValue" => Value::F64(v),
                    "Text" => Value::str(n.value.clone().unwrap_or_default()),
                    _ => return None,
                }
            }
            (TEXT, "CharacterCount") => Value::I32(n.filter(|n| has_text(n)).map(|n| text_of(n).chars().count()).unwrap_or(0) as i32),
            (TEXT, "CaretOffset") => Value::I32(
                n.filter(|n| has_text(n))
                    .map(|n| {
                        let len = text_of(n).chars().count();
                        n.caret.map_or(len, |c| c.min(len))
                    })
                    .unwrap_or(0) as i32,
            ),
            _ => return None,
        })
    }

    fn all_props(&self, o: Obj, iface: &str) -> Vec<Value> {
        let names: &[&str] = match iface {
            ACCESSIBLE => &["Name", "Description", "Parent", "ChildCount", "Locale", "AccessibleId", "HelpText"],
            APPLICATION => &["ToolkitName", "Version", "AtspiVersion", "Id"],
            ACTION => &["NActions"],
            VALUE => &["MinimumValue", "MaximumValue", "MinimumIncrement", "CurrentValue", "Text"],
            TEXT => &["CharacterCount", "CaretOffset"],
            _ => &[],
        };
        names.iter().filter_map(|p| self.property(o, iface, p).map(|v| entry(p, Value::variant(v)))).collect()
    }

    /// Answer one incoming method call: the reply (None for calls that want none) and any
    /// actions it asked for.
    pub fn handle(&self, m: &Message) -> (Option<Message>, Vec<(u64, Action)>) {
        let mut acts = Vec::new();
        let reply = self.answer(m, &mut acts);
        let reply = if m.flags & crate::dbus::NO_REPLY_EXPECTED != 0 { None } else { Some(reply) };
        (reply, acts)
    }

    fn answer(&self, m: &Message, acts: &mut Vec<(u64, Action)>) -> Message {
        let iface = m.interface.as_deref().unwrap_or("");
        let member = m.member.as_deref().unwrap_or("");
        let path = m.path.as_deref().unwrap_or("");
        let arg_i = |k: usize| m.body.get(k).and_then(Value::as_i64).unwrap_or(0);
        let ok = |body: Vec<Value>| m.reply_to(body);
        if iface == "org.freedesktop.DBus.Peer" && member == "Ping" {
            return ok(vec![]);
        }
        if iface == "org.freedesktop.DBus.Introspectable" && member == "Introspect" {
            return ok(vec![Value::str("<node/>")]);
        }
        if path == "/org/a11y/atspi/cache" && member == "GetItems" {
            let mut items = Vec::with_capacity(self.nodes.len() + 2);
            let mut push_item = |o: Obj, node: Option<&Node>| {
                let ifaces = interfaces(o, node).into_iter().map(Value::str).collect();
                let st = self.state(o);
                items.push(Value::Struct(vec![
                    self.r(o),
                    self.r(Obj::App),
                    self.parent(o),
                    Value::I32(self.index_in_parent(o)),
                    Value::I32(self.children(o).len() as i32),
                    Value::Array("s".into(), ifaces),
                    Value::str(self.name(o)),
                    Value::U32(self.role(o).0),
                    Value::str(self.description(o)),
                    Value::Array("u".into(), vec![Value::U32(st[0]), Value::U32(st[1])]),
                ]));
            };
            push_item(Obj::App, None);
            push_item(Obj::Window, None);
            for n in self.nodes {
                push_item(Obj::Node(n.id), Some(n));
            }
            return ok(vec![Value::Array("((so)(so)(so)iiassusau)".into(), items)]);
        }
        let Some(o) = obj_of(path) else { return m.error_to("org.freedesktop.DBus.Error.UnknownObject", path) };
        let node = match o {
            Obj::Node(id) => match self.node(id) {
                Some(n) => Some(n),
                None => return m.error_to("org.freedesktop.DBus.Error.UnknownObject", "the element is gone"),
            },
            _ => None,
        };
        let unknown = || m.error_to("org.freedesktop.DBus.Error.UnknownMethod", &format!("{iface}.{member}"));
        match (iface, member) {
            (PROPS, "Get") => {
                let (i, p) = (m.body.first().and_then(Value::as_str).unwrap_or(""), m.body.get(1).and_then(Value::as_str).unwrap_or(""));
                match self.property(o, i, p) {
                    Some(v) => ok(vec![Value::variant(v)]),
                    None => m.error_to("org.freedesktop.DBus.Error.UnknownProperty", p),
                }
            }
            (PROPS, "GetAll") => ok(vec![Value::Array("{sv}".into(), self.all_props(o, m.body.first().and_then(Value::as_str).unwrap_or("")))]),
            (PROPS, "Set") => {
                let (i, p) = (m.body.first().and_then(Value::as_str).unwrap_or(""), m.body.get(1).and_then(Value::as_str).unwrap_or(""));
                if let (VALUE, "CurrentValue", Some(n)) = (i, p, node) {
                    if let Some(a) = m.body.get(2).and_then(Value::as_f64).and_then(|t| uia::range_step(n, t)) {
                        acts.push((n.id, a));
                    }
                }
                // Application.Id is set by the registry; nothing to keep.
                ok(vec![])
            }
            (ACCESSIBLE, "GetChildAtIndex") => ok(vec![self.children(o).get(arg_i(0) as usize).map(|c| self.r(*c)).unwrap_or_else(|| self.null_ref())]),
            (ACCESSIBLE, "GetChildren") => ok(vec![Value::Array("(so)".into(), self.children(o).into_iter().map(|c| self.r(c)).collect())]),
            (ACCESSIBLE, "GetIndexInParent") => ok(vec![Value::I32(self.index_in_parent(o))]),
            (ACCESSIBLE, "GetRelationSet") => ok(vec![Value::Array("(ua(so))".into(), vec![])]),
            (ACCESSIBLE, "GetRole") => ok(vec![Value::U32(self.role(o).0)]),
            (ACCESSIBLE, "GetRoleName") | (ACCESSIBLE, "GetLocalizedRoleName") => ok(vec![Value::str(self.role(o).1)]),
            (ACCESSIBLE, "GetState") => {
                let s = self.state(o);
                ok(vec![Value::Array("u".into(), vec![Value::U32(s[0]), Value::U32(s[1])])])
            }
            (ACCESSIBLE, "GetAttributes") => ok(vec![Value::Array("{ss}".into(), vec![Value::Entry(Box::new(Value::str("toolkit")), Box::new(Value::str("ModelDive")))])]),
            (ACCESSIBLE, "GetApplication") => ok(vec![self.r(Obj::App)]),
            (ACCESSIBLE, "GetInterfaces") => ok(vec![Value::Array("s".into(), interfaces(o, node).into_iter().map(Value::str).collect())]),
            (APPLICATION, "GetLocale") => ok(vec![Value::str(system_locale())]),
            (COMPONENT, "GetExtents") => {
                let (x, y, w, h) = self.extents(o, arg_i(0) as u32);
                ok(vec![Value::Struct(vec![Value::I32(x), Value::I32(y), Value::I32(w), Value::I32(h)])])
            }
            (COMPONENT, "GetPosition") => {
                let (x, y, _, _) = self.extents(o, arg_i(0) as u32);
                ok(vec![Value::I32(x), Value::I32(y)])
            }
            (COMPONENT, "GetSize") => {
                let (_, _, w, h) = self.extents(o, 1);
                ok(vec![Value::I32(w), Value::I32(h)])
            }
            (COMPONENT, "Contains") => {
                let (x, y, w, h) = self.extents(o, arg_i(2) as u32);
                let (px, py) = (arg_i(0) as i32, arg_i(1) as i32);
                ok(vec![Value::Bool(px >= x && py >= y && px < x + w && py < y + h)])
            }
            (COMPONENT, "GetAccessibleAtPoint") => ok(vec![self.at_point(arg_i(0) as i32, arg_i(1) as i32, arg_i(2) as u32)]),
            (COMPONENT, "GetLayer") => ok(vec![Value::U32(if o == Obj::Window { 7 } else { 3 })]), // WINDOW / WIDGET
            (COMPONENT, "GetMDIZOrder") => ok(vec![Value::I16(0)]),
            (COMPONENT, "GetAlpha") => ok(vec![Value::F64(1.0)]),
            (COMPONENT, "GrabFocus") => {
                let can = node.is_some_and(|n| n.role.focusable() && n.enabled);
                if let (true, Some(n)) = (can, node) {
                    acts.push((n.id, Action::Focus));
                }
                ok(vec![Value::Bool(can)])
            }
            (ACTION, _) => {
                let list = node.map(actions).unwrap_or_default();
                let i = arg_i(0) as usize;
                match member {
                    "GetActions" => ok(vec![Value::Array("(sss)".into(), list.iter().map(|(name, _)| Value::Struct(vec![Value::str(*name), Value::str(""), Value::str("")])).collect())]),
                    "GetName" | "GetLocalizedName" => ok(vec![Value::str(list.get(i).map(|a| a.0).unwrap_or(""))]),
                    "GetDescription" | "GetKeyBinding" => ok(vec![Value::str("")]),
                    "DoAction" => {
                        let did = match (list.get(i), node) {
                            (Some(&(_, a)), Some(n)) if n.enabled => {
                                acts.push((n.id, a));
                                true
                            }
                            _ => false,
                        };
                        ok(vec![Value::Bool(did)])
                    }
                    _ => unknown(),
                }
            }
            (TEXT, _) => {
                let text: Vec<char> = node.filter(|n| has_text(n)).map(text_of).unwrap_or_default().chars().collect();
                let len = text.len() as i64;
                let caret = node
                    .filter(|n| has_text(n))
                    .and_then(|n| n.caret)
                    .map(|c| (c as i64).min(len))
                    .unwrap_or(len);
                let sel = node.filter(|n| has_text(n)).and_then(|n| n.selection).map(|(a, b)| {
                    let a = (a as i64).min(len);
                    let b = (b as i64).min(len);
                    (a.min(b), a.max(b))
                });
                match member {
                    "GetText" => {
                        let a = arg_i(0).clamp(0, len) as usize;
                        let b = if arg_i(1) < 0 { len as usize } else { arg_i(1).clamp(0, len) as usize };
                        ok(vec![Value::str(text[a.min(b)..b].iter().collect::<String>())])
                    }
                    "GetCharacterAtOffset" => ok(vec![Value::I32(text.get(arg_i(0).max(0) as usize).map(|c| *c as i32).unwrap_or(0))]),
                    "GetStringAtOffset" => ok(vec![Value::str(text.iter().collect::<String>()), Value::I32(0), Value::I32(len as i32)]),
                    "GetCaretOffset" => ok(vec![Value::I32(caret as i32)]),
                    "GetNSelections" => ok(vec![Value::I32(if sel.is_some() { 1 } else { 0 })]),
                    "GetSelection" => match sel {
                        Some((a, b)) if arg_i(0) == 0 => ok(vec![Value::I32(a as i32), Value::I32(b as i32)]),
                        _ => ok(vec![Value::I32(0), Value::I32(0)]),
                    },
                    "GetAttributeRun" => ok(vec![Value::Array("{ss}".into(), vec![]), Value::I32(0), Value::I32(len as i32)]),
                    _ => unknown(),
                }
            }
            _ => unknown(),
        }
    }
}

fn event(path: &str, iface: &str, member: &str, detail: &str, d1: i32, d2: i32, any: Value) -> Message {
    Message::signal(path, iface, member, vec![Value::str(detail), Value::I32(d1), Value::I32(d2), Value::variant(any), Value::Array("{sv}".into(), vec![])])
}

/// The signals to send after a frame: focus, value / name / selection / check changes, and
/// children added or removed (at most 50 a frame).
pub fn events(t: &Tree, old: &[Node], old_focus: Option<u64>) -> Vec<Message> {
    let mut out = Vec::new();
    let mut structure = 0;
    for n in old.iter().filter(|o| uia::find(t.nodes, o.id).is_none()) {
        if structure < 50 {
            let parent = n.parent.filter(|p| uia::find(t.nodes, *p).is_some()).map(Obj::Node).unwrap_or(Obj::Window);
            out.push(event(&path_of(parent), EVENT_OBJECT, "ChildrenChanged", "remove", -1, 0, t.r(Obj::Node(n.id))));
            structure += 1;
        }
    }
    for n in t.nodes {
        let path = path_of(Obj::Node(n.id));
        let Some(o) = uia::find(old, n.id) else {
            if structure < 50 {
                let parent = uia::parent_of(t.nodes, n).map(Obj::Node).unwrap_or(Obj::Window);
                out.push(event(&path_of(parent), EVENT_OBJECT, "ChildrenChanged", "add", t.index_in_parent(Obj::Node(n.id)), 0, t.r(Obj::Node(n.id))));
                structure += 1;
            }
            continue;
        };
        if o.label != n.label {
            out.push(event(&path, EVENT_OBJECT, "PropertyChange", "accessible-name", 0, 0, Value::str(&n.label)));
        }
        if o.value != n.value {
            let v = if n.role == Role::Slider { Value::F64(uia::range_value(n).0) } else { Value::str(text_of(n)) };
            out.push(event(&path, EVENT_OBJECT, "PropertyChange", "accessible-value", 0, 0, v));
            if n.role == Role::CheckBox {
                out.push(event(&path, EVENT_OBJECT, "StateChanged", "checked", (n.value.as_deref() == Some("1")) as i32, 0, Value::I32(0)));
            }
        }
        if o.selected != n.selected {
            out.push(event(&path, EVENT_OBJECT, "StateChanged", "selected", n.selected as i32, 0, Value::I32(0)));
        }
        if o.enabled != n.enabled {
            out.push(event(&path, EVENT_OBJECT, "StateChanged", "sensitive", n.enabled as i32, 0, Value::I32(0)));
            out.push(event(&path, EVENT_OBJECT, "StateChanged", "enabled", n.enabled as i32, 0, Value::I32(0)));
        }
        if has_text(n) && o.caret != n.caret {
            if let Some(c) = n.caret {
                out.push(event(&path, EVENT_OBJECT, "TextCaretMoved", "", c as i32, 0, Value::I32(0)));
            }
        }
    }
    if t.focus != old_focus {
        if let Some(f) = old_focus.filter(|f| uia::find(t.nodes, *f).is_some()) {
            out.push(event(&path_of(Obj::Node(f)), EVENT_OBJECT, "StateChanged", "focused", 0, 0, Value::I32(0)));
        }
        if let Some(f) = t.focus.filter(|f| uia::find(t.nodes, *f).is_some()) {
            let path = path_of(Obj::Node(f));
            out.push(event(&path, EVENT_OBJECT, "StateChanged", "focused", 1, 0, Value::I32(0)));
            out.push(event(&path, EVENT_FOCUS, "Focus", "", 0, 0, Value::I32(0)));
        }
    }
    out
}

/// Announce window activation/deactivation (`window:activate` / `window:deactivate`) so Orca
/// tracks ModelDive as the active foreground frame.
pub fn window_activate(active: bool) -> Message {
    event(WINDOW, EVENT_WINDOW, if active { "Activate" } else { "Deactivate" }, "", 0, 0, Value::I32(0))
}

/// The `Embed` call that registers our root with the registry.
pub fn embed(bus: &str) -> Message {
    Message::call("org.a11y.atspi.Registry", ROOT, "org.a11y.atspi.Socket", "Embed", vec![Value::obj_ref(bus, ROOT)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::Rect;
    use crate::dbus::METHOD_RETURN;

    fn nodes() -> Vec<Node> {
        let mut v = vec![Node::new(1, Role::Button, "Run", Rect::new(10.0, 10.0, 80.0, 20.0))];
        let mut s = Node::new(2, Role::Slider, "Steps", Rect::new(10.0, 40.0, 200.0, 20.0));
        s.value = Some("5".into());
        s.range = Some((0.0, 10.0));
        v.push(s);
        let mut f = Node::new(3, Role::TextField, "Prompt", Rect::new(10.0, 70.0, 200.0, 20.0));
        f.value = Some("héllo".into());
        f.focused = true;
        v.push(f);
        let mut c = Node::new(4, Role::Image, "Bar chart", Rect::new(10.0, 100.0, 200.0, 100.0));
        c.value = Some("3 bars, 1 to 9".into());
        v.push(c);
        let mut t = Node::new(5, Role::Table, "Bar chart data", Rect::new(10.0, 100.0, 200.0, 100.0));
        t.parent = Some(4);
        v.push(t);
        v
    }

    fn tree(n: &[Node]) -> Tree<'_> {
        Tree { nodes: n, focus: Some(3), bus: ":1.9", title: "ModelDive", desktop: ("org.a11y.atspi.Registry", ROOT), origin: (100, 50), scale: 2.0, size: (800.0, 600.0), app_id: 0 }
    }

    fn call(t: &Tree, path: &str, iface: &str, member: &str, body: Vec<Value>) -> (Message, Vec<(u64, Action)>) {
        let mut m = Message::call(":1.9", path, iface, member, body);
        m.serial = 5;
        m.sender = Some(":1.2".into());
        // Through the wire both ways, as it would arrive and leave.
        let m = Message::decode(&m.encode()).unwrap();
        let (r, a) = t.handle(&m);
        let r = Message::decode(&r.unwrap().encode()).unwrap();
        (r, a)
    }

    #[test]
    fn tree_shape_and_roles() {
        let n = nodes();
        let t = tree(&n);
        let (r, _) = call(&t, ROOT, ACCESSIBLE, "GetChildren", vec![]);
        assert_eq!((r.kind, r.reply_serial, r.destination.as_deref()), (METHOD_RETURN, Some(5), Some(":1.2")));
        assert_eq!(r.body, vec![Value::Array("(so)".into(), vec![Value::obj_ref(":1.9", WINDOW)])]);
        let (r, _) = call(&t, WINDOW, ACCESSIBLE, "GetChildren", vec![]);
        let Value::Array(_, kids) = &r.body[0] else { panic!() };
        assert_eq!(kids.len(), 4);
        assert_eq!(kids[0], Value::obj_ref(":1.9", "/org/a11y/atspi/accessible/n1"));
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n1", ACCESSIBLE, "GetRole", vec![]).0.body, vec![Value::U32(43)]);
        assert_eq!(call(&t, ROOT, ACCESSIBLE, "GetRole", vec![]).0.body, vec![Value::U32(75)]);
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n5", PROPS, "Get", vec![Value::str(ACCESSIBLE), Value::str("Parent")]).0.body, vec![Value::variant(Value::obj_ref(":1.9", "/org/a11y/atspi/accessible/n4"))]);
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n4", PROPS, "Get", vec![Value::str(ACCESSIBLE), Value::str("Description")]).0.body, vec![Value::variant(Value::str("3 bars, 1 to 9"))]);
        assert_eq!(call(&t, ROOT, PROPS, "Get", vec![Value::str(ACCESSIBLE), Value::str("Parent")]).0.body, vec![Value::variant(Value::obj_ref("org.a11y.atspi.Registry", ROOT))]);
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n5", ACCESSIBLE, "GetIndexInParent", vec![]).0.body, vec![Value::I32(0)]);
        let (r, _) = call(&t, "/org/a11y/atspi/accessible/n2", ACCESSIBLE, "GetInterfaces", vec![]);
        assert_eq!(r.body, vec![Value::Array("s".into(), vec![Value::str(ACCESSIBLE), Value::str(COMPONENT), Value::str(ACTION), Value::str(VALUE)])]);
        let gone = call(&t, "/org/a11y/atspi/accessible/n77", ACCESSIBLE, "GetRole", vec![]).0;
        assert_eq!(gone.kind, crate::dbus::ERROR);
    }

    #[test]
    fn states_extents_text() {
        let n = nodes();
        let t = tree(&n);
        let s = states(&n[2], t.focus);
        for b in [STATE_FOCUSED, STATE_FOCUSABLE, STATE_EDITABLE, STATE_SINGLE_LINE, STATE_ENABLED, STATE_SHOWING] {
            assert!(s[0] & (1 << b) != 0, "bit {b}");
        }
        assert_eq!(s[0] & (1 << STATE_SELECTED), 0);
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n1", COMPONENT, "GetExtents", vec![Value::U32(0)]).0.body, vec![Value::Struct(vec![Value::I32(120), Value::I32(70), Value::I32(160), Value::I32(40)])]);
        assert_eq!(call(&t, "/org/a11y/atspi/accessible/n1", COMPONENT, "GetExtents", vec![Value::U32(1)]).0.body, vec![Value::Struct(vec![Value::I32(20), Value::I32(20), Value::I32(160), Value::I32(40)])]);
        assert_eq!(call(&t, WINDOW, COMPONENT, "GetAccessibleAtPoint", vec![Value::I32(130), Value::I32(80), Value::U32(0)]).0.body, vec![Value::obj_ref(":1.9", "/org/a11y/atspi/accessible/n1")]);
        let p = "/org/a11y/atspi/accessible/n3";
        assert_eq!(call(&t, p, TEXT, "GetText", vec![Value::I32(0), Value::I32(-1)]).0.body, vec![Value::str("héllo")]);
        assert_eq!(call(&t, p, TEXT, "GetText", vec![Value::I32(-1), Value::I32(-1)]).0.body, vec![Value::str("héllo")]);
        assert_eq!(call(&t, p, TEXT, "GetText", vec![Value::I32(-5), Value::I32(2)]).0.body, vec![Value::str("hé")]);
        assert_eq!(call(&t, p, TEXT, "GetText", vec![Value::I32(1), Value::I32(3)]).0.body, vec![Value::str("él")]);
        assert_eq!(call(&t, p, PROPS, "Get", vec![Value::str(TEXT), Value::str("CharacterCount")]).0.body, vec![Value::variant(Value::I32(5))]);
    }

    #[test]
    fn actions_and_values() {
        let n = nodes();
        let t = tree(&n);
        let (r, a) = call(&t, "/org/a11y/atspi/accessible/n1", ACTION, "DoAction", vec![Value::I32(0)]);
        assert_eq!((r.body, a), (vec![Value::Bool(true)], vec![(1, Action::Press)]));
        let (r, a) = call(&t, "/org/a11y/atspi/accessible/n2", ACTION, "DoAction", vec![Value::I32(1)]);
        assert_eq!((r.body, a), (vec![Value::Bool(true)], vec![(2, Action::Decrement)]));
        let (_, a) = call(&t, "/org/a11y/atspi/accessible/n2", PROPS, "Set", vec![Value::str(VALUE), Value::str("CurrentValue"), Value::variant(Value::F64(8.0))]);
        assert_eq!(a, vec![(2, Action::Increment)]);
        let (r, _) = call(&t, "/org/a11y/atspi/accessible/n2", PROPS, "GetAll", vec![Value::str(VALUE)]);
        let Value::Array(_, items) = &r.body[0] else { panic!() };
        assert!(items.contains(&entry("CurrentValue", Value::variant(Value::F64(5.0)))));
        assert!(items.contains(&entry("MaximumValue", Value::variant(Value::F64(10.0)))));
        let (r, a) = call(&t, "/org/a11y/atspi/accessible/n1", COMPONENT, "GrabFocus", vec![]);
        assert_eq!((r.body, a), (vec![Value::Bool(true)], vec![(1, Action::Focus)]));
        let (r, a) = call(&t, "/org/a11y/atspi/accessible/n4", ACTION, "DoAction", vec![Value::I32(0)]);
        assert_eq!((r.body, a), (vec![Value::Bool(false)], vec![]));
    }

    #[test]
    fn focus_and_change_events() {
        let old = nodes();
        let mut new = nodes();
        new[1].value = Some("6".into());
        new.pop();
        let t = Tree { focus: Some(1), ..tree(&new) };
        let ev = events(&t, &old, Some(3));
        let names: Vec<(String, String, String)> = ev.iter().map(|m| (m.path.clone().unwrap(), m.member.clone().unwrap(), m.body[0].as_str().unwrap().to_string())).collect();
        assert!(names.contains(&("/org/a11y/atspi/accessible/n4".into(), "ChildrenChanged".into(), "remove".into())));
        assert!(names.contains(&("/org/a11y/atspi/accessible/n2".into(), "PropertyChange".into(), "accessible-value".into())));
        assert!(names.contains(&("/org/a11y/atspi/accessible/n3".into(), "StateChanged".into(), "focused".into())));
        let last = ev.iter().rev().find(|m| m.member.as_deref() == Some("StateChanged")).unwrap();
        assert_eq!(last.path.as_deref(), Some("/org/a11y/atspi/accessible/n1"));
        assert_eq!(last.body[1], Value::I32(1));
        assert_eq!(last.signature(), "siiva{sv}");
        assert!(ev.iter().all(|m| Message::decode(&Message { serial: 1, ..m.clone() }.encode()).is_ok()));
        assert!(events(&tree(&old), &old, Some(3)).is_empty());
        assert_eq!(embed(":1.9").signature(), "(so)");

        // Real CaretOffset, Cache::GetItems, and window_activate.
        let mut n2 = nodes();
        n2[2].caret = Some(2);
        n2[2].selection = Some((1, 4));
        let t2 = tree(&n2);
        let p = "/org/a11y/atspi/accessible/n3";
        assert_eq!(call(&t2, p, TEXT, "GetCaretOffset", vec![]).0.body, vec![Value::I32(2)]);
        assert_eq!(call(&t2, p, TEXT, "GetNSelections", vec![]).0.body, vec![Value::I32(1)]);
        assert_eq!(call(&t2, p, TEXT, "GetSelection", vec![Value::I32(0)]).0.body, vec![Value::I32(1), Value::I32(4)]);
        let (cache_r, _) = call(&t2, "/org/a11y/atspi/cache", "org.a11y.atspi.Cache", "GetItems", vec![]);
        let Value::Array(_, cached_items) = &cache_r.body[0] else { panic!() };
        assert_eq!(cached_items.len(), n2.len() + 2);
        let wa = window_activate(true);
        assert_eq!(wa.interface.as_deref(), Some(EVENT_WINDOW));
        assert_eq!(wa.member.as_deref(), Some("Activate"));
    }
}
