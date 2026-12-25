//! The accessibility tree: every frame, each widget adds a node (role, label, value, place,
//! state) to `UiState::a11y`; `Ui::finish` keeps the finished tree in `UiState::a11y_tree` for the
//! platform layer, which exposes it to the screen reader:
//!
//! - macOS: `mac.rs` answers NSAccessibility for the one view (`accessibilityChildren`,
//!   `accessibilityFocusedUIElement`, `accessibilityHitTest:`) with `NSAccessibilityElement`
//!   objects, one per node, kept by node id so VoiceOver's cursor stays put across frames; press /
//!   increment / decrement / focus from VoiceOver come back as `Action`s through `push_action`.
//! - Windows: `win.rs` answers `WM_GETOBJECT` with a UI Automation provider (hand-built COM
//!   vtables: `IRawElementProviderSimple` + `IRawElementProviderFragment(Root)` per node, the
//!   Invoke / Toggle / Value / RangeValue / SelectionItem / Selection patterns); what each node
//!   answers is decided by the platform-neutral `crate::uia` (unit-tested on every OS).
//! - Linux: `linux.rs` talks AT-SPI2 over D-Bus with our own wire client (`crate::dbus`), the
//!   object tree and method answers coming from the platform-neutral `crate::atspi`.

use crate::canvas::Rect;

/// What a node is, for the screen reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Button,
    CheckBox,
    Slider,
    TextField,
    SecureTextField,
    TextArea,
    PopUpButton,
    /// A row of tabs (segmented control); its children are `Tab`s.
    TabGroup,
    Tab,
    List,
    ListItem,
    /// The open drop-down list; its children are `ListItem`s.
    Menu,
    /// A custom-drawn picture with meaning (a chart, a 3-D scene): label = what it is,
    /// value = a one-line summary; its data, if any, is a `Table` child.
    Image,
    /// A data table (a chart's numbers); its children are `Row`s.
    Table,
    /// One row of a `Table`: label = the row's cells joined ("x: y").
    Row,
    /// A container of related nodes (a pipeline canvas, a scene): children are its parts.
    Group,
    /// Read-only text (a chip, a badge).
    StaticText,
}

impl Role {
    /// The NSAccessibility role (and subrole) strings.
    pub fn ax_role(self) -> (&'static str, Option<&'static str>) {
        match self {
            Role::Button => ("AXButton", None),
            Role::CheckBox => ("AXCheckBox", None),
            Role::Slider => ("AXSlider", None),
            Role::TextField => ("AXTextField", None),
            Role::SecureTextField => ("AXTextField", Some("AXSecureTextField")),
            Role::TextArea => ("AXTextArea", None),
            Role::PopUpButton => ("AXPopUpButton", None),
            Role::TabGroup => ("AXTabGroup", None),
            // AppKit's own tab views expose their tabs as radio buttons.
            Role::Tab => ("AXRadioButton", Some("AXTabButton")),
            Role::List => ("AXList", None),
            Role::ListItem => ("AXStaticText", None),
            Role::Menu => ("AXList", None),
            Role::Image => ("AXImage", None),
            Role::Table => ("AXTable", None),
            Role::Row => ("AXRow", None),
            Role::Group => ("AXGroup", None),
            Role::StaticText => ("AXStaticText", None),
        }
    }

    /// UI Automation control type ids (UIA_*ControlTypeId), for the Windows provider.
    pub fn uia_control_type(self) -> i32 {
        match self {
            Role::Button => 50000,
            Role::CheckBox => 50002,
            Role::Slider => 50015,
            Role::TextField | Role::SecureTextField | Role::TextArea => 50004, // Edit
            Role::PopUpButton => 50003,                                       // ComboBox
            Role::TabGroup => 50018,
            Role::Tab => 50019, // TabItem
            Role::List | Role::Menu => 50008,
            Role::ListItem => 50007,
            Role::Image => 50006,
            Role::Table => 50036,
            Role::Row => 50007, // DataItem is 50029; rows read best as list items in Narrator
            Role::Group => 50026,
            Role::StaticText => 50020, // Text
        }
    }

    /// AT-SPI role names, for the Linux bridge.
    pub fn atspi_role(self) -> &'static str {
        match self {
            Role::Button => "push button",
            Role::CheckBox => "check box",
            Role::Slider => "slider",
            Role::TextField => "entry",
            Role::SecureTextField => "password text",
            Role::TextArea => "text",
            Role::PopUpButton => "combo box",
            Role::TabGroup => "page tab list",
            Role::Tab => "page tab",
            Role::List | Role::Menu => "list",
            Role::ListItem => "list item",
            Role::Image => "image",
            Role::Table => "table",
            Role::Row => "table row",
            Role::Group => "panel",
            Role::StaticText => "label",
        }
    }

    /// Keyboard-focusable on its own (Tab stops).
    pub fn focusable(self) -> bool {
        !matches!(self, Role::Tab | Role::ListItem | Role::Menu | Role::Image | Role::Table | Role::Row | Role::Group | Role::StaticText)
    }

    /// The AT-SPI role number (`AtspiRole` in at-spi2-core's `atspi-constants.h`), which
    /// `org.a11y.atspi.Accessible.GetRole` returns.
    pub fn atspi_role_id(self) -> u32 {
        match self {
            Role::Button => 43,                                   // PUSH_BUTTON
            Role::CheckBox => 7,                                  // CHECK_BOX
            Role::Slider => 51,                                   // SLIDER
            Role::TextField => 79,                                // ENTRY
            Role::SecureTextField => 40,                          // PASSWORD_TEXT
            Role::TextArea => 61,                                 // TEXT
            Role::PopUpButton => 11,                              // COMBO_BOX
            Role::TabGroup => 38,                                 // PAGE_TAB_LIST
            Role::Tab => 37,                                      // PAGE_TAB
            Role::List | Role::Menu => 31,                        // LIST
            Role::ListItem => 32,                                 // LIST_ITEM
            Role::Image => 27,                                    // IMAGE
            Role::Table => 55,                                    // TABLE
            Role::Row => 90,                                      // TABLE_ROW
            Role::Group => 39,                                    // PANEL
            Role::StaticText => 29,                               // LABEL
        }
    }

    /// Takes text input (exposes the Value pattern / Text interface with its contents).
    pub fn editable(self) -> bool {
        matches!(self, Role::TextField | Role::SecureTextField | Role::TextArea)
    }
}

/// One accessible element drawn this frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: u64,
    /// The node this one sits inside (a tab group for a tab, a list for a row); None = the window.
    pub parent: Option<u64>,
    pub role: Role,
    pub label: String,
    /// Shown value: a text field's text, a drop-down's choice, a check box "0"/"1", a slider number.
    pub value: Option<String>,
    /// Slider range.
    pub range: Option<(f32, f32)>,
    /// Logical points, y down, in the window's content.
    pub rect: Rect,
    /// Wholly scrolled out of sight (kept so it can be reached); `rect` is then where it would be.
    pub hidden: bool,
    pub enabled: bool,
    pub focused: bool,
    pub selected: bool,
    /// Character caret offset (for text controls), used by VoiceOver / AT-SPI2 / UIA.
    pub caret: Option<usize>,
    /// Character selection range `(start, end)` (for text controls).
    pub selection: Option<(usize, usize)>,
}

/// What a screen reader (or a test) asks a node to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    /// Click a button, toggle a check box, choose a tab or a list item, open a drop-down.
    Press,
    Increment,
    Decrement,
    /// Move keyboard focus to it.
    Focus,
}

impl Node {
    pub fn new(id: u64, role: Role, label: &str, rect: Rect) -> Node {
        Node { id, parent: None, role, label: label.to_string(), value: None, range: None, rect, hidden: false, enabled: true, focused: false, selected: false, caret: None, selection: None }
    }
}

/// The tree as nested lines ("role label = value"), for tests and the `a11y` debug dump.
pub fn outline(nodes: &[Node]) -> String {
    fn walk(nodes: &[Node], parent: Option<u64>, depth: usize, out: &mut String) {
        for n in nodes.iter().filter(|n| n.parent == parent) {
            out.push_str(&"  ".repeat(depth));
            out.push_str(n.role.ax_role().1.unwrap_or(n.role.ax_role().0));
            out.push_str(&format!(" {:?}", n.label));
            if let Some(v) = &n.value {
                out.push_str(&format!(" = {v:?}"));
            }
            if n.focused {
                out.push_str(" [focused]");
            }
            if n.selected {
                out.push_str(" [selected]");
            }
            if !n.enabled {
                out.push_str(" [disabled]");
            }
            out.push('\n');
            walk(nodes, Some(n.id), depth + 1, out);
        }
    }
    let mut s = String::new();
    walk(nodes, None, 0, &mut s);
    s
}

/// The deepest node under a point.
pub fn hit(nodes: &[Node], x: f32, y: f32) -> Option<&Node> {
    // Children come after their parent in drawing order; the last hit is the deepest / topmost.
    nodes.iter().rev().find(|n| n.rect.contains(x, y))
}

/// A chart's accessible form: an `Image` node (label = `what`, value = `summary`) with a `Table`
/// child holding one `Row` per data point (`rows`, at most 500 kept). Charts in `charts.rs` call
/// this; views drawing their own charts may too.
pub fn chart(ui: &mut crate::Ui, r: Rect, what: &str, summary: &str, rows: impl IntoIterator<Item = String>) {
    if ui.state.a11y_skip {
        return;
    }
    let id = ui.auto_id("chart", what);
    let mut n = Node::new(id, Role::Image, what, r);
    n.value = Some(summary.to_string());
    ui.a11y_node(n);
    let tid = id ^ 0x7ab1e;
    let mut t = Node::new(tid, Role::Table, &format!("{what} data"), r);
    t.parent = Some(id);
    ui.a11y_node(t);
    for (i, label) in rows.into_iter().take(500).enumerate() {
        let mut row = Node::new(tid.wrapping_add(1 + i as u64).rotate_left(7), Role::Row, &label, r);
        row.parent = Some(tid);
        ui.a11y_node(row);
    }
}
