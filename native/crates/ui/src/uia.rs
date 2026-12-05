//! UI Automation, platform-neutral half: what each `a11y::Node` answers to a UIA client
//! (properties, patterns, navigation, runtime ids, events). `win.rs` wraps this in the COM
//! provider objects; keeping the decisions here lets them be unit-tested on every OS.
//!
//! Ids and numbers are from the Windows SDK's `UIAutomationClient.h` / `UIAutomationCore.h`.

use crate::a11y::{Action, Node, Role};

// Property ids (UIA_*PropertyId).
pub const RUNTIME_ID: i32 = 30000;
pub const BOUNDING_RECTANGLE: i32 = 30001;
pub const CONTROL_TYPE: i32 = 30003;
pub const LOCALIZED_CONTROL_TYPE: i32 = 30004;
pub const NAME: i32 = 30005;
pub const HAS_KEYBOARD_FOCUS: i32 = 30008;
pub const IS_KEYBOARD_FOCUSABLE: i32 = 30009;
pub const IS_ENABLED: i32 = 30010;
pub const AUTOMATION_ID: i32 = 30011;
pub const CLASS_NAME: i32 = 30012;
pub const HELP_TEXT: i32 = 30013;
pub const IS_CONTROL_ELEMENT: i32 = 30016;
pub const IS_CONTENT_ELEMENT: i32 = 30017;
pub const IS_PASSWORD: i32 = 30019;
pub const IS_OFFSCREEN: i32 = 30022;
pub const FRAMEWORK_ID: i32 = 30024;
pub const VALUE_VALUE: i32 = 30045;
pub const RANGE_VALUE_VALUE: i32 = 30047;
pub const SELECTION_ITEM_IS_SELECTED: i32 = 30079;
pub const TOGGLE_STATE: i32 = 30086;
pub const FULL_DESCRIPTION: i32 = 30159;

// Pattern ids (UIA_*PatternId).
pub const INVOKE: i32 = 10000;
pub const SELECTION: i32 = 10001;
pub const VALUE: i32 = 10002;
pub const RANGE_VALUE: i32 = 10003;
pub const SELECTION_ITEM: i32 = 10010;
pub const TOGGLE: i32 = 10015;

// Event ids.
pub const FOCUS_CHANGED_EVENT: i32 = 20005;
pub const STRUCTURE_CHANGED_EVENT: i32 = 20002;

/// `NavigateDirection`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dir {
    Parent = 0,
    NextSibling = 1,
    PreviousSibling = 2,
    FirstChild = 3,
    LastChild = 4,
}

impl Dir {
    pub fn from_i32(d: i32) -> Option<Dir> {
        Some(match d {
            0 => Dir::Parent,
            1 => Dir::NextSibling,
            2 => Dir::PreviousSibling,
            3 => Dir::FirstChild,
            4 => Dir::LastChild,
            _ => return None,
        })
    }
}

/// A property value, before it becomes a `VARIANT`.
#[derive(Debug, Clone, PartialEq)]
pub enum Prop {
    Empty,
    I32(i32),
    Bool(bool),
    F64(f64),
    Str(String),
}

/// The patterns a node supports.
pub fn patterns(n: &Node) -> &'static [i32] {
    match n.role {
        Role::Button => &[INVOKE],
        Role::PopUpButton => &[INVOKE, VALUE],
        Role::CheckBox => &[TOGGLE],
        Role::Slider => &[RANGE_VALUE],
        Role::TextField | Role::SecureTextField | Role::TextArea => &[VALUE],
        Role::TabGroup | Role::List | Role::Menu => &[SELECTION],
        Role::Tab | Role::ListItem => &[SELECTION_ITEM],
        Role::Image => &[VALUE],
        Role::Table | Role::Row | Role::Group | Role::StaticText => &[],
    }
}

pub fn has_pattern(n: &Node, pattern: i32) -> bool {
    patterns(n).contains(&pattern)
}

pub fn localized_control_type(r: Role) -> &'static str {
    match r {
        Role::Button => "button",
        Role::CheckBox => "check box",
        Role::Slider => "slider",
        Role::TextField | Role::SecureTextField | Role::TextArea => "edit",
        Role::PopUpButton => "combo box",
        Role::TabGroup => "tab",
        Role::Tab => "tab item",
        Role::List | Role::Menu => "list",
        Role::ListItem | Role::Row => "list item",
        Role::Image => "image",
        Role::Table => "table",
        Role::Group => "group",
        Role::StaticText => "text",
    }
}

/// `GetPropertyValue` for a node. `Empty` lets UIA fall back to its default.
pub fn property(n: &Node, prop: i32) -> Prop {
    match prop {
        CONTROL_TYPE => Prop::I32(n.role.uia_control_type()),
        LOCALIZED_CONTROL_TYPE => Prop::Str(localized_control_type(n.role).into()),
        NAME => Prop::Str(n.label.clone()),
        AUTOMATION_ID => Prop::Str(format!("md-{}", n.id)),
        CLASS_NAME => Prop::Str("ModelDiveElement".into()),
        FRAMEWORK_ID => Prop::Str("ModelDive".into()),
        HAS_KEYBOARD_FOCUS => Prop::Bool(n.focused),
        IS_KEYBOARD_FOCUSABLE => Prop::Bool(n.role.focusable() && n.enabled),
        IS_ENABLED => Prop::Bool(n.enabled),
        IS_CONTROL_ELEMENT => Prop::Bool(true),
        IS_CONTENT_ELEMENT => Prop::Bool(true),
        IS_PASSWORD => Prop::Bool(n.role == Role::SecureTextField),
        IS_OFFSCREEN => Prop::Bool(n.rect.w <= 0.0 || n.rect.h <= 0.0),
        HELP_TEXT | FULL_DESCRIPTION if n.role == Role::Image => n.value.clone().map(Prop::Str).unwrap_or(Prop::Empty),
        VALUE_VALUE if has_pattern(n, VALUE) => Prop::Str(value_text(n)),
        RANGE_VALUE_VALUE if n.role == Role::Slider => Prop::F64(range_value(n).0),
        TOGGLE_STATE if n.role == Role::CheckBox => Prop::I32(toggle_state(n)),
        SELECTION_ITEM_IS_SELECTED if has_pattern(n, SELECTION_ITEM) => Prop::Bool(n.selected),
        _ => Prop::Empty,
    }
}

/// `IValueProvider::get_Value`: never the text of a secure field.
pub fn value_text(n: &Node) -> String {
    if n.role == Role::SecureTextField {
        return String::new();
    }
    n.value.clone().unwrap_or_default()
}

/// `IValueProvider::get_IsReadOnly`: editable text controls are writable; images/popups are read-only.
pub fn value_read_only(n: &Node) -> bool {
    !n.enabled || !matches!(n.role, Role::TextField | Role::SecureTextField | Role::TextArea)
}

/// (value, minimum, maximum, small change, large change) of a slider.
pub fn range_value(n: &Node) -> (f64, f64, f64, f64, f64) {
    let v = n.value.as_deref().and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
    let (lo, hi) = n.range.map(|(a, b)| (a as f64, b as f64)).unwrap_or((0.0, 1.0));
    let small = ((hi - lo) / 100.0).abs();
    (v, lo, hi, small, small * 10.0)
}

/// `ToggleState`: Off = 0, On = 1.
pub fn toggle_state(n: &Node) -> i32 {
    (n.value.as_deref() == Some("1")) as i32
}

/// The action `IRangeValueProvider::SetValue(target)` asks for: one step toward the target
/// (sliders move by their own step; the client sees the new value next frame).
pub fn range_step(n: &Node, target: f64) -> Option<Action> {
    let (v, ..) = range_value(n);
    if (target - v).abs() < 1e-9 {
        None
    } else if target > v {
        Some(Action::Increment)
    } else {
        Some(Action::Decrement)
    }
}

/// The action an Invoke / Toggle / Select call becomes.
pub fn press_action(n: &Node) -> Option<Action> {
    n.enabled.then_some(Action::Press)
}

/// Is the node in this frame's tree?
pub fn find(nodes: &[Node], id: u64) -> Option<&Node> {
    nodes.iter().find(|n| n.id == id)
}

/// The parent as UIA sees it: None = the root (window) fragment. Nodes whose parent was not
/// drawn hang off the root.
pub fn parent_of(nodes: &[Node], n: &Node) -> Option<u64> {
    n.parent.filter(|p| find(nodes, *p).is_some())
}

/// Children of `parent` (None = root) in drawing order.
pub fn children(nodes: &[Node], parent: Option<u64>) -> Vec<u64> {
    nodes.iter().filter(|n| parent_of(nodes, n) == parent).map(|n| n.id).collect()
}

/// `IRawElementProviderFragment::Navigate`. `from` None = the root. Outer None = no element;
/// `Some(None)` = the root.
pub fn navigate(nodes: &[Node], from: Option<u64>, dir: Dir) -> Option<Option<u64>> {
    match (from, dir) {
        (None, Dir::Parent | Dir::NextSibling | Dir::PreviousSibling) => None,
        (_, Dir::FirstChild) => children(nodes, from).first().map(|&c| Some(c)),
        (_, Dir::LastChild) => children(nodes, from).last().map(|&c| Some(c)),
        (Some(id), _) => {
            let n = find(nodes, id)?;
            let parent = parent_of(nodes, n);
            if dir == Dir::Parent {
                return Some(parent);
            }
            let sibs = children(nodes, parent);
            let i = sibs.iter().position(|&s| s == id)?;
            let j = if dir == Dir::NextSibling { i.checked_add(1)? } else { i.checked_sub(1)? };
            sibs.get(j).map(|&s| Some(s))
        }
    }
}

/// `GetRuntimeId`: `UiaAppendRuntimeId` (3) then the node id in two halves.
pub fn runtime_id(id: u64) -> [i32; 3] {
    [3, id as u32 as i32, (id >> 32) as u32 as i32]
}

/// The deepest node under a client point (logical points), for `ElementProviderFromPoint`.
pub fn at_point(nodes: &[Node], x: f32, y: f32) -> Option<u64> {
    crate::a11y::hit(nodes, x, y).map(|n| n.id)
}

/// Screen rectangle (left, top, width, height in physical pixels) for a node, given the client
/// area's screen origin and the window scale.
pub fn screen_rect(n: &Node, origin: (f64, f64), scale: f64) -> [f64; 4] {
    let r = n.rect;
    [origin.0 + r.x as f64 * scale, origin.1 + r.y as f64 * scale, r.w as f64 * scale, r.h as f64 * scale]
}

/// Children of a selection container that are selected (`ISelectionProvider::GetSelection`).
pub fn selection(nodes: &[Node], container: u64) -> Vec<u64> {
    nodes.iter().filter(|n| n.parent == Some(container) && n.selected).map(|n| n.id).collect()
}

/// What to raise after a frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Focus(u64),
    Property { id: u64, prop: i32, old: Prop, new: Prop },
    /// Nodes were added or removed (raised on the root).
    Structure,
}

/// Events between two frames' trees.
pub fn changes(old: &[Node], old_focus: Option<u64>, new: &[Node], new_focus: Option<u64>) -> Vec<Event> {
    let mut out = Vec::new();
    let ids = |v: &[Node]| v.iter().map(|n| n.id).collect::<Vec<_>>();
    if ids(old) != ids(new) {
        out.push(Event::Structure);
    }
    for n in new {
        let Some(o) = find(old, n.id) else { continue };
        for prop in [NAME, VALUE_VALUE, RANGE_VALUE_VALUE, TOGGLE_STATE, SELECTION_ITEM_IS_SELECTED, IS_ENABLED] {
            let (a, b) = (property(o, prop), property(n, prop));
            if a != b && b != Prop::Empty {
                out.push(Event::Property { id: n.id, prop, old: a, new: b });
            }
        }
    }
    if new_focus != old_focus {
        if let Some(f) = new_focus.filter(|f| find(new, *f).is_some()) {
            out.push(Event::Focus(f));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canvas::Rect;

    fn tree() -> Vec<Node> {
        let mut v = Vec::new();
        v.push(Node::new(1, Role::Button, "Open", Rect::new(0.0, 0.0, 80.0, 24.0)));
        v.push(Node::new(2, Role::TabGroup, "Mode", Rect::new(0.0, 30.0, 300.0, 24.0)));
        let mut t = Node::new(3, Role::Tab, "Train", Rect::new(0.0, 30.0, 100.0, 24.0));
        t.parent = Some(2);
        t.selected = true;
        v.push(t);
        let mut t = Node::new(4, Role::Tab, "Test", Rect::new(100.0, 30.0, 100.0, 24.0));
        t.parent = Some(2);
        v.push(t);
        let mut s = Node::new(5, Role::Slider, "Temperature", Rect::new(0.0, 60.0, 200.0, 20.0));
        s.value = Some("0.7".into());
        s.range = Some((0.0, 2.0));
        v.push(s);
        let mut c = Node::new(6, Role::CheckBox, "Stream", Rect::new(0.0, 90.0, 20.0, 20.0));
        c.value = Some("1".into());
        v.push(c);
        // Parent 99 was not drawn: hangs off the root.
        let mut o = Node::new(7, Role::ListItem, "orphan", Rect::new(0.0, 120.0, 20.0, 20.0));
        o.parent = Some(99);
        v.push(o);
        let mut p = Node::new(8, Role::SecureTextField, "Token", Rect::new(0.0, 150.0, 200.0, 20.0));
        p.value = Some("secret".into());
        v.push(p);
        v
    }

    #[test]
    fn control_types_and_patterns() {
        let t = tree();
        assert_eq!(property(&t[0], CONTROL_TYPE), Prop::I32(50000));
        assert_eq!(patterns(&t[0]), &[INVOKE]);
        assert_eq!(property(&t[1], CONTROL_TYPE), Prop::I32(50018));
        assert!(has_pattern(&t[1], SELECTION));
        assert!(has_pattern(&t[2], SELECTION_ITEM));
        assert_eq!(property(&t[2], SELECTION_ITEM_IS_SELECTED), Prop::Bool(true));
        assert_eq!(property(&t[3], SELECTION_ITEM_IS_SELECTED), Prop::Bool(false));
        assert_eq!(property(&t[4], CONTROL_TYPE), Prop::I32(50015));
        assert_eq!(range_value(&t[4]), (0.7, 0.0, 2.0, 0.02, 0.2));
        assert_eq!(property(&t[5], TOGGLE_STATE), Prop::I32(1));
        assert_eq!(property(&t[0], NAME), Prop::Str("Open".into()));
        assert_eq!(property(&t[0], AUTOMATION_ID), Prop::Str("md-1".into()));
        assert_eq!(property(&t[0], TOGGLE_STATE), Prop::Empty);
        assert_eq!(property(&t[7], IS_PASSWORD), Prop::Bool(true));
        assert_eq!(property(&t[7], VALUE_VALUE), Prop::Str(String::new()), "secure text never leaks");
        assert!(!value_read_only(&t[7]), "enabled editable field must not report Value.IsReadOnly");
        let mut disabled_edit = t[7].clone();
        disabled_edit.enabled = false;
        assert!(value_read_only(&disabled_edit), "disabled editable field must report Value.IsReadOnly");
        assert!(value_read_only(&t[0]), "non-editable button must report Value.IsReadOnly");
        assert_eq!(selection(&t, 2), vec![3]);
    }

    #[test]
    fn navigation() {
        let t = tree();
        assert_eq!(children(&t, None), vec![1, 2, 5, 6, 7, 8]);
        assert_eq!(navigate(&t, None, Dir::FirstChild), Some(Some(1)));
        assert_eq!(navigate(&t, None, Dir::LastChild), Some(Some(8)));
        assert_eq!(navigate(&t, None, Dir::Parent), None);
        assert_eq!(navigate(&t, Some(1), Dir::Parent), Some(None));
        assert_eq!(navigate(&t, Some(1), Dir::PreviousSibling), None);
        assert_eq!(navigate(&t, Some(1), Dir::NextSibling), Some(Some(2)));
        assert_eq!(navigate(&t, Some(2), Dir::FirstChild), Some(Some(3)));
        assert_eq!(navigate(&t, Some(3), Dir::NextSibling), Some(Some(4)));
        assert_eq!(navigate(&t, Some(4), Dir::NextSibling), None);
        assert_eq!(navigate(&t, Some(4), Dir::Parent), Some(Some(2)));
        assert_eq!(navigate(&t, Some(7), Dir::Parent), Some(None));
        assert_eq!(navigate(&t, Some(1), Dir::FirstChild), None);
        assert_eq!(navigate(&t, Some(42), Dir::NextSibling), None);
        assert_eq!(at_point(&t, 150.0, 40.0), Some(4));
        assert_eq!(at_point(&t, 500.0, 500.0), None);
    }

    #[test]
    fn ids_rects_actions() {
        let t = tree();
        assert_eq!(runtime_id(0x1_0000_0002), [3, 2, 1]);
        assert_eq!(screen_rect(&t[3], (10.0, 20.0), 2.0), [210.0, 80.0, 200.0, 48.0]);
        assert_eq!(range_step(&t[4], 1.5), Some(Action::Increment));
        assert_eq!(range_step(&t[4], 0.1), Some(Action::Decrement));
        assert_eq!(range_step(&t[4], 0.7), None);
        let mut off = t[0].clone();
        off.enabled = false;
        assert_eq!(press_action(&off), None);
        assert_eq!(press_action(&t[0]), Some(Action::Press));
    }

    #[test]
    fn events_between_frames() {
        let old = tree();
        let mut new = tree();
        new[4].value = Some("0.8".into());
        new[2].selected = false;
        new[3].selected = true;
        let ev = changes(&old, Some(1), &new, Some(5));
        assert!(!ev.contains(&Event::Structure));
        assert!(ev.contains(&Event::Property { id: 5, prop: RANGE_VALUE_VALUE, old: Prop::F64(0.7), new: Prop::F64(0.8) }));
        assert!(ev.contains(&Event::Property { id: 4, prop: SELECTION_ITEM_IS_SELECTED, old: Prop::Bool(false), new: Prop::Bool(true) }));
        assert_eq!(ev.last(), Some(&Event::Focus(5)));
        new.pop();
        assert!(changes(&old, None, &new, None).contains(&Event::Structure));
        assert!(changes(&old, Some(1), &old, Some(1)).is_empty());
    }
}
