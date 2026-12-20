//! macOS NSAccessibility bridge for VoiceOver and keyboard navigation.

use super::*;

// ---------------------------------------------------------------------------------------------
// Accessibility (NSAccessibility): the frame's `a11y::Node`s as `NSAccessibilityElement`s.

use crate::a11y::{Action, Node, Role};

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
}
#[link(name = "AppKit", kind = "framework")]
extern "C" {
    fn NSAccessibilityPostNotification(element: Id, notification: Id);
    static NSAccessibilityFocusedUIElementChangedNotification: Id;
    static NSAccessibilityValueChangedNotification: Id;
    static NSAccessibilitySelectedTextChangedNotification: Id;
}

thread_local! {
    /// One element per node id, kept across frames so VoiceOver's cursor stays on its element.
    pub(super) static AX: RefCell<std::collections::HashMap<u64, Id>> = RefCell::new(std::collections::HashMap::new());
    /// Per-node text snapshot `(value, caret_char_idx, selection_char_range)` for VoiceOver text APIs.
    pub(super) static AX_TEXT: RefCell<std::collections::HashMap<u64, (String, Option<usize>, Option<(usize, usize)>)>> =
        RefCell::new(std::collections::HashMap::new());
    /// True while `ax_sync` is pushing state into elements (prevents `setAccessibilityValue:` recursion).
    static AX_SYNCING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The tree the elements were last updated from, and the focus last announced.
    pub(super) static AX_LAST: RefCell<(Vec<Node>, Option<u64>)> = const { RefCell::new((Vec::new(), None)) };
    pub(super) static AX_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static AX_FOCUS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static AX_CLASS: std::cell::Cell<Id> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    /// Requests made without a window (tests): drained by `take_ax_actions`.
    static AX_QUEUE: RefCell<Vec<(u64, Action)>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` inside a fresh autorelease pool and return an autoreleased `Id` safely into the caller's pool.
pub(super) fn ax_autoreleased(f: impl FnOnce() -> Id) -> Id {
    let retained = {
        let _pool = Pool::new();
        let obj = f();
        if !obj.is_null() {
            msg!(Id; obj, "retain");
        }
        obj
    };
    if retained.is_null() {
        retained
    } else {
        msg!(Id; retained, "autorelease")
    }
}

pub(super) fn ax_id(el: Id) -> Option<u64> {
    rust_string(msg!(Id; el, "accessibilityIdentifier")).strip_prefix("md-").and_then(|s| s.parse().ok())
}

pub(super) fn ax_queue(el: Id, a: Action) -> bool {
    let Some(id) = ax_id(el) else { return false };
    let view = with(|p| {
        p.state.a11y_actions.push((id, a));
        p.dirty = true;
        p.view
    });
    match view {
        Some(v) => redraw(v),
        None => AX_QUEUE.with(|q| q.borrow_mut().push((id, a))),
    }
    true
}

pub(super) fn char_idx_to_utf16(s: &str, idx: usize) -> usize {
    s.chars().take(idx).map(char::len_utf16).sum()
}

pub(super) fn slice_utf16(s: &str, range: NsRange) -> String {
    let units: Vec<u16> = s.encode_utf16().collect();
    let start = range.location.min(units.len());
    let end = start.saturating_add(range.length).min(units.len());
    String::from_utf16_lossy(&units[start..end])
}

/// Requests made through elements while no window runs (for tests).
pub fn take_ax_actions() -> Vec<(u64, Action)> {
    AX_QUEUE.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

extern "C" fn ax_press(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Press)
}
extern "C" fn ax_increment(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Increment)
}
extern "C" fn ax_decrement(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    ax_queue(this, Action::Decrement)
}
extern "C" fn ax_set_focused(this: Id, _: Sel, on: bool) {
    let _pool = Pool::new();
    if on {
        ax_queue(this, Action::Focus);
    }
}
extern "C" fn ax_is_focused(this: Id, _: Sel) -> bool {
    let _pool = Pool::new();
    let id = ax_id(this);
    id.is_some() && id == AX_FOCUS.with(|f| f.get())
}

extern "C" fn ax_set_value(this: Id, _: Sel, val: Id) {
    let _pool = Pool::new();
    let mut sup = ObjcSuper { receiver: this, super_class: class("NSAccessibilityElement") };
    unsafe {
        let f: unsafe extern "C" fn(*mut ObjcSuper, Sel, Id) = std::mem::transmute(objc_msgSendSuper as *const c_void);
        f(&mut sup, sel("setAccessibilityValue:"), val);
    }
    if AX_SYNCING.with(|s| s.get()) {
        return;
    }
    if !val.is_null() && msg!(bool; val, "isKindOfClass:", class("NSString") => Id) {
        if let Some(id) = ax_id(this) {
            let s = rust_string(val);
            let view = with(|p| {
                p.state.a11y_set_values.push((id, s));
                p.dirty = true;
                p.view
            });
            if let Some(v) = view {
                redraw(v);
            }
        }
    }
}

extern "C" fn ax_num_chars(this: Id, _: Sel) -> isize {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return 0 };
    AX_TEXT.with(|t| {
        t.borrow()
            .get(&id)
            .map_or(0, |(s, _, _)| s.encode_utf16().count() as isize)
    })
}

extern "C" fn ax_selected_text_range(this: Id, _: Sel) -> NsRange {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return NsRange { location: 0, length: 0 } };
    AX_TEXT.with(|t| {
        let map = t.borrow();
        let Some((s, caret, sel_range)) = map.get(&id) else {
            return NsRange { location: 0, length: 0 };
        };
        if let Some((a, b)) = *sel_range {
            let u0 = char_idx_to_utf16(s, a);
            let u1 = char_idx_to_utf16(s, b);
            NsRange { location: u0, length: u1.saturating_sub(u0) }
        } else if let Some(c) = *caret {
            NsRange { location: char_idx_to_utf16(s, c), length: 0 }
        } else {
            NsRange { location: 0, length: 0 }
        }
    })
}

extern "C" fn ax_visible_char_range(this: Id, _: Sel) -> NsRange {
    let _pool = Pool::new();
    let Some(id) = ax_id(this) else { return NsRange { location: 0, length: 0 } };
    AX_TEXT.with(|t| {
        t.borrow()
            .get(&id)
            .map_or(NsRange { location: 0, length: 0 }, |(s, _, _)| NsRange {
                location: 0,
                length: s.encode_utf16().count(),
            })
    })
}

extern "C" fn ax_selected_text(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        let Some(id) = ax_id(this) else { return ns_string("") };
        let s = AX_TEXT.with(|t| {
            let map = t.borrow();
            let Some((text, _, Some((a, b)))) = map.get(&id) else {
                return String::new();
            };
            text.chars().skip(*a).take(b.saturating_sub(*a)).collect()
        });
        ns_string(&s)
    })
}

extern "C" fn ax_string_for_range(this: Id, _: Sel, range: NsRange) -> Id {
    ax_autoreleased(|| {
        let Some(id) = ax_id(this) else { return ns_string("") };
        let s = AX_TEXT.with(|t| {
            let map = t.borrow();
            map.get(&id).map_or_else(String::new, |(text, _, _)| slice_utf16(text, range))
        });
        ns_string(&s)
    })
}

pub(super) fn ax_class() -> Id {
    AX_CLASS.with(|c| {
        if c.get().is_null() {
            let name = CString::new("ModelDiveAXElement").unwrap();
            let cls = unsafe { objc_allocateClassPair(class("NSAccessibilityElement"), name.as_ptr(), 0) };
            add(cls, "accessibilityPerformPress", ax_press as *const c_void, "B@:");
            add(cls, "accessibilityPerformIncrement", ax_increment as *const c_void, "B@:");
            add(cls, "accessibilityPerformDecrement", ax_decrement as *const c_void, "B@:");
            add(cls, "setAccessibilityFocused:", ax_set_focused as *const c_void, "v@:B");
            add(cls, "isAccessibilityFocused", ax_is_focused as *const c_void, "B@:");
            add(cls, "setAccessibilityValue:", ax_set_value as *const c_void, "v@:@");
            add(cls, "accessibilityNumberOfCharacters", ax_num_chars as *const c_void, "q@:");
            add(cls, "accessibilitySelectedTextRange", ax_selected_text_range as *const c_void, "{_NSRange=QQ}@:");
            add(cls, "accessibilityVisibleCharacterRange", ax_visible_char_range as *const c_void, "{_NSRange=QQ}@:");
            add(cls, "accessibilitySelectedText", ax_selected_text as *const c_void, "@@:");
            add(cls, "accessibilityStringForRange:", ax_string_for_range as *const c_void, "@@:{_NSRange=QQ}");
            unsafe { objc_registerClassPair(cls) };
            c.set(cls);
        }
        c.get()
    })
}

pub(super) fn ns_array(items: &[Id]) -> Id {
    msg!(Id; class("NSArray"), "arrayWithObjects:count:", items.as_ptr() => *const Id, items.len() => usize)
}

pub(super) fn set_str(el: Id, setter: &str, s: &str) {
    let ns = ns_string(s);
    msg!((); el, setter, ns => Id);
}

/// Logical rect (y down, in the view) → screen rect (y up), when the view is in a window.
pub(super) fn screen_rect(view: Id, r: crate::canvas::Rect) -> NsRect {
    let local = NsRect { origin: Point { x: r.x as f64, y: r.y as f64 }, size: Size { w: r.w as f64, h: r.h as f64 } };
    if view.is_null() {
        return local;
    }
    let window = msg!(Id; view, "window");
    if window.is_null() {
        return local;
    }
    let in_window = msg_rect!(view, "convertRect:toView:", local => NsRect, std::ptr::null_mut::<c_void>() => Id);
    msg_rect!(window, "convertRectToScreen:", in_window => NsRect)
}

/// Bring the elements up to date with `nodes` (parents: their parent node's element, else `view`)
/// and return the window-level elements.
pub(super) fn ax_sync(view: Id, nodes: &[Node], focus: Option<u64>) -> Vec<Id> {
    AX_FOCUS.with(|f| f.set(focus));
    let cls = ax_class();
    // Prepare elements and parent/child wiring while holding `AX.borrow_mut()`, then drop the
    // borrow BEFORE sending ObjC accessibility messages (VoiceOver may synchronously query back).
    let (prepared, top, stale) = AX.with(|m| {
        let Ok(mut m) = m.try_borrow_mut() else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        let live: std::collections::HashSet<u64> = nodes.iter().map(|n| n.id).collect();
        let mut stale = Vec::new();
        m.retain(|k, e| {
            let keep = live.contains(k);
            if !keep {
                stale.push(*e);
            }
            keep
        });
        for n in nodes {
            m.entry(n.id).or_insert_with(|| msg!(Id; msg!(Id; cls, "alloc"), "init"));
        }
        let mut by_parent: std::collections::HashMap<u64, Vec<Id>> = std::collections::HashMap::new();
        let mut top = Vec::new();
        for n in nodes {
            let Some(&el) = m.get(&n.id) else { continue };
            match n.parent {
                Some(p) if live.contains(&p) => by_parent.entry(p).or_default().push(el),
                _ => top.push(el),
            }
        }
        let prepared: Vec<(Id, Id, Vec<Id>, Node)> = nodes
            .iter()
            .filter_map(|n| {
                let el = *m.get(&n.id)?;
                let parent = n.parent.and_then(|p| m.get(&p).copied()).unwrap_or(view);
                let kids = by_parent.remove(&n.id).unwrap_or_default();
                Some((el, parent, kids, n.clone()))
            })
            .collect();
        (prepared, top, stale)
    });
    for el in stale {
        if !el.is_null() {
            msg!((); el, "release");
        }
    }
    AX_TEXT.with(|t| {
        if let Ok(mut t) = t.try_borrow_mut() {
            t.clear();
            for (_, _, _, n) in &prepared {
                if matches!(n.role, Role::TextField | Role::TextArea) {
                    t.insert(n.id, (n.value.clone().unwrap_or_default(), n.caret, n.selection));
                }
            }
        }
    });
    struct SyncGuard;
    impl Drop for SyncGuard {
        fn drop(&mut self) {
            AX_SYNCING.with(|s| s.set(false));
        }
    }
    AX_SYNCING.with(|s| s.set(true));
    let _sync_guard = SyncGuard;
    for (el, parent, kids, n) in prepared {
        let (role, sub) = n.role.ax_role();
        set_str(el, "setAccessibilityRole:", role);
        if let Some(s) = sub {
            set_str(el, "setAccessibilitySubrole:", s);
        } else {
            msg!((); el, "setAccessibilitySubrole:", std::ptr::null_mut::<c_void>() => Id);
        }
        set_str(el, "setAccessibilityIdentifier:", &format!("md-{}", n.id));
        set_str(el, "setAccessibilityLabel:", &n.label);
        match (n.role, &n.value) {
            (Role::Slider, Some(v)) => {
                let num = |x: f64| msg!(Id; class("NSNumber"), "numberWithDouble:", x => f64);
                msg!((); el, "setAccessibilityValue:", num(v.parse().unwrap_or(0.0)) => Id);
                if let Some((lo, hi)) = n.range {
                    msg!((); el, "setAccessibilityMinValue:", num(lo as f64) => Id);
                    msg!((); el, "setAccessibilityMaxValue:", num(hi as f64) => Id);
                }
            }
            (Role::CheckBox, Some(v)) => {
                let num = msg!(Id; class("NSNumber"), "numberWithInteger:", (v == "1") as isize => isize);
                msg!((); el, "setAccessibilityValue:", num => Id);
            }
            (Role::Tab, _) => {
                let num = msg!(Id; class("NSNumber"), "numberWithInteger:", n.selected as isize => isize);
                msg!((); el, "setAccessibilityValue:", num => Id);
            }
            (_, Some(v)) => set_str(el, "setAccessibilityValue:", v),
            (_, None) => msg!((); el, "setAccessibilityValue:", std::ptr::null_mut::<c_void>() => Id),
        }
        msg!((); el, "setAccessibilityEnabled:", n.enabled => bool);
        msg!((); el, "setAccessibilitySelected:", n.selected => bool);
        msg!((); el, "setAccessibilityFrame:", screen_rect(view, n.rect) => NsRect);
        msg!((); el, "setAccessibilityParent:", parent => Id);
        if !kids.is_empty() {
            msg!((); el, "setAccessibilityChildren:", ns_array(&kids) => Id);
        } else {
            msg!((); el, "setAccessibilityChildren:", std::ptr::null_mut::<c_void>() => Id);
        }
    }
    top
}

pub(super) fn ax_tree(view: Id) -> (Vec<Node>, Option<u64>) {
    let needs_build = with(|p| p.state.a11y_tree.is_empty() && p.state.a11y_skip).unwrap_or(false);
    if needs_build && !view.is_null() {
        render_frame(view, false);
    }
    with(|p| (p.state.a11y_tree.clone(), p.state.focus)).unwrap_or_default()
}

extern "C" fn view_ax_children(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let (nodes, focus) = ax_tree(this);
        let top = ax_sync(this, &nodes, focus);
        AX_LAST.with(|l| *l.borrow_mut() = (nodes, focus));
        ns_array(&top)
    })
}

extern "C" fn view_ax_role(_: Id, _: Sel) -> Id {
    ax_autoreleased(|| ns_string("AXGroup"))
}

extern "C" fn view_ax_label(_: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        let title = with(|p| p.title.clone()).unwrap_or_default();
        ns_string(&title)
    })
}

extern "C" fn view_ax_focused(this: Id, _: Sel) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let (nodes, focus) = ax_tree(this);
        if AX.with(|m| m.borrow().is_empty()) {
            ax_sync(this, &nodes, focus);
        }
        focus.and_then(|f| AX.with(|m| m.borrow().get(&f).copied())).unwrap_or(this)
    })
}

extern "C" fn view_ax_hit(this: Id, _: Sel, screen: Point) -> Id {
    ax_autoreleased(|| {
        AX_ACTIVE.with(|a| a.set(true));
        let window = msg!(Id; this, "window");
        if window.is_null() {
            return this;
        }
        let r = msg_rect!(window, "convertRectFromScreen:", NsRect { origin: screen, size: Size::default() } => NsRect);
        let local = msg!(Point; this, "convertPoint:fromView:", r.origin => Point, std::ptr::null_mut::<c_void>() => Id);
        let (nodes, focus) = ax_tree(this);
        if AX.with(|m| m.borrow().is_empty()) {
            ax_sync(this, &nodes, focus);
        }
        crate::a11y::hit(&nodes, local.x as f32, local.y as f32)
            .and_then(|n| AX.with(|m| m.borrow().get(&n.id).copied()))
            .unwrap_or(this)
    })
}

/// Register the view's NSAccessibility methods.
pub(super) fn add_ax_methods(cls: Id) {
    add(cls, "accessibilityChildren", view_ax_children as *const c_void, "@@:");
    add(cls, "accessibilityRole", view_ax_role as *const c_void, "@@:");
    add(cls, "accessibilityLabel", view_ax_label as *const c_void, "@@:");
    add(cls, "accessibilityFocusedUIElement", view_ax_focused as *const c_void, "@@:");
    add(cls, "accessibilityHitTest:", view_ax_hit as *const c_void, "@@:{CGPoint=dd}");
    // Container view exposes its child `ModelDiveAXElement`s directly instead of acting as an opaque leaf.
    add(cls, "isAccessibilityElement", no as *const c_void, "B@:");
}

/// After a frame: once a screen reader has asked for the elements, keep them current and announce
/// focus, value, and text-selection changes. Costs nothing while no assistive app is listening.
pub(super) fn ax_after_frame(view: Id) {
    if !AX_ACTIVE.with(|a| a.get()) {
        return;
    }
    let _pool = Pool::new();
    let (nodes, focus) = ax_tree(view);
    let (changed, focus_moved, value_of, sel_of) = AX_LAST.with(|l| {
        let l = l.borrow();
        let value_changed = focus.and_then(|f| {
            let now = nodes.iter().find(|n| n.id == f)?;
            let was = l.0.iter().find(|n| n.id == f)?;
            (now.value != was.value).then_some(f)
        });
        let sel_changed = focus.and_then(|f| {
            let now = nodes.iter().find(|n| n.id == f)?;
            let was = l.0.iter().find(|n| n.id == f)?;
            (now.caret != was.caret || now.selection != was.selection).then_some(f)
        });
        (l.0 != nodes, l.1 != focus, value_changed, sel_changed)
    });
    if !changed && !focus_moved {
        return;
    }
    ax_sync(view, &nodes, focus);
    AX_LAST.with(|l| *l.borrow_mut() = (nodes, focus));
    let el = |f: u64| AX.with(|m| m.borrow().get(&f).copied());
    if focus_moved {
        if let Some(e) = focus.and_then(el) {
            unsafe { NSAccessibilityPostNotification(e, NSAccessibilityFocusedUIElementChangedNotification) };
        }
    }
    if let Some(e) = value_of.and_then(el) {
        unsafe { NSAccessibilityPostNotification(e, NSAccessibilityValueChangedNotification) };
    }
    if let Some(e) = sel_of.and_then(el) {
        unsafe { NSAccessibilityPostNotification(e, NSAccessibilitySelectedTextChangedNotification) };
    }
}

/// Walk an element through the NSAccessibility protocol, as an assistive app sees it:
/// "AXRole[/AXSubrole] "label" = value" per line, children indented.
pub(crate) fn ax_dump(el: Id, depth: usize, out: &mut String) {
    let s = |sel_name: &str| -> String {
        let v = msg!(Id; el, sel_name);
        if v.is_null() { String::new() } else { rust_string(msg!(Id; v, "description")) }
    };
    let role = s("accessibilityRole");
    let sub = s("accessibilitySubrole");
    out.push_str(&"  ".repeat(depth));
    out.push_str(&role);
    if !sub.is_empty() {
        out.push('/');
        out.push_str(&sub);
    }
    out.push_str(&format!(" {:?}", s("accessibilityLabel")));
    let value = s("accessibilityValue");
    if !value.is_empty() {
        out.push_str(&format!(" = {value:?}"));
    }
    if msg!(bool; el, "isAccessibilityFocused") {
        out.push_str(" [focused]");
    }
    if msg!(bool; el, "respondsToSelector:", sel("accessibilityPerformPress") => Sel) && role != "AXGroup" {
        out.push_str(" [press]");
    }
    out.push('\n');
    let kids = msg!(Id; el, "accessibilityChildren");
    if !kids.is_null() {
        for i in 0..msg!(usize; kids, "count") {
            ax_dump(msg!(Id; kids, "objectAtIndex:", i => usize), depth + 1, out);
        }
    }
}

/// The `a11y OUT` verification hook: the live view's tree through NSAccessibility, plus whether
/// this process could read other apps' trees (AXIsProcessTrusted; never prompts).
pub(super) fn ax_hook_dump(view: Id, out: &str) {
    let mut s = format!("AXIsProcessTrusted: {}\n", unsafe { AXIsProcessTrusted() });
    ax_dump(view, 0, &mut s);
    let _ = std::fs::write(out, s);
}

/// The `axpress LABEL` hook: press the first element with that label, as VoiceOver's VO-Space.
pub(super) fn ax_hook_press(view: Id, label: &str) -> bool {
    fn find(el: Id, label: &str) -> Option<Id> {
        let l = msg!(Id; el, "accessibilityLabel");
        if !l.is_null() && rust_string(l) == label && msg!(bool; el, "respondsToSelector:", sel("accessibilityPerformPress") => Sel) {
            return Some(el);
        }
        let kids = msg!(Id; el, "accessibilityChildren");
        if kids.is_null() {
            return None;
        }
        (0..msg!(usize; kids, "count")).find_map(|i| find(msg!(Id; kids, "objectAtIndex:", i => usize), label))
    }
    find(view, label).is_some_and(|e| msg!(bool; e, "accessibilityPerformPress"))
}

#[cfg(test)]
mod ax_tests {
    use super::*;
    use crate::canvas::Rect;

    /// The NSAccessibility side without a window: elements built from a tree answer role, label,
    /// value and children through the protocol, and a press comes back as an action.
    #[test]
    fn elements_answer_the_accessibility_protocol() {
        let pool = msg!(Id; msg!(Id; class("NSAutoreleasePool"), "alloc"), "init");
        let mut ok = Node::new(1, Role::Button, "Open model", Rect::new(10.0, 10.0, 80.0, 24.0));
        ok.focused = true;
        let mut sl = Node::new(2, Role::Slider, "", Rect::new(10.0, 40.0, 100.0, 20.0));
        sl.value = Some("0.25".into());
        sl.range = Some((0.0, 1.0));
        let tabs = Node::new(3, Role::TabGroup, "", Rect::new(10.0, 70.0, 200.0, 24.0));
        let mut t1 = Node::new(4, Role::Tab, "Chat", Rect::new(10.0, 70.0, 100.0, 24.0));
        t1.parent = Some(3);
        t1.selected = true;
        let mut t2 = Node::new(5, Role::Tab, "Look", Rect::new(110.0, 70.0, 100.0, 24.0));
        t2.parent = Some(3);
        let mut tf = Node::new(6, Role::TextField, "Prompt", Rect::new(10.0, 100.0, 200.0, 28.0));
        tf.value = Some("hello 🌍".into());
        tf.caret = Some(7);
        tf.selection = Some((6, 7));
        let top = ax_sync(std::ptr::null_mut(), &[ok, sl, tabs, t1, t2, tf], Some(1));
        assert_eq!(top.len(), 4);
        let mut s = String::new();
        for e in &top {
            ax_dump(*e, 0, &mut s);
        }
        assert!(s.contains("AXButton \"Open model\" [focused] [press]"), "{s}");
        assert!(s.contains("AXSlider \"\" = \"0.25\""), "{s}");
        assert!(s.contains("AXTabGroup") && s.contains("  AXRadioButton/AXTabButton \"Chat\" = \"1\""), "{s}");
        assert!(msg!(bool; top[0], "accessibilityPerformPress"));
        assert_eq!(take_ax_actions(), vec![(1, Action::Press)]);
        // Text range properties use UTF-16 code units ("hello " = 6, 🌍 = 2 -> total 8).
        let tf_el = top[3];
        assert_eq!(msg!(isize; tf_el, "accessibilityNumberOfCharacters"), 8);
        let sel_r = msg!(NsRange; tf_el, "accessibilitySelectedTextRange");
        assert_eq!((sel_r.location, sel_r.length), (6, 2));
        assert_eq!(rust_string(msg!(Id; tf_el, "accessibilitySelectedText")), "🌍");
        assert_eq!(rust_string(msg!(Id; tf_el, "accessibilityStringForRange:", NsRange { location: 0, length: 5 } => NsRange)), "hello");
        assert_eq!(ansi_keycode_char(9), Some('v'));
        assert_eq!(ansi_keycode_char(50), Some('`'));
        msg!((); pool, "drain");
    }
}
