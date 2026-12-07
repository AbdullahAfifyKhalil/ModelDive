//! The Windows UI Automation provider: hand-built COM objects over the frame's accessibility
//! tree. One object per element (the window root, or a node id), with nine interface slots:
//! `IRawElementProviderSimple`, `…Fragment`, `…FragmentRoot` (root only) and the Invoke, Toggle,
//! Value, RangeValue, SelectionItem and Selection pattern providers (only those
//! `uia::patterns` lists for the node). Every slot points at its own vtable; `this` for slot K
//! is `&elem.vtbls[K]`, so the object is found again by stepping back K pointers, and
//! `QueryInterface(IUnknown)` always returns slot 0 (COM identity).
//!
//! What each element answers is decided in `crate::uia` (unit-tested); this file only converts
//! to COM types. The tree is a snapshot under a mutex (`update` after each frame), so a call on
//! any thread is safe; actions are queued and taken by the next frame.
//!
//! Written without a Windows machine: prototypes and IIDs from the SDK's `UIAutomationCore.h`
//! / `UIAutomationCoreApi.h` / `OleAuto.h`, checked with `cargo check --target
//! x86_64-pc-windows-msvc`, not against a running Narrator or NVDA.

#![allow(non_snake_case, clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::a11y::{Action, Node, Role};
use crate::uia::{self, Prop};

type HRESULT = i32;
type HWND = *mut c_void;
type BOOL = i32;
type BSTR = *mut u16;
type SAFEARRAY = c_void;

const S_OK: HRESULT = 0;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
const UIA_E_ELEMENTNOTAVAILABLE: HRESULT = 0x8004_0201_u32 as i32;
const UIA_E_INVALIDOPERATION: HRESULT = 0x8013_1509_u32 as i32;

/// `typedef struct _GUID { unsigned long Data1; unsigned short Data2, Data3; unsigned char Data4[8]; } GUID;`
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct GUID(u32, u16, u16, [u8; 8]);

const IID_IUNKNOWN: GUID = GUID(0x00000000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
const IID_SIMPLE: GUID = GUID(0xd6dd68d1, 0x86fd, 0x4332, [0x86, 0x66, 0x9a, 0xbe, 0xde, 0xa2, 0xd2, 0x4c]);
const IID_FRAGMENT: GUID = GUID(0xf7063da8, 0x8359, 0x439c, [0x92, 0x97, 0xbb, 0xc5, 0x29, 0x9a, 0x7d, 0x87]);
const IID_FRAGMENT_ROOT: GUID = GUID(0x620ce2a5, 0xab8f, 0x40a9, [0x86, 0xcb, 0xde, 0x3c, 0x75, 0x59, 0x9b, 0x58]);
const IID_INVOKE: GUID = GUID(0x54fcb24b, 0xe18e, 0x47a2, [0xb4, 0xd3, 0xec, 0xcb, 0xe7, 0x75, 0x99, 0xa2]);
const IID_TOGGLE: GUID = GUID(0x56d00bd0, 0xc4f4, 0x433c, [0xa8, 0x36, 0x1a, 0x52, 0xa5, 0x7e, 0x08, 0x92]);
const IID_VALUE: GUID = GUID(0xc7935180, 0x6fb3, 0x4201, [0xb1, 0x74, 0x7d, 0xf7, 0x3a, 0xdb, 0xf6, 0x4a]);
const IID_RANGE_VALUE: GUID = GUID(0x36dc7aef, 0x33e6, 0x4691, [0xaf, 0xe1, 0x2b, 0xe7, 0x27, 0x4b, 0x3d, 0x33]);
const IID_SELECTION_ITEM: GUID = GUID(0x2acad808, 0xb2d4, 0x452d, [0xa4, 0x07, 0x91, 0xff, 0x1a, 0xd1, 0x67, 0xb2]);
const IID_SELECTION: GUID = GUID(0xfb8b03af, 0x3bdf, 0x48d4, [0xbd, 0x36, 0x1a, 0x65, 0x79, 0x3b, 0xe1, 0x68]);

/// `VARIANT` (24 bytes on 64-bit: VARTYPE + 3 reserved WORDs + a 16-byte union).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VARIANT {
    vt: u16,
    r1: u16,
    r2: u16,
    r3: u16,
    data: [u64; 2],
}

const VT_EMPTY: u16 = 0;
const VT_I4: u16 = 3;
const VT_R8: u16 = 5;
const VT_BSTR: u16 = 8;
const VT_BOOL: u16 = 11;
const VT_UNKNOWN: u16 = 13;

/// `struct UiaRect { double left; double top; double width; double height; };`
#[repr(C)]
pub struct UiaRect {
    left: f64,
    top: f64,
    width: f64,
    height: f64,
}

/// `typedef struct tagRECT { LONG left, top, right, bottom; } RECT;`
#[repr(C)]
struct RECT {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// `typedef struct tagPOINT { LONG x; LONG y; } POINT;`
#[repr(C)]
struct POINT {
    x: i32,
    y: i32,
}

#[link(name = "uiautomationcore")]
extern "system" {
    /// `LRESULT UiaReturnRawElementProvider(HWND, WPARAM, LPARAM, IRawElementProviderSimple *);`
    fn UiaReturnRawElementProvider(hwnd: HWND, w: usize, l: isize, el: *mut c_void) -> isize;
    /// `HRESULT UiaHostProviderFromHwnd(HWND, IRawElementProviderSimple **);`
    fn UiaHostProviderFromHwnd(hwnd: HWND, out: *mut *mut c_void) -> HRESULT;
    /// `HRESULT UiaRaiseAutomationEvent(IRawElementProviderSimple *, EVENTID);`
    fn UiaRaiseAutomationEvent(el: *mut c_void, id: i32) -> HRESULT;
    /// `HRESULT UiaRaiseAutomationPropertyChangedEvent(IRawElementProviderSimple *, PROPERTYID, VARIANT oldValue, VARIANT newValue);`
    fn UiaRaiseAutomationPropertyChangedEvent(el: *mut c_void, id: i32, old: VARIANT, new: VARIANT) -> HRESULT;
    /// `HRESULT UiaRaiseStructureChangedEvent(IRawElementProviderSimple *, StructureChangeType, int *pRuntimeId, int cRuntimeIdLen);`
    fn UiaRaiseStructureChangedEvent(el: *mut c_void, kind: i32, rid: *mut i32, len: i32) -> HRESULT;
    /// `BOOL UiaClientsAreListening(void);`
    fn UiaClientsAreListening() -> BOOL;
}

#[link(name = "oleaut32")]
extern "system" {
    /// `BSTR SysAllocStringLen(const OLECHAR *, UINT);`
    fn SysAllocStringLen(s: *const u16, n: u32) -> BSTR;
    /// `void SysFreeString(BSTR);`
    fn SysFreeString(s: BSTR);
    /// `SAFEARRAY *SafeArrayCreateVector(VARTYPE vt, LONG lLbound, ULONG cElements);`
    fn SafeArrayCreateVector(vt: u16, lbound: i32, n: u32) -> *mut SAFEARRAY;
    /// `HRESULT SafeArrayPutElement(SAFEARRAY *, LONG *rgIndices, void *pv);`
    fn SafeArrayPutElement(sa: *mut SAFEARRAY, idx: *const i32, v: *const c_void) -> HRESULT;
    /// `HRESULT SafeArrayDestroy(SAFEARRAY *);`
    fn SafeArrayDestroy(sa: *mut SAFEARRAY) -> HRESULT;
}

#[link(name = "user32")]
extern "system" {
    /// `BOOL ClientToScreen(HWND, LPPOINT);`
    fn ClientToScreen(hwnd: HWND, p: *mut POINT) -> BOOL;
    /// `BOOL InvalidateRect(HWND, const RECT *, BOOL);`
    fn InvalidateRect(hwnd: HWND, r: *const RECT, erase: BOOL) -> BOOL;
}

// ---------------------------------------------------------------------------------------------
// The shared snapshot

struct Snapshot {
    nodes: Vec<Node>,
    focus: Option<u64>,
    /// Client area's top-left on screen (pixels), scale, client size (pixels).
    origin: (f64, f64),
    scale: f64,
    size: (f64, f64),
}

static SNAP: Mutex<Snapshot> = Mutex::new(Snapshot { nodes: Vec::new(), focus: None, origin: (0.0, 0.0), scale: 1.0, size: (0.0, 0.0) });
static ACTIONS: Mutex<Vec<(u64, Action)>> = Mutex::new(Vec::new());
static SET_VALUES: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());
static HWND_: AtomicUsize = AtomicUsize::new(0);
/// A client has asked for our tree (WM_GETOBJECT), so events are worth raising.
static ASKED: AtomicBool = AtomicBool::new(false);

/// True when a UI Automation client has queried our window and is actively listening.
pub fn is_active() -> bool {
    ASKED.load(Ordering::Relaxed) && unsafe { UiaClientsAreListening() != 0 }
}

fn snap<R>(f: impl FnOnce(&Snapshot) -> R) -> R {
    f(&SNAP.lock().unwrap_or_else(|e| e.into_inner()))
}

fn node(id: u64) -> Option<Node> {
    snap(|s| uia::find(&s.nodes, id).cloned())
}

fn queue(id: u64, a: Action) {
    ACTIONS.lock().unwrap_or_else(|e| e.into_inner()).push((id, a));
    let hwnd = HWND_.load(Ordering::Relaxed) as HWND;
    if !hwnd.is_null() {
        unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
    }
}

fn queue_set_value(id: u64, val: String) {
    SET_VALUES.lock().unwrap_or_else(|e| e.into_inner()).push((id, val));
    let hwnd = HWND_.load(Ordering::Relaxed) as HWND;
    if !hwnd.is_null() {
        unsafe { InvalidateRect(hwnd, std::ptr::null(), 0) };
    }
}

/// Actions screen readers asked for since the last frame.
pub fn take_actions() -> Vec<(u64, Action)> {
    std::mem::take(&mut *ACTIONS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Text values written by UI Automation clients via `IValueProvider::SetValue`.
pub fn take_set_values() -> Vec<(u64, String)> {
    std::mem::take(&mut *SET_VALUES.lock().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------------------------
// Elements

const SLOTS: usize = 9;
const S_SIMPLE: usize = 0;
const S_FRAGMENT: usize = 1;
const S_ROOT: usize = 2;
const S_INVOKE: usize = 3;
const S_TOGGLE: usize = 4;
const S_VALUE: usize = 5;
const S_RANGE: usize = 6;
const S_SEL_ITEM: usize = 7;
const S_SELECTION: usize = 8;

#[repr(C)]
struct Elem {
    vtbls: [*const c_void; SLOTS],
    refs: AtomicU32,
    /// None = the window's root fragment.
    id: Option<u64>,
}

/// A new element (one reference), as the pointer for interface slot `k`.
fn elem(id: Option<u64>, k: usize) -> *mut c_void {
    let e = Box::new(Elem {
        vtbls: [
            &SIMPLE_VT as *const _ as *const c_void,
            &FRAGMENT_VT as *const _ as *const c_void,
            &ROOT_VT as *const _ as *const c_void,
            &INVOKE_VT as *const _ as *const c_void,
            &TOGGLE_VT as *const _ as *const c_void,
            &VALUE_VT as *const _ as *const c_void,
            &RANGE_VT as *const _ as *const c_void,
            &SEL_ITEM_VT as *const _ as *const c_void,
            &SELECTION_VT as *const _ as *const c_void,
        ],
        refs: AtomicU32::new(1),
        id,
    });
    let p = Box::into_raw(e);
    unsafe { (p as *mut *const c_void).add(k) as *mut c_void }
}

unsafe fn base<const K: usize>(this: *mut c_void) -> *mut Elem {
    (this as *mut *const c_void).sub(K) as *mut Elem
}

/// Release a reference we hold through slot `k`.
unsafe fn release_ptr(p: *mut c_void, k: usize) {
    let e = (p as *mut *const c_void).sub(k) as *mut Elem;
    if (*e).refs.fetch_sub(1, Ordering::AcqRel) == 1 {
        drop(Box::from_raw(e));
    }
}

unsafe fn slot_for(e: *const Elem, iid: &GUID) -> Option<usize> {
    let n = (*e).id.and_then(node);
    let pat = |p: i32| n.as_ref().is_some_and(|n| uia::has_pattern(n, p));
    Some(match *iid {
        IID_IUNKNOWN | IID_SIMPLE => S_SIMPLE,
        IID_FRAGMENT => S_FRAGMENT,
        IID_FRAGMENT_ROOT if (*e).id.is_none() => S_ROOT,
        IID_INVOKE if pat(uia::INVOKE) => S_INVOKE,
        IID_TOGGLE if pat(uia::TOGGLE) => S_TOGGLE,
        IID_VALUE if pat(uia::VALUE) => S_VALUE,
        IID_RANGE_VALUE if pat(uia::RANGE_VALUE) => S_RANGE,
        IID_SELECTION_ITEM if pat(uia::SELECTION_ITEM) => S_SEL_ITEM,
        IID_SELECTION if pat(uia::SELECTION) => S_SELECTION,
        _ => return None,
    })
}

unsafe fn slot_ptr(e: *const Elem, k: usize) -> *mut c_void {
    (*e).refs.fetch_add(1, Ordering::AcqRel);
    std::ptr::addr_of!((*e).vtbls[k]) as *mut c_void
}

unsafe extern "system" fn qi<const K: usize>(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    let e = base::<K>(this);
    match slot_for(e, &*iid) {
        Some(k) => {
            *out = slot_ptr(e, k);
            S_OK
        }
        None => {
            *out = std::ptr::null_mut();
            E_NOINTERFACE
        }
    }
}

unsafe extern "system" fn add_ref<const K: usize>(this: *mut c_void) -> u32 {
    (*base::<K>(this)).refs.fetch_add(1, Ordering::AcqRel) + 1
}

unsafe extern "system" fn release<const K: usize>(this: *mut c_void) -> u32 {
    let e = base::<K>(this);
    let left = (*e).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        drop(Box::from_raw(e));
    }
    left
}

type Qi = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
type Rc = unsafe extern "system" fn(*mut c_void) -> u32;
type Out<T> = unsafe extern "system" fn(*mut c_void, *mut T) -> HRESULT;
type Call = unsafe extern "system" fn(*mut c_void) -> HRESULT;

fn to_variant(p: &Prop) -> VARIANT {
    let mut v = VARIANT { vt: VT_EMPTY, r1: 0, r2: 0, r3: 0, data: [0; 2] };
    match p {
        Prop::Empty => {}
        Prop::I32(x) => {
            v.vt = VT_I4;
            v.data[0] = *x as u32 as u64;
        }
        Prop::Bool(b) => {
            v.vt = VT_BOOL;
            v.data[0] = if *b { 0xFFFF } else { 0 }; // VARIANT_TRUE = -1
        }
        Prop::F64(x) => {
            v.vt = VT_R8;
            v.data[0] = x.to_bits();
        }
        Prop::Str(s) => {
            v.vt = VT_BSTR;
            v.data[0] = bstr(s) as u64;
        }
    }
    v
}

fn bstr(s: &str) -> BSTR {
    let w: Vec<u16> = s.encode_utf16().collect();
    unsafe { SysAllocStringLen(w.as_ptr(), w.len() as u32) }
}

fn free_variant(v: &VARIANT) {
    if v.vt == VT_BSTR && v.data[0] != 0 {
        unsafe { SysFreeString(v.data[0] as BSTR) };
    }
}

// --- IRawElementProviderSimple

#[repr(C)]
struct SimpleVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    get_provider_options: Out<i32>,
    get_pattern_provider: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> HRESULT,
    get_property_value: unsafe extern "system" fn(*mut c_void, i32, *mut VARIANT) -> HRESULT,
    get_host_raw_element_provider: Out<*mut c_void>,
}

unsafe extern "system" fn provider_options(_: *mut c_void, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // ProviderOptions_ServerSideProvider | ProviderOptions_UseComThreading: calls come on our
    // (single-threaded apartment) window thread.
    *out = 0x2 | 0x20;
    S_OK
}

unsafe extern "system" fn pattern_provider(this: *mut c_void, pattern: i32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let e = base::<S_SIMPLE>(this);
    *out = std::ptr::null_mut();
    let Some(id) = (*e).id else { return S_OK };
    let Some(n) = node(id) else { return UIA_E_ELEMENTNOTAVAILABLE };
    if !uia::has_pattern(&n, pattern) {
        return S_OK;
    }
    let k = match pattern {
        uia::INVOKE => S_INVOKE,
        uia::TOGGLE => S_TOGGLE,
        uia::VALUE => S_VALUE,
        uia::RANGE_VALUE => S_RANGE,
        uia::SELECTION_ITEM => S_SEL_ITEM,
        uia::SELECTION => S_SELECTION,
        _ => return S_OK,
    };
    *out = slot_ptr(e, k);
    S_OK
}

unsafe extern "system" fn property_value(this: *mut c_void, prop: i32, out: *mut VARIANT) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let e = base::<S_SIMPLE>(this);
    let p = match (*e).id {
        // The host (the HWND's own provider) supplies the window's name and type.
        None => Prop::Empty,
        Some(id) => match node(id) {
            Some(n) => uia::property(&n, prop),
            None => return UIA_E_ELEMENTNOTAVAILABLE,
        },
    };
    *out = to_variant(&p);
    S_OK
}

unsafe extern "system" fn host_provider(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    if (*base::<S_SIMPLE>(this)).id.is_none() {
        return UiaHostProviderFromHwnd(HWND_.load(Ordering::Relaxed) as HWND, out);
    }
    S_OK
}

static SIMPLE_VT: SimpleVt = SimpleVt { qi: qi::<S_SIMPLE>, add_ref: add_ref::<S_SIMPLE>, release: release::<S_SIMPLE>, get_provider_options: provider_options, get_pattern_provider: pattern_provider, get_property_value: property_value, get_host_raw_element_provider: host_provider };

// --- IRawElementProviderFragment

#[repr(C)]
struct FragmentVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    navigate: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> HRESULT,
    get_runtime_id: Out<*mut SAFEARRAY>,
    get_bounding_rectangle: Out<UiaRect>,
    get_embedded_fragment_roots: Out<*mut SAFEARRAY>,
    set_focus: Call,
    get_fragment_root: Out<*mut c_void>,
}

unsafe extern "system" fn navigate(this: *mut c_void, dir: i32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    let Some(dir) = uia::Dir::from_i32(dir) else { return E_INVALIDARG };
    let from = (*base::<S_FRAGMENT>(this)).id;
    if let Some(to) = snap(|s| uia::navigate(&s.nodes, from, dir)) {
        *out = elem(to, S_FRAGMENT);
    }
    S_OK
}

unsafe extern "system" fn runtime_id(this: *mut c_void, out: *mut *mut SAFEARRAY) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    let Some(id) = (*base::<S_FRAGMENT>(this)).id else { return S_OK }; // the host gives the root's
    let rid = uia::runtime_id(id);
    let sa = SafeArrayCreateVector(VT_I4, 0, rid.len() as u32);
    if sa.is_null() {
        return E_INVALIDARG;
    }
    for (i, x) in rid.iter().enumerate() {
        let hr = SafeArrayPutElement(sa, &(i as i32), x as *const i32 as *const c_void);
        if hr < 0 {
            SafeArrayDestroy(sa);
            return hr;
        }
    }
    *out = sa;
    S_OK
}

unsafe extern "system" fn bounding(this: *mut c_void, out: *mut UiaRect) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let id = (*base::<S_FRAGMENT>(this)).id;
    let r = snap(|s| match id {
        None => Some([s.origin.0, s.origin.1, s.size.0, s.size.1]),
        Some(id) => uia::find(&s.nodes, id).map(|n| uia::screen_rect(n, s.origin, s.scale)),
    });
    let Some(r) = r else { return UIA_E_ELEMENTNOTAVAILABLE };
    *out = UiaRect { left: r[0], top: r[1], width: r[2], height: r[3] };
    S_OK
}

unsafe extern "system" fn embedded_roots(_: *mut c_void, out: *mut *mut SAFEARRAY) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    S_OK
}

unsafe extern "system" fn set_focus(this: *mut c_void) -> HRESULT {
    if let Some(n) = (*base::<S_FRAGMENT>(this)).id.and_then(node) {
        if n.role.focusable() && n.enabled {
            queue(n.id, Action::Focus);
        }
    }
    S_OK
}

unsafe extern "system" fn fragment_root(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = elem(None, S_ROOT);
    S_OK
}

static FRAGMENT_VT: FragmentVt = FragmentVt { qi: qi::<S_FRAGMENT>, add_ref: add_ref::<S_FRAGMENT>, release: release::<S_FRAGMENT>, navigate, get_runtime_id: runtime_id, get_bounding_rectangle: bounding, get_embedded_fragment_roots: embedded_roots, set_focus, get_fragment_root: fragment_root };

// --- IRawElementProviderFragmentRoot

#[repr(C)]
struct RootVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    element_from_point: unsafe extern "system" fn(*mut c_void, f64, f64, *mut *mut c_void) -> HRESULT,
    get_focus: Out<*mut c_void>,
}

unsafe extern "system" fn from_point(_: *mut c_void, x: f64, y: f64, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    let hit = snap(|s| uia::at_point(&s.nodes, ((x - s.origin.0) / s.scale.max(0.25)) as f32, ((y - s.origin.1) / s.scale.max(0.25)) as f32));
    if let Some(id) = hit {
        *out = elem(Some(id), S_FRAGMENT);
    }
    S_OK
}

unsafe extern "system" fn get_focus(_: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    if let Some(f) = snap(|s| s.focus.filter(|f| uia::find(&s.nodes, *f).is_some())) {
        *out = elem(Some(f), S_FRAGMENT);
    }
    S_OK
}

static ROOT_VT: RootVt = RootVt { qi: qi::<S_ROOT>, add_ref: add_ref::<S_ROOT>, release: release::<S_ROOT>, element_from_point: from_point, get_focus };

// --- Patterns

fn press<const K: usize>(this: *mut c_void) -> HRESULT {
    let Some(n) = (unsafe { (*base::<K>(this)).id }).and_then(node) else { return UIA_E_ELEMENTNOTAVAILABLE };
    match uia::press_action(&n) {
        Some(a) => {
            queue(n.id, a);
            S_OK
        }
        None => UIA_E_INVALIDOPERATION,
    }
}

fn with_node<const K: usize, T>(this: *mut c_void, out: *mut T, f: impl FnOnce(&Node) -> T) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    match (unsafe { (*base::<K>(this)).id }).and_then(node) {
        Some(n) => {
            unsafe { *out = f(&n) };
            S_OK
        }
        None => UIA_E_ELEMENTNOTAVAILABLE,
    }
}

#[repr(C)]
struct InvokeVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    invoke: Call,
}
unsafe extern "system" fn invoke(this: *mut c_void) -> HRESULT {
    press::<S_INVOKE>(this)
}
static INVOKE_VT: InvokeVt = InvokeVt { qi: qi::<S_INVOKE>, add_ref: add_ref::<S_INVOKE>, release: release::<S_INVOKE>, invoke };

#[repr(C)]
struct ToggleVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    toggle: Call,
    get_toggle_state: Out<i32>,
}
unsafe extern "system" fn toggle(this: *mut c_void) -> HRESULT {
    press::<S_TOGGLE>(this)
}
unsafe extern "system" fn toggle_state(this: *mut c_void, out: *mut i32) -> HRESULT {
    with_node::<S_TOGGLE, _>(this, out, uia::toggle_state)
}
static TOGGLE_VT: ToggleVt = ToggleVt { qi: qi::<S_TOGGLE>, add_ref: add_ref::<S_TOGGLE>, release: release::<S_TOGGLE>, toggle, get_toggle_state: toggle_state };

#[repr(C)]
struct ValueVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    set_value: unsafe extern "system" fn(*mut c_void, *const u16) -> HRESULT,
    get_value: Out<BSTR>,
    get_is_read_only: Out<BOOL>,
}
unsafe extern "system" fn value_set(this: *mut c_void, val: *const u16) -> HRESULT {
    let Some(n) = (*base::<S_VALUE>(this)).id.and_then(node) else {
        return UIA_E_ELEMENTNOTAVAILABLE;
    };
    if uia::value_read_only(&n) {
        return UIA_E_INVALIDOPERATION;
    }
    let text = if val.is_null() {
        String::new()
    } else {
        let mut len = 0usize;
        while len < 65_536 && *val.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(val, len))
    };
    queue_set_value(n.id, text);
    S_OK
}
unsafe extern "system" fn value_get(this: *mut c_void, out: *mut BSTR) -> HRESULT {
    with_node::<S_VALUE, _>(this, out, |n| bstr(&uia::value_text(n)))
}
unsafe extern "system" fn value_read_only(this: *mut c_void, out: *mut BOOL) -> HRESULT {
    with_node::<S_VALUE, _>(this, out, |n| uia::value_read_only(n) as BOOL)
}
static VALUE_VT: ValueVt = ValueVt { qi: qi::<S_VALUE>, add_ref: add_ref::<S_VALUE>, release: release::<S_VALUE>, set_value: value_set, get_value: value_get, get_is_read_only: value_read_only };

#[repr(C)]
struct RangeVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    set_value: unsafe extern "system" fn(*mut c_void, f64) -> HRESULT,
    get_value: Out<f64>,
    get_is_read_only: Out<BOOL>,
    get_maximum: Out<f64>,
    get_minimum: Out<f64>,
    get_large_change: Out<f64>,
    get_small_change: Out<f64>,
}
unsafe extern "system" fn range_set(this: *mut c_void, v: f64) -> HRESULT {
    let Some(n) = (*base::<S_RANGE>(this)).id.and_then(node) else { return UIA_E_ELEMENTNOTAVAILABLE };
    if let Some(a) = uia::range_step(&n, v) {
        queue(n.id, a);
    }
    S_OK
}
unsafe extern "system" fn range_value(this: *mut c_void, out: *mut f64) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| uia::range_value(n).0)
}
unsafe extern "system" fn range_read_only(this: *mut c_void, out: *mut BOOL) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| !n.enabled as BOOL)
}
unsafe extern "system" fn range_max(this: *mut c_void, out: *mut f64) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| uia::range_value(n).2)
}
unsafe extern "system" fn range_min(this: *mut c_void, out: *mut f64) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| uia::range_value(n).1)
}
unsafe extern "system" fn range_large(this: *mut c_void, out: *mut f64) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| uia::range_value(n).4)
}
unsafe extern "system" fn range_small(this: *mut c_void, out: *mut f64) -> HRESULT {
    with_node::<S_RANGE, _>(this, out, |n| uia::range_value(n).3)
}
static RANGE_VT: RangeVt = RangeVt { qi: qi::<S_RANGE>, add_ref: add_ref::<S_RANGE>, release: release::<S_RANGE>, set_value: range_set, get_value: range_value, get_is_read_only: range_read_only, get_maximum: range_max, get_minimum: range_min, get_large_change: range_large, get_small_change: range_small };

#[repr(C)]
struct SelItemVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    select: Call,
    add_to_selection: Call,
    remove_from_selection: Call,
    get_is_selected: Out<BOOL>,
    get_selection_container: Out<*mut c_void>,
}
unsafe extern "system" fn sel_select(this: *mut c_void) -> HRESULT {
    press::<S_SEL_ITEM>(this)
}
unsafe extern "system" fn sel_remove(_: *mut c_void) -> HRESULT {
    S_OK // single selection: choosing another item is how one deselects
}
unsafe extern "system" fn sel_is_selected(this: *mut c_void, out: *mut BOOL) -> HRESULT {
    with_node::<S_SEL_ITEM, _>(this, out, |n| n.selected as BOOL)
}
unsafe extern "system" fn sel_container(this: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    let Some(id) = (*base::<S_SEL_ITEM>(this)).id else { return S_OK };
    if let Some(p) = snap(|s| uia::find(&s.nodes, id).and_then(|n| uia::parent_of(&s.nodes, n))) {
        *out = elem(Some(p), S_SIMPLE);
    }
    S_OK
}
static SEL_ITEM_VT: SelItemVt = SelItemVt { qi: qi::<S_SEL_ITEM>, add_ref: add_ref::<S_SEL_ITEM>, release: release::<S_SEL_ITEM>, select: sel_select, add_to_selection: sel_select, remove_from_selection: sel_remove, get_is_selected: sel_is_selected, get_selection_container: sel_container };

#[repr(C)]
struct SelectionVt {
    qi: Qi,
    add_ref: Rc,
    release: Rc,
    get_selection: Out<*mut SAFEARRAY>,
    get_can_select_multiple: Out<BOOL>,
    get_is_selection_required: Out<BOOL>,
}
unsafe extern "system" fn selection_get(this: *mut c_void, out: *mut *mut SAFEARRAY) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = std::ptr::null_mut();
    let Some(id) = (*base::<S_SELECTION>(this)).id else { return S_OK };
    let picked = snap(|s| uia::selection(&s.nodes, id));
    let sa = SafeArrayCreateVector(VT_UNKNOWN, 0, picked.len() as u32);
    if sa.is_null() {
        return E_INVALIDARG;
    }
    for (i, c) in picked.iter().enumerate() {
        let p = elem(Some(*c), S_SIMPLE);
        // The array takes its own reference to an IUnknown; drop ours.
        let hr = SafeArrayPutElement(sa, &(i as i32), p);
        release_ptr(p, S_SIMPLE);
        if hr < 0 {
            SafeArrayDestroy(sa);
            return hr;
        }
    }
    *out = sa;
    S_OK
}
unsafe extern "system" fn selection_multiple(_: *mut c_void, out: *mut BOOL) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    *out = 0;
    S_OK
}
unsafe extern "system" fn selection_required(this: *mut c_void, out: *mut BOOL) -> HRESULT {
    with_node::<S_SELECTION, _>(this, out, |n| (n.role == Role::TabGroup) as BOOL)
}
static SELECTION_VT: SelectionVt = SelectionVt { qi: qi::<S_SELECTION>, add_ref: add_ref::<S_SELECTION>, release: release::<S_SELECTION>, get_selection: selection_get, get_can_select_multiple: selection_multiple, get_is_selection_required: selection_required };

// ---------------------------------------------------------------------------------------------
// Window hooks

/// `WM_GETOBJECT`: hand UIA our root when it asks for it (`UiaRootObjectId` = -25).
pub fn on_get_object(hwnd: HWND, w: usize, l: isize) -> Option<isize> {
    if l as i32 != -25 {
        return None;
    }
    HWND_.store(hwnd as usize, Ordering::Relaxed);
    ASKED.store(true, Ordering::Relaxed);
    let root = elem(None, S_SIMPLE);
    let r = unsafe { UiaReturnRawElementProvider(hwnd, w, l, root) };
    unsafe { release_ptr(root, S_SIMPLE) };
    Some(r)
}

/// `WM_DESTROY`: let UIA drop what it holds of ours and reset cached state.
pub fn on_destroy(hwnd: HWND) {
    if ASKED.swap(false, Ordering::Relaxed) {
        unsafe { UiaReturnRawElementProvider(hwnd, 0, 0, std::ptr::null_mut()) };
    }
    HWND_.store(0, Ordering::Relaxed);
    let mut s = SNAP.lock().unwrap_or_else(|e| e.into_inner());
    s.nodes.clear();
    s.focus = None;
    ACTIONS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    SET_VALUES.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// After a frame: take the new tree and raise focus / property / structure events.
pub fn update(hwnd: HWND, nodes: &[Node], focus: Option<u64>, scale: f32, client: (i32, i32)) {
    HWND_.store(hwnd as usize, Ordering::Relaxed);
    let mut pt = POINT { x: 0, y: 0 };
    unsafe { ClientToScreen(hwnd, &mut pt) };
    let origin = (pt.x as f64, pt.y as f64);
    let scale = scale as f64;
    let size = (client.0 as f64, client.1 as f64);
    let (old, old_focus) = {
        let mut s = SNAP.lock().unwrap_or_else(|e| e.into_inner());
        if s.nodes == nodes && s.focus == focus && s.origin == origin && s.scale == scale && s.size == size {
            return;
        }
        let old = std::mem::replace(&mut s.nodes, nodes.to_vec());
        let old_focus = std::mem::replace(&mut s.focus, focus);
        s.origin = origin;
        s.scale = scale;
        s.size = size;
        (old, old_focus)
    };
    // Raised outside the lock: UIA may call straight back into the provider.
    if !ASKED.load(Ordering::Relaxed) || unsafe { UiaClientsAreListening() } == 0 {
        return;
    }
    for ev in uia::changes(&old, old_focus, nodes, focus) {
        unsafe {
            match ev {
                uia::Event::Focus(id) => {
                    let p = elem(Some(id), S_SIMPLE);
                    UiaRaiseAutomationEvent(p, uia::FOCUS_CHANGED_EVENT);
                    release_ptr(p, S_SIMPLE);
                }
                uia::Event::Property { id, prop, old, new } => {
                    let p = elem(Some(id), S_SIMPLE);
                    let (a, b) = (to_variant(&old), to_variant(&new));
                    UiaRaiseAutomationPropertyChangedEvent(p, prop, a, b);
                    free_variant(&a);
                    free_variant(&b);
                    release_ptr(p, S_SIMPLE);
                }
                uia::Event::Structure => {
                    let p = elem(None, S_SIMPLE);
                    // StructureChangeType_ChildrenInvalidated = 2.
                    UiaRaiseStructureChangedEvent(p, 2, std::ptr::null_mut(), 0);
                    release_ptr(p, S_SIMPLE);
                }
            }
        }
    }
}
