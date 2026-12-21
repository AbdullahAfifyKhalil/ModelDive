//! The Windows window: Win32 through user32, gdi32 and friends, with no wrapper libraries.
//!
//! One top-level window. Its window procedure turns mouse, keyboard, wheel and gesture messages
//! into an `Input`; a frame is drawn by asking the app to paint onto our canvas and blitting the
//! canvas with `StretchDIBits` in `WM_PAINT`. Frames come at 60 Hz while something moves (an
//! animation, a running job, a held button) and only on events otherwise.
//!
//! Every declaration below is annotated with the C prototype it matches. The code cannot be run
//! on the machine that wrote it, so the signatures were checked against the Windows SDK headers
//! rather than by running.

#![allow(non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::cell::RefCell;
use std::ffi::c_void;

use crate::canvas::Canvas;
use crate::text::Text;
use crate::ui::{Cursor, Input, Key, Theme, Ui, UiState};
use crate::App;

// ---------------------------------------------------------------------------------------------
// Win32 types and structures (the 64-bit layouts from the SDK headers)

type HANDLE = *mut c_void;
type HWND = HANDLE;
type HDC = HANDLE;
type HINSTANCE = HANDLE;
type HICON = HANDLE;
type HCURSOR = HANDLE;
type HBITMAP = HANDLE;
type HGLOBAL = HANDLE;
type HDROP = HANDLE;
type HMENU = HANDLE;
type HBRUSH = HANDLE;
type HKEY = HANDLE;
type HMONITOR = HANDLE;
type HRESULT = i32;
type BOOL = i32;
type UINT = u32;
type DWORD = u32;
type WORD = u16;
type LONG = i32;
type WPARAM = usize;
type LPARAM = isize;
type LRESULT = isize;
type LPCWSTR = *const u16;
type LPWSTR = *mut u16;
type WNDPROC = unsafe extern "system" fn(HWND, UINT, WPARAM, LPARAM) -> LRESULT;

/// `typedef struct tagPOINT { LONG x; LONG y; } POINT;`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct POINT {
    x: LONG,
    y: LONG,
}

/// `typedef struct tagPOINTS { SHORT x; SHORT y; } POINTS;`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct POINTS {
    x: i16,
    y: i16,
}

/// `typedef struct tagRECT { LONG left; LONG top; LONG right; LONG bottom; } RECT;`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RECT {
    left: LONG,
    top: LONG,
    right: LONG,
    bottom: LONG,
}

/// `typedef struct tagMSG { HWND hwnd; UINT message; WPARAM wParam; LPARAM lParam; DWORD time; POINT pt; } MSG;`
#[repr(C)]
struct MSG {
    hwnd: HWND,
    message: UINT,
    wParam: WPARAM,
    lParam: LPARAM,
    time: DWORD,
    pt: POINT,
}

/// `typedef struct tagWNDCLASSEXW { UINT cbSize; UINT style; WNDPROC lpfnWndProc; int cbClsExtra;
/// int cbWndExtra; HINSTANCE hInstance; HICON hIcon; HCURSOR hCursor; HBRUSH hbrBackground;
/// LPCWSTR lpszMenuName; LPCWSTR lpszClassName; HICON hIconSm; } WNDCLASSEXW;`
#[repr(C)]
struct WNDCLASSEXW {
    cbSize: UINT,
    style: UINT,
    lpfnWndProc: WNDPROC,
    cbClsExtra: i32,
    cbWndExtra: i32,
    hInstance: HINSTANCE,
    hIcon: HICON,
    hCursor: HCURSOR,
    hbrBackground: HBRUSH,
    lpszMenuName: LPCWSTR,
    lpszClassName: LPCWSTR,
    hIconSm: HICON,
}

/// `typedef struct tagPAINTSTRUCT { HDC hdc; BOOL fErase; RECT rcPaint; BOOL fRestore;
/// BOOL fIncUpdate; BYTE rgbReserved[32]; } PAINTSTRUCT;`
#[repr(C)]
struct PAINTSTRUCT {
    hdc: HDC,
    fErase: BOOL,
    rcPaint: RECT,
    fRestore: BOOL,
    fIncUpdate: BOOL,
    rgbReserved: [u8; 32],
}

/// `typedef struct tagBITMAPINFOHEADER { DWORD biSize; LONG biWidth; LONG biHeight; WORD biPlanes;
/// WORD biBitCount; DWORD biCompression; DWORD biSizeImage; LONG biXPelsPerMeter;
/// LONG biYPelsPerMeter; DWORD biClrUsed; DWORD biClrImportant; } BITMAPINFOHEADER;`
#[repr(C)]
struct BITMAPINFOHEADER {
    biSize: DWORD,
    biWidth: LONG,
    biHeight: LONG,
    biPlanes: WORD,
    biBitCount: WORD,
    biCompression: DWORD,
    biSizeImage: DWORD,
    biXPelsPerMeter: LONG,
    biYPelsPerMeter: LONG,
    biClrUsed: DWORD,
    biClrImportant: DWORD,
}

/// `typedef struct tagBITMAPINFO { BITMAPINFOHEADER bmiHeader; RGBQUAD bmiColors[1]; } BITMAPINFO;`
/// With BI_RGB and 32 bits per pixel no colour table is read, so one placeholder entry is fine.
#[repr(C)]
struct BITMAPINFO {
    bmiHeader: BITMAPINFOHEADER,
    bmiColors: [u32; 1],
}

/// `typedef struct _ICONINFO { BOOL fIcon; DWORD xHotspot; DWORD yHotspot; HBITMAP hbmMask; HBITMAP hbmColor; } ICONINFO;`
#[repr(C)]
struct ICONINFO {
    fIcon: BOOL,
    xHotspot: DWORD,
    yHotspot: DWORD,
    hbmMask: HBITMAP,
    hbmColor: HBITMAP,
}

/// `typedef struct tagMINMAXINFO { POINT ptReserved; POINT ptMaxSize; POINT ptMaxPosition;
/// POINT ptMinTrackSize; POINT ptMaxTrackSize; } MINMAXINFO;`
#[repr(C)]
struct MINMAXINFO {
    ptReserved: POINT,
    ptMaxSize: POINT,
    ptMaxPosition: POINT,
    ptMinTrackSize: POINT,
    ptMaxTrackSize: POINT,
}

/// `typedef struct tagWINDOWPLACEMENT { UINT length; UINT flags; UINT showCmd; POINT ptMinPosition;
/// POINT ptMaxPosition; RECT rcNormalPosition; } WINDOWPLACEMENT;`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WINDOWPLACEMENT {
    length: UINT,
    flags: UINT,
    showCmd: UINT,
    ptMinPosition: POINT,
    ptMaxPosition: POINT,
    rcNormalPosition: RECT,
}

/// `typedef struct tagMONITORINFO { DWORD cbSize; RECT rcMonitor; RECT rcWork; DWORD dwFlags; } MONITORINFO;`
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MONITORINFO {
    cbSize: DWORD,
    rcMonitor: RECT,
    rcWork: RECT,
    dwFlags: DWORD,
}

/// `typedef struct _GESTUREINFO { UINT cbSize; DWORD dwFlags; DWORD dwID; HWND hwndTarget;
/// POINTS ptsLocation; DWORD dwInstanceID; DWORD dwSequenceID; ULONGLONG ullArguments;
/// UINT cbExtraArgs; } GESTUREINFO;`
#[repr(C)]
struct GESTUREINFO {
    cbSize: UINT,
    dwFlags: DWORD,
    dwID: DWORD,
    hwndTarget: HWND,
    ptsLocation: POINTS,
    dwInstanceID: DWORD,
    dwSequenceID: DWORD,
    ullArguments: u64,
    cbExtraArgs: UINT,
}

/// `typedef struct tagOFNW { DWORD lStructSize; HWND hwndOwner; HINSTANCE hInstance;
/// LPCWSTR lpstrFilter; LPWSTR lpstrCustomFilter; DWORD nMaxCustFilter; DWORD nFilterIndex;
/// LPWSTR lpstrFile; DWORD nMaxFile; LPWSTR lpstrFileTitle; DWORD nMaxFileTitle;
/// LPCWSTR lpstrInitialDir; LPCWSTR lpstrTitle; DWORD Flags; WORD nFileOffset;
/// WORD nFileExtension; LPCWSTR lpstrDefExt; LPARAM lCustData; LPOFNHOOKPROC lpfnHook;
/// LPCWSTR lpTemplateName; void *pvReserved; DWORD dwReserved; DWORD FlagsEx; } OPENFILENAMEW;`
#[repr(C)]
struct OPENFILENAMEW {
    lStructSize: DWORD,
    hwndOwner: HWND,
    hInstance: HINSTANCE,
    lpstrFilter: LPCWSTR,
    lpstrCustomFilter: LPWSTR,
    nMaxCustFilter: DWORD,
    nFilterIndex: DWORD,
    lpstrFile: LPWSTR,
    nMaxFile: DWORD,
    lpstrFileTitle: LPWSTR,
    nMaxFileTitle: DWORD,
    lpstrInitialDir: LPCWSTR,
    lpstrTitle: LPCWSTR,
    Flags: DWORD,
    nFileOffset: WORD,
    nFileExtension: WORD,
    lpstrDefExt: LPCWSTR,
    lCustData: LPARAM,
    lpfnHook: *const c_void,
    lpTemplateName: LPCWSTR,
    pvReserved: *mut c_void,
    dwReserved: DWORD,
    FlagsEx: DWORD,
}

/// `typedef struct _GUID { DWORD Data1; WORD Data2; WORD Data3; BYTE Data4[8]; } GUID;`
#[repr(C)]
#[derive(Clone, Copy)]
struct GUID {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

/// `typedef struct tagHIGHCONTRASTW { UINT cbSize; DWORD dwFlags; LPWSTR lpszDefaultScheme; } HIGHCONTRASTW;`
#[repr(C)]
struct HIGHCONTRASTW {
    cbSize: UINT,
    dwFlags: DWORD,
    lpszDefaultScheme: LPWSTR,
}

/// `typedef struct tagCOMPOSITIONFORM { DWORD dwStyle; POINT ptCurrentPos; RECT rcArea; } COMPOSITIONFORM;`
#[repr(C)]
struct COMPOSITIONFORM {
    dwStyle: DWORD,
    ptCurrentPos: POINT,
    rcArea: RECT,
}

#[link(name = "user32")]
extern "system" {
    /// `ATOM RegisterClassExW(const WNDCLASSEXW *);`
    fn RegisterClassExW(class: *const WNDCLASSEXW) -> u16;
    /// `HWND CreateWindowExW(DWORD dwExStyle, LPCWSTR lpClassName, LPCWSTR lpWindowName, DWORD dwStyle,
    /// int X, int Y, int nWidth, int nHeight, HWND hWndParent, HMENU hMenu, HINSTANCE hInstance, LPVOID lpParam);`
    fn CreateWindowExW(ex: DWORD, class: LPCWSTR, name: LPCWSTR, style: DWORD, x: i32, y: i32, w: i32, h: i32, parent: HWND, menu: HMENU, inst: HINSTANCE, param: *mut c_void) -> HWND;
    /// `LRESULT DefWindowProcW(HWND, UINT, WPARAM, LPARAM);`
    fn DefWindowProcW(hwnd: HWND, msg: UINT, w: WPARAM, l: LPARAM) -> LRESULT;
    /// `BOOL PeekMessageW(LPMSG, HWND, UINT wMsgFilterMin, UINT wMsgFilterMax, UINT wRemoveMsg);`
    fn PeekMessageW(msg: *mut MSG, hwnd: HWND, min: UINT, max: UINT, remove: UINT) -> BOOL;
    /// `BOOL TranslateMessage(const MSG *);`
    fn TranslateMessage(msg: *const MSG) -> BOOL;
    /// `LRESULT DispatchMessageW(const MSG *);`
    fn DispatchMessageW(msg: *const MSG) -> LRESULT;
    /// `DWORD MsgWaitForMultipleObjectsEx(DWORD nCount, const HANDLE *pHandles, DWORD dwMilliseconds, DWORD dwWakeMask, DWORD dwFlags);`
    fn MsgWaitForMultipleObjectsEx(n: DWORD, handles: *const HANDLE, ms: DWORD, mask: DWORD, flags: DWORD) -> DWORD;
    /// `BOOL PostMessageW(HWND, UINT, WPARAM, LPARAM);`
    fn PostMessageW(hwnd: HWND, msg: UINT, w: WPARAM, l: LPARAM) -> BOOL;
    /// `void PostQuitMessage(int nExitCode);`
    fn PostQuitMessage(code: i32);
    /// `BOOL DestroyWindow(HWND);`
    fn DestroyWindow(hwnd: HWND) -> BOOL;
    /// `HDC BeginPaint(HWND, LPPAINTSTRUCT);`
    fn BeginPaint(hwnd: HWND, ps: *mut PAINTSTRUCT) -> HDC;
    /// `BOOL EndPaint(HWND, const PAINTSTRUCT *);`
    fn EndPaint(hwnd: HWND, ps: *const PAINTSTRUCT) -> BOOL;
    /// `BOOL GetClientRect(HWND, LPRECT);`
    fn GetClientRect(hwnd: HWND, r: *mut RECT) -> BOOL;
    /// `BOOL InvalidateRect(HWND, const RECT *, BOOL bErase);`
    fn InvalidateRect(hwnd: HWND, r: *const RECT, erase: BOOL) -> BOOL;
    /// `BOOL UpdateWindow(HWND);`
    fn UpdateWindow(hwnd: HWND) -> BOOL;
    /// `BOOL ShowWindow(HWND, int nCmdShow);`
    fn ShowWindow(hwnd: HWND, cmd: i32) -> BOOL;
    /// `BOOL SetWindowTextW(HWND, LPCWSTR);`
    fn SetWindowTextW(hwnd: HWND, s: LPCWSTR) -> BOOL;
    /// `BOOL SetWindowPos(HWND, HWND hWndInsertAfter, int X, int Y, int cx, int cy, UINT uFlags);`
    fn SetWindowPos(hwnd: HWND, after: HWND, x: i32, y: i32, cx: i32, cy: i32, flags: UINT) -> BOOL;
    /// `HCURSOR LoadCursorW(HINSTANCE, LPCWSTR lpCursorName);`
    fn LoadCursorW(inst: HINSTANCE, name: LPCWSTR) -> HCURSOR;
    /// `HCURSOR SetCursor(HCURSOR);`
    fn SetCursor(cursor: HCURSOR) -> HCURSOR;
    /// `UINT_PTR SetTimer(HWND, UINT_PTR nIDEvent, UINT uElapse, TIMERPROC);`
    fn SetTimer(hwnd: HWND, id: usize, ms: UINT, proc_: *const c_void) -> usize;
    /// `BOOL KillTimer(HWND, UINT_PTR uIDEvent);`
    fn KillTimer(hwnd: HWND, id: usize) -> BOOL;
    /// `SHORT GetKeyState(int nVirtKey);`
    fn GetKeyState(vk: i32) -> i16;
    /// `BOOL OpenClipboard(HWND hWndNewOwner);`
    fn OpenClipboard(hwnd: HWND) -> BOOL;
    /// `BOOL CloseClipboard(void);`
    fn CloseClipboard() -> BOOL;
    /// `BOOL EmptyClipboard(void);`
    fn EmptyClipboard() -> BOOL;
    /// `HANDLE GetClipboardData(UINT uFormat);`
    fn GetClipboardData(format: UINT) -> HANDLE;
    /// `HANDLE SetClipboardData(UINT uFormat, HANDLE hMem);`
    fn SetClipboardData(format: UINT, mem: HANDLE) -> HANDLE;
    /// `HWND SetCapture(HWND);`
    fn SetCapture(hwnd: HWND) -> HWND;
    /// `BOOL ReleaseCapture(void);`
    fn ReleaseCapture() -> BOOL;
    /// `BOOL ScreenToClient(HWND, LPPOINT);`
    fn ScreenToClient(hwnd: HWND, p: *mut POINT) -> BOOL;
    /// `HICON CreateIconIndirect(PICONINFO);`
    fn CreateIconIndirect(info: *const ICONINFO) -> HICON;
    /// `BOOL DestroyIcon(HICON);`
    fn DestroyIcon(icon: HICON) -> BOOL;
    /// `LRESULT SendMessageW(HWND, UINT, WPARAM, LPARAM);`
    fn SendMessageW(hwnd: HWND, msg: UINT, w: WPARAM, l: LPARAM) -> LRESULT;
    /// `BOOL GetGestureInfo(HGESTUREINFO, PGESTUREINFO);`
    fn GetGestureInfo(h: HANDLE, info: *mut GESTUREINFO) -> BOOL;
    /// `BOOL CloseGestureInfoHandle(HGESTUREINFO);`
    fn CloseGestureInfoHandle(h: HANDLE) -> BOOL;
    /// `BOOL SetProcessDPIAware(void);` (Vista; the fallback when the per-monitor call is missing)
    fn SetProcessDPIAware() -> BOOL;
    /// `BOOL AdjustWindowRectEx(LPRECT, DWORD dwStyle, BOOL bMenu, DWORD dwExStyle);`
    fn AdjustWindowRectEx(r: *mut RECT, style: DWORD, menu: BOOL, ex: DWORD) -> BOOL;
    /// `LONG GetWindowLongW(HWND, int nIndex);`
    fn GetWindowLongW(hwnd: HWND, index: i32) -> LONG;
    /// `LONG SetWindowLongW(HWND, int nIndex, LONG dwNewLong);`
    fn SetWindowLongW(hwnd: HWND, index: i32, new_long: LONG) -> LONG;
    /// `BOOL GetWindowPlacement(HWND, WINDOWPLACEMENT *);`
    fn GetWindowPlacement(hwnd: HWND, lpwndpl: *mut WINDOWPLACEMENT) -> BOOL;
    /// `BOOL SetWindowPlacement(HWND, const WINDOWPLACEMENT *);`
    fn SetWindowPlacement(hwnd: HWND, lpwndpl: *const WINDOWPLACEMENT) -> BOOL;
    /// `HMONITOR MonitorFromWindow(HWND, DWORD dwFlags);`
    fn MonitorFromWindow(hwnd: HWND, flags: DWORD) -> HMONITOR;
    /// `BOOL GetMonitorInfoW(HMONITOR, LPMONITORINFO);`
    fn GetMonitorInfoW(monitor: HMONITOR, info: *mut MONITORINFO) -> BOOL;
    /// `BOOL SystemParametersInfoW(UINT uiAction, UINT uiParam, PVOID pvParam, UINT fWinIni);`
    fn SystemParametersInfoW(action: UINT, param: UINT, out: *mut c_void, win_ini: UINT) -> BOOL;
}

#[link(name = "gdi32")]
extern "system" {
    /// `int StretchDIBits(HDC, int xDest, int yDest, int DestWidth, int DestHeight, int xSrc, int ySrc,
    /// int SrcWidth, int SrcHeight, const VOID *lpBits, const BITMAPINFO *, UINT iUsage, DWORD rop);`
    fn StretchDIBits(hdc: HDC, xd: i32, yd: i32, wd: i32, hd: i32, xs: i32, ys: i32, ws: i32, hs: i32, bits: *const c_void, info: *const BITMAPINFO, usage: UINT, rop: DWORD) -> i32;
    /// `HBITMAP CreateBitmap(int nWidth, int nHeight, UINT nPlanes, UINT nBitCount, const VOID *lpBits);`
    fn CreateBitmap(w: i32, h: i32, planes: UINT, bits: UINT, data: *const c_void) -> HBITMAP;
    /// `BOOL DeleteObject(HGDIOBJ);`
    fn DeleteObject(obj: HANDLE) -> BOOL;
    /// `int GetDeviceCaps(HDC, int index);`
    fn GetDeviceCaps(hdc: HDC, index: i32) -> i32;
    /// `HDC GetDC(HWND);`
    fn GetDC(hwnd: HWND) -> HDC;
    /// `int ReleaseDC(HWND, HDC);`
    fn ReleaseDC(hwnd: HWND, hdc: HDC) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    /// `HMODULE GetModuleHandleW(LPCWSTR);`
    fn GetModuleHandleW(name: LPCWSTR) -> HINSTANCE;
    /// `FARPROC GetProcAddress(HMODULE, LPCSTR);`
    fn GetProcAddress(module: HINSTANCE, name: *const u8) -> *const c_void;
    /// `HGLOBAL GlobalAlloc(UINT uFlags, SIZE_T dwBytes);`
    fn GlobalAlloc(flags: UINT, bytes: usize) -> HGLOBAL;
    /// `HGLOBAL GlobalFree(HGLOBAL);`
    fn GlobalFree(mem: HGLOBAL) -> HGLOBAL;
    /// `LPVOID GlobalLock(HGLOBAL);`
    fn GlobalLock(mem: HGLOBAL) -> *mut c_void;
    /// `BOOL GlobalUnlock(HGLOBAL);`
    fn GlobalUnlock(mem: HGLOBAL) -> BOOL;
    /// `SIZE_T GlobalSize(HGLOBAL);`
    fn GlobalSize(mem: HGLOBAL) -> usize;
}

#[link(name = "shell32")]
extern "system" {
    /// `void DragAcceptFiles(HWND, BOOL fAccept);`
    fn DragAcceptFiles(hwnd: HWND, accept: BOOL);
    /// `UINT DragQueryFileW(HDROP, UINT iFile, LPWSTR lpszFile, UINT cch);`
    fn DragQueryFileW(drop: HDROP, i: UINT, buf: LPWSTR, len: UINT) -> UINT;
    /// `void DragFinish(HDROP);`
    fn DragFinish(drop: HDROP);
}

#[link(name = "comdlg32")]
extern "system" {
    /// `BOOL GetOpenFileNameW(LPOPENFILENAMEW);`
    fn GetOpenFileNameW(ofn: *mut OPENFILENAMEW) -> BOOL;
    /// `BOOL GetSaveFileNameW(LPOPENFILENAMEW);`
    fn GetSaveFileNameW(ofn: *mut OPENFILENAMEW) -> BOOL;
}

#[link(name = "ole32")]
extern "system" {
    /// `HRESULT CoInitializeEx(LPVOID pvReserved, DWORD dwCoInit);`
    fn CoInitializeEx(reserved: *mut c_void, init: DWORD) -> HRESULT;
    /// `void CoUninitialize(void);`
    fn CoUninitialize();
    /// `HRESULT CoCreateInstance(REFCLSID, LPUNKNOWN, DWORD, REFIID, LPVOID *);`
    fn CoCreateInstance(rclsid: *const GUID, outer: *mut c_void, clsctx: DWORD, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT;
    /// `void CoTaskMemFree(LPVOID);`
    fn CoTaskMemFree(p: *mut c_void);
}

#[link(name = "dwmapi")]
extern "system" {
    /// `HRESULT DwmSetWindowAttribute(HWND, DWORD dwAttribute, LPCVOID pvAttribute, DWORD cbAttribute);`
    fn DwmSetWindowAttribute(hwnd: HWND, attr: DWORD, value: *const c_void, size: DWORD) -> HRESULT;
    /// `HRESULT DwmFlush(void);`
    fn DwmFlush() -> HRESULT;
}

#[link(name = "imm32")]
extern "system" {
    /// `HIMC ImmGetContext(HWND);`
    fn ImmGetContext(hwnd: HWND) -> HANDLE;
    /// `BOOL ImmReleaseContext(HWND, HIMC);`
    fn ImmReleaseContext(hwnd: HWND, himc: HANDLE) -> BOOL;
    /// `LONG ImmGetCompositionStringW(HIMC, DWORD dwIndex, LPVOID lpBuf, DWORD dwBufLen);`
    fn ImmGetCompositionStringW(himc: HANDLE, index: DWORD, buf: *mut c_void, len: DWORD) -> LONG;
    /// `BOOL ImmSetCompositionWindow(HIMC, LPCOMPOSITIONFORM);`
    fn ImmSetCompositionWindow(himc: HANDLE, form: *const COMPOSITIONFORM) -> BOOL;
}

#[link(name = "advapi32")]
extern "system" {
    /// `LSTATUS RegGetValueW(HKEY, LPCWSTR lpSubKey, LPCWSTR lpValue, DWORD dwFlags, LPDWORD pdwType, PVOID pvData, LPDWORD pcbData);`
    fn RegGetValueW(key: HKEY, sub: LPCWSTR, value: LPCWSTR, flags: DWORD, kind: *mut DWORD, data: *mut c_void, size: *mut DWORD) -> LONG;
}

// Message numbers and constants from winuser.h, wingdi.h, shellapi.h, commdlg.h.
const WM_DESTROY: UINT = 0x0002;
const WM_SIZE: UINT = 0x0005;
const WM_KILLFOCUS: UINT = 0x0008;
const WM_PAINT: UINT = 0x000F;
const WM_CLOSE: UINT = 0x0010;
const WM_ERASEBKGND: UINT = 0x0014;
const WM_SETTINGCHANGE: UINT = 0x001A;
const WM_SETCURSOR: UINT = 0x0020;
const WM_GETMINMAXINFO: UINT = 0x0024;
const WM_GETOBJECT: UINT = 0x003D;
const WM_SETICON: UINT = 0x0080;
const WM_KEYDOWN: UINT = 0x0100;
const WM_KEYUP: UINT = 0x0101;
const WM_CHAR: UINT = 0x0102;
const WM_SYSKEYDOWN: UINT = 0x0104;
const WM_SYSKEYUP: UINT = 0x0105;
const WM_IME_STARTCOMPOSITION: UINT = 0x010D;
const WM_IME_ENDCOMPOSITION: UINT = 0x010E;
const WM_IME_COMPOSITION: UINT = 0x010F;
const WM_TIMER: UINT = 0x0113;
const WM_APP_WAKE: UINT = 0x8001;

static MAIN_HWND: std::sync::atomic::AtomicPtr<c_void> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Wake the Windows `MsgWaitForMultipleObjectsEx` loop immediately from any background thread.
pub fn wake() {
    let hwnd = MAIN_HWND.load(std::sync::atomic::Ordering::Acquire);
    if !hwnd.is_null() {
        unsafe { PostMessageW(hwnd, WM_APP_WAKE, 0, 0) };
    }
}
const WM_GESTURE: UINT = 0x0119;
const WM_MOUSEMOVE: UINT = 0x0200;
const WM_LBUTTONDOWN: UINT = 0x0201;
const WM_LBUTTONUP: UINT = 0x0202;
const WM_LBUTTONDBLCLK: UINT = 0x0203;
const WM_RBUTTONDOWN: UINT = 0x0204;
const WM_MOUSEWHEEL: UINT = 0x020A;
const WM_MOUSEHWHEEL: UINT = 0x020E;
const WM_CAPTURECHANGED: UINT = 0x0215;
const WM_ENTERSIZEMOVE: UINT = 0x0231;
const WM_EXITSIZEMOVE: UINT = 0x0232;
const WM_DROPFILES: UINT = 0x0233;
const WM_DPICHANGED: UINT = 0x02E0;
const WM_QUIT: UINT = 0x0012;

const GCS_COMPSTR: DWORD = 0x0008;
const GCS_RESULTSTR: DWORD = 0x0800;
const CFS_POINT: DWORD = 0x0002;

const CS_DBLCLKS: UINT = 0x0008;
const WS_OVERLAPPEDWINDOW: DWORD = 0x00CF_0000;
const WS_MAXIMIZE: DWORD = 0x0100_0000;
const CW_USEDEFAULT: i32 = 0x8000_0000u32 as i32;
const SW_SHOW: i32 = 5;
const PM_REMOVE: UINT = 1;
const QS_ALLINPUT: DWORD = 0x04FF;
const MWMO_INPUTAVAILABLE: DWORD = 0x0004;
const INFINITE: DWORD = 0xFFFF_FFFF;
const HTCLIENT: isize = 1;
const GWL_STYLE: i32 = -16;
const SIZE_MINIMIZED: WPARAM = 1;
const MONITOR_DEFAULTTONEAREST: DWORD = 2;
const SWP_NOSIZE: UINT = 0x0001;
const SWP_NOMOVE: UINT = 0x0002;
const SWP_NOZORDER: UINT = 0x0004;
const SWP_NOACTIVATE: UINT = 0x0010;
const SWP_FRAMECHANGED: UINT = 0x0020;
const SWP_NOOWNERZORDER: UINT = 0x0200;
const DIB_RGB_COLORS: UINT = 0;
const SRCCOPY: DWORD = 0x00CC_0020;
const LOGPIXELSX: i32 = 88;
const CF_UNICODETEXT: UINT = 13;
const GMEM_MOVEABLE: UINT = 0x0002;
const GID_ZOOM: DWORD = 3;
const GF_BEGIN: DWORD = 1;
const ICON_SMALL: WPARAM = 0;
const ICON_BIG: WPARAM = 1;
const DWMWA_USE_IMMERSIVE_DARK_MODE: DWORD = 20;
const DWMWA_USE_IMMERSIVE_DARK_MODE_OLD: DWORD = 19;
const HKEY_CURRENT_USER: HKEY = 0x8000_0001usize as HKEY;
const RRF_RT_REG_DWORD: DWORD = 0x10;
const SPI_GETHIGHCONTRAST: UINT = 0x0042;
const HCF_HIGHCONTRASTON: DWORD = 0x0001;
const SPI_GETCLIENTAREAANIMATION: UINT = 0x1042;
const OFN_OVERWRITEPROMPT: DWORD = 0x0002;
const OFN_NOCHANGEDIR: DWORD = 0x0008;
const OFN_PATHMUSTEXIST: DWORD = 0x0800;
const OFN_FILEMUSTEXIST: DWORD = 0x1000;
const OFN_EXPLORER: DWORD = 0x0008_0000;
const COINIT_APARTMENTTHREADED: DWORD = 0x2;
const CLSCTX_INPROC_SERVER: DWORD = 0x1;
const FOS_OVERWRITEPROMPT: DWORD = 0x0000_0002;
const FOS_NOCHANGEDIR: DWORD = 0x0000_0008;
const FOS_PICKFOLDERS: DWORD = 0x0000_0020;
const FOS_FORCEFILESYSTEM: DWORD = 0x0000_0040;
const FOS_PATHMUSTEXIST: DWORD = 0x0000_0800;
const FOS_FILEMUSTEXIST: DWORD = 0x0000_1000;
const SIGDN_FILESYSPATH: u32 = 0x8005_8000;

const CLSID_FILE_OPEN_DIALOG: GUID = GUID { d1: 0xDC1C_5A9C, d2: 0xE88A, d3: 0x4DDE, d4: [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7] };
const IID_IFILE_OPEN_DIALOG: GUID = GUID { d1: 0xD57C_7288, d2: 0xD4AD, d3: 0x4768, d4: [0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60] };
const CLSID_FILE_SAVE_DIALOG: GUID = GUID { d1: 0xC0B4_E2F3, d2: 0xBA21, d3: 0x4773, d4: [0x8D, 0xBA, 0x33, 0x5E, 0xC9, 0x46, 0xEB, 0x8B] };
const IID_IFILE_SAVE_DIALOG: GUID = GUID { d1: 0x84BC_CD23, d2: 0x5FDE, d3: 0x4CDB, d4: [0xAE, 0xA4, 0xAF, 0x64, 0xB8, 0x3D, 0x78, 0xAB] };

// Virtual keys.
const VK_BACK: usize = 0x08;
const VK_TAB: usize = 0x09;
const VK_RETURN: usize = 0x0D;
const VK_SHIFT: i32 = 0x10;
const VK_LCONTROL: i32 = 0xA2;
const VK_RCONTROL: i32 = 0xA3;
const VK_LMENU: i32 = 0xA4;
const VK_RMENU: i32 = 0xA5;
const VK_ESCAPE: usize = 0x1B;
const VK_PRIOR: usize = 0x21;
const VK_NEXT: usize = 0x22;
const VK_END: usize = 0x23;
const VK_HOME: usize = 0x24;
const VK_LEFT: usize = 0x25;
const VK_UP: usize = 0x26;
const VK_RIGHT: usize = 0x27;
const VK_DOWN: usize = 0x28;
const VK_DELETE: usize = 0x2E;
const VK_F11: usize = 0x7A;
const VK_OEM_PLUS: usize = 0xBB;
const VK_OEM_COMMA: usize = 0xBC;
const VK_OEM_MINUS: usize = 0xBD;
const VK_OEM_2: usize = 0xBF;
const VK_OEM_4: usize = 0xDB;
const VK_OEM_5: usize = 0xDC;
const VK_OEM_6: usize = 0xDD;

// Standard cursors (MAKEINTRESOURCE values).
const IDC_ARROW: usize = 32512;
const IDC_IBEAM: usize = 32513;
const IDC_SIZEALL: usize = 32646;
const IDC_SIZEWE: usize = 32644;
const IDC_HAND: usize = 32649;

/// A UTF-16 string with the terminating zero Win32 wants.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Back from a zero-terminated UTF-16 buffer.
fn narrow(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end])
}

// ---------------------------------------------------------------------------------------------
// The platform state, owned by the main thread

struct Platform {
    app: Box<dyn App>,
    canvas: Canvas,
    text: Text,
    state: UiState,
    input: Input,
    started: std::time::Instant,
    title: String,
    dirty: bool,
    minimized: bool,
    cursor: HCURSOR,
    /// Cached standard Win32 cursors `[Arrow, Hand, Text, ResizeH, Grab]` loaded once at startup.
    cursors: [HCURSOR; 5],
    /// Window scale: 1.0 at 96 dpi, 2.0 at 192 dpi.
    scale: f32,
    /// The high half of a surrogate pair from `WM_CHAR`, waiting for its low half.
    surrogate: Option<u16>,
    /// Active IME composition text (`WM_IME_COMPOSITION` `GCS_COMPSTR`), cleared on commit/end.
    ime_preedit: Option<String>,
    /// Finger distance at the previous zoom gesture message, to turn distances into a ratio.
    pinch: Option<f64>,
    /// When the previous frame was drawn.
    last_frame: std::time::Instant,
    /// Scheduled wakeup instant from `UiState::next_wake` (caret blink, toast expiry).
    next_wake_at: Option<std::time::Instant>,
    dark: bool,
    last_effective_dark: bool,
    high_contrast: bool,
    reduced_motion: bool,
    fullscreen: bool,
    saved_style: DWORD,
    saved_placement: WINDOWPLACEMENT,
}

thread_local! {
    static PLATFORM: RefCell<Option<Platform>> = const { RefCell::new(None) };
    static REQUESTS: RefCell<Vec<Request>> = const { RefCell::new(Vec::new()) };
    /// Re-entrancy guard while a modal file open/save dialog is running its nested message loop.
    static IN_MODAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

enum Request {
    Open { folders: bool },
    OpenDir,
    Save(String),
}

/// Ask for a file or folder; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open(folders: bool) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Open { folders }));
}

/// Ask for a folder only; the chosen path arrives in `Input::dropped` on a later frame.
pub fn request_open_dir() {
    REQUESTS.with(|r| r.borrow_mut().push(Request::OpenDir));
}

/// Ask where to save; the chosen path arrives prefixed with "save:" in `Input::dropped`.
pub fn request_save(name: &str) {
    REQUESTS.with(|r| r.borrow_mut().push(Request::Save(name.to_string())));
}

/// Run `f` on the platform state. Returns None before the window exists or if a message arrives
/// while a frame is being drawn (a re-entrant call), which keeps the borrow sound.
fn with<R>(f: impl FnOnce(&mut Platform) -> R) -> Option<R> {
    PLATFORM.with(|p| p.try_borrow_mut().ok().and_then(|mut p| p.as_mut().map(f)))
}

// ---------------------------------------------------------------------------------------------
// Frames

/// Side effects deferred until `PLATFORM` is unlocked and `EndPaint` has finished, so COM/Win32
/// callbacks (`WM_GETTEXT`, UIA re-entrancy, clipboard messages) can never collide with a paint borrow.
struct PaintPost {
    a11y: Vec<crate::a11y::Node>,
    focus: Option<u64>,
    scale: f32,
    size: (i32, i32),
    clip: Option<String>,
    title: Option<String>,
    dark_title: Option<bool>,
    quit: bool,
}

/// Ask the app for a frame onto the canvas (sized to the client area) and blit it while the
/// `PLATFORM` borrow is held so the pixel buffer pointer can never dangle.
fn paint(hwnd: HWND, hdc: HDC) -> Option<PaintPost> {
    let mut r = RECT::default();
    unsafe { GetClientRect(hwnd, &mut r) };
    let (w, h) = ((r.right - r.left).max(0) as usize, (r.bottom - r.top).max(0) as usize);
    if w == 0 || h == 0 {
        with(|p| p.dirty = false);
        return None;
    }
    let mut post = with(|p| {
        let dark = p.app.appearance().unwrap_or(p.dark);
        let dark_title = if dark != p.last_effective_dark {
            p.last_effective_dark = dark;
            Some(dark)
        } else {
            None
        };
        p.canvas.resize(w, h, p.scale);
        p.input.time = p.started.elapsed().as_secs_f64();
        p.input.preedit = p.ime_preedit.clone();
        let theme = Theme::for_frame_with(dark, p.high_contrast);
        p.state.high_contrast = p.high_contrast;
        p.state.reduced_motion = p.reduced_motion;
        p.state.fullscreen = p.fullscreen;
        p.state.modal_active = false;
        p.state.cursor = None;
        p.state.animating = false;
        p.state.next_wake = None;
        p.state.focus_rect = None;
        p.state.focus_is_text = false;
        p.state.focus_at_frame_start = Some(p.state.focus);
        p.state.popup_alive = false;
        p.state.window_action = None;
        p.state.a11y_skip = !crate::uia_win::is_active();
        p.text.next_frame();
        p.state.a11y_actions.extend(crate::uia_win::take_actions());
        p.state.a11y_set_values.extend(crate::uia_win::take_set_values());
        let input = std::mem::take(&mut p.input);
        let began = std::time::Instant::now();
        {
            let mut ui = Ui { canvas: &mut p.canvas, text: &mut p.text, input: &input, theme: &theme, state: &mut p.state, blocked: None };
            ui.blocked = ui.state.popup.as_ref().map(|_| crate::canvas::Rect::new(-1e6, -1e6, 2e6, 2e6));
            p.app.frame(&mut ui);
            ui.finish();
        }
        p.state.frame_ms = began.elapsed().as_secs_f32() * 1000.0;
        // Keep what lasts: pointer position and button state.
        p.input = Input { mouse: input.mouse, down: input.down, command: input.command, shift: input.shift, option: input.option, ..Default::default() };
        let clip = p.state.clipboard_out.take();
        let title = p.app.title();
        let new_title = if title != p.title {
            p.title = title.clone();
            Some(title)
        } else {
            None
        };
        let cidx = match p.state.cursor.unwrap_or(Cursor::Arrow) {
            Cursor::Arrow => 0,
            Cursor::Hand => 1,
            Cursor::Text => 2,
            Cursor::ResizeH => 3,
            Cursor::Grab => 4,
        };
        let next_cursor = p.cursors[cidx];
        let (mx, my) = p.input.mouse;
        let (lw, lh) = (w as f32 / p.scale.max(0.5), h as f32 / p.scale.max(0.5));
        let in_interior = mx >= 6.0 && mx <= lw - 6.0 && my >= 6.0 && my <= lh - 6.0;
        if next_cursor != p.cursor {
            p.cursor = next_cursor;
            if in_interior && !p.cursor.is_null() {
                unsafe { SetCursor(p.cursor) };
            }
        }
        let now = std::time::Instant::now();
        p.dirty = p.state.animating || p.app.busy() || crate::probing();
        p.next_wake_at = p.state.next_wake.map(|secs| now + std::time::Duration::from_secs_f64(secs.clamp(0.01, 10.0)));
        p.last_frame = now;
        // Blit while `p.canvas.px` is still borrowed so no re-entrant resize can invalidate `px`.
        let (pw, ph) = (p.canvas.w, p.canvas.h);
        if pw > 0 && ph > 0 && p.canvas.px.len() >= pw.saturating_mul(ph) {
            let info = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as DWORD,
                    biWidth: pw as LONG,
                    biHeight: -(ph as LONG),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: 0,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [0],
            };
            unsafe {
                StretchDIBits(
                    hdc,
                    0,
                    0,
                    pw as i32,
                    ph as i32,
                    0,
                    0,
                    pw as i32,
                    ph as i32,
                    p.canvas.px.as_ptr() as *const c_void,
                    &info,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );
            }
        }
        PaintPost {
            a11y: p.state.a11y_tree.clone(),
            focus: p.state.focus,
            scale: p.scale,
            size: (w as i32, h as i32),
            clip,
            title: new_title,
            dark_title,
            quit: false,
        }
    })?;
    crate::drawn_frame();
    post.quit = crate::shown_frame();
    Some(post)
}

/// Draw a frame now if one is wanted (events, animation, background work, or expired `next_wake`)
/// and pace active animations to the DWM compositor vblank (`DwmFlush`) without forcing a global
/// 1 ms timer tick. Returns the wait timeout in milliseconds (`INFINITE` when completely idle).
fn frame_if_due(hwnd: HWND, allow_vsync: bool) -> DWORD {
    if !IN_MODAL.with(|m| m.get()) {
        run_requests(hwnd);
    }
    let now = std::time::Instant::now();
    let (active, wake_at) = with(|p| {
        if p.minimized {
            return (false, None);
        }
        let wake_due = p.next_wake_at.is_some_and(|at| now >= at);
        if wake_due {
            p.dirty = true;
            p.next_wake_at = None;
        }
        (p.dirty || p.app.busy(), p.next_wake_at)
    })
    .unwrap_or((false, None));

    if active {
        unsafe {
            InvalidateRect(hwnd, std::ptr::null(), 0);
            UpdateWindow(hwnd);
        }
        let (still_active, last_frame) = with(|p| (!p.minimized && (p.dirty || p.app.busy()), p.last_frame)).unwrap_or((false, now));
        if still_active {
            if allow_vsync {
                // Pace active animations to real display refresh (60/120/144/240 Hz) via DWM vblank.
                if unsafe { DwmFlush() } >= 0 {
                    return 0;
                }
                // Fallback when DWM composition is unavailable (e.g., basic RDP session).
                let elapsed = last_frame.elapsed();
                let target = std::time::Duration::from_micros(16_667);
                return target.saturating_sub(elapsed).as_millis().max(1) as DWORD;
            }
            return 16;
        }
        // Re-check `next_wake_at` written during the frame we just painted.
        let next = with(|p| p.next_wake_at).flatten();
        if let Some(at) = next {
            let ms = at.saturating_duration_since(std::time::Instant::now()).as_millis();
            return (ms.clamp(1, 10_000)) as DWORD;
        }
        return if REQUESTS.with(|r| !r.borrow().is_empty()) { 1 } else { INFINITE };
    }

    if let Some(at) = wake_at {
        let ms = at.saturating_duration_since(now).as_millis();
        return (ms.clamp(1, 10_000)) as DWORD;
    }
    if REQUESTS.with(|r| !r.borrow().is_empty()) {
        1
    } else {
        INFINITE
    }
}

/// Show the file dialogs the app asked for since the last frame, guarded against modal re-entrancy.
fn run_requests(hwnd: HWND) {
    if IN_MODAL.with(|m| m.get()) {
        return;
    }
    let requests: Vec<Request> = REQUESTS.with(|r| r.borrow_mut().drain(..).collect());
    if requests.is_empty() {
        return;
    }
    struct ModalGuard;
    impl Drop for ModalGuard {
        fn drop(&mut self) {
            IN_MODAL.with(|m| m.set(false));
        }
    }
    IN_MODAL.with(|m| m.set(true));
    let _guard = ModalGuard;
    for req in requests {
        let resolve = |res: ComDialog, save: Option<&str>| match res {
            ComDialog::Picked(p) => Some(p),
            ComDialog::Cancelled => None,
            ComDialog::Unavailable => legacy_file_dialog(hwnd, save),
        };
        let picked = match req {
            Request::Open { folders: true } => resolve(com_file_dialog(hwnd, false, None, "Choose a model file"), None),
            Request::OpenDir => match com_file_dialog(hwnd, true, None, "Choose a folder") {
                ComDialog::Picked(p) => Some(p),
                ComDialog::Cancelled | ComDialog::Unavailable => None,
            },
            Request::Open { folders: false } => resolve(com_file_dialog(hwnd, false, None, "Open"), None),
            Request::Save(name) => resolve(com_file_dialog(hwnd, false, Some(&name), "Save"), Some(&name)).map(|p| format!("save:{p}")),
        };
        if let Some(path) = picked.filter(|s| !s.is_empty()) {
            with(|p| {
                p.input.dropped.push(path);
                p.dirty = true;
            });
        } else {
            with(|p| {
                p.input.dialog_cancelled = true;
                p.dirty = true;
            });
        }
    }
}

enum ComDialog {
    Picked(String),
    Cancelled,
    Unavailable,
}

/// Modern Vista+/Windows 11 COM `IFileOpenDialog` / `IFileSaveDialog` (`ole32.dll`), supporting
/// arbitrary path lengths (no `MAX_PATH` truncation) and native Explorer folder picking.
/// Distinguishes user cancellation from COM unavailability so Cancel never opens a second dialog.
fn com_file_dialog(hwnd: HWND, pick_folders: bool, save_name: Option<&str>, title: &str) -> ComDialog {
    unsafe {
        let mut raw: *mut c_void = std::ptr::null_mut();
        let (clsid, iid) = if save_name.is_some() {
            (&CLSID_FILE_SAVE_DIALOG, &IID_IFILE_SAVE_DIALOG)
        } else {
            (&CLSID_FILE_OPEN_DIALOG, &IID_IFILE_OPEN_DIALOG)
        };
        let hr = CoCreateInstance(clsid, std::ptr::null_mut(), CLSCTX_INPROC_SERVER, iid, &mut raw);
        if hr < 0 || raw.is_null() {
            return ComDialog::Unavailable;
        }
        struct ComRelease(*mut c_void);
        impl Drop for ComRelease {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe {
                        let vt = *(self.0 as *const *const *const c_void);
                        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
                        release(self.0);
                    }
                }
            }
        }
        let _dlg_guard = ComRelease(raw);
        let vt = *(raw as *const *const *const c_void);
        let show: unsafe extern "system" fn(*mut c_void, HWND) -> HRESULT = std::mem::transmute(*vt.add(3));
        let set_options: unsafe extern "system" fn(*mut c_void, DWORD) -> HRESULT = std::mem::transmute(*vt.add(9));
        let get_options: unsafe extern "system" fn(*mut c_void, *mut DWORD) -> HRESULT = std::mem::transmute(*vt.add(10));
        let set_file_name: unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT = std::mem::transmute(*vt.add(15));
        let set_title: unsafe extern "system" fn(*mut c_void, LPCWSTR) -> HRESULT = std::mem::transmute(*vt.add(17));
        let get_result: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> HRESULT = std::mem::transmute(*vt.add(20));

        let mut opts: DWORD = 0;
        let _ = get_options(raw, &mut opts);
        opts |= FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR | FOS_PATHMUSTEXIST;
        if save_name.is_some() {
            opts |= FOS_OVERWRITEPROMPT;
        } else if pick_folders {
            opts |= FOS_PICKFOLDERS;
        } else {
            opts |= FOS_FILEMUSTEXIST;
        }
        let _ = set_options(raw, opts);
        let wtitle = wide(title);
        let _ = set_title(raw, wtitle.as_ptr());
        if let Some(name) = save_name {
            let wname = wide(name);
            let _ = set_file_name(raw, wname.as_ptr());
        }
        if show(raw, hwnd) < 0 {
            return ComDialog::Cancelled;
        }
        let mut item: *mut c_void = std::ptr::null_mut();
        if get_result(raw, &mut item) < 0 || item.is_null() {
            return ComDialog::Cancelled;
        }
        let _item_guard = ComRelease(item);
        let ivt = *(item as *const *const *const c_void);
        let get_display_name: unsafe extern "system" fn(*mut c_void, u32, *mut LPWSTR) -> HRESULT =
            std::mem::transmute(*ivt.add(5));
        let mut psz: LPWSTR = std::ptr::null_mut();
        if get_display_name(item, SIGDN_FILESYSPATH, &mut psz) < 0 || psz.is_null() {
            return ComDialog::Cancelled;
        }
        let mut len = 0usize;
        while *psz.add(len) != 0 {
            len += 1;
        }
        let path = String::from_utf16_lossy(std::slice::from_raw_parts(psz, len));
        CoTaskMemFree(psz as *mut c_void);
        ComDialog::Picked(path)
    }
}

/// Fallback open/save dialog if COM `IFileDialog` ever fails to instantiate.
fn legacy_file_dialog(hwnd: HWND, save: Option<&str>) -> Option<String> {
    let mut buf = vec![0u16; 32768];
    if let Some(name) = save {
        let w = wide(name);
        let n = w.len().min(buf.len() - 1);
        buf[..n].copy_from_slice(&w[..n]);
        buf[n] = 0;
    }
    let filter = wide("All files\u{0}*.*\u{0}");
    let mut ofn = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as DWORD,
        hwndOwner: hwnd,
        hInstance: std::ptr::null_mut(),
        lpstrFilter: filter.as_ptr(),
        lpstrCustomFilter: std::ptr::null_mut(),
        nMaxCustFilter: 0,
        nFilterIndex: 1,
        lpstrFile: buf.as_mut_ptr(),
        nMaxFile: buf.len() as DWORD,
        lpstrFileTitle: std::ptr::null_mut(),
        nMaxFileTitle: 0,
        lpstrInitialDir: std::ptr::null(),
        lpstrTitle: std::ptr::null(),
        Flags: OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | if save.is_some() { OFN_OVERWRITEPROMPT } else { OFN_FILEMUSTEXIST },
        nFileOffset: 0,
        nFileExtension: 0,
        lpstrDefExt: std::ptr::null(),
        lCustData: 0,
        lpfnHook: std::ptr::null(),
        lpTemplateName: std::ptr::null(),
        pvReserved: std::ptr::null_mut(),
        dwReserved: 0,
        FlagsEx: 0,
    };
    let ok = unsafe { if save.is_some() { GetSaveFileNameW(&mut ofn) } else { GetOpenFileNameW(&mut ofn) } };
    if ok == 0 {
        return None;
    }
    Some(narrow(&buf))
}

// ---------------------------------------------------------------------------------------------
// Clipboard

fn paste(hwnd: HWND) -> String {
    unsafe {
        if OpenClipboard(hwnd) == 0 {
            return String::new();
        }
        let mut out = String::new();
        let mem = GetClipboardData(CF_UNICODETEXT);
        if !mem.is_null() {
            let max_units = GlobalSize(mem) / 2;
            let p = GlobalLock(mem) as *const u16;
            if !p.is_null() && max_units > 0 {
                let mut n = 0;
                while n < max_units && *p.add(n) != 0 {
                    n += 1;
                }
                out = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
                GlobalUnlock(mem);
            } else if !p.is_null() {
                GlobalUnlock(mem);
            }
        }
        CloseClipboard();
        out
    }
}

fn copy(hwnd: HWND, s: &str) {
    let w = wide(s);
    unsafe {
        if OpenClipboard(hwnd) == 0 {
            return;
        }
        EmptyClipboard();
        let mem = GlobalAlloc(GMEM_MOVEABLE, w.len() * 2);
        if !mem.is_null() {
            let p = GlobalLock(mem) as *mut u16;
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
                GlobalUnlock(mem);
                // If SetClipboardData fails, we still own `mem` and must free it.
                if SetClipboardData(CF_UNICODETEXT, mem).is_null() {
                    GlobalFree(mem);
                }
            } else {
                GlobalFree(mem);
            }
        }
        CloseClipboard();
    }
}

// ---------------------------------------------------------------------------------------------
// Appearance and scale

/// Dark mode as set in Settings > Personalization > Colors (`AppsUseLightTheme` = 0).
fn dark_mode() -> bool {
    let sub = wide("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize");
    let value = wide("AppsUseLightTheme");
    let mut data: DWORD = 1;
    let mut size: DWORD = 4;
    let status = unsafe { RegGetValueW(HKEY_CURRENT_USER, sub.as_ptr(), value.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), &mut data as *mut DWORD as *mut c_void, &mut size) };
    status == 0 && data == 0
}

/// System High-Contrast (`SPI_GETHIGHCONTRAST`) and Reduced-Motion (`SPI_GETCLIENTAREAANIMATION`).
fn a11y_prefs() -> (bool, bool) {
    unsafe {
        let mut hc = HIGHCONTRASTW {
            cbSize: std::mem::size_of::<HIGHCONTRASTW>() as UINT,
            dwFlags: 0,
            lpszDefaultScheme: std::ptr::null_mut(),
        };
        let high_contrast = SystemParametersInfoW(SPI_GETHIGHCONTRAST, hc.cbSize, &mut hc as *mut HIGHCONTRASTW as *mut c_void, 0) != 0
            && (hc.dwFlags & HCF_HIGHCONTRASTON) != 0;
        let mut anim: BOOL = 1;
        let reduced_motion = SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &mut anim as *mut BOOL as *mut c_void, 0) != 0 && anim == 0;
        (high_contrast, reduced_motion)
    }
}

/// Read an IME composition or result string from `himc`.
unsafe fn imm_get_string(himc: HANDLE, index: DWORD) -> Option<String> {
    let bytes = ImmGetCompositionStringW(himc, index, std::ptr::null_mut(), 0);
    if bytes <= 0 {
        return None;
    }
    let units = (bytes as usize) / 2;
    let mut buf = vec![0u16; units];
    let got = ImmGetCompositionStringW(himc, index, buf.as_mut_ptr() as *mut c_void, (units * 2) as DWORD);
    if got <= 0 {
        return None;
    }
    let n = ((got as usize) / 2).min(buf.len());
    Some(String::from_utf16_lossy(&buf[..n]))
}

/// Place the Windows IME candidate window at the active text field's caret.
unsafe fn position_ime(hwnd: HWND) {
    let pos = with(|p| {
        let r = p.state.focus_rect?;
        Some(((r.x * p.scale).round() as LONG, (r.bottom() * p.scale).round() as LONG))
    })
    .flatten();
    let Some((x, y)) = pos else { return };
    let himc = ImmGetContext(hwnd);
    if !himc.is_null() {
        let form = COMPOSITIONFORM {
            dwStyle: CFS_POINT,
            ptCurrentPos: POINT { x, y },
            rcArea: RECT::default(),
        };
        ImmSetCompositionWindow(himc, &form);
        ImmReleaseContext(hwnd, himc);
    }
}

/// Tell the window manager to draw the title bar dark (Windows 10 1809+ and Windows 11).
fn apply_dark_title(hwnd: HWND, dark: bool) {
    let v: BOOL = dark as BOOL;
    unsafe {
        if DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &v as *const BOOL as *const c_void, 4) != 0 {
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, &v as *const BOOL as *const c_void, 4);
        }
    }
}

/// Toggle borderless full-screen on the current monitor (F11 / Alt+Enter), saving and restoring
/// the window's previous style and placement (including maximized state).
fn toggle_fullscreen(hwnd: HWND) {
    let entering = with(|p| !p.fullscreen).unwrap_or(false);
    unsafe {
        if entering {
            let style = GetWindowLongW(hwnd, GWL_STYLE) as DWORD;
            let mut wp = WINDOWPLACEMENT { length: std::mem::size_of::<WINDOWPLACEMENT>() as UINT, ..Default::default() };
            let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as DWORD, ..Default::default() };
            let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            if GetWindowPlacement(hwnd, &mut wp) != 0 && !mon.is_null() && GetMonitorInfoW(mon, &mut mi) != 0 {
                with(|p| {
                    p.saved_style = style;
                    p.saved_placement = wp;
                    p.fullscreen = true;
                    p.dirty = true;
                });
                SetWindowLongW(hwnd, GWL_STYLE, (style & !(WS_OVERLAPPEDWINDOW | WS_MAXIMIZE)) as LONG);
                let m = mi.rcMonitor;
                SetWindowPos(hwnd, std::ptr::null_mut(), m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            }
        } else if let Some((style, wp)) = with(|p| {
            p.fullscreen = false;
            p.dirty = true;
            (if p.saved_style != 0 { p.saved_style } else { WS_OVERLAPPEDWINDOW }, p.saved_placement)
        }) {
            SetWindowLongW(hwnd, GWL_STYLE, style as LONG);
            if wp.length != 0 {
                SetWindowPlacement(hwnd, &wp);
            }
            SetWindowPos(hwnd, std::ptr::null_mut(), 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        }
    }
}

/// `AdjustWindowRectExForDpi` (Windows 10 1607+) when available, else `AdjustWindowRectEx`.
fn adjust_window_rect(r: &mut RECT, style: DWORD, dpi: UINT) {
    unsafe {
        let user32 = GetModuleHandleW(wide("user32.dll").as_ptr());
        let f = if user32.is_null() { std::ptr::null() } else { GetProcAddress(user32, c"AdjustWindowRectExForDpi".as_ptr() as *const u8) };
        if !f.is_null() && dpi > 0 {
            let adjust: unsafe extern "system" fn(*mut RECT, DWORD, BOOL, DWORD, UINT) -> BOOL = std::mem::transmute(f);
            if adjust(r, style, 0, 0, dpi) != 0 {
                return;
            }
        }
        AdjustWindowRectEx(r, style, 0, 0);
    }
}

/// Per-monitor DPI awareness, so the window gets real pixels on high-density screens and a
/// `WM_DPICHANGED` when it moves between screens. The call exists from Windows 10 1703; older
/// systems get the system-wide awareness instead.
fn enable_dpi_awareness() {
    unsafe {
        let user32 = GetModuleHandleW(wide("user32.dll").as_ptr());
        let f = if user32.is_null() { std::ptr::null() } else { GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr() as *const u8) };
        if !f.is_null() {
            // `BOOL SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT value);`
            // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 is the handle value -4.
            let set: unsafe extern "system" fn(isize) -> BOOL = std::mem::transmute(f);
            if set(-4) != 0 {
                return;
            }
        }
        SetProcessDPIAware();
    }
}

/// The window's scale from its DPI (`GetDpiForWindow`, Windows 10 1607+), else the screen's.
fn window_scale(hwnd: HWND) -> f32 {
    unsafe {
        let user32 = GetModuleHandleW(wide("user32.dll").as_ptr());
        let f = if user32.is_null() { std::ptr::null() } else { GetProcAddress(user32, c"GetDpiForWindow".as_ptr() as *const u8) };
        let dpi = if !f.is_null() {
            // `UINT GetDpiForWindow(HWND hwnd);`
            let get: unsafe extern "system" fn(HWND) -> UINT = std::mem::transmute(f);
            get(hwnd)
        } else {
            let hdc = GetDC(hwnd);
            let d = GetDeviceCaps(hdc, LOGPIXELSX) as UINT;
            ReleaseDC(hwnd, hdc);
            d
        };
        if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 }
    }
}

/// The window icon from the app's pixels: a 32-bit colour bitmap plus an (unused) 1-bit mask.
/// `CreateBitmap` takes rows top-down, so the pixels go in as they are.
fn make_icon(w: usize, h: usize, px: &[u32]) -> HICON {
    unsafe {
        let color = CreateBitmap(w as i32, h as i32, 1, 32, px.as_ptr() as *const c_void);
        let mask_bits = vec![0u8; (w.div_ceil(16) * 2) * h];
        let mask = CreateBitmap(w as i32, h as i32, 1, 1, mask_bits.as_ptr() as *const c_void);
        let info = ICONINFO { fIcon: 1, xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: color };
        let icon = CreateIconIndirect(&info);
        DeleteObject(color);
        DeleteObject(mask);
        icon
    }
}

/// Shrink premultiplied pixels to `size`×`size` by averaging boxes (icons are square).
fn shrink(w: usize, h: usize, px: &[u32], size: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(size * size);
    for y in 0..size {
        for x in 0..size {
            let (x0, x1) = (x * w / size, ((x + 1) * w / size).max(x * w / size + 1));
            let (y0, y1) = (y * h / size, ((y + 1) * h / size).max(y * h / size + 1));
            let mut acc = [0u32; 4];
            let mut n = 0;
            for sy in y0..y1.min(h) {
                for sx in x0..x1.min(w) {
                    let v = px[sy * w + sx];
                    for (k, a) in acc.iter_mut().enumerate() {
                        *a += (v >> (8 * (3 - k))) & 255;
                    }
                    n += 1;
                }
            }
            let n = n.max(1);
            out.push((acc[0] / n) << 24 | (acc[1] / n) << 16 | (acc[2] / n) << 8 | (acc[3] / n));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Messages

fn mouse_point(p: &Platform, l: LPARAM) -> (f32, f32) {
    let x = (l & 0xFFFF) as u16 as i16 as f32;
    let y = ((l >> 16) & 0xFFFF) as u16 as i16 as f32;
    (x / p.scale, y / p.scale)
}

fn modifiers(p: &mut Platform) {
    unsafe {
        let lctrl = GetKeyState(VK_LCONTROL) < 0;
        let rctrl = GetKeyState(VK_RCONTROL) < 0;
        let lalt = GetKeyState(VK_LMENU) < 0;
        let ralt = GetKeyState(VK_RMENU) < 0;
        // On European layouts, AltGr arrives as LCtrl + RAlt: never treat it as Ctrl shortcut.
        let altgr = lctrl && ralt && !rctrl;
        p.input.shift = GetKeyState(VK_SHIFT) < 0;
        p.input.command = (lctrl || rctrl) && !altgr && !(lalt || ralt);
        p.input.option = (lalt || ralt) && !altgr;
    }
}

fn key_for(vk: usize) -> Option<Key> {
    Some(match vk {
        VK_RETURN => Key::Enter,
        VK_BACK => Key::Backspace,
        VK_DELETE => Key::Delete,
        VK_LEFT => Key::Left,
        VK_RIGHT => Key::Right,
        VK_UP => Key::Up,
        VK_DOWN => Key::Down,
        VK_HOME => Key::Home,
        VK_END => Key::End,
        VK_TAB => Key::Tab,
        VK_ESCAPE => Key::Escape,
        VK_PRIOR => Key::PageUp,
        VK_NEXT => Key::PageDown,
        _ => return None,
    })
}

// Screen readers: WM_GETOBJECT is answered by the UI Automation provider in `uia_win.rs`; each
// frame hands it the tree (`uia_win::update`) and takes back what Narrator / NVDA asked for.
unsafe extern "system" fn wndproc(hwnd: HWND, msg: UINT, w: WPARAM, l: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT { hdc: std::ptr::null_mut(), fErase: 0, rcPaint: RECT::default(), fRestore: 0, fIncUpdate: 0, rgbReserved: [0; 32] };
            let hdc = BeginPaint(hwnd, &mut ps);
            let post = paint(hwnd, hdc);
            EndPaint(hwnd, &ps);
            if let Some(post) = post {
                if let Some(s) = post.clip {
                    copy(hwnd, &s);
                }
                if let Some(title) = post.title {
                    SetWindowTextW(hwnd, wide(&title).as_ptr());
                }
                if let Some(dark) = post.dark_title {
                    apply_dark_title(hwnd, dark);
                }
                crate::uia_win::update(hwnd, &post.a11y, post.focus, post.scale, post.size);
                if post.quit {
                    PostQuitMessage(0);
                }
            }
            0
        }
        // The canvas covers everything; nothing to erase.
        WM_ERASEBKGND => 1,
        WM_GETOBJECT => match crate::uia_win::on_get_object(hwnd, w, l) {
            Some(res) => {
                let need_build = with(|p| {
                    p.dirty = true;
                    p.state.a11y_tree.is_empty()
                })
                .unwrap_or(false);
                if need_build {
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                }
                res
            }
            None => DefWindowProcW(hwnd, msg, w, l),
        },
        WM_SIZE => {
            if w == SIZE_MINIMIZED {
                with(|p| {
                    p.minimized = true;
                    p.dirty = false;
                });
            } else {
                let (nw, nh) = ((l & 0xFFFF) as usize, ((l >> 16) & 0xFFFF) as usize);
                let changed = with(|p| {
                    p.minimized = false;
                    p.dirty = true;
                    nw > 0 && nh > 0 && (p.canvas.w != nw || p.canvas.h != nh)
                })
                .unwrap_or(false);
                if changed {
                    // Paint immediately during live resize so edges never show stale gutters.
                    InvalidateRect(hwnd, std::ptr::null(), 0);
                    UpdateWindow(hwnd);
                }
            }
            0
        }
        WM_TIMER => {
            // Keeps frames coming inside the modal loops Windows runs while a window is moved
            // or resized, where our own loop does not get a turn.
            frame_if_due(hwnd, false);
            0
        }
        WM_APP_WAKE => {
            with(|p| p.dirty = true);
            frame_if_due(hwnd, false);
            0
        }
        WM_MOUSEMOVE => {
            with(|p| {
                p.input.mouse = mouse_point(p, l);
                p.dirty = true;
            });
            0
        }
        WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => {
            SetCapture(hwnd);
            with(|p| {
                p.input.mouse = mouse_point(p, l);
                p.input.down = true;
                p.input.pressed = true;
                p.input.double = msg == WM_LBUTTONDBLCLK;
                modifiers(p);
                p.dirty = true;
            });
            0
        }
        WM_LBUTTONUP => {
            ReleaseCapture();
            with(|p| {
                p.input.mouse = mouse_point(p, l);
                p.input.down = false;
                p.input.released = true;
                p.dirty = true;
            });
            0
        }
        WM_RBUTTONDOWN => {
            with(|p| {
                p.input.mouse = mouse_point(p, l);
                p.input.right = true;
                p.dirty = true;
            });
            0
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
            // Wheel messages carry screen coordinates and a delta in 120ths of a notch.
            // Precision touchpads send sub-notch deltas (`raw % 120 != 0`).
            let raw_delta = ((w >> 16) & 0xFFFF) as u16 as i16;
            let delta = raw_delta as f32 / 120.0;
            let precise = raw_delta != 0 && (raw_delta % 120) != 0;
            let mut pt = POINT { x: (l & 0xFFFF) as u16 as i16 as LONG, y: ((l >> 16) & 0xFFFF) as u16 as i16 as LONG };
            ScreenToClient(hwnd, &mut pt);
            with(|p| {
                p.input.mouse = (pt.x as f32 / p.scale, pt.y as f32 / p.scale);
                modifiers(p);
                p.input.scroll_precise = precise;
                if msg == WM_MOUSEWHEEL && p.input.command {
                    // Ctrl + wheel zooms, as everywhere on Windows.
                    p.input.zoom += delta * 0.1;
                } else if msg == WM_MOUSEWHEEL {
                    p.input.scroll.1 += delta * 40.0;
                } else {
                    p.input.scroll.0 -= delta * 40.0;
                }
                p.dirty = true;
            });
            0
        }
        WM_GESTURE => {
            // Touch-pad and touch-screen pinch: LODWORD(ullArguments) is the finger distance.
            let mut info = GESTUREINFO { cbSize: std::mem::size_of::<GESTUREINFO>() as UINT, dwFlags: 0, dwID: 0, hwndTarget: std::ptr::null_mut(), ptsLocation: POINTS::default(), dwInstanceID: 0, dwSequenceID: 0, ullArguments: 0, cbExtraArgs: 0 };
            if GetGestureInfo(l as HANDLE, &mut info) != 0 && info.dwID == GID_ZOOM {
                let distance = (info.ullArguments & 0xFFFF_FFFF) as u32 as f64;
                let mut pt = POINT { x: info.ptsLocation.x as LONG, y: info.ptsLocation.y as LONG };
                ScreenToClient(hwnd, &mut pt);
                with(|p| {
                    if info.dwFlags & GF_BEGIN != 0 {
                        p.pinch = None;
                    }
                    if let Some(prev) = p.pinch {
                        if prev > 0.0 {
                            p.input.zoom += (distance / prev - 1.0) as f32;
                        }
                    }
                    p.pinch = Some(distance);
                    p.input.mouse = (pt.x as f32 / p.scale, pt.y as f32 / p.scale);
                    p.dirty = true;
                });
                CloseGestureInfoHandle(l as HANDLE);
                return 0;
            }
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let repeat = (l & (1 << 30)) != 0;
            if !repeat && (w == VK_F11 || (msg == WM_SYSKEYDOWN && w == VK_RETURN)) {
                toggle_fullscreen(hwnd);
                return 0;
            }
            let mut want_paste = false;
            with(|p| {
                modifiers(p);
                match key_for(w) {
                    Some(k) => p.input.keys.push(k),
                    None => {
                        // Ctrl + letter/digit/shortcut punctuation: WM_CHAR would carry a control
                        // code or nothing, so the key goes in here for app shortcuts (Ctrl+C, Ctrl+1..9, Ctrl+[, ], , \, -, =, /).
                        // Windows VK codes 0x41..=0x5A correspond to hardware Latin letters regardless of layout.
                        if p.input.command {
                            let c = match w {
                                0x41..=0x5A => Some((w as u8).to_ascii_lowercase() as char),
                                0x30..=0x39 => Some(w as u8 as char),
                                VK_OEM_COMMA => Some(','),
                                VK_OEM_MINUS => Some('-'),
                                VK_OEM_PLUS => Some('='),
                                VK_OEM_2 => Some('/'),
                                VK_OEM_4 => Some('['),
                                VK_OEM_5 => Some('\\'),
                                VK_OEM_6 => Some(']'),
                                _ => None,
                            };
                            if let Some(c) = c {
                                if c == 'v' && !p.input.shift {
                                    want_paste = true;
                                }
                                p.input.shortcuts.push((c, p.input.shift));
                            }
                        }
                    }
                }
                p.dirty = true;
            });
            if want_paste {
                let text = paste(hwnd);
                with(|p| {
                    p.input.paste = Some(text);
                    p.dirty = true;
                });
            }
            if msg == WM_SYSKEYDOWN {
                return DefWindowProcW(hwnd, msg, w, l);
            }
            0
        }
        WM_KEYUP | WM_SYSKEYUP => {
            with(modifiers);
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_IME_STARTCOMPOSITION => {
            position_ime(hwnd);
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_IME_COMPOSITION => {
            position_ime(hwnd);
            let himc = ImmGetContext(hwnd);
            if !himc.is_null() {
                let flags = l as DWORD;
                let mut handled = false;
                if flags & GCS_RESULTSTR != 0 {
                    if let Some(committed) = imm_get_string(himc, GCS_RESULTSTR) {
                        with(|p| {
                            p.ime_preedit = None;
                            for c in committed.chars() {
                                if c >= ' ' && c != '\u{7f}' {
                                    p.input.text.push(c);
                                }
                            }
                            p.dirty = true;
                        });
                    }
                    handled = true;
                }
                if flags & GCS_COMPSTR != 0 {
                    let comp = imm_get_string(himc, GCS_COMPSTR).filter(|s| !s.is_empty());
                    with(|p| {
                        p.ime_preedit = comp;
                        p.dirty = true;
                    });
                    handled = true;
                }
                if flags == 0 {
                    with(|p| {
                        p.ime_preedit = None;
                        p.dirty = true;
                    });
                    handled = true;
                }
                ImmReleaseContext(hwnd, himc);
                if handled {
                    return 0;
                }
            }
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_IME_ENDCOMPOSITION => {
            with(|p| {
                p.ime_preedit = None;
                p.dirty = true;
            });
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_CHAR => {
            // Text, one UTF-16 unit at a time; pairs are joined before converting.
            let unit = w as u16;
            with(|p| {
                if (0xD800..0xDC00).contains(&unit) {
                    p.surrogate = Some(unit);
                    return;
                }
                let s = match p.surrogate.take() {
                    Some(high) if (0xDC00..0xE000).contains(&unit) => String::from_utf16_lossy(&[high, unit]),
                    _ => String::from_utf16_lossy(&[unit]),
                };
                // Control characters are keys (Enter, Tab, Backspace) or Ctrl combinations,
                // both already handled from WM_KEYDOWN.
                if s.chars().all(|c| c >= ' ' && c != '\u{7f}') {
                    p.input.text.push_str(&s);
                    p.dirty = true;
                }
            });
            0
        }
        WM_SETCURSOR => {
            if l & 0xFFFF == HTCLIENT {
                if let Some(c) = with(|p| p.cursor) {
                    if !c.is_null() {
                        SetCursor(c);
                        return 1;
                    }
                }
            }
            DefWindowProcW(hwnd, msg, w, l)
        }
        WM_DROPFILES => {
            let drop = w as HDROP;
            let n = DragQueryFileW(drop, 0xFFFF_FFFF, std::ptr::null_mut(), 0);
            let mut paths = Vec::new();
            for i in 0..n {
                let len = DragQueryFileW(drop, i, std::ptr::null_mut(), 0) as usize;
                let mut buf = vec![0u16; len + 1];
                DragQueryFileW(drop, i, buf.as_mut_ptr(), buf.len() as UINT);
                paths.push(narrow(&buf));
            }
            DragFinish(drop);
            with(|p| {
                p.input.dropped.extend(paths);
                p.dirty = true;
            });
            0
        }
        WM_DPICHANGED => {
            // The new DPI is in wParam; lParam points at the rectangle Windows suggests.
            let dpi = (w & 0xFFFF) as f32;
            let fullscreen = with(|p| {
                p.scale = (dpi / 96.0).max(0.5);
                p.dirty = true;
                p.fullscreen
            })
            .unwrap_or(false);
            let before = with(|p| (p.canvas.w, p.canvas.h));
            if fullscreen {
                let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as DWORD, ..Default::default() };
                let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                if !mon.is_null() && GetMonitorInfoW(mon, &mut mi) != 0 {
                    let m = mi.rcMonitor;
                    SetWindowPos(hwnd, std::ptr::null_mut(), m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_NOZORDER | SWP_NOACTIVATE);
                }
            } else {
                let r = &*(l as *const RECT);
                SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
            }
            // Only repaint if SetWindowPos did not already trigger an immediate WM_SIZE paint.
            if with(|p| (p.canvas.w, p.canvas.h)) == before {
                InvalidateRect(hwnd, std::ptr::null(), 0);
                UpdateWindow(hwnd);
            }
            0
        }
        WM_SETTINGCHANGE => {
            let dark = dark_mode();
            let (hc, rm) = a11y_prefs();
            let eff_dark = with(|p| {
                let mut changed = false;
                if p.dark != dark {
                    p.dark = dark;
                    changed = true;
                }
                if p.high_contrast != hc {
                    p.high_contrast = hc;
                    changed = true;
                }
                if p.reduced_motion != rm {
                    p.reduced_motion = rm;
                    changed = true;
                }
                if changed {
                    p.dirty = true;
                }
                let eff = p.app.appearance().unwrap_or(dark);
                if eff != p.last_effective_dark {
                    p.last_effective_dark = eff;
                    Some(eff)
                } else {
                    None
                }
            })
            .flatten();
            if let Some(d) = eff_dark {
                apply_dark_title(hwnd, d);
            }
            0
        }
        WM_GETMINMAXINFO => {
            let scale = with(|p| p.scale).unwrap_or_else(|| window_scale(hwnd));
            let style = GetWindowLongW(hwnd, GWL_STYLE) as DWORD;
            let style = if style == 0 { WS_OVERLAPPEDWINDOW } else { style };
            let mut r = RECT { left: 0, top: 0, right: (680.0 * scale) as LONG, bottom: (500.0 * scale) as LONG };
            adjust_window_rect(&mut r, style, (scale * 96.0).round() as UINT);
            let info = &mut *(l as *mut MINMAXINFO);
            info.ptMinTrackSize = POINT { x: r.right - r.left, y: r.bottom - r.top };
            0
        }
        WM_ENTERSIZEMOVE => {
            SetTimer(hwnd, 1, 16, std::ptr::null());
            0
        }
        WM_EXITSIZEMOVE => {
            KillTimer(hwnd, 1);
            0
        }
        WM_CAPTURECHANGED => {
            with(|p| {
                if p.input.down {
                    p.input.down = false;
                    p.input.released = true;
                    p.dirty = true;
                }
            });
            0
        }
        WM_KILLFOCUS => {
            with(|p| {
                p.input.command = false;
                p.input.shift = false;
                p.input.option = false;
                p.input.down = false;
                p.ime_preedit = None;
                p.dirty = true;
            });
            0
        }
        WM_CLOSE => {
            if with(|p| p.app.should_close()).unwrap_or(true) {
                DestroyWindow(hwnd);
            }
            0
        }
        WM_DESTROY => {
            KillTimer(hwnd, 1);
            crate::uia_win::on_destroy(hwnd);
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, w, l),
    }
}

struct WinRuntimeGuard {
    com_init: bool,
}

impl Drop for WinRuntimeGuard {
    fn drop(&mut self) {
        unsafe {
            if self.com_init {
                CoUninitialize();
            }
        }
    }
}

/// Open the window and run until it is closed.
pub fn run(app: Box<dyn App>, title: &str, width: f64, height: f64) {
    enable_dpi_awareness();
    let _guard = unsafe {
        let hr = CoInitializeEx(std::ptr::null_mut(), COINIT_APARTMENTTHREADED);
        WinRuntimeGuard { com_init: hr >= 0 }
    };
    let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
    let class_name = wide("ModelDiveWindow");
    let class = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as UINT,
        style: CS_DBLCLKS,
        lpfnWndProc: wndproc,
        cbClsExtra: 0,
        cbWndExtra: 0,
        hInstance: instance,
        hIcon: std::ptr::null_mut(),
        hCursor: std::ptr::null_mut(), // set per frame in WM_SETCURSOR
        hbrBackground: std::ptr::null_mut(),
        lpszMenuName: std::ptr::null(),
        lpszClassName: class_name.as_ptr(),
        hIconSm: std::ptr::null_mut(),
    };
    unsafe { RegisterClassExW(&class) };

    // The requested size is in logical units; the window is created at the primary screen's
    // scale and told its real DPI once it exists.
    let hdc = unsafe { GetDC(std::ptr::null_mut()) };
    let screen_dpi = unsafe { GetDeviceCaps(hdc, LOGPIXELSX) }.max(96) as UINT;
    let screen_scale = screen_dpi as f32 / 96.0;
    unsafe { ReleaseDC(std::ptr::null_mut(), hdc) };
    let mut r = RECT { left: 0, top: 0, right: (width as f32 * screen_scale) as LONG, bottom: (height as f32 * screen_scale) as LONG };
    adjust_window_rect(&mut r, WS_OVERLAPPEDWINDOW, screen_dpi);
    let hwnd = unsafe {
        CreateWindowExW(0, class_name.as_ptr(), wide(title).as_ptr(), WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, std::ptr::null_mut(), std::ptr::null_mut(), instance, std::ptr::null_mut())
    };
    if hwnd.is_null() {
        eprintln!("The window could not be created.");
        return;
    }
    let dark = dark_mode();
    let eff_dark = app.appearance().unwrap_or(dark);
    apply_dark_title(hwnd, eff_dark);
    let (high_contrast, reduced_motion) = a11y_prefs();
    let mut owned_icons = Vec::new();
    if let Some((w, h, px)) = app.icon_pixels() {
        for (which, size) in [(ICON_BIG, 32), (ICON_SMALL, 16)] {
            let small = shrink(w, h, &px, size);
            let icon = make_icon(size, size, &small);
            if !icon.is_null() {
                unsafe { SendMessageW(hwnd, WM_SETICON, which, icon as LPARAM) };
                owned_icons.push(icon);
            }
        }
    }
    unsafe { DragAcceptFiles(hwnd, 1) };
    let scale = window_scale(hwnd);
    let cursors = unsafe {
        [
            LoadCursorW(std::ptr::null_mut(), IDC_ARROW as LPCWSTR),
            LoadCursorW(std::ptr::null_mut(), IDC_HAND as LPCWSTR),
            LoadCursorW(std::ptr::null_mut(), IDC_IBEAM as LPCWSTR),
            LoadCursorW(std::ptr::null_mut(), IDC_SIZEWE as LPCWSTR),
            LoadCursorW(std::ptr::null_mut(), IDC_SIZEALL as LPCWSTR),
        ]
    };

    PLATFORM.with(|p| {
        *p.borrow_mut() = Some(Platform {
            app,
            canvas: Canvas::new(1, 1, scale),
            text: Text::new(),
            state: UiState::default(),
            input: Input::default(),
            started: std::time::Instant::now(),
            title: title.to_string(),
            dirty: true,
            minimized: false,
            cursor: cursors[0],
            cursors,
            scale,
            surrogate: None,
            ime_preedit: None,
            pinch: None,
            last_frame: std::time::Instant::now() - std::time::Duration::from_secs(1),
            next_wake_at: None,
            dark,
            last_effective_dark: eff_dark,
            high_contrast,
            reduced_motion,
            fullscreen: false,
            saved_style: WS_OVERLAPPEDWINDOW,
            saved_placement: WINDOWPLACEMENT::default(),
        })
    });
    unsafe {
        MAIN_HWND.store(hwnd, std::sync::atomic::Ordering::Release);
        ShowWindow(hwnd, SW_SHOW);
        UpdateWindow(hwnd);
    }

    // The loop: handle every pending message, draw a frame if one is due (paced via DwmFlush
    // while active), then block cleanly until the next wakeup or message arrives.
    let mut msg = MSG { hwnd: std::ptr::null_mut(), message: 0, wParam: 0, lParam: 0, time: 0, pt: POINT::default() };
    'outer: loop {
        unsafe {
            while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    break 'outer;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        let wait_ms = frame_if_due(hwnd, true);
        if wait_ms > 0 {
            unsafe { MsgWaitForMultipleObjectsEx(0, std::ptr::null(), wait_ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE) };
        }
    }
    MAIN_HWND.store(std::ptr::null_mut(), std::sync::atomic::Ordering::Release);
    PLATFORM.with(|p| *p.borrow_mut() = None);
    for icon in owned_icons {
        unsafe { DestroyIcon(icon) };
    }
}
