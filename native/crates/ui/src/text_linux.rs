//! Text on Linux through FreeType, fontconfig and (when installed) HarfBuzz, all loaded at run
//! time with `dlopen` so the program still starts on a minimal system without them.
//!
//! fontconfig resolves the default sans-serif (regular, medium, bold) and monospace faces plus
//! a multi-script fallback chain and on-demand per-script / per-codepoint `FcFontMatch` lookup
//! (Arabic, Hebrew, Persian, Urdu, CJK, Hindi/Devanagari, Bengali, Thai, Cyrillic, Greek).
//!
//! Shaping:
//! - When `libharfbuzz.so.0` is available, `shape::visual_runs` orders bidirectional runs (with
//!   Arabic-Indic/Persian digits LTR and Unicode bidi isolates resolved) and HarfBuzz performs
//!   full OpenType GSUB/GPOS shaping (contextual joining, ligatures, Indic/Thai reordering,
//!   mark attachment, kerning) per font segment.
//! - When HarfBuzz is absent, `shape::visual_indexed` prepares visual order, Arabic/Persian/Urdu
//!   contextual presentation forms, lam-alef ligatures, ZWNJ/ZWJ handling and cluster-preserving
//!   combining marks, and FreeType lays out each glyph with per-face kerning.
//!
//! Each declaration is annotated with the C prototype it matches; the structure layouts are the
//! 64-bit ones from FreeType's `freetype.h`, fontconfig's `fontconfig.h` and HarfBuzz's `hb.h`.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_ushort, c_void, CStr, CString};
use std::rc::Rc;

use crate::canvas::Mask;
use crate::shape;
use crate::text::{Font, Line};

// ---------------------------------------------------------------------------------------------
// FreeType structures (only the leading fields are read; the rest is never touched)

type FT_Library = *mut c_void;
type FT_Pos = c_long;
type FT_Fixed = c_long;

/// `typedef struct FT_Vector_ { FT_Pos x; FT_Pos y; } FT_Vector;`
#[repr(C)]
#[derive(Default)]
struct FT_Vector {
    x: FT_Pos,
    y: FT_Pos,
}

/// `typedef struct FT_Generic_ { void *data; FT_Generic_Finalizer finalizer; } FT_Generic;`
#[repr(C)]
struct FT_Generic {
    data: *mut c_void,
    finalizer: *mut c_void,
}

/// `typedef struct FT_BBox_ { FT_Pos xMin, yMin; FT_Pos xMax, yMax; } FT_BBox;`
#[repr(C)]
struct FT_BBox {
    xMin: FT_Pos,
    yMin: FT_Pos,
    xMax: FT_Pos,
    yMax: FT_Pos,
}

/// The start of `FT_FaceRec`: `FT_Long num_faces; FT_Long face_index; FT_Long face_flags;
/// FT_Long style_flags; FT_Long num_glyphs; FT_String *family_name; FT_String *style_name;
/// FT_Int num_fixed_sizes; FT_Bitmap_Size *available_sizes; FT_Int num_charmaps; FT_CharMap *charmaps;
/// FT_Generic generic; FT_BBox bbox; FT_UShort units_per_EM; FT_Short ascender; FT_Short descender;
/// FT_Short height; FT_Short max_advance_width; FT_Short max_advance_height; FT_Short underline_position;
/// FT_Short underline_thickness; FT_GlyphSlot glyph; FT_Size size; FT_CharMap charmap; …`
#[repr(C)]
struct FT_FaceRec {
    num_faces: c_long,
    face_index: c_long,
    face_flags: c_long,
    style_flags: c_long,
    num_glyphs: c_long,
    family_name: *mut c_char,
    style_name: *mut c_char,
    num_fixed_sizes: c_int,
    available_sizes: *mut c_void,
    num_charmaps: c_int,
    charmaps: *mut c_void,
    generic: FT_Generic,
    bbox: FT_BBox,
    units_per_EM: c_ushort,
    ascender: i16,
    descender: i16,
    height: i16,
    max_advance_width: i16,
    max_advance_height: i16,
    underline_position: i16,
    underline_thickness: i16,
    glyph: *mut FT_GlyphSlotRec,
    size: *mut FT_SizeRec,
    charmap: *mut c_void,
}

/// `typedef struct FT_Size_Metrics_ { FT_UShort x_ppem; FT_UShort y_ppem; FT_Fixed x_scale; FT_Fixed y_scale;
/// FT_Pos ascender; FT_Pos descender; FT_Pos height; FT_Pos max_advance; } FT_Size_Metrics;`
#[repr(C)]
struct FT_Size_Metrics {
    x_ppem: c_ushort,
    y_ppem: c_ushort,
    x_scale: FT_Fixed,
    y_scale: FT_Fixed,
    ascender: FT_Pos,
    descender: FT_Pos,
    height: FT_Pos,
    max_advance: FT_Pos,
}

/// `typedef struct FT_SizeRec_ { FT_Face face; FT_Generic generic; FT_Size_Metrics metrics; FT_Size_Internal internal; } FT_SizeRec;`
#[repr(C)]
struct FT_SizeRec {
    face: *mut FT_FaceRec,
    generic: FT_Generic,
    metrics: FT_Size_Metrics,
    internal: *mut c_void,
}

/// `typedef struct FT_Glyph_Metrics_ { FT_Pos width; FT_Pos height; FT_Pos horiBearingX; FT_Pos horiBearingY;
/// FT_Pos horiAdvance; FT_Pos vertBearingX; FT_Pos vertBearingY; FT_Pos vertAdvance; } FT_Glyph_Metrics;`
#[repr(C)]
struct FT_Glyph_Metrics {
    width: FT_Pos,
    height: FT_Pos,
    horiBearingX: FT_Pos,
    horiBearingY: FT_Pos,
    horiAdvance: FT_Pos,
    vertBearingX: FT_Pos,
    vertBearingY: FT_Pos,
    vertAdvance: FT_Pos,
}

/// `typedef struct FT_Bitmap_ { unsigned int rows; unsigned int width; int pitch; unsigned char *buffer;
/// unsigned short num_grays; unsigned char pixel_mode; unsigned char palette_mode; void *palette; } FT_Bitmap;`
#[repr(C)]
struct FT_Bitmap {
    rows: c_uint,
    width: c_uint,
    pitch: c_int,
    buffer: *mut u8,
    num_grays: c_ushort,
    pixel_mode: u8,
    palette_mode: u8,
    palette: *mut c_void,
}

/// The start of `FT_GlyphSlotRec`: `FT_Library library; FT_Face face; FT_GlyphSlot next; FT_UInt glyph_index;
/// FT_Generic generic; FT_Glyph_Metrics metrics; FT_Fixed linearHoriAdvance; FT_Fixed linearVertAdvance;
/// FT_Vector advance; FT_Glyph_Format format; FT_Bitmap bitmap; FT_Int bitmap_left; FT_Int bitmap_top; …`
#[repr(C)]
struct FT_GlyphSlotRec {
    library: FT_Library,
    face: *mut FT_FaceRec,
    next: *mut FT_GlyphSlotRec,
    glyph_index: c_uint,
    generic: FT_Generic,
    metrics: FT_Glyph_Metrics,
    linearHoriAdvance: FT_Fixed,
    linearVertAdvance: FT_Fixed,
    advance: FT_Vector,
    format: c_uint,
    bitmap: FT_Bitmap,
    bitmap_left: c_int,
    bitmap_top: c_int,
}

const FT_LOAD_RENDER: i32 = 1 << 2;
const FT_FACE_FLAG_KERNING: c_long = 1 << 6;
const FT_PIXEL_MODE_MONO: u8 = 1;
const FT_PIXEL_MODE_GRAY: u8 = 2;
const FT_PIXEL_MODE_BGRA: u8 = 7;

// fontconfig.
type FcPattern = c_void;
type FcConfig = c_void;
type FcCharSet = c_void;
/// `typedef struct _FcFontSet { int nfont; int sfont; FcPattern **fonts; } FcFontSet;`
#[repr(C)]
struct FcFontSet {
    nfont: c_int,
    sfont: c_int,
    fonts: *mut *mut FcPattern,
}
const FcMatchPattern: c_int = 0;
const FcResultMatch: c_int = 0;

// HarfBuzz.
type HbBlob = c_void;
type HbFace = c_void;
type HbFont = c_void;
type HbBuffer = c_void;

/// `typedef struct hb_glyph_info_t { hb_codepoint_t codepoint; hb_mask_t mask; uint32_t cluster; hb_var_int_t var1; hb_var_int_t var2; } hb_glyph_info_t;`
#[repr(C)]
#[derive(Clone, Copy)]
struct HbGlyphInfo {
    codepoint: u32,
    mask: u32,
    cluster: u32,
    var1: u32,
    var2: u32,
}

/// `typedef struct hb_glyph_position_t { hb_position_t x_advance; hb_position_t y_advance; hb_position_t x_offset; hb_position_t y_offset; hb_var_int_t var; } hb_glyph_position_t;`
#[repr(C)]
#[derive(Clone, Copy)]
struct HbGlyphPosition {
    x_advance: i32,
    y_advance: i32,
    x_offset: i32,
    y_offset: i32,
    var: u32,
}

const HB_MEMORY_MODE_READONLY: c_int = 1;
const HB_DIRECTION_LTR: c_int = 4;
const HB_DIRECTION_RTL: c_int = 5;

// ---------------------------------------------------------------------------------------------
// Runtime-loaded libraries

extern "C" {
    /// `void *dlopen(const char *filename, int flags);` (RTLD_NOW = 2)
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    /// `void *dlsym(void *handle, const char *symbol);`
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Look up one symbol; None if the library lacks it.
unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(lib, c.as_ptr());
    if p.is_null() {
        return None;
    }
    // A function pointer type is the same size as a data pointer here.
    Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

/// FreeType's entry points.
#[derive(Clone, Copy)]
struct FreeType {
    /// `FT_Error FT_Init_FreeType(FT_Library *alibrary);`
    init: unsafe extern "C" fn(*mut FT_Library) -> c_int,
    /// `FT_Error FT_New_Face(FT_Library, const char *filepathname, FT_Long face_index, FT_Face *aface);`
    new_face: unsafe extern "C" fn(FT_Library, *const c_char, c_long, *mut *mut FT_FaceRec) -> c_int,
    /// `FT_Error FT_Set_Pixel_Sizes(FT_Face, FT_UInt pixel_width, FT_UInt pixel_height);`
    set_pixel_sizes: unsafe extern "C" fn(*mut FT_FaceRec, c_uint, c_uint) -> c_int,
    /// `FT_UInt FT_Get_Char_Index(FT_Face, FT_ULong charcode);`
    char_index: unsafe extern "C" fn(*mut FT_FaceRec, c_ulong) -> c_uint,
    /// `FT_Error FT_Load_Glyph(FT_Face, FT_UInt glyph_index, FT_Int32 load_flags);`
    load_glyph: unsafe extern "C" fn(*mut FT_FaceRec, c_uint, i32) -> c_int,
    /// `FT_Error FT_Get_Kerning(FT_Face, FT_UInt left_glyph, FT_UInt right_glyph, FT_UInt kern_mode, FT_Vector *akerning);`
    kerning: unsafe extern "C" fn(*mut FT_FaceRec, c_uint, c_uint, c_uint, *mut FT_Vector) -> c_int,
}

/// fontconfig's entry points.
#[derive(Clone, Copy)]
struct FontConfig {
    /// `FcBool FcInit(void);`
    init: unsafe extern "C" fn() -> c_int,
    /// `FcPattern *FcNameParse(const FcChar8 *name);`
    name_parse: unsafe extern "C" fn(*const u8) -> *mut FcPattern,
    /// `FcBool FcConfigSubstitute(FcConfig *config, FcPattern *p, FcMatchKind kind);`
    config_substitute: unsafe extern "C" fn(*mut FcConfig, *mut FcPattern, c_int) -> c_int,
    /// `void FcDefaultSubstitute(FcPattern *pattern);`
    default_substitute: unsafe extern "C" fn(*mut FcPattern),
    /// `FcFontSet *FcFontSort(FcConfig *config, FcPattern *p, FcBool trim, FcCharSet **csp, FcResult *result);`
    font_sort: unsafe extern "C" fn(*mut FcConfig, *mut FcPattern, c_int, *mut *mut c_void, *mut c_int) -> *mut FcFontSet,
    /// `FcPattern *FcFontMatch(FcConfig *config, FcPattern *p, FcResult *result);`
    font_match: unsafe extern "C" fn(*mut FcConfig, *mut FcPattern, *mut c_int) -> *mut FcPattern,
    /// `FcCharSet *FcCharSetCreate(void);`
    charset_create: unsafe extern "C" fn() -> *mut FcCharSet,
    /// `FcBool FcCharSetAddChar(FcCharSet *fcs, FcChar32 ucs4);`
    charset_add: unsafe extern "C" fn(*mut FcCharSet, u32) -> c_int,
    /// `void FcCharSetDestroy(FcCharSet *fcs);`
    charset_destroy: unsafe extern "C" fn(*mut FcCharSet),
    /// `FcBool FcPatternAddCharSet(FcPattern *p, const char *object, const FcCharSet *c);`
    add_charset: unsafe extern "C" fn(*mut FcPattern, *const c_char, *const FcCharSet) -> c_int,
    /// `FcBool FcPatternAddString(FcPattern *p, const char *object, const FcChar8 *s);`
    add_string: unsafe extern "C" fn(*mut FcPattern, *const c_char, *const u8) -> c_int,
    /// `FcResult FcPatternGetString(const FcPattern *p, const char *object, int n, FcChar8 **s);`
    get_string: unsafe extern "C" fn(*const FcPattern, *const c_char, c_int, *mut *mut u8) -> c_int,
    /// `FcResult FcPatternGetInteger(const FcPattern *p, const char *object, int n, int *i);`
    get_integer: unsafe extern "C" fn(*const FcPattern, *const c_char, c_int, *mut c_int) -> c_int,
    /// `void FcPatternDestroy(FcPattern *p);`
    pattern_destroy: unsafe extern "C" fn(*mut FcPattern),
    /// `void FcFontSetDestroy(FcFontSet *s);`
    font_set_destroy: unsafe extern "C" fn(*mut FcFontSet),
}

/// HarfBuzz's entry points (optional; full OpenType GSUB/GPOS shaping when installed).
#[derive(Clone, Copy)]
struct HarfBuzz {
    /// `hb_blob_t *hb_blob_create(const char *data, unsigned int length, hb_memory_mode_t mode, void *user_data, hb_destroy_func_t destroy);`
    blob_create: unsafe extern "C" fn(*const c_char, c_uint, c_int, *mut c_void, *mut c_void) -> *mut HbBlob,
    /// `hb_face_t *hb_face_create(hb_blob_t *blob, unsigned int index);`
    face_create: unsafe extern "C" fn(*mut HbBlob, c_uint) -> *mut HbFace,
    /// `hb_font_t *hb_font_create(hb_face_t *face);`
    font_create: unsafe extern "C" fn(*mut HbFace) -> *mut HbFont,
    /// `void hb_ot_font_set_funcs(hb_font_t *font);`
    ot_font_set_funcs: unsafe extern "C" fn(*mut HbFont),
    /// `void hb_font_set_scale(hb_font_t *font, int x_scale, int y_scale);`
    font_set_scale: unsafe extern "C" fn(*mut HbFont, c_int, c_int),
    /// `void hb_font_set_ppem(hb_font_t *font, unsigned int x_ppem, unsigned int y_ppem);`
    font_set_ppem: unsafe extern "C" fn(*mut HbFont, c_uint, c_uint),
    /// `void hb_blob_destroy(hb_blob_t *blob);`
    blob_destroy: unsafe extern "C" fn(*mut HbBlob),
    /// `void hb_face_destroy(hb_face_t *face);`
    face_destroy: unsafe extern "C" fn(*mut HbFace),
    /// `hb_buffer_t *hb_buffer_create(void);`
    buffer_create: unsafe extern "C" fn() -> *mut HbBuffer,
    /// `void hb_buffer_destroy(hb_buffer_t *buffer);`
    buffer_destroy: unsafe extern "C" fn(*mut HbBuffer),
    /// `void hb_buffer_set_direction(hb_buffer_t *buffer, hb_direction_t direction);`
    buffer_set_direction: unsafe extern "C" fn(*mut HbBuffer, c_int),
    /// `void hb_buffer_add_utf8(hb_buffer_t *buffer, const char *text, int text_length, unsigned int item_offset, int item_length);`
    buffer_add_utf8: unsafe extern "C" fn(*mut HbBuffer, *const c_char, c_int, c_uint, c_int),
    /// `void hb_buffer_guess_segment_properties(hb_buffer_t *buffer);`
    buffer_guess: unsafe extern "C" fn(*mut HbBuffer),
    /// `void hb_shape(hb_font_t *font, hb_buffer_t *buffer, const hb_feature_t *features, unsigned int num_features);`
    shape: unsafe extern "C" fn(*mut HbFont, *mut HbBuffer, *const c_void, c_uint),
    /// `hb_glyph_info_t *hb_buffer_get_glyph_infos(hb_buffer_t *buffer, unsigned int *length);`
    glyph_infos: unsafe extern "C" fn(*mut HbBuffer, *mut c_uint) -> *const HbGlyphInfo,
    /// `hb_glyph_position_t *hb_buffer_get_glyph_positions(hb_buffer_t *buffer, unsigned int *length);`
    glyph_positions: unsafe extern "C" fn(*mut HbBuffer, *mut c_uint) -> *const HbGlyphPosition,
}

fn load_freetype() -> Option<FreeType> {
    unsafe {
        let lib = dlopen(c"libfreetype.so.6".as_ptr(), 2);
        if lib.is_null() {
            return None;
        }
        Some(FreeType {
            init: sym(lib, "FT_Init_FreeType")?,
            new_face: sym(lib, "FT_New_Face")?,
            set_pixel_sizes: sym(lib, "FT_Set_Pixel_Sizes")?,
            char_index: sym(lib, "FT_Get_Char_Index")?,
            load_glyph: sym(lib, "FT_Load_Glyph")?,
            kerning: sym(lib, "FT_Get_Kerning")?,
        })
    }
}

fn load_fontconfig() -> Option<FontConfig> {
    unsafe {
        let lib = dlopen(c"libfontconfig.so.1".as_ptr(), 2);
        if lib.is_null() {
            return None;
        }
        Some(FontConfig {
            init: sym(lib, "FcInit")?,
            name_parse: sym(lib, "FcNameParse")?,
            config_substitute: sym(lib, "FcConfigSubstitute")?,
            default_substitute: sym(lib, "FcDefaultSubstitute")?,
            font_sort: sym(lib, "FcFontSort")?,
            font_match: sym(lib, "FcFontMatch")?,
            charset_create: sym(lib, "FcCharSetCreate")?,
            charset_add: sym(lib, "FcCharSetAddChar")?,
            charset_destroy: sym(lib, "FcCharSetDestroy")?,
            add_charset: sym(lib, "FcPatternAddCharSet")?,
            add_string: sym(lib, "FcPatternAddString")?,
            get_string: sym(lib, "FcPatternGetString")?,
            get_integer: sym(lib, "FcPatternGetInteger")?,
            pattern_destroy: sym(lib, "FcPatternDestroy")?,
            font_set_destroy: sym(lib, "FcFontSetDestroy")?,
        })
    }
}

fn load_harfbuzz() -> Option<HarfBuzz> {
    unsafe {
        let mut lib = dlopen(c"libharfbuzz.so.0".as_ptr(), 2);
        if lib.is_null() {
            lib = dlopen(c"libharfbuzz.so".as_ptr(), 2);
        }
        if lib.is_null() {
            return None;
        }
        Some(HarfBuzz {
            blob_create: sym(lib, "hb_blob_create")?,
            face_create: sym(lib, "hb_face_create")?,
            font_create: sym(lib, "hb_font_create")?,
            ot_font_set_funcs: sym(lib, "hb_ot_font_set_funcs")?,
            font_set_scale: sym(lib, "hb_font_set_scale")?,
            font_set_ppem: sym(lib, "hb_font_set_ppem")?,
            blob_destroy: sym(lib, "hb_blob_destroy")?,
            face_destroy: sym(lib, "hb_face_destroy")?,
            buffer_create: sym(lib, "hb_buffer_create")?,
            buffer_destroy: sym(lib, "hb_buffer_destroy")?,
            buffer_set_direction: sym(lib, "hb_buffer_set_direction")?,
            buffer_add_utf8: sym(lib, "hb_buffer_add_utf8")?,
            buffer_guess: sym(lib, "hb_buffer_guess_segment_properties")?,
            shape: sym(lib, "hb_shape")?,
            glyph_infos: sym(lib, "hb_buffer_get_glyph_infos")?,
            glyph_positions: sym(lib, "hb_buffer_get_glyph_positions")?,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// Faces and glyphs

/// One rendered glyph: its coverage, where it sits relative to the pen, and the advance.
struct Glyph {
    w: usize,
    h: usize,
    data: Vec<u8>,
    left: i32,
    top: i32,
    /// Horizontal advance in pixels (26.6 fixed point turned into a float).
    advance: f32,
}

/// One cached HarfBuzz font plus the backing font file bytes kept alive for its `hb_blob_t`.
struct HbEntry {
    font: *mut HbFont,
    _bytes: Rc<[u8]>,
}

/// The faces fontconfig suggests for one style, best first; opened on demand.
struct Style {
    pattern: &'static str,
    files: Vec<(String, c_long)>,
    faces: Vec<Option<*mut FT_FaceRec>>,
    /// Per-face HarfBuzz handle (None = not opened yet, Some(None) = failed to open).
    hb_fonts: Vec<Option<Option<HbEntry>>>,
}

/// One placed glyph ready for rasterisation into the line mask.
struct ShapedGlyph {
    face_index: usize,
    glyph_id: c_uint,
    src_byte: usize,
    /// Pen position in pixels before this glyph.
    pen_x: f32,
    /// Shaping offsets in pixels (GPOS mark attachment, kerning, cursive shifts).
    x_off: f32,
    y_off: f32,
    /// Advance in pixels.
    advance: f32,
}

struct Engine {
    ft: FreeType,
    fc: FontConfig,
    hb: Option<HarfBuzz>,
    library: FT_Library,
    styles: HashMap<Font, Style>,
    /// Shared font file bytes across styles/faces so multi-weight/fallback faces don't duplicate
    /// multi-megabyte font files (e.g. CJK TTCs) in memory.
    file_bytes: HashMap<String, Rc<[u8]>>,
    /// Rendered glyphs by (font, face index, pixel size in quarters, glyph index).
    glyphs: HashMap<(Font, usize, u32, c_uint), Glyph>,
    /// Which face in a style's list has a character (face index), by (font, char).
    coverage: HashMap<(Font, char), Option<usize>>,
}

thread_local! {
    /// None until the first use; Some(None) if the libraries are missing.
    static ENGINE: RefCell<Option<Option<Engine>>> = const { RefCell::new(None) };
}

/// Ask fontconfig for the files behind a pattern such as "sans-serif:weight=bold".
fn font_files(fc: &FontConfig, pattern: &str) -> Vec<(String, c_long)> {
    let mut out = Vec::new();
    unsafe {
        let name = CString::new(pattern).unwrap_or_default();
        let pat = (fc.name_parse)(name.as_ptr() as *const u8);
        if pat.is_null() {
            return out;
        }
        (fc.config_substitute)(std::ptr::null_mut(), pat, FcMatchPattern);
        (fc.default_substitute)(pat);
        let mut result: c_int = 0;
        let set = (fc.font_sort)(std::ptr::null_mut(), pat, 1, std::ptr::null_mut(), &mut result);
        if !set.is_null() {
            let n = (*set).nfont.max(0) as usize;
            // Keep up to 64 trimmed fallback faces (opened lazily) so every script in the 25
            // languages (Arabic, Hebrew, Persian, Urdu, CJK, Hindi, Bengali, Thai, Cyrillic)
            // stays reachable without truncating the sort list.
            for i in 0..n.min(64) {
                let font = *(*set).fonts.add(i);
                let mut file: *mut u8 = std::ptr::null_mut();
                let mut index: c_int = 0;
                if (fc.get_string)(font, c"file".as_ptr(), 0, &mut file) == FcResultMatch && !file.is_null() {
                    (fc.get_integer)(font, c"index".as_ptr(), 0, &mut index);
                    let entry = (CStr::from_ptr(file as *const c_char).to_string_lossy().into_owned(), index as c_long);
                    if !out.contains(&entry) {
                        out.push(entry);
                    }
                }
            }
            (fc.font_set_destroy)(set);
        }
        (fc.pattern_destroy)(pat);
    }
    out
}

/// Ask fontconfig for the single best face that covers `c` (hinting the script's language tag
/// when known, e.g. `"ar"`, `"he"`, `"ur"`, `"fa"`, `"hi"`, `"bn"`, `"th"`, `"zh-cn"`).
fn font_match_char(fc: &FontConfig, base_pattern: &str, c: char) -> Option<(String, c_long)> {
    unsafe {
        let name = CString::new(base_pattern).ok()?;
        let pat = (fc.name_parse)(name.as_ptr() as *const u8);
        if pat.is_null() {
            return None;
        }
        let cs = (fc.charset_create)();
        if !cs.is_null() {
            (fc.charset_add)(cs, c as u32);
            (fc.add_charset)(pat, c"charset".as_ptr(), cs);
            (fc.charset_destroy)(cs);
        }
        if let Some(lang) = shape::script_lang(c) {
            if let Ok(lc) = CString::new(lang) {
                (fc.add_string)(pat, c"lang".as_ptr(), lc.as_ptr() as *const u8);
            }
        }
        (fc.config_substitute)(std::ptr::null_mut(), pat, FcMatchPattern);
        (fc.default_substitute)(pat);
        let mut result: c_int = 0;
        let matched = (fc.font_match)(std::ptr::null_mut(), pat, &mut result);
        let mut out = None;
        if !matched.is_null() {
            let mut file: *mut u8 = std::ptr::null_mut();
            let mut index: c_int = 0;
            if (fc.get_string)(matched, c"file".as_ptr(), 0, &mut file) == FcResultMatch && !file.is_null() {
                (fc.get_integer)(matched, c"index".as_ptr(), 0, &mut index);
                out = Some((CStr::from_ptr(file as *const c_char).to_string_lossy().into_owned(), index as c_long));
            }
            (fc.pattern_destroy)(matched);
        }
        (fc.pattern_destroy)(pat);
        out
    }
}

fn open_engine() -> Option<Engine> {
    let ft = load_freetype()?;
    let fc = load_fontconfig()?;
    let hb = load_harfbuzz();
    let mut library: FT_Library = std::ptr::null_mut();
    unsafe {
        if (fc.init)() == 0 || (ft.init)(&mut library) != 0 || library.is_null() {
            return None;
        }
    }
    let mut styles = HashMap::new();
    for (font, pattern) in [(Font::Regular, "sans-serif"), (Font::Medium, "sans-serif:weight=demibold"), (Font::Bold, "sans-serif:weight=bold"), (Font::Mono, "monospace")] {
        let files = font_files(&fc, pattern);
        if files.is_empty() {
            return None;
        }
        let n = files.len();
        styles.insert(font, Style { pattern, files, faces: vec![None; n], hb_fonts: (0..n).map(|_| None).collect() });
    }
    Some(Engine { ft, fc, hb, library, styles, file_bytes: HashMap::new(), glyphs: HashMap::new(), coverage: HashMap::new() })
}

impl Engine {
    /// The face at `index` in a style's list, opened on first use (None if the file fails).
    fn face(&mut self, font: Font, index: usize) -> Option<*mut FT_FaceRec> {
        let style = self.styles.get_mut(&font)?;
        if let Some(cached) = style.faces.get(index)? {
            return Some(*cached);
        }
        let (path, face_index) = style.files[index].clone();
        if path.is_empty() {
            return None;
        }
        let c = CString::new(path).ok()?;
        let mut face: *mut FT_FaceRec = std::ptr::null_mut();
        let ok = unsafe { (self.ft.new_face)(self.library, c.as_ptr(), face_index, &mut face) } == 0 && !face.is_null();
        if ok {
            style.faces[index] = Some(face);
            Some(face)
        } else {
            // Remember the failure by clearing the file path.
            style.files[index] = (String::new(), 0);
            None
        }
    }

    /// Open (or reuse) a HarfBuzz OpenType font handle for `(font, index)`.
    fn hb_font(&mut self, font: Font, index: usize) -> Option<*mut HbFont> {
        let hb = self.hb?;
        let (path, face_index) = {
            let style = self.styles.get_mut(&font)?;
            if let Some(Some(entry)) = style.hb_fonts.get(index) {
                return entry.as_ref().map(|e| e.font);
            }
            let (path, face_index) = style.files.get(index)?.clone();
            if path.is_empty() {
                style.hb_fonts[index] = Some(None);
                return None;
            }
            (path, face_index)
        };
        let bytes = if let Some(cached) = self.file_bytes.get(&path) {
            Rc::clone(cached)
        } else {
            let Ok(raw) = std::fs::read(&path) else {
                if let Some(style) = self.styles.get_mut(&font) {
                    style.hb_fonts[index] = Some(None);
                }
                return None;
            };
            let rc: Rc<[u8]> = raw.into();
            self.file_bytes.insert(path, Rc::clone(&rc));
            rc
        };
        let hb_font = unsafe {
            let blob = (hb.blob_create)(bytes.as_ptr() as *const c_char, bytes.len().min(u32::MAX as usize) as c_uint, HB_MEMORY_MODE_READONLY, std::ptr::null_mut(), std::ptr::null_mut());
            if blob.is_null() {
                if let Some(style) = self.styles.get_mut(&font) {
                    style.hb_fonts[index] = Some(None);
                }
                return None;
            }
            let face = (hb.face_create)(blob, face_index.max(0) as c_uint);
            (hb.blob_destroy)(blob);
            if face.is_null() {
                if let Some(style) = self.styles.get_mut(&font) {
                    style.hb_fonts[index] = Some(None);
                }
                return None;
            }
            let f = (hb.font_create)(face);
            (hb.face_destroy)(face);
            if f.is_null() {
                if let Some(style) = self.styles.get_mut(&font) {
                    style.hb_fonts[index] = Some(None);
                }
                return None;
            }
            (hb.ot_font_set_funcs)(f);
            f
        };
        if let Some(style) = self.styles.get_mut(&font) {
            style.hb_fonts[index] = Some(Some(HbEntry { font: hb_font, _bytes: bytes }));
        }
        Some(hb_font)
    }

    /// True if `face_index` carries a glyph for `c`.
    fn face_has(&mut self, font: Font, index: usize, c: char) -> bool {
        let Some(face) = self.face(font, index) else { return false };
        unsafe { (self.ft.char_index)(face, c as c_ulong) != 0 }
    }

    /// Which face in the style's list has this character; queries fontconfig on demand if the
    /// initial sorted list did not include a matching script font, and falls back to the first
    /// valid face when no installed font has the character.
    fn face_for(&mut self, font: Font, c: char) -> Option<usize> {
        if let Some(&known) = self.coverage.get(&(font, c)) {
            return known;
        }
        let n = self.styles.get(&font)?.files.len();
        let mut found = None;
        for i in 0..n {
            if self.styles[&font].files[i].0.is_empty() {
                continue;
            }
            if self.face_has(font, i, c) {
                found = Some(i);
                break;
            }
        }
        // On-demand fontconfig fallback by codepoint + script language tag.
        if found.is_none() {
            let pattern = self.styles[&font].pattern;
            if let Some(candidate) = font_match_char(&self.fc, pattern, c) {
                let idx = if let Some(pos) = self.styles[&font].files.iter().position(|f| *f == candidate) {
                    pos
                } else {
                    let style = self.styles.get_mut(&font)?;
                    let pos = style.files.len();
                    style.files.push(candidate);
                    style.faces.push(None);
                    style.hb_fonts.push(None);
                    pos
                };
                if self.face_has(font, idx, c) {
                    found = Some(idx);
                }
            }
        }
        let n = self.styles[&font].files.len();
        let found = found.or_else(|| (0..n).find(|&i| !self.styles[&font].files[i].0.is_empty()));
        self.coverage.insert((font, c), found);
        found
    }

    /// Render (or fetch) a glyph at a pixel size.
    fn glyph(&mut self, font: Font, face_index: usize, px: f32, glyph: c_uint) -> Option<&Glyph> {
        let key = (font, face_index, (px * 4.0).round() as u32, glyph);
        if !self.glyphs.contains_key(&key) {
            if self.glyphs.len() >= 4096 {
                self.glyphs.clear();
            }
            let face = self.face(font, face_index)?;
            unsafe {
                (self.ft.set_pixel_sizes)(face, 0, px.round().max(1.0) as c_uint);
                if (self.ft.load_glyph)(face, glyph, FT_LOAD_RENDER) != 0 {
                    return None;
                }
                let slot = &*(*face).glyph;
                let b = &slot.bitmap;
                let (w, h) = (b.width as usize, b.rows as usize);
                if w > 4096 || h > 4096 {
                    return None;
                }
                let len = w.checked_mul(h)?;
                let mut data = vec![0u8; len];
                let abs_pitch = b.pitch.unsigned_abs() as usize;
                if !b.buffer.is_null() && w > 0 && h > 0 && abs_pitch > 0 {
                    // FreeType bitmaps with negative `pitch` store rows bottom-up, with `buffer`
                    // pointing to the lowest row in memory (last scanline).
                    let row_ptr = |y: usize| -> *const u8 {
                        if b.pitch >= 0 {
                            b.buffer.add(y * abs_pitch)
                        } else {
                            b.buffer.add((h - 1 - y) * abs_pitch)
                        }
                    };
                    match b.pixel_mode {
                        FT_PIXEL_MODE_GRAY if abs_pitch >= w => {
                            for y in 0..h {
                                let row = row_ptr(y);
                                data[y * w..(y + 1) * w].copy_from_slice(std::slice::from_raw_parts(row, w));
                            }
                        }
                        FT_PIXEL_MODE_MONO => {
                            // A 1-bit bitmap font: each set bit is full coverage.
                            for y in 0..h {
                                let row = row_ptr(y);
                                for x in 0..w {
                                    let idx = x / 8;
                                    if idx < abs_pitch {
                                        let byte = *row.add(idx);
                                        data[y * w + x] = if byte & (0x80 >> (x % 8)) != 0 { 255 } else { 0 };
                                    }
                                }
                            }
                        }
                        FT_PIXEL_MODE_BGRA if abs_pitch >= w.saturating_mul(4) => {
                            // Color/emoji bitmap: extract alpha coverage safely.
                            for y in 0..h {
                                let row = row_ptr(y);
                                for x in 0..w {
                                    data[y * w + x] = *row.add(x * 4 + 3);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                self.glyphs.insert(key, Glyph { w, h, data, left: slot.bitmap_left, top: slot.bitmap_top, advance: slot.advance.x as f32 / 64.0 });
            }
        }
        self.glyphs.get(&key)
    }

    /// Shape a line with HarfBuzz (OpenType GSUB/GPOS across bidirectional runs and script faces).
    /// Returns `None` if HarfBuzz is unavailable or any segment's font could not be opened.
    fn shape_harfbuzz(&mut self, s: &str, font: Font, px: f32) -> Option<(Vec<ShapedGlyph>, f32)> {
        let hb = self.hb?;
        let runs = shape::visual_runs(s);
        let mut out: Vec<ShapedGlyph> = Vec::new();
        let mut pen = 0.0f32;
        let scale_26_6 = (px * 64.0).round().max(64.0) as c_int;
        let ppem = px.round().max(1.0) as c_uint;

        for run in runs {
            // Assign each character to a face, keeping combining marks and ZWNJ/ZWJ with their
            // preceding base character's face whenever that face supports them.
            let mut assigned: Vec<(usize, usize, char)> = Vec::with_capacity(run.chars.len());
            let mut prev_face: Option<usize> = None;
            for &(src_byte, ch) in &run.chars {
                let face_index = match prev_face {
                    Some(fi) if ch == '\u{200C}' || ch == '\u{200D}' => fi,
                    Some(fi) if shape::is_combining_mark(ch) && self.face_has(font, fi, ch) => fi,
                    _ => self.face_for(font, ch)?,
                };
                if !shape::is_combining_mark(ch) && ch != '\u{200C}' && ch != '\u{200D}' {
                    prev_face = Some(face_index);
                }
                assigned.push((face_index, src_byte, ch));
            }

            // Shape each contiguous face segment in visual order: for an RTL run, face segments
            // themselves sit right-to-left (so the last logical segment is drawn leftmost).
            let mut segments: Vec<(usize, Vec<(usize, char)>)> = Vec::new();
            for (fi, src_byte, ch) in assigned {
                match segments.last_mut() {
                    Some((last_fi, items)) if *last_fi == fi => items.push((src_byte, ch)),
                    _ => segments.push((fi, vec![(src_byte, ch)])),
                }
            }
            if run.rtl {
                segments.reverse();
            }

            for (face_index, items) in segments {
                let hb_font = self.hb_font(font, face_index)?;
                let mut text = String::with_capacity(items.len() * 2);
                let mut byte_to_src: Vec<usize> = Vec::with_capacity(items.len() * 2);
                for &(src_byte, ch) in &items {
                    let len = ch.len_utf8();
                    text.push(ch);
                    for _ in 0..len {
                        byte_to_src.push(src_byte);
                    }
                }
                unsafe {
                    (hb.font_set_scale)(hb_font, scale_26_6, scale_26_6);
                    (hb.font_set_ppem)(hb_font, ppem, ppem);
                    let buf = (hb.buffer_create)();
                    if buf.is_null() {
                        return None;
                    }
                    (hb.buffer_add_utf8)(buf, text.as_ptr() as *const c_char, text.len() as c_int, 0, text.len() as c_int);
                    (hb.buffer_set_direction)(buf, if run.rtl { HB_DIRECTION_RTL } else { HB_DIRECTION_LTR });
                    (hb.buffer_guess)(buf);
                    (hb.shape)(hb_font, buf, std::ptr::null(), 0);
                    let mut count: c_uint = 0;
                    let infos = (hb.glyph_infos)(buf, &mut count);
                    let pos = (hb.glyph_positions)(buf, &mut count);
                    if !infos.is_null() && !pos.is_null() {
                        let infos = std::slice::from_raw_parts(infos, count as usize);
                        let pos = std::slice::from_raw_parts(pos, count as usize);
                        for (info, p) in infos.iter().zip(pos.iter()) {
                            let src_byte = byte_to_src.get(info.cluster as usize).copied().or_else(|| items.first().map(|x| x.0)).unwrap_or(0);
                            let adv = p.x_advance as f32 / 64.0;
                            out.push(ShapedGlyph {
                                face_index,
                                glyph_id: info.codepoint,
                                src_byte,
                                pen_x: pen,
                                x_off: p.x_offset as f32 / 64.0,
                                y_off: p.y_offset as f32 / 64.0,
                                advance: adv,
                            });
                            pen += adv;
                        }
                    }
                    (hb.buffer_destroy)(buf);
                }
            }
        }
        Some((out, pen.max(0.0)))
    }

    /// Fallback shaper when HarfBuzz is not installed: uses `shape::visual_indexed` (Arabic,
    /// Persian and Urdu contextual forms, lam-alef ligatures, RTL bidi ordering, cluster-safe
    /// combining marks) plus FreeType per-face kerning.
    fn shape_freetype(&mut self, s: &str, font: Font, px: f32) -> Option<(Vec<ShapedGlyph>, f32)> {
        let visual = shape::visual_indexed(s);
        let mut placed: Vec<(usize, c_uint, usize, char)> = Vec::with_capacity(visual.len());
        let mut prev_face: Option<usize> = None;
        for &(src_byte, c) in &visual {
            let face_index = if shape::is_combining_mark(c) && prev_face.is_some_and(|fi| self.face_has(font, fi, c)) {
                prev_face.unwrap()
            } else {
                self.face_for(font, c)?
            };
            if !shape::is_combining_mark(c) {
                prev_face = Some(face_index);
            }
            let face = self.face(font, face_index)?;
            let glyph_id = unsafe { (self.ft.char_index)(face, c as c_ulong) };
            placed.push((face_index, glyph_id, src_byte, c));
        }

        let mut out = Vec::with_capacity(placed.len());
        let mut pen = 0.0f32;
        let mut last_base_adv = 0.0f32;
        for (i, &(face_index, glyph_id, src_byte, c)) in placed.iter().enumerate() {
            if i > 0 && placed[i - 1].0 == face_index && !shape::is_combining_mark(c) {
                if let Some(face) = self.face(font, face_index) {
                    unsafe {
                        if (*face).face_flags & FT_FACE_FLAG_KERNING != 0 {
                            (self.ft.set_pixel_sizes)(face, 0, px.round().max(1.0) as c_uint);
                            let mut k = FT_Vector::default();
                            (self.ft.kerning)(face, placed[i - 1].1, glyph_id, 0, &mut k);
                            pen += k.x as f32 / 64.0;
                        }
                    }
                }
            }
            let raw_adv = self.glyph(font, face_index, px, glyph_id).map(|g| g.advance).unwrap_or(0.0);
            if shape::is_combining_mark(c) {
                // Keep combining marks anchored on the preceding base glyph even when a fallback
                // font gives the mark a non-zero advance.
                let x_off = if raw_adv > 0.5 && last_base_adv > 0.0 { -(last_base_adv + raw_adv) * 0.5 } else { 0.0 };
                out.push(ShapedGlyph { face_index, glyph_id, src_byte, pen_x: pen, x_off, y_off: 0.0, advance: 0.0 });
            } else {
                out.push(ShapedGlyph { face_index, glyph_id, src_byte, pen_x: pen, x_off: 0.0, y_off: 0.0, advance: raw_adv });
                pen += raw_adv;
                last_base_adv = raw_adv;
            }
        }
        Some((out, pen.max(0.0)))
    }

    fn render(&mut self, s: &str, size: f32, font: Font, scale: f32) -> Option<Line> {
        let scale = if scale.is_finite() && scale > 0.0 { scale.clamp(0.25, 8.0) } else { 1.0 };
        let size = if size.is_finite() && size > 0.0 { size.clamp(1.0, 512.0) } else { 12.0 };
        let px = size * scale * if font == Font::Mono { 0.95 } else { 1.0 };
        let (shaped, width) = self.shape_harfbuzz(s, font, px).or_else(|| self.shape_freetype(s, font, px))?;

        // Line metrics from the main face at this size.
        let main = self.face(font, (0..self.styles[&font].files.len()).find(|&i| !self.styles[&font].files[i].0.is_empty())?)?;
        let (ascent, descent) = unsafe {
            (self.ft.set_pixel_sizes)(main, 0, px.round().max(1.0) as c_uint);
            let m = &(*(*main).size).metrics;
            (((m.ascender as f32) / 64.0).ceil().max(1.0), ((-m.descender) as f32 / 64.0).ceil().max(0.0))
        };

        // Where each glyph landed, with the byte index of its character, in logical units.
        let glyphs: Vec<(usize, f32, f32)> = shaped.iter().map(|g| (g.src_byte, g.pen_x / scale, (g.pen_x + g.advance) / scale)).collect();
        let pad = 2i64;
        let w = (width.ceil() as i64 + pad * 2).clamp(1, 16384) as usize;
        let h = ((ascent + descent) as i64 + 2).clamp(1, 4096) as usize;
        let baseline = ascent as i64 + 1;
        let mut data = vec![0u8; w.checked_mul(h)?];
        for sg in &shaped {
            let Some(g) = self.glyph(font, sg.face_index, px, sg.glyph_id) else { continue };
            let x0 = pad + (sg.pen_x + sg.x_off).round() as i64 + g.left as i64;
            let y0 = baseline - sg.y_off.round() as i64 - g.top as i64;
            for gy in 0..g.h as i64 {
                let y = y0 + gy;
                if y < 0 || y >= h as i64 {
                    continue;
                }
                for gx in 0..g.w as i64 {
                    let xx = x0 + gx;
                    if xx < 0 || xx >= w as i64 {
                        continue;
                    }
                    let d = &mut data[y as usize * w + xx as usize];
                    *d = (*d).max(g.data[gy as usize * g.w + gx as usize]);
                }
            }
        }
        Some(Line { mask: Mask { w, h, data }, width: width / scale, ascent: (ascent + 1.0) / scale, descent: descent / scale, pad, glyphs })
    }
}

/// Render one line; None when FreeType or fontconfig is not installed.
pub fn render(s: &str, size: f32, font: Font, scale: f32) -> Option<Line> {
    ENGINE.with(|e| {
        let mut e = e.borrow_mut();
        let engine = e.get_or_insert_with(open_engine);
        engine.as_mut()?.render(s, size, font, scale)
    })
}
