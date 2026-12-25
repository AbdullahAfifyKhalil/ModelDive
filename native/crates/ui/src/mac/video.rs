//! AVFoundation screen/canvas video recording (`Recorder`).


    use super::*;
    use crate::canvas::{Canvas, Rect};

    #[link(name = "AVFoundation", kind = "framework")]
    extern "C" {
        static AVVideoCodecKey: Id;
        static AVVideoCodecTypeH264: Id;
        static AVVideoWidthKey: Id;
        static AVVideoHeightKey: Id;
        static AVVideoCompressionPropertiesKey: Id;
        static AVVideoAverageBitRateKey: Id;
        static AVMediaTypeVideo: Id;
        static AVFileTypeMPEG4: Id;
        static AVMediaTypeAudio: Id;
        static AVFormatIDKey: Id;
        static AVSampleRateKey: Id;
        static AVNumberOfChannelsKey: Id;
        static AVEncoderBitRateKey: Id;
    }
    #[link(name = "CoreVideo", kind = "framework")]
    extern "C" {
        fn CVPixelBufferPoolCreatePixelBuffer(alloc: *const c_void, pool: Id, out: *mut Id) -> i32;
        fn CVPixelBufferLockBaseAddress(pb: Id, flags: u64) -> i32;
        fn CVPixelBufferUnlockBaseAddress(pb: Id, flags: u64) -> i32;
        fn CVPixelBufferGetBaseAddress(pb: Id) -> *mut u8;
        fn CVPixelBufferGetBytesPerRow(pb: Id) -> usize;
        fn CVPixelBufferGetHeight(pb: Id) -> usize;
        fn CVPixelBufferRelease(pb: Id);
    }
    #[link(name = "CoreMedia", kind = "framework")]
    extern "C" {
        fn CMAudioFormatDescriptionCreate(alloc: *const c_void, asbd: *const StreamFormat, layout_size: usize, layout: *const c_void, cookie_size: usize, cookie: *const c_void, extensions: *const c_void, out: *mut Id) -> i32;
        fn CMBlockBufferCreateWithMemoryBlock(alloc: *const c_void, block: *const c_void, len: usize, block_alloc: *const c_void, source: *const c_void, offset: usize, data_len: usize, flags: u32, out: *mut Id) -> i32;
        fn CMBlockBufferReplaceDataBytes(from: *const c_void, block: Id, offset: usize, len: usize) -> i32;
        fn CMAudioSampleBufferCreateReadyWithPacketDescriptions(alloc: *const c_void, data: Id, format: Id, count: isize, time: CMTime, packets: *const c_void, out: *mut Id) -> i32;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(v: *const c_void);
    }

    /// AudioStreamBasicDescription.
    #[repr(C)]
    struct StreamFormat {
        rate: f64,
        format: u32,
        flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels: u32,
        bits: u32,
        reserved: u32,
    }
    extern "C" {
        static _NSConcreteGlobalBlock: c_void;
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CMTime {
        value: i64,
        timescale: i32,
        flags: u32,
        epoch: i64,
    }

    fn time(ms: i64) -> CMTime {
        CMTime { value: ms, timescale: 1000, flags: 1, epoch: 0 }
    }

    fn number(v: i64) -> Id {
        msg!(Id; class("NSNumber"), "numberWithLongLong:", v => i64)
    }

    fn dict(pairs: &[(Id, Id)]) -> Id {
        let d = msg!(Id; class("NSMutableDictionary"), "dictionary");
        for &(k, v) in pairs {
            msg!((); d, "setObject:forKey:", v => Id, k => Id);
        }
        d
    }

    pub struct Recorder {
        writer: Id,
        input: Id,
        adaptor: Id,
        pub width: usize,
        pub height: usize,
        half: bool,
        started: Option<f64>,
        last: f64,
        fps: f64,
        pub frames: usize,
        pub path: std::path::PathBuf,
        sound: Option<Sound>,
    }

    /// The sound track: its writer input, format, rate, and the frames written so far.
    struct Sound {
        input: Id,
        format: Id,
        rate: u32,
        written: usize,
        ended: bool,
    }

    impl Recorder {
        /// Like `start`, for a film made picture by picture (not live), with a stereo sound
        /// track of `rate` samples a second: send it with `sound`, a little ahead of the frames.
        pub fn start_with_sound(path: &std::path::Path, width: usize, height: usize, fps: usize, rate: u32) -> Result<Recorder, String> {
            Recorder::open(path, width, height, fps, false, Some(rate))
        }

        /// Start a recording of `width`×`height` output pixels (made even) at up to `fps`.
        pub fn start(path: &std::path::Path, width: usize, height: usize, fps: usize, half: bool) -> Result<Recorder, String> {
            Recorder::open(path, width, height, fps, half, None)
        }

        fn open(path: &std::path::Path, width: usize, height: usize, fps: usize, half: bool, rate: Option<u32>) -> Result<Recorder, String> {
            let _pool = Pool::new();
            super::surface::capturing();
            let (width, height) = (width & !1, height & !1);
            if width < 16 || height < 16 {
                return Err("The area to record is too small.".into());
            }
            let _ = std::fs::remove_file(path);
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            let url = msg!(Id; class("NSURL"), "fileURLWithPath:", ns_string(&path.display().to_string()) => Id);
            let mut err: Id = std::ptr::null_mut();
            let writer = msg!(Id; msg!(Id; class("AVAssetWriter"), "alloc"), "initWithURL:fileType:error:", url => Id, unsafe { AVFileTypeMPEG4 } => Id, &mut err as *mut Id => *mut Id);
            if writer.is_null() {
                return Err("The video writer could not start.".into());
            }
            // About 0.15 bits per pixel per frame: crisp for interface graphics. A film made
            // without hurry is packed better and needs less.
            let bitrate = ((width * height) as f64 * fps as f64 * if rate.is_some() { 0.08 } else { 0.15 }).max(4e6) as i64;
            let compression = dict(&[(unsafe { AVVideoAverageBitRateKey }, number(bitrate))]);
            let settings = unsafe { dict(&[(AVVideoCodecKey, AVVideoCodecTypeH264), (AVVideoWidthKey, number(width as i64)), (AVVideoHeightKey, number(height as i64)), (AVVideoCompressionPropertiesKey, compression)]) };
            let input = msg!(Id; class("AVAssetWriterInput"), "assetWriterInputWithMediaType:outputSettings:", unsafe { AVMediaTypeVideo } => Id, settings => Id);
            msg!((); input, "setExpectsMediaDataInRealTime:", rate.is_none() => bool);
            let attrs = dict(&[
                (ns_string("PixelFormatType"), number(0x42475241)), // kCVPixelFormatType_32BGRA
                (ns_string("Width"), number(width as i64)),
                (ns_string("Height"), number(height as i64)),
            ]);
            let adaptor = msg!(Id; class("AVAssetWriterInputPixelBufferAdaptor"), "assetWriterInputPixelBufferAdaptorWithAssetWriterInput:sourcePixelBufferAttributes:", input => Id, attrs => Id);
            if !msg!(bool; writer, "canAddInput:", input => Id) {
                msg!((); writer, "release");
                return Err("The video writer refused the video settings.".into());
            }
            msg!((); writer, "addInput:", input => Id);
            let mut sound = None;
            if let Some(rate) = rate {
                // AAC, stereo.
                let settings = unsafe { dict(&[(AVFormatIDKey, number(0x6161_6320)), (AVSampleRateKey, number(rate as i64)), (AVNumberOfChannelsKey, number(2)), (AVEncoderBitRateKey, number(192_000))]) };
                let audio = msg!(Id; class("AVAssetWriterInput"), "assetWriterInputWithMediaType:outputSettings:", unsafe { AVMediaTypeAudio } => Id, settings => Id);
                msg!((); audio, "setExpectsMediaDataInRealTime:", false => bool);
                // 16-bit signed whole numbers, packed, left and right in turn.
                let pcm = StreamFormat { rate: rate as f64, format: 0x6c70_636d, flags: 4 | 8, bytes_per_packet: 4, frames_per_packet: 1, bytes_per_frame: 4, channels: 2, bits: 16, reserved: 0 };
                let mut format: Id = std::ptr::null_mut();
                // SAFETY: `pcm` outlives the call; no layout, cookie or extensions are given.
                let made = unsafe { CMAudioFormatDescriptionCreate(std::ptr::null(), &pcm, 0, std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), &mut format) };
                if made != 0 || format.is_null() || !msg!(bool; writer, "canAddInput:", audio => Id) {
                    msg!((); writer, "release");
                    return Err("The video writer refused the sound settings.".into());
                }
                msg!((); writer, "addInput:", audio => Id);
                msg!(Id; audio, "retain");
                sound = Some(Sound { input: audio, format, rate, written: 0, ended: false });
            }
            if !msg!(bool; writer, "startWriting") {
                msg!((); writer, "release");
                return Err("The video writer could not open the file.".into());
            }
            let f: unsafe extern "C" fn(Id, Sel, CMTime) = unsafe { std::mem::transmute(objc_msgSend as *const c_void) };
            unsafe { f(writer, sel("startSessionAtSourceTime:"), time(0)) };
            // `writer` came from `alloc` + `init...` (+1 owned already); `input` and `adaptor` are autoreleased.
            msg!(Id; input, "retain");
            msg!(Id; adaptor, "retain");
            Ok(Recorder { writer, input, adaptor, width, height, half, started: None, last: -1.0, fps: fps as f64, frames: 0, path: path.to_path_buf(), sound })
        }

        /// No more sound comes. The writer keeps the two side by side, so without this it would
        /// wait for more sound before it takes the last pictures.
        pub fn end_sound(&mut self) {
            if let Some(s) = self.sound.as_mut().filter(|s| !s.ended) {
                s.ended = true;
                msg!((); s.input, "markAsFinished");
            }
        }

        /// Add samples (left and right in turn) after those already sent. False when the writer
        /// cannot take them yet: send the same ones again after the next frame.
        pub fn sound(&mut self, samples: &[i16]) -> bool {
            let _pool = Pool::new();
            let Some(s) = &mut self.sound else { return true };
            if samples.len() < 2 {
                return true;
            }
            if !msg!(bool; s.input, "isReadyForMoreMediaData") {
                return false;
            }
            let bytes = samples.len() / 2 * 4;
            let mut block: Id = std::ptr::null_mut();
            let mut buffer: Id = std::ptr::null_mut();
            // SAFETY: CoreMedia allocates `bytes` bytes itself (no memory given, flag 1 = at once)
            // and copies them from `samples`; both objects are released here, the writer keeps its own.
            unsafe {
                if CMBlockBufferCreateWithMemoryBlock(std::ptr::null(), std::ptr::null(), bytes, std::ptr::null(), std::ptr::null(), 0, bytes, 1, &mut block) != 0 || block.is_null() {
                    return false;
                }
                let mut ok = CMBlockBufferReplaceDataBytes(samples.as_ptr() as *const c_void, block, 0, bytes) == 0;
                let at = CMTime { value: s.written as i64, timescale: s.rate as i32, flags: 1, epoch: 0 };
                ok = ok && CMAudioSampleBufferCreateReadyWithPacketDescriptions(std::ptr::null(), block, s.format, (samples.len() / 2) as isize, at, std::ptr::null(), &mut buffer) == 0 && !buffer.is_null();
                ok = ok && msg!(bool; s.input, "appendSampleBuffer:", buffer => Id);
                if !buffer.is_null() {
                    CFRelease(buffer as *const c_void);
                }
                CFRelease(block as *const c_void);
                if ok {
                    s.written += samples.len() / 2;
                }
                ok
            }
        }

        /// Add the part of the canvas inside `region` (logical units) as the frame at `seconds`.
        pub fn frame(&mut self, canvas: &Canvas, region: Rect, seconds: f64) {
            let _pool = Pool::new();
            let start = *self.started.get_or_insert(seconds);
            let t = seconds - start;
            if self.frames > 0 && t - self.last < 0.9 / self.fps {
                return;
            }
            if !msg!(bool; self.input, "isReadyForMoreMediaData") {
                return;
            }
            let pool = msg!(Id; self.adaptor, "pixelBufferPool");
            if pool.is_null() {
                return;
            }
            let mut pb: Id = std::ptr::null_mut();
            let appended = unsafe {
                if CVPixelBufferPoolCreatePixelBuffer(std::ptr::null(), pool, &mut pb) != 0 || pb.is_null() {
                    return;
                }
                if CVPixelBufferLockBaseAddress(pb, 0) != 0 {
                    CVPixelBufferRelease(pb);
                    return;
                }
                let base = CVPixelBufferGetBaseAddress(pb);
                let stride = CVPixelBufferGetBytesPerRow(pb);
                let pb_h = CVPixelBufferGetHeight(pb);
                let min_stride = self.width.checked_mul(4);
                let total_bytes = self.height.checked_mul(stride);
                let writable = !base.is_null()
                    && (base as usize).is_multiple_of(4)
                    && stride.is_multiple_of(4)
                    && min_stride.is_some_and(|ms| stride >= ms)
                    && total_bytes.is_some()
                    && pb_h >= self.height;
                if writable {
                    let s = if canvas.scale.is_finite() && canvas.scale > 0.0 { canvas.scale } else { 1.0 };
                    let rx = if region.x.is_finite() { (region.x * s).round().max(0.0) } else { 0.0 };
                    let ry = if region.y.is_finite() { (region.y * s).round().max(0.0) } else { 0.0 };
                    let x0 = (rx as usize).min(canvas.w);
                    let y0 = (ry as usize).min(canvas.h);
                    let k = if self.half { 2usize } else { 1usize };
                    for y in 0..self.height {
                        let row = std::slice::from_raw_parts_mut(base.add(y * stride) as *mut u32, self.width);
                        let sy_opt = y.checked_mul(k).and_then(|dy| y0.checked_add(dy));
                        for (x, out) in row.iter_mut().enumerate() {
                            let sx_opt = x.checked_mul(k).and_then(|dx| x0.checked_add(dx));
                            *out = match (sx_opt, sy_opt) {
                                (Some(sx), Some(sy))
                                    if sx.checked_add(k).is_some_and(|ex| ex <= canvas.w)
                                        && sy.checked_add(k).is_some_and(|ey| ey <= canvas.h) =>
                                {
                                    if k == 1 {
                                        canvas.row(sy)[sx] | 0xFF00_0000
                                    } else {
                                        // Average a 2×2 block.
                                        let mut acc = [0u32; 3];
                                        for dy in 0..2 {
                                            let srow = canvas.row(sy + dy);
                                            for dx in 0..2 {
                                                let v = srow[sx + dx];
                                                acc[0] += (v >> 16) & 255;
                                                acc[1] += (v >> 8) & 255;
                                                acc[2] += v & 255;
                                            }
                                        }
                                        0xFF00_0000 | ((acc[0] / 4) << 16) | ((acc[1] / 4) << 8) | (acc[2] / 4)
                                    }
                                }
                                _ => 0xFF00_0000,
                            };
                        }
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, 0);
                let ok = if writable {
                    let f: unsafe extern "C" fn(Id, Sel, Id, CMTime) -> bool = std::mem::transmute(objc_msgSend as *const c_void);
                    f(self.adaptor, sel("appendPixelBuffer:withPresentationTime:"), pb, time((t * 1000.0).round() as i64))
                } else {
                    false
                };
                CVPixelBufferRelease(pb);
                ok
            };
            if appended {
                self.last = t;
                self.frames += 1;
            }
            super::surface::capturing();
        }

        /// Close the file without blocking the UI thread for multi-second AVFoundation flushes.
        /// On a background thread waits until writing finishes; on the main thread waits up to
        /// 150 ms and hands off any remaining flush to a worker thread that retains the writer
        /// handles until `AVAssetWriter` completes.
        pub fn finish(mut self) -> Result<std::path::PathBuf, String> {
            let _pool = Pool::new();
            self.begin_finish();
            let is_main = msg!(bool; class("NSThread"), "isMainThread");
            let wait_limit = if is_main {
                std::time::Duration::from_millis(150)
            } else {
                std::time::Duration::from_secs(20)
            };
            let t0 = std::time::Instant::now();
            // AVAssetWriterStatusWriting = 1; transitions atomically to 2 (Completed), 3 (Failed), or 4 (Cancelled).
            while msg!(isize; self.writer, "status") == 1 && t0.elapsed() < wait_limit {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let status = msg!(isize; self.writer, "status");
            if is_main && status == 1 && self.frames > 0 {
                // Still flushing: hand ownership of the ObjC handles to a background finalizer
                // thread so the UI thread never freezes while AVFoundation finishes writing moov.
                let w = std::mem::replace(&mut self.writer, std::ptr::null_mut()) as usize;
                let i = std::mem::replace(&mut self.input, std::ptr::null_mut()) as usize;
                let a = std::mem::replace(&mut self.adaptor, std::ptr::null_mut()) as usize;
                let path = std::mem::take(&mut self.path);
                std::thread::spawn(move || {
                    let _pool = Pool::new();
                    let writer = w as Id;
                    let input = i as Id;
                    let adaptor = a as Id;
                    let bg_start = std::time::Instant::now();
                    while !writer.is_null() && msg!(isize; writer, "status") == 1 && bg_start.elapsed().as_secs() < 20 {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    if !adaptor.is_null() {
                        msg!((); adaptor, "release");
                    }
                    if !input.is_null() {
                        msg!((); input, "release");
                    }
                    if !writer.is_null() {
                        msg!((); writer, "release");
                    }
                });
                return Ok(path);
            }
            self.release_handles();
            // AVAssetWriterStatusCompleted = 2
            if status == 2 && self.frames > 0 {
                Ok(std::mem::take(&mut self.path))
            } else {
                Err(format!("The video could not be finished (status {status}, {} frames).", self.frames))
            }
        }

        fn begin_finish(&mut self) {
            extern "C" fn finished(_block: *const c_void) {}
            #[repr(C)]
            struct Descriptor {
                reserved: usize,
                size: usize,
            }
            #[repr(C)]
            struct Block {
                isa: *const c_void,
                flags: i32,
                reserved: i32,
                invoke: extern "C" fn(*const c_void),
                descriptor: *const Descriptor,
            }
            unsafe impl Sync for Block {}
            static DESCRIPTOR: Descriptor = Descriptor { reserved: 0, size: std::mem::size_of::<Block>() };
            // Stateless global block in static storage; completion is polled per-instance via
            // `AVAssetWriter.status` so concurrent or overlapping recorders never share mutable state.
            static BLOCK: Block = Block {
                isa: std::ptr::addr_of!(_NSConcreteGlobalBlock),
                flags: 1 << 28,
                reserved: 0,
                invoke: finished,
                descriptor: &DESCRIPTOR,
            };
            msg!((); self.input, "markAsFinished");
            self.end_sound();
            msg!((); self.writer, "finishWritingWithCompletionHandler:", &BLOCK as *const Block as Id => Id);
        }

        fn release_handles(&mut self) {
            if let Some(s) = self.sound.take() {
                msg!((); s.input, "release");
                // SAFETY: made in `open` and not used after this.
                unsafe { CFRelease(s.format as *const c_void) };
            }
            if !self.adaptor.is_null() {
                msg!((); self.adaptor, "release");
                self.adaptor = std::ptr::null_mut();
            }
            if !self.input.is_null() {
                msg!((); self.input, "release");
                self.input = std::ptr::null_mut();
            }
            if !self.writer.is_null() {
                msg!((); self.writer, "release");
                self.writer = std::ptr::null_mut();
            }
        }
    }

    impl Drop for Recorder {
        fn drop(&mut self) {
            self.release_handles();
        }
    }
