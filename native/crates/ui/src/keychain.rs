//! Secrets (API keys) kept by the operating system: the login Keychain on macOS.
//!
//! Items are generic passwords under the service "ModelDive". Elsewhere they fall back to a file
//! readable only by the user, next to the settings.

/// Read a secret; None when there is none.
pub fn get(account: &str) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        mac::get(account)
    }
    #[cfg(not(target_os = "macos"))]
    {
        file::get(account)
    }
}

/// Store a secret (an empty value removes it). Returns false if the system refused.
pub fn set(account: &str, value: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        mac::set(account, value)
    }
    #[cfg(not(target_os = "macos"))]
    {
        file::set(account, value)
    }
}

#[cfg(not(target_os = "macos"))]
mod file {
    fn safe_name(account: &str) -> String {
        let s: String = account.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        if s.is_empty() { "_".into() } else { s }
    }
    fn path(account: &str) -> std::path::PathBuf {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(std::path::PathBuf::from).unwrap_or_default();
        home.join(".modeldive").join("secrets").join(safe_name(account))
    }
    pub fn get(account: &str) -> Option<String> {
        std::fs::read_to_string(path(account)).ok().filter(|s| !s.is_empty())
    }
    pub fn set(account: &str, value: &str) -> bool {
        let p = path(account);
        if value.is_empty() {
            return match std::fs::remove_file(&p) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            };
        }
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
            }
        }
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::OpenOptionsExt;
            return std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&p).and_then(|mut f| f.write_all(value.as_bytes())).is_ok();
        }
        #[allow(unreachable_code)]
        std::fs::write(&p, value).is_ok()
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::os::raw::c_void;
    type CFTypeRef = *const c_void;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithBytes(alloc: CFTypeRef, bytes: *const u8, len: isize, encoding: u32, external: u8) -> CFTypeRef;
        fn CFDataCreate(alloc: CFTypeRef, bytes: *const u8, len: isize) -> CFTypeRef;
        fn CFDataGetBytePtr(data: CFTypeRef) -> *const u8;
        fn CFDataGetLength(data: CFTypeRef) -> isize;
        fn CFDictionaryCreate(alloc: CFTypeRef, keys: *const CFTypeRef, values: *const CFTypeRef, n: isize, kcb: *const c_void, vcb: *const c_void) -> CFTypeRef;
        fn CFRelease(v: CFTypeRef);
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        static kCFBooleanTrue: CFTypeRef;
    }
    #[link(name = "Security", kind = "framework")]
    extern "C" {
        fn SecItemCopyMatching(query: CFTypeRef, result: *mut CFTypeRef) -> i32;
        fn SecItemAdd(attrs: CFTypeRef, result: *mut CFTypeRef) -> i32;
        fn SecItemUpdate(query: CFTypeRef, update: CFTypeRef) -> i32;
        fn SecItemDelete(query: CFTypeRef) -> i32;
        static kSecClass: CFTypeRef;
        static kSecClassGenericPassword: CFTypeRef;
        static kSecAttrService: CFTypeRef;
        static kSecAttrAccount: CFTypeRef;
        static kSecValueData: CFTypeRef;
        static kSecReturnData: CFTypeRef;
        static kSecMatchLimit: CFTypeRef;
        static kSecMatchLimitOne: CFTypeRef;
    }

    fn cfstr(s: &str) -> CFTypeRef {
        unsafe { CFStringCreateWithBytes(std::ptr::null(), s.as_ptr(), s.len() as isize, 0x0800_0100, 0) }
    }

    fn dict(pairs: &[(CFTypeRef, CFTypeRef)]) -> CFTypeRef {
        let keys: Vec<CFTypeRef> = pairs.iter().map(|p| p.0).collect();
        let values: Vec<CFTypeRef> = pairs.iter().map(|p| p.1).collect();
        unsafe { CFDictionaryCreate(std::ptr::null(), keys.as_ptr(), values.as_ptr(), pairs.len() as isize, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks) }
    }

    pub fn get(account: &str) -> Option<String> {
        unsafe {
            let (service, acct) = (cfstr("ModelDive"), cfstr(account));
            if service.is_null() || acct.is_null() {
                if !service.is_null() {
                    CFRelease(service);
                }
                if !acct.is_null() {
                    CFRelease(acct);
                }
                return None;
            }
            let query = dict(&[(kSecClass, kSecClassGenericPassword), (kSecAttrService, service), (kSecAttrAccount, acct), (kSecReturnData, kCFBooleanTrue), (kSecMatchLimit, kSecMatchLimitOne)]);
            let mut out: CFTypeRef = std::ptr::null();
            let status = if !query.is_null() { SecItemCopyMatching(query, &mut out) } else { -1 };
            if !query.is_null() {
                CFRelease(query);
            }
            CFRelease(service);
            CFRelease(acct);
            if status != 0 || out.is_null() {
                return None;
            }
            let len = CFDataGetLength(out);
            let ptr = CFDataGetBytePtr(out);
            let bytes = if len > 0 && !ptr.is_null() {
                std::slice::from_raw_parts(ptr, len as usize).to_vec()
            } else {
                Vec::new()
            };
            CFRelease(out);
            String::from_utf8(bytes).ok().filter(|s| !s.is_empty())
        }
    }

    pub fn set(account: &str, value: &str) -> bool {
        unsafe {
            let (service, acct) = (cfstr("ModelDive"), cfstr(account));
            if service.is_null() || acct.is_null() {
                if !service.is_null() {
                    CFRelease(service);
                }
                if !acct.is_null() {
                    CFRelease(acct);
                }
                return false;
            }
            let query = dict(&[(kSecClass, kSecClassGenericPassword), (kSecAttrService, service), (kSecAttrAccount, acct)]);
            if query.is_null() {
                CFRelease(service);
                CFRelease(acct);
                return false;
            }
            let ok = if value.is_empty() {
                let s = SecItemDelete(query);
                s == 0 || s == -25300 // errSecItemNotFound
            } else {
                let data = CFDataCreate(std::ptr::null(), value.as_ptr(), value.len() as isize);
                if data.is_null() {
                    false
                } else {
                    let update = dict(&[(kSecValueData, data)]);
                    let mut s = if !update.is_null() { SecItemUpdate(query, update) } else { -1 };
                    if s == -25300 {
                        let attrs = dict(&[(kSecClass, kSecClassGenericPassword), (kSecAttrService, service), (kSecAttrAccount, acct), (kSecValueData, data)]);
                        if !attrs.is_null() {
                            s = SecItemAdd(attrs, std::ptr::null_mut());
                            CFRelease(attrs);
                        }
                    }
                    if !update.is_null() {
                        CFRelease(update);
                    }
                    CFRelease(data);
                    s == 0
                }
            };
            CFRelease(query);
            CFRelease(service);
            CFRelease(acct);
            ok
        }
    }
}
