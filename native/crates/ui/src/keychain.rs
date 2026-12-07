//! Secrets (API keys) kept by the operating system:
//! - macOS: login Keychain (`Security.framework`)
//! - Windows: Win32 Credential Manager (`advapi32.dll`, `CRED_TYPE_GENERIC`)
//! - Linux: FreeDesktop Secret Service over D-Bus (`org.freedesktop.secrets`), with `secret-tool`
//!   fallback and a `0o700`/`0o600` private file fallback only when no Secret Service is running.
//!
//! Items are generic passwords under the service `"ModelDive"`.

/// Read a secret; None when there is none.
pub fn get(account: &str) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        mac::get(account)
    }
    #[cfg(target_os = "windows")]
    {
        win::get(account)
    }
    #[cfg(target_os = "linux")]
    {
        linux::get(account)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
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
    #[cfg(target_os = "windows")]
    {
        win::set(account, value)
    }
    #[cfg(target_os = "linux")]
    {
        linux::set(account, value)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        file::set(account, value)
    }
}

/// Bijective hex encoding of an account name so punctuation (`:`, `/`, `_`, etc.) never collides.
#[cfg(any(not(target_os = "macos"), test))]
fn hex_account(account: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(account.len() * 2 + 2);
    out.push_str("a_");
    for &b in account.as_bytes() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(any(target_os = "linux", not(any(target_os = "macos", target_os = "windows")), test))]
#[cfg_attr(any(target_os = "macos", target_os = "windows"), allow(dead_code))]
mod file {
    use std::path::PathBuf;

    fn secrets_dir() -> Option<PathBuf> {
        // Never fall back to the current working directory when HOME/XDG_DATA_HOME are unset.
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            let p = PathBuf::from(xdg);
            if p.is_absolute() {
                return Some(p.join("modeldive").join("secrets"));
            }
        }
        let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
        let p = PathBuf::from(home);
        if !p.is_absolute() {
            return None;
        }
        Some(p.join(".modeldive").join("secrets"))
    }

    pub(crate) fn path_in(base: Option<PathBuf>, account: &str) -> Option<PathBuf> {
        let dir = base?;
        if !dir.is_absolute() {
            return None;
        }
        Some(dir.join(super::hex_account(account)))
    }

    fn path(account: &str) -> Option<PathBuf> {
        path_in(secrets_dir(), account)
    }

    pub fn get(account: &str) -> Option<String> {
        let p = path(account)?;
        std::fs::read_to_string(p).ok().filter(|s| !s.is_empty())
    }

    pub fn set(account: &str, value: &str) -> bool {
        let Some(p) = path(account) else {
            return false;
        };
        if value.is_empty() {
            return match std::fs::remove_file(&p) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(_) => false,
            };
        }
        if let Some(parent) = p.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return false;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700)).is_err() {
                    return false;
                }
            }
        }
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let ok = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&p)
                .and_then(|mut f| {
                    let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
                    f.write_all(value.as_bytes())
                })
                .is_ok();
            return ok;
        }
        #[allow(unreachable_code)]
        std::fs::write(&p, value).is_ok()
    }
}

#[cfg(target_os = "windows")]
mod win {
    use std::ffi::c_void;

    const CRED_TYPE_GENERIC: u32 = 1;
    const CRED_PERSIST_LOCAL_MACHINE: u32 = 2;
    const ERROR_NOT_FOUND: u32 = 1168;

    #[repr(C)]
    struct CredentialW {
        flags: u32,
        cred_type: u32,
        target_name: *mut u16,
        comment: *mut u16,
        last_written_low: u32,
        last_written_high: u32,
        credential_blob_size: u32,
        credential_blob: *mut u8,
        persist: u32,
        attribute_count: u32,
        attributes: *mut c_void,
        target_alias: *mut u16,
        user_name: *mut u16,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn CredWriteW(credential: *const CredentialW, flags: u32) -> i32;
        fn CredReadW(target_name: *const u16, cred_type: u32, flags: u32, credential: *mut *mut CredentialW) -> i32;
        fn CredDeleteW(target_name: *const u16, cred_type: u32, flags: u32) -> i32;
        fn CredFree(buffer: *mut c_void);
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLastError() -> u32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn target(account: &str) -> Vec<u16> {
        wide(&format!("ModelDive:{}", super::hex_account(account)))
    }

    pub fn get(account: &str) -> Option<String> {
        let mut target = target(account);
        let mut ptr: *mut CredentialW = std::ptr::null_mut();
        let ok = unsafe { CredReadW(target.as_mut_ptr(), CRED_TYPE_GENERIC, 0, &mut ptr) };
        if ok == 0 || ptr.is_null() {
            return None;
        }
        let result = unsafe {
            let cred = &*ptr;
            if cred.credential_blob.is_null() || cred.credential_blob_size == 0 {
                None
            } else {
                let slice = std::slice::from_raw_parts(cred.credential_blob, cred.credential_blob_size as usize);
                String::from_utf8(slice.to_vec()).ok().filter(|s| !s.is_empty())
            }
        };
        unsafe { CredFree(ptr as *mut c_void) };
        result
    }

    pub fn set(account: &str, value: &str) -> bool {
        let mut target = target(account);
        if value.is_empty() {
            let ok = unsafe { CredDeleteW(target.as_mut_ptr(), CRED_TYPE_GENERIC, 0) };
            return ok != 0 || unsafe { GetLastError() } == ERROR_NOT_FOUND;
        }
        let bytes = value.as_bytes();
        // Win32 CRED_MAX_CREDENTIAL_BLOB_SIZE is 2560 bytes.
        if bytes.len() > 2560 {
            return false;
        }
        let mut user = wide(account);
        let mut blob = bytes.to_vec();
        let cred = CredentialW {
            flags: 0,
            cred_type: CRED_TYPE_GENERIC,
            target_name: target.as_mut_ptr(),
            comment: std::ptr::null_mut(),
            last_written_low: 0,
            last_written_high: 0,
            credential_blob_size: blob.len() as u32,
            credential_blob: blob.as_mut_ptr(),
            persist: CRED_PERSIST_LOCAL_MACHINE,
            attribute_count: 0,
            attributes: std::ptr::null_mut(),
            target_alias: std::ptr::null_mut(),
            user_name: user.as_mut_ptr(),
        };
        let ok = unsafe { CredWriteW(&cred, 0) != 0 };
        // Wipe temporary copy of secret bytes.
        for b in &mut blob {
            unsafe { std::ptr::write_volatile(b, 0) };
        }
        ok
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use crate::dbus::{session::SessionBus, Message, Value};
    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::time::Duration;

    const DEST: &str = "org.freedesktop.secrets";
    const SERVICE_PATH: &str = "/org/freedesktop/secrets";
    const SERVICE_IFACE: &str = "org.freedesktop.Secret.Service";
    const COLLECTION_IFACE: &str = "org.freedesktop.Secret.Collection";
    const ITEM_IFACE: &str = "org.freedesktop.Secret.Item";
    const SESSION_IFACE: &str = "org.freedesktop.Secret.Session";
    const PROMPT_IFACE: &str = "org.freedesktop.Secret.Prompt";

    fn attrs(account: &str) -> Value {
        Value::Array(
            "{ss}".into(),
            vec![
                Value::Entry(Box::new(Value::str("service")), Box::new(Value::str("ModelDive"))),
                Value::Entry(Box::new(Value::str("account")), Box::new(Value::str(account))),
            ],
        )
    }

    fn resolve_prompt(bus: &mut SessionBus, prompt_path: &str) -> Option<Value> {
        if prompt_path == "/" || prompt_path.is_empty() {
            return None;
        }
        let rule = format!("type='signal',interface='{PROMPT_IFACE}',member='Completed',path='{prompt_path}'");
        bus.add_match(&rule);
        bus.call(Message::call(DEST, prompt_path, PROMPT_IFACE, "Prompt", vec![Value::str("")]))?;
        let sig = bus.wait_signal(Duration::from_secs(30), |m| {
            m.path.as_deref() == Some(prompt_path)
                && m.interface.as_deref() == Some(PROMPT_IFACE)
                && m.member.as_deref() == Some("Completed")
        })?;
        let dismissed = sig.body.first().and_then(Value::as_bool).unwrap_or(true);
        if dismissed {
            return None;
        }
        sig.body.get(1).cloned()
    }

    fn open_session(bus: &mut SessionBus) -> Option<String> {
        let reply = bus.call(Message::call(
            DEST,
            SERVICE_PATH,
            SERVICE_IFACE,
            "OpenSession",
            vec![Value::str("plain"), Value::variant(Value::str(""))],
        ))?;
        reply.body.get(1)?.as_str().map(str::to_string)
    }

    fn close_session(bus: &mut SessionBus, session: &str) {
        let _ = bus.call(Message::call(DEST, session, SESSION_IFACE, "Close", vec![]));
    }

    fn unlock_paths(bus: &mut SessionBus, paths: Vec<String>) -> Vec<String> {
        if paths.is_empty() {
            return Vec::new();
        }
        let arr = Value::Array("o".into(), paths.into_iter().map(Value::path).collect());
        let Some(reply) = bus.call(Message::call(DEST, SERVICE_PATH, SERVICE_IFACE, "Unlock", vec![arr])) else {
            return Vec::new();
        };
        let mut unlocked = Vec::new();
        if let Some(Value::Array(_, items)) = reply.body.first() {
            for it in items {
                if let Some(p) = it.as_str() {
                    unlocked.push(p.to_string());
                }
            }
        }
        if let Some(prompt) = reply.body.get(1).and_then(Value::as_str) {
            if prompt != "/" && !prompt.is_empty() {
                if let Some(val) = resolve_prompt(bus, prompt) {
                    let inner = match val {
                        Value::Variant(v) => *v,
                        v => v,
                    };
                    if let Value::Array(_, items) = inner {
                        for it in items {
                            if let Some(p) = it.as_str() {
                                unlocked.push(p.to_string());
                            }
                        }
                    }
                }
            }
        }
        unlocked
    }

    fn search_items(bus: &mut SessionBus, account: &str) -> Option<(Vec<String>, Vec<String>)> {
        let reply = bus.call(Message::call(DEST, SERVICE_PATH, SERVICE_IFACE, "SearchItems", vec![attrs(account)]))?;
        let extract = |v: Option<&Value>| -> Vec<String> {
            match v {
                Some(Value::Array(_, items)) => items.iter().filter_map(Value::as_str).map(str::to_string).collect(),
                _ => Vec::new(),
            }
        };
        Some((extract(reply.body.first()), extract(reply.body.get(1))))
    }

    /// `Ok(Some(v))` = found in Secret Service, `Ok(None)` = Secret Service reachable but item absent,
    /// `Err(())` = Secret Service unavailable.
    fn dbus_get(account: &str) -> Result<Option<String>, ()> {
        let mut bus = SessionBus::connect(Some(Duration::from_secs(3))).ok_or(())?;
        let session = open_session(&mut bus).ok_or(())?;
        let res = (|| -> Result<Option<String>, ()> {
            let (mut unlocked, locked) = search_items(&mut bus, account).ok_or(())?;
            if unlocked.is_empty() && !locked.is_empty() {
                unlocked = unlock_paths(&mut bus, locked);
            }
            let Some(item) = unlocked.into_iter().next() else {
                return Ok(None);
            };
            let reply = bus
                .call(Message::call(
                    DEST,
                    SERVICE_PATH,
                    SERVICE_IFACE,
                    "GetSecrets",
                    vec![Value::Array("o".into(), vec![Value::path(&item)]), Value::path(&session)],
                ))
                .ok_or(())?;
            let Some(Value::Array(_, entries)) = reply.body.first() else {
                return Ok(None);
            };
            for entry in entries {
                if let Value::Entry(_, secret_val) = entry {
                    if let Value::Struct(fields) = secret_val.as_ref() {
                        if let Some(bytes) = fields.get(2).and_then(Value::as_bytes) {
                            let s = String::from_utf8(bytes).ok().filter(|s| !s.is_empty());
                            return Ok(s);
                        }
                    }
                }
            }
            Ok(None)
        })();
        close_session(&mut bus, &session);
        res
    }

    /// `Ok(true/false)` = Secret Service handled the request; `Err(())` = Secret Service unavailable.
    fn dbus_set(account: &str, value: &str) -> Result<bool, ()> {
        let mut bus = SessionBus::connect(Some(Duration::from_secs(3))).ok_or(())?;
        let session = open_session(&mut bus).ok_or(())?;
        let res = (|| -> Result<bool, ()> {
            if value.is_empty() {
                let (mut unlocked, locked) = search_items(&mut bus, account).ok_or(())?;
                if !locked.is_empty() {
                    unlocked.extend(unlock_paths(&mut bus, locked));
                }
                for item in unlocked {
                    if let Some(reply) = bus.call(Message::call(DEST, &item, ITEM_IFACE, "Delete", vec![])) {
                        if let Some(prompt) = reply.body.first().and_then(Value::as_str) {
                            if prompt != "/" && !prompt.is_empty() {
                                let _ = resolve_prompt(&mut bus, prompt);
                            }
                        }
                    }
                }
                return Ok(true);
            }
            let alias = bus
                .call(Message::call(DEST, SERVICE_PATH, SERVICE_IFACE, "ReadAlias", vec![Value::str("default")]))
                .and_then(|r| r.body.first().and_then(Value::as_str).map(str::to_string))
                .filter(|p| p != "/" && !p.is_empty())
                .unwrap_or_else(|| "/org/freedesktop/secrets/aliases/default".to_string());
            let _ = unlock_paths(&mut bus, vec![alias.clone()]);
            let props = Value::Array(
                "{sv}".into(),
                vec![
                    Value::Entry(
                        Box::new(Value::str("org.freedesktop.Secret.Item.Label")),
                        Box::new(Value::variant(Value::str(format!("ModelDive ({account})")))),
                    ),
                    Value::Entry(
                        Box::new(Value::str("org.freedesktop.Secret.Item.Attributes")),
                        Box::new(Value::variant(attrs(account))),
                    ),
                ],
            );
            let secret = Value::Struct(vec![
                Value::path(&session),
                Value::Array("y".into(), vec![]),
                Value::Array("y".into(), value.as_bytes().iter().copied().map(Value::Byte).collect()),
                Value::str("text/plain; charset=utf8"),
            ]);
            let reply = bus
                .call(Message::call(
                    DEST,
                    &alias,
                    COLLECTION_IFACE,
                    "CreateItem",
                    vec![props, secret, Value::Bool(true)],
                ))
                .ok_or(())?;
            let item = reply.body.first().and_then(Value::as_str).unwrap_or("/");
            let prompt = reply.body.get(1).and_then(Value::as_str).unwrap_or("/");
            if item != "/" && !item.is_empty() {
                return Ok(true);
            }
            if prompt != "/" && !prompt.is_empty() {
                return Ok(resolve_prompt(&mut bus, prompt).is_some());
            }
            Ok(false)
        })();
        close_session(&mut bus, &session);
        res
    }

    fn secret_tool_get(account: &str) -> Result<Option<String>, ()> {
        let out = Command::new("secret-tool")
            .args(["lookup", "service", "ModelDive", "account", account])
            .stdin(Stdio::null())
            .output()
            .map_err(|_| ())?;
        if out.status.success() {
            let s = String::from_utf8(out.stdout).ok().map(|s| s.trim_end_matches(&['\r', '\n'][..]).to_string());
            return Ok(s.filter(|s| !s.is_empty()));
        }
        // Exit code 1 means item not found (service is working); other errors mean unavailable.
        if out.status.code() == Some(1) {
            return Ok(None);
        }
        Err(())
    }

    fn secret_tool_set(account: &str, value: &str) -> Result<bool, ()> {
        if value.is_empty() {
            let status = Command::new("secret-tool")
                .args(["clear", "service", "ModelDive", "account", account])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map_err(|_| ())?;
            return Ok(status.success());
        }
        let label = format!("ModelDive ({account})");
        let mut child = Command::new("secret-tool")
            .args(["store", "--label", &label, "service", "ModelDive", "account", account])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| ())?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(value.as_bytes());
        }
        let status = child.wait().map_err(|_| ())?;
        Ok(status.success())
    }

    pub fn get(account: &str) -> Option<String> {
        match dbus_get(account) {
            Ok(Some(v)) => return Some(v),
            Ok(None) => return super::file::get(account),
            Err(()) => {}
        }
        if let Ok(v) = secret_tool_get(account) {
            if v.is_some() {
                return v;
            }
        }
        super::file::get(account)
    }

    pub fn set(account: &str, value: &str) -> bool {
        if let Ok(ok) = dbus_set(account, value) {
            if ok {
                // Remove any legacy fallback file if Secret Service succeeded.
                let _ = super::file::set(account, "");
                return true;
            }
        }
        if let Ok(ok) = secret_tool_set(account, value) {
            if ok {
                let _ = super::file::set(account, "");
                return true;
            }
        }
        super::file::set(account, value)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_account_avoids_punctuation_collisions() {
        let a = hex_account("assistant:Anthropic");
        let b = hex_account("assistant_Anthropic");
        let c = hex_account("assistant/Anthropic");
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert!(a.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '_'));
    }

    #[test]
    fn file_fallback_refuses_cwd_and_relative_paths() {
        assert!(file::path_in(None, "tok").is_none());
        assert!(file::path_in(Some(std::path::PathBuf::from("")), "tok").is_none());
        assert!(file::path_in(Some(std::path::PathBuf::from(".modeldive/secrets")), "tok").is_none());
        #[cfg(unix)]
        assert!(file::path_in(Some(std::path::PathBuf::from("/tmp/secrets")), "tok").is_some());
    }
}
