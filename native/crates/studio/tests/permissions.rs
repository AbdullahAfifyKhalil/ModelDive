//! What an API or MCP client gets is what its scopes cover: the headset pairing code, the actions
//! that open the app to others, calls a view makes on a client's behalf, and files.
//! Its own process: it needs a private settings folder and headset mode on.

use std::time::{Duration, Instant};

use modeldive_core::{obj, Json};
use modeldive_studio::catalog::clients::Caller;
use modeldive_studio::catalog::confirm::Gate;
use modeldive_studio::catalog::owner::Handle;
use modeldive_studio::catalog::scopes::{Scope, ADMIN_ACTIONS};
use modeldive_studio::catalog::{headless, CallError};
use modeldive_studio::mcp::resources;

fn client(scopes: &[Scope]) -> Caller {
    Caller { id: "c1".into(), name: "test client".into(), scopes: scopes.to_vec(), trusted: false }
}

fn as_client(h: &Handle, who: &Caller, name: &str, args: Json) -> Result<Json, CallError> {
    h.call_wait_checked(name, args, "http:test", Some(who.clone()), &Gate::default(), Duration::from_secs(120), &mut |_, _| true).map(|v| v.json)
}

fn as_app(h: &Handle, name: &str, args: Json) -> Json {
    h.call_wait(name, args, "test", Duration::from_secs(120), &mut |_, _| true).unwrap_or_else(|e| panic!("{name}: {} {}", e.code, e.message)).json
}

fn read_resource(h: &Handle, who: &Caller, uri: &str) -> Result<Json, CallError> {
    resources::read(&resources::Reader { handle: h, gate: &Gate::default(), caller: Some(who.clone()) }, uri)
}

#[test]
fn clients_get_what_their_scopes_cover() {
    let dir = std::env::temp_dir().join(format!("modeldive-permissions-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (k, v) in [("MODELDIVE_XR", "1"), ("MODELDIVE_XR_LAN", "0"), ("MODELDIVE_XR_LOCAL_PORT", "0"), ("MODELDIVE_ADB", "0"), ("MODELDIVE_OFFLINE", "1")] {
        std::env::set_var(k, v);
    }
    std::env::set_var("MODELDIVE_SETTINGS_DIR", dir.join("settings"));
    let owner = headless::spawn(None, false).expect("owner");
    let h = &owner.handle;
    as_app(h, "model.open", obj! { "path" => concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny_lm") });

    pairing_code(h);
    admin_actions(h);
    calls_on_behalf(h, &dir);
    files(h, &dir);
    let _ = std::fs::remove_dir_all(&dir);
}

fn pairing_code(h: &Handle) {
    let end = Instant::now() + Duration::from_secs(20);
    let code = loop {
        // The app itself and the command line (no client) see it.
        let r = as_app(h, "view.headset.status", Json::object());
        if let Some(c) = r.at(&["data", "running", "pair_code"]).and_then(Json::as_str) {
            break c.to_string();
        }
        assert!(Instant::now() < end, "headset mode did not start: {}", r.to_pretty());
        std::thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(code.len(), 6);

    let reader = client(&[Scope::Read]);
    let partial = client(&[Scope::Read, Scope::Run, Scope::Files, Scope::Network]);
    let full = client(&[Scope::Read, Scope::Run, Scope::Modify]);
    let status = as_client(h, &full, "view.headset.status", Json::object()).unwrap();
    assert_eq!(status.at(&["data", "running", "pair_code"]).and_then(Json::as_str), Some(code.as_str()), "pairing gives modify and run, which this client has");

    as_app(h, "views.open", obj! { "view" => "Headset" });
    for who in [&reader, &partial] {
        let status = as_client(h, who, "view.headset.status", Json::object()).unwrap();
        assert!(status.at(&["data", "running", "local_port"]).is_some(), "the rest is still there");
        let mut seen = vec![("status", status.to_compact())];
        seen.push(("views.context", as_client(h, who, "views.context", obj! { "view" => "Headset" }).unwrap().to_compact()));
        seen.push(("views.explain", as_client(h, who, "views.explain", obj! { "view" => "Headset" }).unwrap().to_compact()));
        seen.push(("resource", read_resource(h, who, "modeldive://view/headset/context").unwrap().to_compact()));
        for (what, text) in seen {
            assert!(!text.contains(&code) && !text.contains("#pair="), "{what} gives the pairing code away: {text}");
        }
    }
    // The picture has dots and a plain link where the code and the pairing QR are.
    let shot = |who: &Caller| h.call_wait_checked("snapshot.view", obj! { "view" => "Headset" }, "http:test", Some(who.clone()), &Gate::default(), Duration::from_secs(60), &mut |_, _| true).unwrap().png.unwrap();
    assert!(shot(&reader) != shot(&full), "a read-only client's picture shows the code");
    // Resources are calls: they need the scope the call needs.
    let e = read_resource(h, &client(&[Scope::Run]), "modeldive://view/headset/context").unwrap_err();
    assert_eq!(e.code, "forbidden");
}

fn admin_actions(h: &Handle) {
    let most = client(&[Scope::Read, Scope::Run, Scope::Modify, Scope::Files, Scope::Network]);
    for a in ADMIN_ACTIONS {
        let args = match *a {
            "view.settings.reset" => Json::object(),
            "view.headset.revoke" => obj! { "device" => "c0" },
            _ => obj! { "on" => true },
        };
        let e = as_client(h, &most, a, args).expect_err(a);
        assert!(e.code == "forbidden" && e.message.contains("admin"), "{a}: {} {}", e.code, e.message);
    }
    let mut all = most.clone();
    all.scopes.push(Scope::Admin);
    as_client(h, &all, "view.serve.keyless", obj! { "on" => false }).unwrap();
}

/// Watch mode calls an action again and again; for a client it may only be one the client may call.
fn calls_on_behalf(h: &Handle, dir: &std::path::Path) {
    let watched = dir.join("watched.txt");
    std::fs::write(&watched, "x").unwrap();
    let start = || obj! { "path" => watched.display().to_string(), "view" => "Serve", "action" => "keyless", "args" => obj! { "on" => false } };
    let first_run = || {
        let end = Instant::now() + Duration::from_secs(20);
        let run = loop {
            let d = h.call_wait("view.watch_mode.stop", Json::object(), "test", Duration::from_secs(20), &mut |_, _| true).unwrap().json;
            if let Some(r) = d.at(&["data", "runs"]).and_then(Json::as_array).and_then(|a| a.first().cloned()) {
                break r;
            }
            assert!(Instant::now() < end, "the action was not run: {}", d.to_pretty());
            std::thread::sleep(Duration::from_millis(100));
        };
        (run.get("ok").and_then(Json::as_bool) == Some(true), run.to_compact())
    };
    let who = client(&[Scope::Read, Scope::Run, Scope::Modify]);
    as_client(h, &who, "view.watch_mode.start", start()).unwrap();
    let (ok, said) = first_run();
    assert!(!ok && said.contains("admin"), "{said}");
    // Started in the app it runs, as before.
    as_app(h, "view.watch_mode.start", start());
    let (ok, said) = first_run();
    assert!(ok, "{said}");
}

fn files(h: &Handle, dir: &std::path::Path) {
    let no_files = client(&[Scope::Read, Scope::Run, Scope::Modify]);
    let with_files = client(&[Scope::Read, Scope::Run, Scope::Modify, Scope::Files]);
    modeldive_studio::xr::rooms::save("Office", &obj! { "models" => Json::Array(Vec::new()) }).unwrap();
    // Listing needs no files scope; exporting does.
    as_client(h, &no_files, "view.headset.rooms", obj! { "op" => "list" }).unwrap();
    for (name, file, extra) in [("view.headset.rooms", "room.json", obj! { "op" => "export", "name" => "Office" }), ("view.trust.report", "report.html", Json::object())] {
        let path = dir.join(file);
        let mut args = extra;
        args.insert("file", path.display().to_string());
        assert_eq!(as_client(h, &no_files, name, args.clone()).expect_err(name).code, "forbidden", "{name}");
        assert!(!path.exists());
        as_client(h, &with_files, name, args.clone()).unwrap_or_else(|e| panic!("{name}: {}", e.message));
        assert!(path.exists(), "{name}");
        std::fs::write(&path, "precious").unwrap();
        let again = as_client(h, &with_files, name, args.clone());
        assert!(again.is_err(), "{name} says so when a file is in the way: {again:?}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "precious", "{name}");
        args.insert("overwrite", true);
        as_client(h, &with_files, name, args).unwrap();
        assert_ne!(std::fs::read_to_string(&path).unwrap(), "precious", "{name}");
    }
}
