//! `tokens.*`: client-token management through the catalog (scope admin; `scopes::base`).

use modeldive_core::{obj, Json};

use super::clients::Clients;
use super::owner::Outcome;
use super::spec::{array_of, t, ActionSpec};
use super::{scopes, CallError, Capability, Value, VERSION};
use crate::Studio;

fn specs() -> Vec<ActionSpec> {
    let client = t("object", "A client: id, name, scopes, created, expires, last_used (seconds since 1970), revoked, rate_per_minute, approved capabilities, builtin.");
    vec![
        ActionSpec::new("tokens.list", "List client tokens", "The client tokens (never the tokens themselves, which are kept hashed): name, scopes, expiry, last use, revoked or not.").read_only().returns("clients", array_of(client.clone(), "")),
        ActionSpec::new("tokens.create", "Make a client token", "Make a named client token with scopes (read, run, modify, files, network, admin), an optional expiry in days and a rate limit. The token is in the result once and never again.")
            .str("name", "A name for the client (1 to 80 characters).").req()
            .list("scopes", "Scopes: any of read, run, modify, files, network, admin (default read, run).")
            .num("expires_days", "Expire after this many days (default never).").range(0.001, 3650.0)
            .int("rate_per_minute", "Calls per minute allowed (default 600).").range(1.0, 100000.0)
            .returns("client", client.clone()).returns("token", t("string", "The bearer token (shown once).")),
        ActionSpec::new("tokens.rename", "Rename a client token", "Give a client token a new name.").str("id", "The client id (c…).").req().str("name", "The new name.").req().returns("client", client.clone()),
        ActionSpec::new("tokens.scopes", "Change a token's scopes", "Replace a client token's scopes.").str("id", "The client id.").req().list("scopes", "The new scopes.").req().returns("client", client.clone()),
        ActionSpec::new("tokens.revoke", "Revoke a client token", "Revoke a client token: it stops working at once.").str("id", "The client id.").req().returns("client", client),
    ]
}

pub fn capabilities() -> Vec<Capability> {
    specs()
        .into_iter()
        .map(|a| Capability { name: a.name.to_string(), version: VERSION, title: a.label.to_string(), description: a.description.to_string(), output: super::spec::object(&a.result), params: a.params, long: false, read_only: a.read_only, open_world: false, writes: false, needs_model: false, model_optional: false, kinds: Vec::new(), view: None })
        .collect()
}

fn store(st: &mut Studio) -> std::sync::Arc<Clients> {
    if st.headless && st.ctx.clients.is_none() {
        st.ctx.clients = Some(std::sync::Arc::new(Clients::load(&st.ctx.settings.api_token())));
    }
    st.ensure_clients();
    st.ctx.clients.clone().unwrap_or_else(|| std::sync::Arc::new(Clients::memory("")))
}

fn scope_list(args: &Json, default: Option<Vec<scopes::Scope>>) -> Result<Vec<scopes::Scope>, CallError> {
    match args.get("scopes") {
        Some(Json::Array(a)) => {
            let mut names = Vec::with_capacity(a.len());
            for item in a {
                let s = item.as_str().ok_or_else(|| CallError::bad("each scope must be a string"))?;
                names.push(s);
            }
            scopes::parse_list(&names.join(",")).map_err(CallError::bad)
        }
        Some(Json::Str(s)) => scopes::parse_list(&s.replace(['\r', '\n'], ",")).map_err(CallError::bad),
        None | Some(Json::Null) => default.ok_or_else(|| CallError::bad("scopes is missing")),
        Some(_) => Err(CallError::bad("scopes must be a list of scope names or a comma-separated string")),
    }
}

fn s(args: &Json, k: &str) -> String {
    args.get(k).and_then(Json::as_str).unwrap_or("").to_string()
}

pub fn call(st: &mut Studio, name: &str, args: &Json) -> Option<Result<Outcome, CallError>> {
    if !name.starts_with("tokens.") {
        return None;
    }
    let cs = store(st);
    let done = |j: Json| Ok(Outcome::Done(Value::json(j)));
    Some(match name {
        "tokens.list" => done(obj! { "clients" => Json::Array(cs.list().iter().map(|c| c.to_json()).collect()) }),
        "tokens.create" => (|| {
            let sc = scope_list(args, Some(vec![scopes::Scope::Read, scopes::Scope::Run]))?;
            let days = args.get("expires_days").and_then(Json::as_f64);
            let rate = args.get("rate_per_minute").and_then(Json::as_i64).map(|v| v.clamp(1, 100_000) as u32);
            let (c, token) = cs.create(&s(args, "name"), sc, days, rate).map_err(CallError::bad)?;
            done(obj! { "client" => c.to_json(), "token" => token })
        })(),
        "tokens.rename" => cs.rename(&s(args, "id"), &s(args, "name")).map_err(CallError::bad).and_then(|c| done(obj! { "client" => c.to_json() })),
        "tokens.scopes" => scope_list(args, None).and_then(|sc| cs.set_scopes(&s(args, "id"), sc).map_err(CallError::bad)).and_then(|c| done(obj! { "client" => c.to_json() })),
        "tokens.revoke" => cs.revoke(&s(args, "id")).map_err(CallError::bad).and_then(|c| done(obj! { "client" => c.to_json() })),
        _ => Err(CallError::new("not_found", format!("no capability named {name}"))),
    })
}
