//! The OpenAPI 3.1 document of the API, generated from the catalog: one `POST /v1/call/{name}`
//! operation per capability (its input and output schemas), plus the fixed routes.

use modeldive_core::{obj, Json};

use super::Capability;

fn error_schema() -> Json {
    obj! { "type" => "object", "properties" => obj! { "error" => obj! { "type" => "object", "properties" => obj! { "code" => obj! { "type" => "string" }, "message" => obj! { "type" => "string" } }, "required" => vec!["code", "message"] } } }
}

fn errors() -> Json {
    let e = obj! { "description" => "A typed error.", "content" => obj! { "application/json" => obj! { "schema" => obj! { "$ref" => "#/components/schemas/Error" } } } };
    obj! { "400" => e.clone(), "401" => e.clone(), "404" => e.clone(), "409" => e.clone(), "429" => e.clone(), "500" => e }
}

fn get(summary: &str, description: &str, params: Vec<Json>) -> Json {
    obj! { "get" => obj! { "summary" => summary, "description" => description, "parameters" => Json::Array(params), "responses" => { let mut r = errors(); r.insert("200", obj! { "description" => "OK", "content" => obj! { "application/json" => obj! { "schema" => obj! { "type" => "object" } } } }); r } } }
}

fn param(name: &str, place: &str, ty: &str, description: &str) -> Json {
    obj! { "name" => name, "in" => place, "required" => place == "path", "description" => description, "schema" => obj! { "type" => ty } }
}

pub fn document(caps: &[Capability], port: u16) -> Json {
    let mut paths = Json::object();
    for c in caps {
        let mut responses = errors();
        responses.insert("200", obj! { "description" => "The result.", "content" => obj! { "application/json" => obj! { "schema" => c.output.clone() }, "text/event-stream" => obj! { "schema" => obj! { "type" => "string", "description" => "With Accept: text/event-stream: progress, partial, token events, then result." } } } });
        if c.long {
            responses.insert("202", obj! { "description" => "With ?wait=0: the task started.", "content" => obj! { "application/json" => obj! { "schema" => obj! { "type" => "object", "properties" => obj! { "task" => obj! { "type" => "string" }, "events" => obj! { "type" => "string" } } } } } });
        }
        let mut params = Vec::new();
        if c.long {
            params.push(param("wait", "query", "string", "0: return 202 with the task at once."));
            params.push(param("timeout", "query", "integer", "Seconds to wait (default 600)."));
        }
        let op = obj! {
            "operationId" => c.tool_name(),
            "summary" => c.title.clone(),
            "description" => c.description.clone(),
            "tags" => vec![c.name.split('.').next().unwrap_or("app").to_string()],
            "parameters" => Json::Array(params),
            "requestBody" => obj! { "required" => false, "content" => obj! { "application/json" => obj! { "schema" => c.input_schema() } } },
            "responses" => responses,
            "x-long-running" => c.long, "x-read-only" => c.read_only, "x-kinds" => c.kinds.iter().map(|k| k.to_string()).collect::<Vec<_>>(), "x-capability" => c.name.clone(), "x-version" => c.version,
        };
        paths.insert(format!("/v1/call/{}", c.name), obj! { "post" => op });
    }
    paths.insert("/v1/capabilities", get("The catalog", "Every capability with schemas; ?applies=1 lists only those for the open model.", vec![param("applies", "query", "string", "1 to filter")]));
    paths.insert("/v1/jobs", get("Jobs and tasks", "App jobs and API tasks with progress.", vec![]));
    let mut job = get("A task", "One task with its result once done.", vec![param("id", "path", "string", "t12")]);
    job.insert("delete", obj! { "summary" => "Cancel a task or job", "parameters" => Json::Array(vec![param("id", "path", "string", "t12 or an app job id")]), "responses" => { let mut r = errors(); r.insert("200", obj! { "description" => "Cancelled." }); r } });
    paths.insert("/v1/jobs/{id}", job);
    paths.insert("/v1/jobs/{id}/events", obj! { "get" => obj! { "summary" => "Task events (SSE)", "description" => "Server-sent events: progress, partial, token, done, then result or error. ?after=N (or Last-Event-ID) resumes.", "parameters" => Json::Array(vec![param("id", "path", "string", "t12"), param("after", "query", "integer", "Last event id seen")]), "responses" => obj! { "200" => obj! { "description" => "An event stream.", "content" => obj! { "text/event-stream" => obj! { "schema" => obj! { "type" => "string" } } } } } } });
    paths.insert("/v1/snapshot/{view}.png", obj! { "get" => obj! { "summary" => "A picture of a view", "parameters" => Json::Array(vec![param("view", "path", "string", "View name"), param("width", "query", "integer", ""), param("height", "query", "integer", ""), param("scale", "query", "integer", "1 or 2"), param("theme", "query", "string", "light or dark"), param("language", "query", "string", "en, ar, …"), param("settle_ms", "query", "integer", "")]), "responses" => obj! { "200" => obj! { "description" => "PNG", "content" => obj! { "image/png" => obj! { "schema" => obj! { "type" => "string", "contentMediaType" => "image/png" } } } } } } });
    paths.insert("/v1/models/current", get("The open model", "As model.current.", vec![]));
    paths.insert("/v1/results", get("Stored results", "As results.list.", vec![param("kind", "query", "string", ""), param("limit", "query", "integer", "")]));
    paths.insert("/v1/results/{id}", get("One result", "As results.get.", vec![param("id", "path", "string", "")]));
    paths.insert("/v1/workspace", get("The Workspace", "As workspace.get.", vec![]));
    paths.insert("/v1/views", get("The views", "As views.list.", vec![]));
    paths.insert("/v1/log", get("Audit log", "The latest calls: who, what, status, time.", vec![]));
    obj! {
        "openapi" => "3.1.0",
        "info" => obj! { "title" => "ModelDive API", "version" => format!("{}.{}", super::VERSION, env!("CARGO_PKG_VERSION")), "description" => "Every feature of the ModelDive app as a typed call. Local only; send Authorization: Bearer <token>." },
        "servers" => Json::Array(vec![obj! { "url" => format!("http://127.0.0.1:{port}") }]),
        "security" => Json::Array(vec![obj! { "bearer" => Json::Array(Vec::new()) }]),
        "paths" => paths,
        "components" => obj! { "securitySchemes" => obj! { "bearer" => obj! { "type" => "http", "scheme" => "bearer" } }, "schemas" => obj! { "Error" => error_schema() } },
    }
}
