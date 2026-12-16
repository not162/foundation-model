use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{header, HeaderMap, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env,
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Instant,
};
use tower_http::{cors::CorsLayer, limit::RequestBodyLimitLayer, trace::TraceLayer};

#[derive(Clone)]
struct AppState {
    http: Client,
    python_api_url: String,
    checkpoint_path: Option<String>,
    checkpoint_sha256: Option<String>,
    checkpoint_approved: bool,
    api_key: Option<String>,
    request_window: Arc<Mutex<(Instant, usize)>>,
    pii_email: Arc<Regex>,
    pii_phone: Arc<Regex>,
    pii_secret: Arc<Regex>,
}

fn regex_pattern(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid privacy regex")
}

fn checkpoint_is_verified(state: &AppState) -> bool {
    if !state.checkpoint_approved {
        return false;
    }
    let (Some(path), Some(expected)) = (
        state.checkpoint_path.as_deref(),
        state.checkpoint_sha256.as_deref(),
    ) else {
        return false;
    };
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let actual = hex::encode(Sha256::digest(bytes));
    actual.eq_ignore_ascii_case(expected)
}

fn redact(text: &str, state: &AppState) -> String {
    let text = state.pii_email.replace_all(text, "[REDACTED]").into_owned();
    let text = state
        .pii_phone
        .replace_all(&text, "[REDACTED]")
        .into_owned();
    state
        .pii_secret
        .replace_all(&text, "[REDACTED]")
        .into_owned()
}

async fn require_api_key(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    request: axum::extract::Request,
    next: Next,
) -> Response {
    let supplied = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let authorized = state
        .api_key
        .as_deref()
        .zip(supplied.as_deref())
        .is_some_and(|(required, supplied)| supplied == required);
    if state.api_key.is_none() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    if !authorized {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    drop(headers);
    drop(supplied);
    {
        let now = Instant::now();
        let Ok(mut window) = state.request_window.lock() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        if now.duration_since(window.0).as_secs() >= 60 {
            *window = (now, 0);
        }
        window.1 += 1;
        if window.1 > 120 {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
    }
    next.run(request).await
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let approved = checkpoint_is_verified(&state);
    if approved {
        Json(json!({
            "status": "ok",
            "embedding_dimension": 765,
            "pretrained_model_used": false,
            "checkpoint_verified": true
        }))
        .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "degraded",
                "error": "no_valid_approved_checkpoint",
                "pretrained_model_used": false
            })),
        )
            .into_response()
    }
}

async fn proxy(
    state: &AppState,
    method: reqwest::Method,
    path: &str,
    body: Option<Bytes>,
) -> Response {
    if !checkpoint_is_verified(state) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": "no_valid_approved_checkpoint",
                "message": "Inference is disabled until an approved local checkpoint is verified."
            })),
        )
            .into_response();
    }
    let mut request = state
        .http
        .request(method, format!("{}{}", state.python_api_url, path));
    if let Some(body) = body {
        request = request
            .header(header::CONTENT_TYPE, "application/json")
            .body(body);
    }
    match request.send().await {
        Ok(response) => {
            let status =
                StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            match response.bytes().await {
                Ok(bytes) => (status, bytes).into_response(),
                Err(_) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({"error": "python_backend_read_failed"})),
                )
                    .into_response(),
            }
        }
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": "python_backend_unavailable"})),
        )
            .into_response(),
    }
}

async fn embeddings(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "invalid_json"})),
            )
                .into_response();
        }
    };
    let mut value = value;
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        let redacted = redact(text, &state);
        value["text"] = Value::String(redacted);
    } else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": "text_required"})),
        )
            .into_response();
    }
    let body = Bytes::from(serde_json::to_vec(&value).unwrap_or_default());
    proxy(&state, reqwest::Method::POST, "/v1/embeddings", Some(body)).await
}

async fn records(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let mut value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "invalid_json"})),
            )
                .into_response();
        }
    };
    if let Some(text) = value.get("text").and_then(Value::as_str) {
        value["text"] = Value::String(redact(text, &state));
    } else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": "text_required"})),
        )
            .into_response();
    }
    proxy(
        &state,
        reqwest::Method::POST,
        "/v1/records",
        Some(Bytes::from(serde_json::to_vec(&value).unwrap_or_default())),
    )
    .await
}

async fn search(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let mut value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "invalid_json"})),
            )
                .into_response();
        }
    };
    if let Some(query) = value.get("query").and_then(Value::as_str) {
        value["query"] = Value::String(redact(query, &state));
    } else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": "query_required"})),
        )
            .into_response();
    }
    proxy(
        &state,
        reqwest::Method::POST,
        "/v1/search",
        Some(Bytes::from(serde_json::to_vec(&value).unwrap_or_default())),
    )
    .await
}

async fn generate(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error": "invalid_json"})),
            )
                .into_response();
        }
    };
    let mut value = value;
    if let Some(prompt) = value.get("prompt").and_then(Value::as_str) {
        value["prompt"] = Value::String(redact(prompt, &state));
    } else {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error": "prompt_required"})),
        )
            .into_response();
    }
    proxy(
        &state,
        reqwest::Method::POST,
        "/v1/generate",
        Some(Bytes::from(serde_json::to_vec(&value).unwrap_or_default())),
    )
    .await
}

async fn get_record(State(state): State<Arc<AppState>>, Path(record_id): Path<String>) -> Response {
    proxy(
        &state,
        reqwest::Method::GET,
        &format!("/v1/records/{}", record_id),
        None,
    )
    .await
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "foundation_model_api=info,tower_http=info".into()),
        )
        .json()
        .init();

    let state = Arc::new(AppState {
        http: Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("reqwest client"),
        python_api_url: env::var("PYTHON_API_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8000".to_string())
            .trim_end_matches('/')
            .to_string(),
        checkpoint_path: env::var("FOUNDATION_CHECKPOINT").ok(),
        checkpoint_sha256: env::var("FOUNDATION_CHECKPOINT_SHA256").ok(),
        checkpoint_approved: env::var("FOUNDATION_CHECKPOINT_APPROVED")
            .map(|value| value.eq_ignore_ascii_case("true"))
            .unwrap_or(false),
        api_key: env::var("RUST_API_KEY").ok(),
        request_window: Arc::new(Mutex::new((Instant::now(), 0))),
        pii_email: Arc::new(regex_pattern(
            r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        )),
        pii_phone: Arc::new(regex_pattern(r"\b(?:\+62|62|0)8\d{8,12}\b")),
        pii_secret: Arc::new(regex_pattern(
            r"(?i)\b(?:api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+",
        )),
    });

    let protected = Router::new()
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/records", post(records))
        .route("/v1/records/{record_id}", get(get_record))
        .route("/v1/search", post(search))
        .route("/v1/generate", post(generate))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ))
        .with_state(state.clone());
    let public_health = Router::new()
        .route("/health", get(health))
        .with_state(state.clone());

    let cors = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            header::HeaderName::from_static("x-api-key"),
        ])
        .allow_origin(tower_http::cors::Any);

    let app = public_health
        .merge(protected)
        .layer(RequestBodyLimitLayer::new(256 * 1024))
        .layer(cors)
        .layer(TraceLayer::new_for_http());

    let port = env::var("PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(8080);
    let address = SocketAddr::from(([0, 0, 0, 0], port));
    tracing::info!(%address, "starting Rust foundation model API gateway");
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .expect("bind TCP listener");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("serve");
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> AppState {
        AppState {
            http: Client::new(),
            python_api_url: "http://127.0.0.1:8000".to_string(),
            checkpoint_path: None,
            checkpoint_sha256: None,
            checkpoint_approved: false,
            api_key: None,
            request_window: Arc::new(Mutex::new((Instant::now(), 0))),
            pii_email: Arc::new(regex_pattern(
                r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
            )),
            pii_phone: Arc::new(regex_pattern(r"\b(?:\+62|62|0)8\d{8,12}\b")),
            pii_secret: Arc::new(regex_pattern(
                r"(?i)\b(?:api[_-]?key|token|secret|password)\b\s*[:=]\s*\S+",
            )),
        }
    }

    #[test]
    fn redaction_removes_email_phone_and_secret() {
        let state = test_state();
        let result = redact(
            "email a@example.com phone 081234567890 password=secret",
            &state,
        );
        assert!(!result.contains("a@example.com"));
        assert!(!result.contains("081234567890"));
        assert!(!result.contains("password=secret"));
    }

    #[test]
    fn unapproved_checkpoint_is_not_verified() {
        let state = test_state();
        assert!(!checkpoint_is_verified(&state));
    }
}
