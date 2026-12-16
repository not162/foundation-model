FROM rust:1.85 AS builder
WORKDIR /app
COPY rust-api/Cargo.toml rust-api/Cargo.lock* rust-api/
COPY rust-api/src rust-api/src
RUN cargo install --path rust-api --root /out

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /out/bin/foundation-model-api /usr/local/bin/foundation-model-api
ENV RUST_LOG=foundation_model_api=info,tower_http=info
EXPOSE 8080
CMD ["foundation-model-api"]
