# Rust pipeline binary. Run via docker-compose with the postgres service,
# e.g.:
#   docker compose run --rm pipeline --embed --model Qwen3-Embedding-8B
FROM rust:slim AS build
WORKDIR /src
COPY rust ./rust
RUN cargo build --release --manifest-path rust/Cargo.toml

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/rust/target/release/pipeline /usr/local/bin/pipeline
COPY --from=build /src/rust/target/release/fastsplit /usr/local/bin/fastsplit
ENV DL_PATH=/data/pdfs/arxiv
VOLUME ["/data"]
ENTRYPOINT ["pipeline"]
CMD ["--help"]
