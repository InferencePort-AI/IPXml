# CPU-only runtime. Build from repository root.
FROM rust:1.94.0-bookworm AS build
WORKDIR /src
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates && rm -rf /var/lib/apt/lists/*
COPY . .
RUN cargo build --locked --release -p ipxml-engine --features server --bin ipxml-serve
RUN mkdir /runtime && cp target/release/ipxml-serve /runtime/ && \
    find -L target/release -maxdepth 2 -type f -name 'libonnxruntime*.so*' -exec cp -L {} /runtime/ \;

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3 libstdc++6 && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app /models && chmod 755 /app /models
COPY --from=build /runtime/ /app/
ENV LD_LIBRARY_PATH=/app
WORKDIR /app
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/app/ipxml-serve"]
CMD ["--recipe","/models/recipe.yaml","--artifact-root","/models","--bind","0.0.0.0:8080"]
