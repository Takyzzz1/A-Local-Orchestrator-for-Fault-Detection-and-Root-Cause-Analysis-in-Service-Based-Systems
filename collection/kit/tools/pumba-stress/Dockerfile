FROM alpine:3.25.0@sha256:69447917796609cfd4bc55d0e4989e311549510ca3c5ee4eb768e25dce5f78bc AS build
RUN apk add --no-cache build-base linux-headers ca-certificates wget tar
ARG STRESS_NG_SOURCE_SHA256=860004ce7484311b3296fc52796fbbc34dfb7f644a769bbd4e03935b7a1b0ccb
RUN wget -q -O /tmp/stress-ng.tar.gz https://github.com/ColinIanKing/stress-ng/archive/refs/tags/V0.22.02.tar.gz \
    && echo "${STRESS_NG_SOURCE_SHA256}  /tmp/stress-ng.tar.gz" | sha256sum -c - \
    && mkdir -p /src /out \
    && tar -xzf /tmp/stress-ng.tar.gz -C /src --strip-components=1 \
    && make -C /src STATIC=1 -j2 \
    && install -m 0755 /src/stress-ng /out/stress-ng

FROM scratch
COPY --from=build --chmod=0755 /out/stress-ng /stress-ng
COPY --chmod=0755 cg-inject /cg-inject
