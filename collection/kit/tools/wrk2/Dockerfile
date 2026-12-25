FROM ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y build-essential ca-certificates libssl-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
COPY . /src
RUN make -C /src && install -m 0755 /src/wrk /usr/local/bin/wrk
ENTRYPOINT ["/usr/local/bin/wrk"]
