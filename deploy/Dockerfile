# syntax=docker/dockerfile:1
# Multi-stage static container image for Trantor (firstfoundation-labs/trantor).
#
#   docker build -f deploy/Dockerfile -t trantor .
#   docker run --rm -p 8080:8080 trantor serve --addr 0.0.0.0:8080

FROM --platform=$BUILDPLATFORM golang:1.26 AS build
ARG APP_VERSION=dev
ARG TARGETARCH
ENV CGO_ENABLED=0 GOTOOLCHAIN=auto GOARCH=$TARGETARCH
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/root/.cache/go-build \
    go build -trimpath \
    -ldflags "-s -w -X firstfoundation.si/trantor/internal/appversion.BuildVersion=${APP_VERSION}" \
    -o /out/trantor ./cmd/trantor

FROM gcr.io/distroless/static-debian12:nonroot
LABEL io.modelcontextprotocol.server.name="io.github.firstfoundation-labs/trantor"
COPY --from=build /out/trantor /usr/local/bin/trantor
COPY LICENSE /usr/share/doc/trantor/LICENSE
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/trantor"]
CMD ["serve", "--addr", "0.0.0.0:8080"]
