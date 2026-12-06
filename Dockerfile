FROM ubuntu:24.04

ARG TARGETARCH
ARG VGREP_VERSION=v0.2.0

ENV DEBIAN_FRONTEND=noninteractive \
    VGREP_HOME=/var/cache/vgrep \
    VGREP_MODEL=tinyclip

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libopenblas0 \
    && case "${TARGETARCH}" in \
         amd64) TARGET="x86_64-unknown-linux-gnu" ;; \
         arm64) TARGET="aarch64-unknown-linux-gnu" ;; \
         *) echo "unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
       esac \
    && ARCHIVE="vgrep-${VGREP_VERSION}-${TARGET}.tar.gz" \
    && BASE_URL="https://github.com/ykumards/vgrep/releases/download/${VGREP_VERSION}" \
    && curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "/tmp/${ARCHIVE}" \
    && curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o /tmp/SHA256SUMS.txt \
    && (cd /tmp && grep "${ARCHIVE}" SHA256SUMS.txt | sha256sum -c -) \
    && tar -xzf "/tmp/${ARCHIVE}" -C /tmp \
    && DIR="/tmp/vgrep-${VGREP_VERSION}-${TARGET}" \
    && install -m 0755 "${DIR}/vgrep" /usr/local/bin/vgrep \
    && install -m 0755 "${DIR}/vgrep-mcp" /usr/local/bin/vgrep-mcp \
    && mkdir -p /usr/local/share/vgrep/skills/vgrep "${VGREP_HOME}" \
    && cp "${DIR}/skills/vgrep/SKILL.md" /usr/local/share/vgrep/skills/vgrep/SKILL.md \
    && rm -rf "/tmp/${ARCHIVE}" /tmp/SHA256SUMS.txt "${DIR}" \
    && apt-get purge -y --auto-remove curl \
    && rm -rf /var/lib/apt/lists/*

RUN vgrep --model tinyclip --fetch-model

COPY demo/images /demo
RUN vgrep --index -r /demo

WORKDIR /demo

ENTRYPOINT ["vgrep"]
CMD ["-rn", "orange cat", "/demo"]
