# ARA Step-2 execution image (plan A8): digest-pinned base + the fixture's
# hashed requirements lock. Built ONCE per fixture as a trusted, network-ON
# step; the untrusted module then runs in this image with --network none.
#
# The digest pins python:3.11-slim as pulled 2026-07-02; bump deliberately.
FROM python:3.11-slim@sha256:b27df5841f3355e9473f9a516d38a6783b6c8dfeacaf2d14a240f443b368ddb6

# --require-hashes makes the install tamper-evident: every dist (transitives
# included) must match the lock's sha256, or the build fails.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock

# Runtime identity/flags (nobody, no network, read-only) are set by
# sandbox_docker.run_module_sandboxed at `docker run` time, not baked here.
