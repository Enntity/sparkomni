<!-- SPDX-License-Identifier: Apache-2.0 -->
# Security

Please report vulnerabilities privately through GitHub's "Report a
vulnerability" (Security tab) rather than in a public issue.

SparkOmni binds to `127.0.0.1` by default (`--host 127.0.0.1`). If you expose
the Studio Gateway or Glitter engine on a network, put it behind TLS and
authentication; do not expose unauthenticated `/v1/duplex/voice` or
`/v1/chat/completions` endpoints directly to the public internet.
