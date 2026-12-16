# Contributing

Issues and pull requests are welcome.

- **Building, testing and the working rules:** [`AGENTS.md`](AGENTS.md), written for contributors, human or AI: the
  pinned toolchain, the test commands and their memory needs, and how a check is made.
- **A vulnerability:** report it privately, as [`SECURITY.md`](SECURITY.md) says, not in a public issue.
- **A change:** one focused commit, touching every file the change needs (code, tests, documents) and nothing else,
  with a short message that says what it does. The tests pass before it is submitted (`AGENTS.md` has the commands).
- **License:** unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this
  work by you, as defined in the Apache-2.0 license, shall be dual licensed as in the [README](README.md#license),
  without any additional terms or conditions.

## Versions

Releases follow [Semantic Versioning](https://semver.org/):
- every crate of the workspace has the same version, and they are released together, each release tagged `vX.Y.Z`;
- before 1.0, a release that breaks a public API or moves the spec root raises the minor version (0.1.x to 0.2.0);
  any other release raises the patch version (0.1.0 to 0.1.1).

The protocol's own version is the **spec root**. It binds the spec text, its tables and its conformance vectors, which
are compiled into the binary. Every request names it, and a build from a different spec refuses the request, so a
change to any of those files is a protocol change. [`docs/results.md`](docs/results.md) states the current one.
