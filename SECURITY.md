# Security policy

## Reporting a vulnerability

Please email [gbellamy@umd.edu](mailto:gbellamy@umd.edu) or open a private
security advisory on GitHub:
<https://github.com/GraysonBellamy/capa-analyze/security/advisories/new>.

**Do not file public issues for security reports.**

Expect a first response within a few working days. capa-analyze is pre-alpha
and has one maintainer; there is no formal response-time commitment yet.

## Scope

capa-analyze reads recorded data and writes analysis results. It controls no
hardware. Please report:

- **Bundle integrity.** Anything that lets the package change a sealed bundle
  without the user asking, or that lets a packed IR file pass verification
  while holding different bytes from the original.
- **Untrusted input.** A crafted bundle, recipe, project file or IR file that
  makes the package execute code, read or write outside the folders it was
  given, or exhaust memory or disk.
- **Result integrity.** Anything that lets a published revision be changed
  after the fact, or lets a result claim settings it was not made with.
- **Leaks** of personal data or credentials in logs, provenance files or
  exports.

Out of scope today: problems that need local access to the analyst's own
account, and vulnerabilities in dependencies (report those upstream).

## Supported versions

Only the current `main` is supported. There are no backported fixes.
