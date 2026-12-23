# Security and Coordinated Disclosure

## Reporting issues in fpcert

If you find a security bug in `fpcert` itself (for example, unsafe archive extraction in `scan-wheel` or command-injection issues), please email `research@birnayt.com` instead of opening a public issue. You can encrypt sensitive reports using the PGP key at `https://birnayt.com/pgp.asc`.

## Findings in third-party kernels

If you use `fpcert` to discover a numerical defect in an external GPU or CPU library, please report it directly to the upstream maintainers following their disclosure process. Do not attach embargoed third-party kernel artifacts to public issues in this repository.
