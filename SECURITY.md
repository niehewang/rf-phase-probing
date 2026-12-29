# Security

Use the hosting platform’s private vulnerability reporting channel when available.
If it is unavailable, ask the maintainer for a private contact in a public issue
without including the vulnerability, personal information or measurements.
Include the affected revision, Python version and a minimal synthetic example
in the private report.

Use trusted source revisions and a dedicated environment. Review the data terms
and pinned sources before downloading. The data reader checks the archive
commit and all consumed members in memory. It never runs upstream programs.
Keep working files local and analyze only outputs you produced or verified.
The source scanner checks a limited set of patterns. It cannot certify a
repository or a dependency as secure.
