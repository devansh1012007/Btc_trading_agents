# Security Policy

This repository contains trading research and execution code. A defect in order routing, risk checks, persistence, or configuration can cause financial loss when connected to a live account.

## Reporting

Do not publish API keys, account identifiers, exchange credentials, live order identifiers, or exploitable details in a public issue.

Use GitHub **Private vulnerability reporting / Security Advisories** when enabled. If it is not enabled, contact the maintainer through the GitHub profile to arrange a private reporting channel.

Include the affected commit, execution mode, impact, a reproduction using synthetic data or paper mode, and any suggested mitigation. Redact all exchange and account information.

## Safety-critical boundaries

- Preserve the hard-rule risk veto, kill switch, circuit breakers, position limits, and no-look-ahead constraints.
- Do not weaken the explicit live-trading confirmation flow.
- Test changes in synthetic or paper mode before considering any live integration.
- Never commit exchange credentials, private keys, account data, or real trading logs.
- Backtest results do not establish future profitability or live execution quality.

## Supported versions

The default branch is the active development line. No separate release-support policy or response-time SLA is currently published.