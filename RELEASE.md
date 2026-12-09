# Release process

1. Merge changes to `main` and confirm lint, type checking, and tests pass.
2. Reproduce the relevant historical/paper evaluation; record its data window, assumptions, fees, slippage, and baselines.
3. Update `CHANGELOG.md`, the limitations document, and any experiment report affected by the change.
4. Tag the commit:

   ```bash
   git tag -a v5.1.0 -m "BTC Trading Agents v5.1.0"
   git push origin v5.1.0
   ```

The tag workflow reruns quality gates, builds Python distributions, publishes `ghcr.io/devansh1012007/btc-trading-agents`, and creates a GitHub Release.

Do not use a release tag as authorization to trade real funds. Backtests and paper results do not establish live profitability.
