## Problem and expected behavior
Describe the trading-system behavior or research question addressed.

## Implementation
- 

## Financial-risk safeguards
- [ ] Hard rules still veto ML decisions.
- [ ] Position, sizing, breaker, and kill-switch protections are preserved.
- [ ] No look-ahead or train/test leakage was introduced.
- [ ] Live mode is not enabled by default.
- [ ] No exchange credentials or account data are committed.

## Verification
- [ ] `ruff check src/ scripts/ tests/`
- [ ] `mypy src/state/ src/reporting/`
- [ ] `mypy src/`
- [ ] `pytest tests/ -v`
- [ ] Backtest/paper evidence includes data window, fees, slippage, and baseline comparison.

## Results and limitations
Summarize reproducible results; do not imply profitability from backtests:
