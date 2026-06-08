"""Part 1: LSTM/GRU sequence models for financial return forecasting.

Sub-modules:
    data       - data acquisition (yfinance + synthetic fallback) and
                  leakage-safe sliding-window construction
    models     - StockLSTM, StockGRU, and the bi-directional
                  TurningPointClassifier (+ optional 1D-conv feature front-end)
    train      - MSE regression and class-balanced BCE training loops
    evaluate   - test-set metrics, tables, and figures
    run_part1  - task dispatcher and the (b)-vs-(c) stability analysis
"""
