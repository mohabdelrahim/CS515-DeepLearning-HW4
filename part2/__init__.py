"""Part 2: transformer-based interactive feedback communication (course bonus).

Sub-modules:
    channel    - AWGN forward channel, noiseless relay feedback, and the
                  per-round average-power normaliser (E||x||^2 <= 1)
    models     - positional encoding, the standard transformer block, and the
                  transformer TX encoder / RX decoder
    system     - the T-round protocol orchestration, error metrics, and the
                  uncoded 8-PAM repetition baseline
    train      - end-to-end training on on-the-fly random messages
    evaluate   - SNR sweep vs. baseline, confusion matrix, power check
    run_part2  - task dispatcher and the feedback / rounds ablations
"""
