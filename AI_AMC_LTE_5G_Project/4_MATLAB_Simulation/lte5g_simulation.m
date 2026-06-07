% lte5g_simulation.m
% -------------------
% Main simulation script for AI-Based vs Traditional AMC.
% Simulates AWGN and Rayleigh fading channels.
% Computes BER and Throughput for comparison.
%
% Run this file to execute the full simulation pipeline.

clear; clc; close all;
rng(42);  % For reproducibility

fprintf('=====================================================\n');
fprintf('  AI-AMC vs Traditional AMC — LTE/5G Simulation\n');
fprintf('=====================================================\n\n');

%% ── Simulation Parameters ───────────────────────────────────────────────────
SNR_MIN      = 0;
SNR_MAX      = 25;
SNR_STEP     = 1;
SNR_RANGE    = SNR_MIN:SNR_STEP:SNR_MAX;

NUM_BITS     = 1e4;        % Bits per SNR point
CHANNEL_TYPE = 'AWGN';    % 'AWGN' or 'Rayleigh'

fprintf('[Config] Channel   : %s\n', CHANNEL_TYPE);
fprintf('[Config] SNR Range : %d to %d dB (step %d dB)\n', SNR_MIN, SNR_MAX, SNR_STEP);
fprintf('[Config] Bits/Test : %d\n\n', NUM_BITS);

%% ── Pre-allocate Results ────────────────────────────────────────────────────
n_points = length(SNR_RANGE);

ai_ber        = zeros(1, n_points);
trad_ber      = zeros(1, n_points);
ai_mcs_sel    = zeros(1, n_points);
trad_mcs_sel  = zeros(1, n_points);
ai_throughput = zeros(1, n_points);
trad_throughput = zeros(1, n_points);

%% ── Main Simulation Loop ─────────────────────────────────────────────────────
fprintf('Running simulation...\n');
progressbar_width = 40;

for idx = 1:n_points
    snr_db  = SNR_RANGE(idx);
    snr_lin = 10^(snr_db / 10);

    % ── 1. MCS Selection ───────────────────────────────────────────────────
    % Traditional AMC (threshold-based)
    [trad_mcs, trad_mod_order, ~, trad_cr] = traditional_amc(snr_db);

    % AI-Based AMC (ANN model via Python)
    ai_mcs      = double(ai_predict_mcs(snr_db));
    ai_mod_order = mcs_to_modorder(ai_mcs);
    ai_cr        = mcs_to_coderate(ai_mcs);

    trad_mcs_sel(idx) = trad_mcs;
    ai_mcs_sel(idx)   = ai_mcs;

    % ── 2. Generate & Modulate Random Bits ────────────────────────────────
    % Traditional
    [trad_tx, trad_symbols] = modulate_bits(NUM_BITS, trad_mod_order);
    % AI-based
    [ai_tx, ai_symbols]     = modulate_bits(NUM_BITS, ai_mod_order);

    % ── 3. Channel Model ──────────────────────────────────────────────────
    trad_rx = apply_channel(trad_symbols, snr_lin, CHANNEL_TYPE);
    ai_rx   = apply_channel(ai_symbols,   snr_lin, CHANNEL_TYPE);

    % ── 4. Demodulate & Compute BER ──────────────────────────────────────
    trad_rx_bits = demodulate_symbols(trad_rx, trad_mod_order);
    ai_rx_bits   = demodulate_symbols(ai_rx,   ai_mod_order);

    % Trim to same length for comparison
    nb_trad = min(length(trad_tx), length(trad_rx_bits));
    nb_ai   = min(length(ai_tx),   length(ai_rx_bits));

    trad_ber(idx) = sum(trad_tx(1:nb_trad) ~= trad_rx_bits(1:nb_trad)) / nb_trad;
    ai_ber(idx)   = sum(ai_tx(1:nb_ai)     ~= ai_rx_bits(1:nb_ai))     / nb_ai;

    % Clamp to avoid log(0)
    trad_ber(idx) = max(trad_ber(idx), 1e-7);
    ai_ber(idx)   = max(ai_ber(idx),   1e-7);

    % ── 5. Effective Throughput (bits/symbol × (1 - BER)) ─────────────────
    trad_throughput(idx) = trad_mod_order * (1 - trad_ber(idx));
    ai_throughput(idx)   = ai_mod_order   * (1 - ai_ber(idx));

    % Progress indicator
    if mod(idx, 5) == 0 || idx == n_points
        fprintf('  SNR = %2d dB  |  Trad BER = %.4e  |  AI BER = %.4e\n', ...
                snr_db, trad_ber(idx), ai_ber(idx));
    end
end

fprintf('\nSimulation complete!\n\n');

%% ── Save Results ─────────────────────────────────────────────────────────────
results_dir = fullfile(fileparts(mfilename('fullpath')), '..', '5_Results');
if ~exist(results_dir, 'dir'), mkdir(results_dir); end

save(fullfile(results_dir, 'simulation_results.mat'), ...
     'SNR_RANGE', 'ai_ber', 'trad_ber', ...
     'ai_mcs_sel', 'trad_mcs_sel', ...
     'ai_throughput', 'trad_throughput', 'CHANNEL_TYPE');
fprintf('Results saved to 5_Results/simulation_results.mat\n');

%% ── Generate Plots ──────────────────────────────────────────────────────────
performance_analysis(SNR_RANGE, ai_ber, trad_ber, ...
                     ai_throughput, trad_throughput, ...
                     ai_mcs_sel, trad_mcs_sel, results_dir);

%% ── Helper Functions ────────────────────────────────────────────────────────

function [bits, symbols] = modulate_bits(n_bits, mod_order)
    % Generate random bits and modulate
    M    = 2^mod_order;
    bits = randi([0 1], n_bits, 1);

    % Pack bits into symbols
    n_sym = floor(n_bits / mod_order);
    bits_padded = bits(1 : n_sym * mod_order);
    bit_matrix  = reshape(bits_padded, mod_order, n_sym)';

    % Gray-coded mapping
    sym_indices = bi2de(bit_matrix, 'left-msb');  % 0 to M-1

    % Normalize PSK/QAM constellation
    if mod_order == 2
        symbols = pskmod(sym_indices, M, 0, 'gray');
    else
        symbols = qammod(sym_indices, M, 'gray', 'UnitAveragePower', true);
    end
end

function rx = apply_channel(symbols, snr_lin, channel_type)
    n = length(symbols);
    noise_power = 1 / snr_lin;
    noise = sqrt(noise_power/2) * (randn(n,1) + 1j*randn(n,1));

    if strcmp(channel_type, 'Rayleigh')
        h = (randn(n,1) + 1j*randn(n,1)) / sqrt(2);  % Rayleigh fading
        rx = h .* symbols + noise;
        rx = rx ./ h;  % Perfect equalization
    else
        rx = symbols + noise;  % AWGN
    end
end

function bits = demodulate_symbols(rx, mod_order)
    M = 2^mod_order;
    if mod_order == 2
        sym_hat = pskdemod(rx, M, 0, 'gray');
    else
        sym_hat = qamdemod(rx, M, 'gray', 'UnitAveragePower', true);
    end
    bit_matrix = de2bi(sym_hat, mod_order, 'left-msb');
    bits = bit_matrix(:);
end

function mo = mcs_to_modorder(mcs)
    mo_map = [2, 4, 6, 8];
    mo = mo_map(mcs + 1);
end

function cr = mcs_to_coderate(mcs)
    cr_map = [1/3, 1/2, 2/3, 3/4];
    cr = cr_map(mcs + 1);
end
