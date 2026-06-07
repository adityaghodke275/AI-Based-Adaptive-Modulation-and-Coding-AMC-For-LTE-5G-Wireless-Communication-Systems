% traditional_amc.m
% ------------------
% Implements Traditional Threshold-Based AMC for LTE/5G
% Returns MCS index and modulation order based on SNR input.
%
% Usage:
%   mcs_index = traditional_amc(snr_db)
%   [mcs_index, mod_order, code_rate] = traditional_amc(snr_db)

function [mcs_index, mod_order, mod_label, code_rate] = traditional_amc(snr_db)
% TRADITIONAL_AMC  Select MCS using fixed SNR thresholds (3GPP LTE/5G NR)
%
% Inputs:
%   snr_db    - Channel SNR estimate in dB (scalar or vector)
%
% Outputs:
%   mcs_index - Integer class label (0=QPSK, 1=16QAM, 2=64QAM, 3=256QAM)
%   mod_order - Modulation order (bits per symbol)
%   mod_label - String label ('QPSK', '16-QAM', '64-QAM', '256-QAM')
%   code_rate - Approximate coding rate

    % ── Threshold values (dB) ─────────────────────────────
    T1 =  5.0;   % QPSK → 16-QAM
    T2 = 10.0;   % 16-QAM → 64-QAM
    T3 = 18.0;   % 64-QAM → 256-QAM

    % ── Pre-allocate outputs ──────────────────────────────
    n         = numel(snr_db);
    mcs_index = zeros(n, 1);
    mod_order = zeros(n, 1);
    mod_label = cell(n, 1);
    code_rate = zeros(n, 1);

    for i = 1:n
        snr = snr_db(i);
        if snr < T1
            mcs_index(i) = 0;  mod_order(i) = 2;
            mod_label{i} = 'QPSK';    code_rate(i) = 1/3;
        elseif snr < T2
            mcs_index(i) = 1;  mod_order(i) = 4;
            mod_label{i} = '16-QAM';  code_rate(i) = 1/2;
        elseif snr < T3
            mcs_index(i) = 2;  mod_order(i) = 6;
            mod_label{i} = '64-QAM';  code_rate(i) = 2/3;
        else
            mcs_index(i) = 3;  mod_order(i) = 8;
            mod_label{i} = '256-QAM'; code_rate(i) = 3/4;
        end
    end
end
