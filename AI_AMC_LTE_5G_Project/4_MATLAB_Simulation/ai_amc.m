% ai_amc.m
% ---------
% AI-based AMC wrapper. Calls Python ANN model via python_interface.m
% Returns MCS parameters identical in format to traditional_amc.m
%
% Usage:
%   [mcs_index, mod_order, mod_label, code_rate] = ai_amc(snr_db)

function [mcs_index, mod_order, mod_label, code_rate] = ai_amc(snr_db)
% AI_AMC  Select MCS using the trained ANN model via Python.
%
% Inputs:
%   snr_db    - Channel SNR estimate in dB (scalar or vector)
%
% Outputs:
%   mcs_index - Integer class label (0=QPSK, 1=16QAM, 2=64QAM, 3=256QAM)
%   mod_order - Modulation order (bits per symbol)
%   mod_label - String label
%   code_rate - Approximate coding rate

    MOD_ORDERS = [2, 4, 6, 8];
    MOD_LABELS = {'QPSK', '16-QAM', '64-QAM', '256-QAM'};
    CODE_RATES = [1/3, 1/2, 2/3, 3/4];

    n         = numel(snr_db);
    mcs_index = zeros(n, 1, 'int32');
    mod_order = zeros(n, 1);
    mod_label = cell(n, 1);
    code_rate = zeros(n, 1);

    for i = 1:n
        mcs_i        = double(ai_predict_mcs(snr_db(i)));
        mcs_index(i) = mcs_i;
        mod_order(i) = MOD_ORDERS(mcs_i + 1);
        mod_label{i} = MOD_LABELS{mcs_i + 1};
        code_rate(i) = CODE_RATES(mcs_i + 1);
    end
end
