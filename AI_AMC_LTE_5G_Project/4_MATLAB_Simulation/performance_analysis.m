% performance_analysis.m
% -----------------------
% Generates comparison plots: BER vs SNR, Throughput vs SNR, MCS selection.
% Called by lte5g_simulation.m or can be run standalone on saved results.

function performance_analysis(SNR_RANGE, ai_ber, trad_ber, ...
                               ai_tput, trad_tput, ...
                               ai_mcs, trad_mcs, results_dir)

    if nargin < 8
        % Standalone mode: load saved results
        results_dir = fullfile(fileparts(mfilename('fullpath')), '..', '5_Results');
        load(fullfile(results_dir, 'simulation_results.mat'));
        ai_ber   = ai_ber;    trad_ber   = trad_ber;
        ai_tput  = ai_throughput; trad_tput = trad_throughput;
        ai_mcs   = ai_mcs_sel; trad_mcs = trad_mcs_sel;
    end

    % ── Color Scheme ──────────────────────────────────────────────────────
    COLOR_AI   = [0.11 0.45 0.57];    % teal
    COLOR_TRAD = [0.98 0.38 0.40];    % coral-red
    FONT_SIZE  = 13;

    %% ── Plot 1: BER vs SNR ────────────────────────────────────────────────
    fig1 = figure('Name', 'BER vs SNR', 'NumberTitle', 'off', 'Position', [100 100 750 450]);
    semilogy(SNR_RANGE, trad_ber, '--s', 'Color', COLOR_TRAD, 'LineWidth', 2.0, ...
             'MarkerSize', 6, 'DisplayName', 'Traditional AMC'); hold on;
    semilogy(SNR_RANGE, ai_ber,   '-o',  'Color', COLOR_AI,   'LineWidth', 2.0, ...
             'MarkerSize', 6, 'DisplayName', 'AI-Based AMC');
    xlabel('SNR (dB)',  'FontSize', FONT_SIZE);
    ylabel('Bit Error Rate (BER)', 'FontSize', FONT_SIZE);
    title('BER vs SNR — AI-Based AMC vs Traditional AMC', ...
          'FontSize', 14, 'FontWeight', 'bold');
    legend('Location', 'southwest', 'FontSize', 12);
    grid on; grid minor;
    xlim([min(SNR_RANGE) max(SNR_RANGE)]);
    ylim([1e-6 1]);
    set(gca, 'FontSize', 11);
    saveas(fig1, fullfile(results_dir, 'BER_vs_SNR_MATLAB.png'));
    fprintf('✅ BER plot saved\n');

    %% ── Plot 2: Throughput vs SNR ─────────────────────────────────────────
    fig2 = figure('Name', 'Throughput vs SNR', 'NumberTitle', 'off', 'Position', [200 100 750 450]);
    plot(SNR_RANGE, trad_tput, '--s', 'Color', COLOR_TRAD, 'LineWidth', 2.0, ...
         'MarkerSize', 6, 'DisplayName', 'Traditional AMC'); hold on;
    plot(SNR_RANGE, ai_tput,   '-o',  'Color', COLOR_AI,   'LineWidth', 2.0, ...
         'MarkerSize', 6, 'DisplayName', 'AI-Based AMC');
    xlabel('SNR (dB)',  'FontSize', FONT_SIZE);
    ylabel('Effective Throughput (bits/symbol)', 'FontSize', FONT_SIZE);
    title('Throughput vs SNR — AI-Based AMC vs Traditional AMC', ...
          'FontSize', 14, 'FontWeight', 'bold');
    legend('Location', 'northwest', 'FontSize', 12);
    grid on;
    xlim([min(SNR_RANGE) max(SNR_RANGE)]);
    ylim([0 9]);
    set(gca, 'FontSize', 11);
    saveas(fig2, fullfile(results_dir, 'Throughput_vs_SNR_MATLAB.png'));
    fprintf('✅ Throughput plot saved\n');

    %% ── Plot 3: MCS Selection ─────────────────────────────────────────────
    fig3 = figure('Name', 'MCS Selection', 'NumberTitle', 'off', 'Position', [300 100 750 400]);
    stairs(SNR_RANGE, trad_mcs, '--', 'Color', COLOR_TRAD, 'LineWidth', 2.0, ...
           'DisplayName', 'Traditional AMC'); hold on;
    stairs(SNR_RANGE, ai_mcs,   '-',  'Color', COLOR_AI,   'LineWidth', 2.0, ...
           'DisplayName', 'AI-Based AMC');
    xlabel('SNR (dB)',  'FontSize', FONT_SIZE);
    ylabel('MCS Index', 'FontSize', FONT_SIZE);
    title('MCS Selection — AI vs Traditional', 'FontSize', 14, 'FontWeight', 'bold');
    yticks([0 1 2 3]);
    yticklabels({'QPSK', '16-QAM', '64-QAM', '256-QAM'});
    ylim([-0.3 3.3]);
    legend('Location', 'northwest', 'FontSize', 12);
    grid on;
    xlim([min(SNR_RANGE) max(SNR_RANGE)]);
    set(gca, 'FontSize', 11);
    saveas(fig3, fullfile(results_dir, 'MCS_Selection_MATLAB.png'));
    fprintf('✅ MCS selection plot saved\n');

    %% ── Print Summary Table ───────────────────────────────────────────────
    fprintf('\n──────────────────────────────────────────────────\n');
    fprintf('   Performance Summary\n');
    fprintf('──────────────────────────────────────────────────\n');
    fprintf('Metric                   AI AMC     Trad AMC\n');
    fprintf('──────────────────────────────────────────────────\n');
    fprintf('Avg BER              :  %.2e   %.2e\n', mean(ai_ber), mean(trad_ber));
    fprintf('Min BER              :  %.2e   %.2e\n', min(ai_ber), min(trad_ber));
    fprintf('Avg Throughput (b/s) :  %.4f     %.4f\n', mean(ai_tput), mean(trad_tput));
    fprintf('Max Throughput (b/s) :  %.4f     %.4f\n', max(ai_tput), max(trad_tput));
    fprintf('──────────────────────────────────────────────────\n\n');

end
