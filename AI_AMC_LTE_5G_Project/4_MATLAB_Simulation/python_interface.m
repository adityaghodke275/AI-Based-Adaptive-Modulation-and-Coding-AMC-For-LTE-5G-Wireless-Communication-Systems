% python_interface.m
% -------------------
% Provides MATLAB interface to the Python-trained ANN model.
% Uses MATLAB's pyenv to call predict_mcs.py.
%
% Prerequisites:
%   1. Python 3.9+ installed and accessible
%   2. ANN model trained: run train_ann_model.py first
%   3. Set PYTHON_PATH to your Python executable path below
%
% Usage:
%   mcs = ai_predict_mcs(12.5)

function mcs_index = ai_predict_mcs(snr_db)
% AI_PREDICT_MCS  Calls Python ANN model to predict MCS for given SNR.
%
% Input:
%   snr_db    - SNR value in dB (scalar)
%
% Output:
%   mcs_index - Predicted MCS class (0,1,2,3)

    % ── Configuration ─────────────────────────────────────────
    PYTHON_SCRIPT = fullfile(fileparts(mfilename('fullpath')), ...
                             '..', '3_AI_Model_Python', 'predict_mcs.py');
    PYTHON_PATH   = 'python';   % or full path, e.g. '/usr/bin/python3'

    % ── Setup pyenv (only needed once per session) ─────────────
    persistent pyenv_set;
    if isempty(pyenv_set)
        try
            pe = pyenv;
            if pe.Status == "NotLoaded"
                pyenv('Version', PYTHON_PATH);
            end
            pyenv_set = true;
        catch ME
            warning('python_interface:pyenv', ...
                    'Could not configure pyenv: %s', ME.message);
        end
    end

    % ── Method 1: Direct Python call (preferred) ───────────────
    try
        sys    = py.importlib.import_module('sys');
        script_dir = fileparts(PYTHON_SCRIPT);
        if ~any(strcmp(cell(sys.path), script_dir))
            sys.path.insert(int32(0), script_dir);
        end

        predict_mod = py.importlib.import_module('predict_mcs');
        result      = predict_mod.predict(snr_db);
        mcs_index   = int32(result{'mcs_index'});

    catch ME
        % ── Method 2: Fallback via system call ─────────────────
        warning('python_interface:fallback', ...
                'Direct Python call failed (%s). Using system call.', ME.message);

        cmd    = sprintf('%s "%s" %.4f', PYTHON_PATH, PYTHON_SCRIPT, snr_db);
        [status, output] = system(cmd);

        if status ~= 0
            error('python_interface:callFailed', ...
                  'Python call failed. Check Python installation.\nOutput: %s', output);
        end
        mcs_index = int32(str2double(strtrim(output)));
    end
end
