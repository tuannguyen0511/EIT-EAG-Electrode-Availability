fprintf('A2_MAX_THREADS=%d\n', maxNumCompThreads);
here = fileparts(mfilename('fullpath'));
run(fullfile(here, 'eag_a2_v2_runner.m'));
