The single and multi gpu version of the d2d benchmark are in src.
They were run/tested on cuda3 with cuda-12.6
The problem size is N * N * (num_gpus + 2) so that we have the minimum number of layers to allow for halo transfers.

They can be compiled with the following:
    nvcc -Xptxas -v -arch=compute_70 -code=sm_70 <file_name.cu> -o <filename>
To run d2d_single_gpu:
    ./d2d_single <number_of_bodies> <number_of_iterations> <simulated number of devices> <device_id>
    <device_id> is optional and defaults to 0.
    <simulated number of devices> is optional and defaults to 2.
    This parameter is needed so that the problem size is the same for both single and multi gpu versions

To run d2d_multi_gpu:
    ./d2d_multi <number_of_bodies> <number_of_iterations> <number_of_devices>
    <number_of_devices> is optional and defaults to all available gpus.

For example:
    ./d2d_single_gpu 500 10 2
    ./d2d_multi_gpu 500 10 2

run.sh can also be used to compile and run the benchmarks(Will need to chmod 777 run.sh first).
To run it:
    ./run.sh <number_of_bodies> <number_of_iterations> <number_of_gpus>
    If <number_of_gpus> is not provided, the single gpu version will be run.

For example:
    ./run.sh 500 10 2
    ./run.sh 500 10 2

The data/experiments can be found in the data/ folder and the experiments done can be run with ./run_exp.sh

The experiments were run using N ranging from 64 to 768,
2 simulated gpus for the single gpu version, and with number of iterations from 10 to 100.
