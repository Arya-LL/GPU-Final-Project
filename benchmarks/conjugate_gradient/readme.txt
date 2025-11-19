The single and multi gpu version of the nbody benchmark are in src.
They were run/tested on cuda3 with cuda-12.6

They can be compiled with the following:
    nvcc -Xptxas -v -arch=compute_70 -code=sm_70 <file_name.cu> -o <filename>
To run nbody_single_gpu:
    ./nbody_single <number_of_bodies> <number_of_iterations> <device_id>
    <device_id> is optional and defaults to 0.

To run nbody_multi_gpu:
    ./nbody_multi <number_of_bodies> <number_of_iterations> <number_of_devices>
    <number_of_devices> is optional and defaults to all available gpus.

For example:
    ./nbody_single_gpu 500 10
    ./nbody_multi_gpu 500 10 2

run.sh can also be used to compile and run the benchmarks(Will need to chmod 777 run.sh first).
To run it:
    ./run.sh <number_of_bodies> <number_of_iterations> <number_of_gpus>
    If <number_of_gpus> is not provided, the single gpu version will be run.

For example:
    ./run.sh 500 10
    ./run.sh 500 10 2

The data/experiments can be found in the data/ folder and the experiments done can be run with ./run_exp.sh

The experiments were run using N ranging from 64 to 768, and with number of iterations from 10 to 50.
