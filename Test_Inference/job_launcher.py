

import os
import subprocess

# 1. Setup your environment and script paths

path_data = "/gpfs/soma_fs/home/pyaasa/pharynx/Test_Inference"
worker_script = '/gpfs/soma_fs/home/pyaasa/pharynx/Test_Inference/inference_variant.py'
# This string prepares the environment but stops right before the arguments
path_program_base = f"/gpfs/soma_fs/home/pyaasa/miniconda3/bin/activate; conda init; conda activate micro-sam-backup; python -u {worker_script}"
log_dir = os.path.join(path_data, "logs")
os.makedirs(log_dir, exist_ok=True)

# 2. SLURM Resources
slurm_partition = 'GPU-interactive'
slurm_time = '01:00:00'  # Registration might take longer than 15 mins usually
slurm_mem = '15G'
slurm_cores = 2

# 3. Loop through your frames

for i in range(1209, 1700):
    job_name = f"reg_frame_{i}"
    log_id = os.path.join(log_dir, f"frame_{i}")
    #print("log dir ", log_id)
    os.makedirs(log_id, exist_ok=True)
    log_file = os.path.join(log_id, f"frame_{i}.log")


    # Construct the full command array
    command_array = [
        f"srun -p {slurm_partition} -t {slurm_time} --mem={slurm_mem} -c {slurm_cores}",
        f"--error={log_id}/{job_name}_%j.err",
        f"--output={log_id}/{job_name}_%j.out",
        f"--job-name={log_file}",
        f"--chdir={path_data}",
        # The bash -c string handles environment activation + passing your 2 numbers
        f"bash -c '{path_program_base} {worker_script} {i} '"
    ]

    command = " ".join(command_array)

    # Use Popen to fire off the job without waiting for it to finish
    subprocess.Popen(command, shell=True)
    print(f" submitted job: {job_name}")
    #print(command)


