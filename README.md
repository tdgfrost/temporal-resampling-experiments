Publicly available code to reproduce the experiments of the paper, "The hidden risks of temporal resampling in clinical reinforcement learning" by Frost et al.

Code is currently as it was at the time of conducting the experiments and has not been written to maximise legibility or ease of use, which we aim to address in a future commit.

## Reproduction of MIMIC-IV experiments
Our experiments under src_mimic require credentialled access to the MIMIC-IV v3.1 dataset. The derived dataset can be reproduced by following these instructions:
1. Go to the Insulin4RL dataset GitHub repository: [https://github.com/tdgfrost/insulin4rl](https://github.com/tdgfrost/insulin4rl/tree/v1.0.0)
2. Follow the instructions for generating the Insulin4RL dataset. However, after cloning the repo (but **before** running generate_dataset.py), edit generate_dataset.py and add a `return` statement after line 86:

   ```
    feature_encoding_path = os.path.join(intermediate_path, 'feature_encoding.parquet')
    encoded_input_path = os.path.join(intermediate_path, 'encoded_input_data.parquet')

    return   # <--- add this line here to stop script early

    label_path = os.path.join(intermediate_path, 'labels.parquet')
    encodings_path = os.path.join(intermediate_path, 'encodings.yaml')
   ```
    This will stop the script prematurely, after the required `encoded_input_data.parquet` file has been created (under `./data/insulin4rl/_intermediate_data`).

3. Move `encoded_input_data.parquet` into `src_mimic` for this repository, and the required MIMIC-IV experiments should now run.
