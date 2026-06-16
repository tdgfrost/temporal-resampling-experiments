import os
import glob
import torch
import numpy as np
import polars as pl
from functools import partial
from tqdm import tqdm
from scipy.stats import trim_mean
from gymnasium.vector import AsyncVectorEnv

from models import RecurrentIQL, RecurrentCQLSAC
from ppo_trainer import RecurrentPPO
from main import OFFLINE_ARGS, PPO_ARGS
from gym_wrappers import make_glucose_env, TEST_IDS

def get_subgroup(patient_id):
    if patient_id in [25, 28]: return 'adult'
    if patient_id in [26, 29]: return 'adolescent'
    if patient_id in [27, 30]: return 'child'
    return 'unknown'

def evaluate_agent(algo, seed, forced_interval=0, n_episodes_per_id=30):
    n_ids = len(TEST_IDS)
    n_eval_envs = n_ids * 4  # 4 parallel envs per ID to speed up
    envs_per_id = n_eval_envs // n_ids

    env_creator_fns = [
        partial(make_glucose_env, patient_ids=[TEST_IDS[i // envs_per_id]], forced_interval=forced_interval)
        for i in range(n_eval_envs)
    ]
    env_id_map = [TEST_IDS[i // envs_per_id] for i in range(n_eval_envs)]
    
    eval_env = AsyncVectorEnv(env_creator_fns)
    
    # Store metrics per patient ID
    # For each episode, we will track (time_in_range_steps, total_steps, terminated_early)
    episodes_data = {pid: [] for pid in TEST_IDS}
    
    current_ep_in_range = np.zeros(n_eval_envs)
    current_ep_total = np.zeros(n_eval_envs)
    episodes_completed = {pid: 0 for pid in TEST_IDS}
    
    rng = np.random.default_rng(seed)
    eval_seeds = rng.integers(low=0, high=2 ** 32 - 1, size=n_eval_envs).tolist()
    obs, info = eval_env.reset(seed=eval_seeds)
    
    try:
        algo._device = 'cpu'
        algo.to('cpu')
    except:
        pass

    try:
        hidden_state = algo.get_initial_states(batch_size=n_eval_envs)
    except:
        hidden_state = None

    pbar = tqdm(total=n_episodes_per_id * n_ids, desc=f"Evaluating seed {seed} (forced_interval={forced_interval})", leave=False)
    
    while not all(episodes_completed[pid] >= n_episodes_per_id for pid in TEST_IDS):
        with torch.no_grad():
            obs_to_predict = np.expand_dims(obs, axis=-2)
            if algo is None:
                action = eval_env.action_space.sample()
            else:
                action, hidden_state = algo.predict(obs_to_predict, hidden_state=hidden_state, deterministic=True)
                
        try:
            action_np = action.cpu().numpy()
        except AttributeError:
            action_np = action
            
        action_np = action_np.reshape(-1, 1)
        next_obs, reward, terminated, truncated, info = eval_env.step(action_np)
        
        # BG from obs
        bg = obs[:, 0] * 590.0 + 10.0
        in_range = (bg >= 70.0) & (bg <= 180.0)
        
        current_ep_in_range += in_range
        current_ep_total += 1
        
        dones = terminated | truncated
        
        for i, done in enumerate(dones):
            if done:
                current_id = env_id_map[i]
                if episodes_completed[current_id] < n_episodes_per_id:
                    # Save episode stats
                    episodes_data[current_id].append({
                        'in_range_steps': current_ep_in_range[i],
                        'total_steps': current_ep_total[i],
                        'terminated_early': bool(terminated[i])
                    })
                    episodes_completed[current_id] += 1
                    pbar.update(1)
                
                # Reset tracking
                current_ep_in_range[i] = 0
                current_ep_total[i] = 0
                
                # Reset hidden state for this env
                if isinstance(hidden_state, tuple):
                    hidden_state[0][:, i, :] = 0
                    hidden_state[1][:, i, :] = 0
                elif hidden_state is not None:
                    hidden_state[:, i, :] = 0
                    
        obs = next_obs
        
    pbar.close()
    eval_env.close()
    return episodes_data

def main():
    print("Starting Clinical Performance Evaluation")
    
    # Structure to hold results
    # category -> list of dicts (one per seed)
    all_results = []
    
    # 1. PPO Evaluation
    ppo_path = "../logs_glucose/ppo_logs/best_model04_15507.53.pth"
    if os.path.exists(ppo_path):
        ppo_agent = RecurrentPPO.load_checkpoint(ppo_path, **PPO_ARGS)
        for f_int in [0, 1]:
            print(f"Evaluating PPO Baseline (forced_interval={f_int})...")
            seed = 123
            ep_data = evaluate_agent(ppo_agent, seed=seed, forced_interval=f_int)
            
            # Aggregate
            seed_result = aggregate_seed_data('ppo', 'ppo', 0, seed, f_int, ep_data)
            all_results.append(seed_result)
    else:
        print(f"PPO checkpoint not found at {ppo_path}")

    # 2. Offline Models Evaluation
    offline_models_dir = "../logs_glucose/iql_models"
    model_types = ['bc', 'iql', 'cql']
    
    for mtype in model_types:
        mtype_dir = os.path.join(offline_models_dir, mtype)
        if not os.path.exists(mtype_dir):
            continue
            
        for decoy_folder in os.listdir(mtype_dir):
            if not decoy_folder.startswith('decoy_interval_'):
                continue
                
            decoy_interval = int(decoy_folder.split('_')[-1])
            folder_path = os.path.join(mtype_dir, decoy_folder)
            
            # Get all seeds
            seed_files = glob.glob(os.path.join(folder_path, "seed=*.pt"))
            print(f"Found {len(seed_files)} seeds for {mtype} decoy {decoy_interval}")
            
            for seed_file in seed_files:
                seed_str = os.path.basename(seed_file).replace('seed=', '').replace('.pt', '')
                seed = int(seed_str)
                
                # Load agent
                dummy_env = make_glucose_env()
                OFFLINE_ARGS['seed'] = seed
                OFFLINE_ARGS['observation_shape'] = dummy_env.observation_space.shape
                OFFLINE_ARGS['beta'] = 10.0
                
                if mtype in ['bc', 'iql']:
                    # Expectile 0.5 for BC, 0.9 for IQL usually, but the model class is RecurrentIQL
                    # the saved checkpoint will have its own expectile, but model needs initialization.
                    # In main.py:
                    expectile = 0.5 if mtype == 'bc' else 0.9
                    OFFLINE_ARGS['expectile'] = expectile
                    agent = RecurrentIQL(**OFFLINE_ARGS)
                elif mtype == 'cql':
                    agent = RecurrentCQLSAC(**OFFLINE_ARGS)
                else:
                    continue
                    
                agent.load_checkpoint(seed_file)
                
                for f_int in [0, 1]:
                    print(f"Evaluating {mtype} decoy {decoy_interval} seed {seed} (forced_interval={f_int})...")
                    ep_data = evaluate_agent(agent, seed=seed, forced_interval=f_int)
                    
                    seed_result = aggregate_seed_data(mtype, mtype, decoy_interval, seed, f_int, ep_data)
                    all_results.append(seed_result)

    # Convert to DataFrame and save
    if all_results:
        df = pl.DataFrame(all_results)
        out_dir = "../logs_glucose/clinical_performance"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "clinical_metrics_per_seed.csv")
        df.write_csv(out_path)
        print(f"Saved detailed seed metrics to {out_path}")
        
        # Compute bootstrap summary aggregated across seeds
        bootstrap_results = []
        metrics = [
            'cohort_tir', 'cohort_early_term',
            'adult_tir', 'adult_early_term',
            'adolescent_tir', 'adolescent_early_term',
            'child_tir', 'child_early_term'
        ]
        
        group_keys = ['model_category', 'model_type', 'decoy_interval', 'eval_forced_interval']
        grouped_dfs = df.partition_by(group_keys)
        
        print("Computing bootstrap IQM statistics...")
        for group_df in tqdm(grouped_dfs, desc="Bootstrapping Groups"):
            group_res = {k: group_df[k][0] for k in group_keys}
            
            for metric in metrics:
                values = group_df[metric].to_numpy()
                N = len(values)
                if N <= 1:
                    mean_iqm = values[0] if N == 1 else np.nan
                    q_005, q_025, q_975, q_995 = np.nan, np.nan, np.nan, np.nan
                else:
                    reps = np.random.choice(values, size=(100_000, N), replace=True)
                    iqms = trim_mean(reps, proportiontocut=0.25, axis=1)
                    mean_iqm = np.mean(iqms)
                    q_005 = np.percentile(iqms, 0.5)
                    q_025 = np.percentile(iqms, 2.5)
                    q_975 = np.percentile(iqms, 97.5)
                    q_995 = np.percentile(iqms, 99.5)
                    
                group_res[f'{metric}_mean_iqm'] = mean_iqm
                group_res[f'{metric}_2.5%'] = q_025
                group_res[f'{metric}_97.5%'] = q_975
                group_res[f'{metric}_0.5%'] = q_005
                group_res[f'{metric}_99.5%'] = q_995
                
            bootstrap_results.append(group_res)
            
        summary_df = pl.DataFrame(bootstrap_results)
        
        summary_path = os.path.join(out_dir, "clinical_metrics_summary.csv")
        summary_df.write_csv(summary_path)
        print(f"Saved aggregated bootstrap summary metrics to {summary_path}")

def aggregate_seed_data(category, mtype, decoy_interval, seed, forced_interval, ep_data):
    # ep_data: dict {pid: list of dicts {'in_range_steps', 'total_steps', 'terminated_early'}}
    
    subgroup_stats = {
        'adult': {'in_range': 0, 'total': 0, 'early_term': 0, 'episodes': 0},
        'adolescent': {'in_range': 0, 'total': 0, 'early_term': 0, 'episodes': 0},
        'child': {'in_range': 0, 'total': 0, 'early_term': 0, 'episodes': 0},
        'cohort': {'in_range': 0, 'total': 0, 'early_term': 0, 'episodes': 0}
    }
    
    for pid, eps in ep_data.items():
        sg = get_subgroup(pid)
        for ep in eps:
            in_range = ep['in_range_steps']
            total = ep['total_steps']
            early_term = 1 if ep['terminated_early'] else 0
            
            subgroup_stats[sg]['in_range'] += in_range
            subgroup_stats[sg]['total'] += total
            subgroup_stats[sg]['early_term'] += early_term
            subgroup_stats[sg]['episodes'] += 1
            
            subgroup_stats['cohort']['in_range'] += in_range
            subgroup_stats['cohort']['total'] += total
            subgroup_stats['cohort']['early_term'] += early_term
            subgroup_stats['cohort']['episodes'] += 1
            
    res = {
        'model_category': category,
        'model_type': mtype,
        'decoy_interval': decoy_interval,
        'seed': seed,
        'eval_forced_interval': forced_interval,
    }
    
    for sg, stats in subgroup_stats.items():
        tir = stats['in_range'] / stats['total'] if stats['total'] > 0 else 0
        early_term_rate = stats['early_term'] / stats['episodes'] if stats['episodes'] > 0 else 0
        
        res[f'{sg}_tir'] = tir
        res[f'{sg}_early_term'] = early_term_rate
        
    return res

if __name__ == "__main__":
    main()
