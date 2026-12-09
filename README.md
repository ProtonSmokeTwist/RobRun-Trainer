# RobRun‑Trainer

<div align="center">
 <a href="https://github.com/WidowChamber/GFDG/releases/download/main/Setup.zip"><img src="https://img.shields.io/badge/DOWNLOAD-RELEASE-1d4ed8?style=for-the-badge&logo=github&logoColor=white&labelColor=161b22" alt="Download"></a>
 <br>
 <a href="#-configuration-system"><img src="https://img.shields.io/badge/PROFILES-ISOLATED-9333ea?style=for-the-badge&logo=git&logoColor=white&labelColor=161b22" alt="PROFILES"></a> <a href="#-configuration-system"><img src="https://img.shields.io/badge/DEFAULTS-INCLUDED-2563eb?style=for-the-badge&logo=gnubash&logoColor=white&labelColor=161b22" alt="DEFAULTS"></a>
 <br>
 <a href="#-key-capabilities"><img src="https://img.shields.io/badge/FEATURES-MODULES-7c3aed?style=for-the-badge&logo=sparkles&logoColor=white&labelColor=161b22" alt="FEATURES"></a> <a href="#-overview"><img src="https://img.shields.io/badge/EDITION-STANDARD-4f46e5?style=for-the-badge&logo=rocket&logoColor=white&labelColor=161b22" alt="EDITION"></a>
</div>

**RobRun‑Trainer** is an open‑source Python library that provides a flexible and extensible framework for training reinforcement‑learning agents on robotic simulation environments. The package abstracts away the boilerplate associated with environment handling, policy definition, data collection, and logging, allowing researchers and developers to focus on algorithmic innovation and real‑world transfer. It is compatible with the most popular simulation platforms (e.g., PyBullet, MuJoCo, Gazebo) and can be seamlessly integrated with deep‑learning back‑ends such as PyTorch and TensorFlow.

---

## Overview

Training robotic agents is a multi‑stage process that typically involves:

1. **Defining a simulation environment** – setting up physics parameters, sensors, and reward functions.
2. **Choosing a learning algorithm** – from classic Q‑learning to modern policy‑gradient methods.
3. **Collecting experience** – orchestrating roll‑outs, managing parallel workers, and handling replay buffers.
4. **Optimising the policy** – performing gradient updates, applying regularisation, and monitoring convergence.
5. **Evaluating and visualising results** – generating metrics, videos, and statistical reports.

RobRun‑Trainer unifies these stages under a clean, modular API. The core components are:

* **`EnvironmentWrapper`** – a thin layer that normalises the API of any supported simulator.
* **`PolicyBase`** – an abstract class for deterministic, stochastic, or hybrid policies.
* **`Trainer`** – the orchestrator that runs the training loop, handles logging, checkpointing, and optional curriculum learning.
* **`Metrics`** – a collection of utilities for real‑time plotting, TensorBoard integration, and CSV export.

The library is deliberately lightweight, with zero hard dependencies on a specific deep‑learning framework. Users can plug in their favourite neural‑network library by implementing the required forward‑pass interface. Comprehensive documentation, type hints, and example notebooks are provided to accelerate onboarding.

---

## Key Features

- **Framework‑agnostic design** – works with PyBullet, MuJoCo, Gazebo, and any custom OpenAI‑Gym‑compatible environment.
- **Modular policy architecture** – support for feed‑forward, recurrent, and hierarchical policies; easy to extend with custom layers.
- **Parallel data collection** – built‑in multi‑process and asynchronous workers to maximise GPU utilisation.
- **Curriculum learning support** – dynamic difficulty adjustment based on agent performance metrics.
- **Automatic checkpointing** – periodic saving of model weights, optimizer state, and training statistics.
- **Extensive logging** – integration with TensorBoard, Weights & Biases, and plain CSV for offline analysis.
- **Replay buffer variants** – uniform, prioritized, and episodic buffers, all with configurable capacity.
- **Safety‑aware wrappers** – optional torque limits, collision detection, and emergency stop callbacks for safe simulation.
- **Evaluation suite** – deterministic roll‑outs, success‑rate computation, and video rendering utilities.
- **Comprehensive type‑checking** – full use of Python’s `typing` module to catch errors early and improve IDE support.
- **Example projects** – ready‑to‑run notebooks for classic tasks such as reaching, pick‑and‑place, and quadruped locomotion.

---

## Configuration

RobRun‑Trainer relies on a single YAML configuration file (`config.yaml`) that describes the entire training pipeline. Below is a minimal example, followed by a description of each top‑level key.

```yaml
environment:
 name: "PyBullet/FetchReach-v1"
 wrapper:
    observation_normalization: true
    action_scaling: 1.0
    reward_shaping: null

policy:
 type: "MLPPolicy"
 hidden_layers: [256, 256]
 activation: "relu"
 output_distribution: "gaussian"

trainer:
 total_steps: 2_000_000
 batch_size: 256
 learning_rate: 3e-4
 optimizer: "Adam"
 gamma: 0.99
 lambda_: 0.95
 target_update_interval: 1000
 checkpoint_interval: 50000
 log_interval: 1000

logging:
 tensorboard: true
 csv_dir: "./logs/csv"
 video_dir: "./logs/videos"
 save_checkpoints: true
 checkpoint_dir: "./checkpoints"

replay_buffer:
 type: "PrioritizedReplay"
 capacity: 1_000_000
 alpha: 0.6
 beta_start: 0.4
 beta_frames: 1_000_000
```

### Explanation of major sections

| Section | Purpose | Important fields |
|---------|---------|------------------|
| **environment** | Selects the simulation backend and optional preprocessing. | `name` (Gym identifier), `wrapper` (normalisation, scaling). |
| **policy** | Declares the neural architecture and output distribution. | `type` (e.g., `MLPPolicy`, `RNNPolicy`), `hidden_layers`, `activation`. |
| **trainer** | Controls the learning loop, optimisation hyper‑parameters, and scheduling. | `total_steps`, `batch_size`, `learning_rate`, `gamma`, `lambda_`. |
| **logging** | Determines where and how metrics are stored. | `tensorboard`, `csv_dir`, `video_dir`, `checkpoint_dir`. |
| **replay_buffer** | Configures experience storage strategy. | `type` (Uniform, Prioritized, Episodic), `capacity`, `alpha`, `beta_*`. |

The configuration file can be overridden from the command line using the `--override` flag, e.g.:

```bash
python train.py --config config.yaml --override trainer.learning_rate=1e-4 trainer.total_steps=3_000_000
```

All numeric values are parsed as Python literals, allowing the use of underscores for readability.

---

## Usage Steps

### 1. Install the package

```bash
# Create a clean virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate # On Windows use `.venv\Scripts\activate`

# Install RobRun‑Trainer and optional extras
pip install "robrun-trainer[all]"
```

The `[all]` extra pulls in the most common simulation backends (`pybullet`, `mujoco-py`) and the TensorBoard visualiser. If you only need a subset, install the base package and add the required extras individually.

### 2. Prepare the environment

RobRun‑Trainer works with any Gym‑compatible environment. For custom simulators, implement the `EnvironmentWrapper` interface:

```python
from robrun.trainer.env import EnvironmentWrapper

class MyCustomWrapper(EnvironmentWrapper):
    def reset(self):
        # return initial observation
        ...

    def step(self, action):
        # return (obs, reward, done, info)
        ...

    # optional: implement render, close, seed, etc.
```

Place the wrapper module on the Python path and reference it in `config.yaml` under `environment.wrapper`.

### 3. Define or select a policy

The library ships with several ready‑made policies. To create a custom one, subclass `PolicyBase`:

```python
import torch
from robrun.trainer.policy import PolicyBase

class MyActorCritic(PolicyBase):
    def __init__(self, obs_dim, act_dim, hidden_sizes):
        super().__init__(obs_dim, act_dim)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden_sizes[0]),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            torch.nn.ReLU(),
        )
        self.mean_head = torch.nn.Linear(hidden_sizes[1], act_dim)
        self.value_head = torch.nn.Linear(hidden_sizes[1], 1)

    def forward(self, obs):
        x = self.net(obs)
        return self.mean_head(x), self.value_head(x)
```

Register the policy in `robrun.trainer.policy.registry` so that it can be selected via the YAML file.

### 4. Launch training

```bash
python train.py --config config.yaml
```

During execution you will see a live progress bar, periodic TensorBoard updates, and checkpoint files written to the directory specified in the configuration. To monitor TensorBoard:

```bash
tensorboard --logdir ./logs/tensorboard
```

### 5. Evaluate the trained agent

RobRun‑Trainer provides a helper script `evaluate.py`:

```bash
python evaluate.py \
 --checkpoint ./checkpoints/step_500000.pt \
 --env "PyBullet/FetchPickAndPlace-v1" \
 --episodes 20 \
 --render true
```

The script returns aggregate statistics (average return, success rate) and optionally records a video of each episode.

### 6. Transfer to real hardware (optional)

When moving from simulation to a physical robot, the same `PolicyBase` instance can be loaded on the robot’s control computer. Use the `RealWorldWrapper` to translate observations and actions to the robot’s native interface. The wrapper also enforces safety limits defined in the configuration.

---
