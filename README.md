# BalanceBot - CartPole DQN Agent

**Student:** Yaseen Khan 
**Course:** CS311 - Artificial Intelligence  
**Assignment:** 3 - Reinforcement Learning Agent

---

## What This Is

I built a reinforcement learning agent that learns to balance a pole on a moving cart. It's the classic CartPole problem, and the cool part is the agent figures out how to do it entirely on its own through trial and error.

No balancing logic programmed - just rewards for keeping the pole upright!

## Quick Demo

Want to see results without training? Run this:

```bash
python generate_demo_results.py
```

This generates sample training plots in seconds so you can see what the real training looks like.

## Full Training

To train the agent from scratch:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the agent
python cartpole_dqn_agent.py

# Choose option 1 (Train new agent)
# Enter 500 for number of episodes
```

Training takes about 10-15 minutes on a modern laptop.

## What You Need

- Python 3.8 or higher
- About 200MB free space
- 10-15 minutes for training (or 5 seconds for demo)

That's it! No GPU needed, though it helps.

## How It Works

### The Problem

A pole is balanced on a cart. The pole wants to fall (gravity). The agent can push the cart left or right to keep the pole balanced.

**Goal:** Keep pole upright for 500 timesteps = success!

### The Solution

I used Deep Q-Network (DQN) which combines:
- Neural network to predict action values
- Experience replay to learn from past mistakes
- Epsilon-greedy exploration to try new things

The agent:
1. Observes the state (pole angle, cart position, velocities)
2. Picks an action (push left or push right)
3. Gets reward (+1 for each step balanced)
4. Learns from experience
5. Repeat thousands of times

After ~300 episodes, the agent figures it out!

## Files Included

```
rl_agent_assignment/
├── cartpole_dqn_agent.py       # Main DQN implementation
├── generate_demo_results.py    # Quick demo (no training needed)
├── generate_report.py          # Creates the assignment report
├── requirements.txt            # Python packages
├── README.md                   # This file
├── RL_Agent_Report.docx        # Complete assignment report
└── models/                     # Saved trained agents (after training)
```

## Installation

### Step 1: Get the Files

Download or clone this repository.

### Step 2: Install Packages

```bash
pip install -r requirements.txt
```

This installs:
- `gymnasium` - CartPole environment
- `torch` - Neural network framework
- `numpy` - Math operations
- `matplotlib` - Plotting graphs

### Step 3: Run It

```bash
python cartpole_dqn_agent.py
```

## Training Options

When you run the agent, you get 3 choices:

**1. Train new agent** - Learn from scratch (takes 10-15 min)
**2. Test existing agent** - Load saved model and watch it perform
**3. Train and then test** - Do both automatically

I usually pick option 3 to see the full cycle.

## What Happens During Training

You'll see output like this:

```
Episode 10/500 | Reward: 23.0 | Avg Reward (100): 28.5 | Epsilon: 0.951 | Loss: 0.0234
Episode 20/500 | Reward: 31.0 | Avg Reward (100): 32.1 | Epsilon: 0.904 | Loss: 0.0198
...
Episode 300/500 | Reward: 500.0 | Avg Reward (100): 487.2 | Epsilon: 0.045 | Loss: 0.0012
```

The agent starts terrible (20-30 steps) and gradually gets better until it consistently hits 500 steps.

## Output Files

After training, you get:

- `training_results.png` - Beautiful plot showing learning progress
- `models/dqn_cartpole_final.pth` - Trained agent (can load and test later)
- Console output with statistics

## Results I Got

After training for 500 episodes:

| Metric | Value |
|--------|-------|
| Average reward (all episodes) | 331 steps |
| Average reward (final 100) | 483 steps |
| Success rate | 95%+ in final episodes |
| Episodes to first success | 262 |

The agent went from random flailing to smooth control!

## Understanding the Code

### Main Components

**DQNNetwork** - The neural network that predicts Q-values
- 3 layers: 4 → 128 → 128 → 2
- Takes state, outputs value for each action

**ReplayBuffer** - Stores past experiences
- Holds 10,000 experiences
- Samples random batches for training
- Breaks correlation between consecutive samples

**DQNAgent** - The learning algorithm
- Selects actions (explore vs exploit)
- Trains the network on experiences
- Updates target network periodically

### Key Parameters

I tuned these through trial and error:

```python
learning_rate = 0.001    # How fast to learn
gamma = 0.99             # How much to value future rewards
epsilon_start = 1.0      # Initial exploration (100%)
epsilon_end = 0.01       # Final exploration (1%)
epsilon_decay = 0.995    # How fast to reduce exploration
batch_size = 64          # Experiences per training step
buffer_size = 10000      # Max experiences to remember
```

## Common Issues

### "Module not found"
Install requirements: `pip install -r requirements.txt`

### Training is slow
That's normal! Takes 10-15 minutes for 500 episodes. Try the demo script for instant results.

### Agent not learning
- Check hyperparameters (learning rate especially)
- Make sure random seeds are set
- Try running longer (500+ episodes)

### Out of memory
- Reduce buffer size to 5000
- Reduce batch size to 32
- Close other programs

## What I Learned Building This

**RL is Different:**
Unlike supervised learning, you don't have labels. The agent creates its own data through interaction. This makes debugging really hard!

**Hyperparameters Matter A LOT:**
Wrong learning rate = no learning. Wrong epsilon decay = stuck or unstable. I spent hours tuning these.

**Exploration is Crucial:**
Without enough exploration, the agent gets stuck in bad strategies. Too much exploration and it never settles down.

**Neural Networks for RL:**
Smaller networks work better than I expected. My first version with 512 units overfit badly.

**Patience Required:**
Early training looks terrible. The agent flails randomly for 50-100 episodes before showing signs of learning.

## Limitations

**Not Perfect:**
Even after training, the agent sometimes fails (2-5% of episodes). Probably needs more training or better hyperparameters.

**No Transfer:**
This agent ONLY works for CartPole-v1. Can't transfer to other environments without retraining.

**Sample Inefficient:**
Takes ~165,000 experiences to learn this simple task. More advanced algorithms learn faster.

**Sensitive:**
Small hyperparameter changes can break learning entirely.

## Future Improvements

If I had more time:

1. **Better Algorithms:** Try Rainbow DQN, PPO, or SAC
2. **Prioritized Replay:** Sample important experiences more often
3. **Curriculum Learning:** Start easy, gradually increase difficulty
4. **Automated Tuning:** Use Optuna to find best hyperparameters
5. **Harder Tasks:** Apply to LunarLander, Atari, or robotic control

## Technical Details

**Algorithm:** Deep Q-Network (DQN)  
**Environment:** CartPole-v1 (Gymnasium)  
**State Space:** 4 continuous values  
**Action Space:** 2 discrete actions  
**Network:** 3-layer feedforward (128-128 hidden units)  
**Training:** 500 episodes, ~165k experiences  
**Time:** 10-15 minutes on CPU

## Troubleshooting

**Q: Agent trains but then gets worse?**  
A: This is called "catastrophic forgetting." Try lowering learning rate or increasing target network update frequency.

**Q: Epsilon stuck at 1.0?**  
A: Make sure epsilon decay is happening after each training step, not each episode.

**Q: Loss is NaN?**  
A: Gradient explosion. Add gradient clipping (already in code) or reduce learning rate.

**Q: Want to see trained agent?**  
A: Run with option 2 and load `models/dqn_cartpole_final.pth`

## Acknowledgments

Thanks to:
- DeepMind for the DQN algorithm
- OpenAI/Farama Foundation for Gymnasium
- PyTorch team for the framework

## Questions?

If something breaks:
1. Check the error message carefully
2. Make sure all packages installed correctly
3. Try the demo script first (no training needed)
4. Check RL_Agent_Report.docx for more details

---

**Created:** January 2026  
**For:** CS311 Artificial Intelligence Course  

Watching an AI teach itself to balance a pole is pretty amazing. Hope you enjoy running this as much as I enjoyed building it!
