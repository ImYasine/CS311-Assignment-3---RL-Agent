"""
BalanceBot - CartPole DQN Agent
Student: Yaseen Khan
Instructor: Daphane Olivar
Course: CS311 - Artificial Intelligence
Assignment 3: Reinforcement Learning Agent

This agent learns to balance a pole on a moving cart using Deep Q-Learning.
I built this to understand how RL agents learn from scratch through trial and error.
"""

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import os

# Setting random seeds so results are reproducible
# I learned this is important for debugging RL algorithms
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


class DQNNetwork(nn.Module):
    """
    Neural network for approximating Q-values.
    I'm using a simple 3-layer network because CartPole doesn't need anything fancy.
    """
    
    def __init__(self, state_size, action_size, hidden_size=128):
        """
        Initialize the network architecture.
        After some experimentation, I found 128 hidden units works well.
        """
        super(DQNNetwork, self).__init__()
        
        # Building a simple feedforward network
        # I tried 64 units first but 128 gave better results
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
    def forward(self, x):
        """
        Forward pass through the network.
        Using ReLU activation because it's standard and works well.
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        # No activation on output layer - raw Q-values
        return self.fc3(x)


class ReplayBuffer:
    """
    Experience replay buffer to store past experiences.
    This was confusing at first, but it helps break correlation between consecutive samples.
    """
    
    def __init__(self, capacity=10000):
        """
        Initialize buffer with maximum capacity.
        I'm using 10,000 because it's enough without using too much memory.
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """
        Add an experience to the buffer.
        Each experience is a tuple of (state, action, reward, next_state, done).
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """
        Sample a random batch of experiences.
        Random sampling helps avoid learning from correlated sequences.
        """
        batch = random.sample(self.buffer, batch_size)
        
        # Separating the batch into individual components
        states = torch.FloatTensor([e[0] for e in batch])
        actions = torch.LongTensor([e[1] for e in batch])
        rewards = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones = torch.FloatTensor([e[4] for e in batch])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return current size of buffer."""
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network agent for learning optimal policies.
    This is where all the RL magic happens!
    """
    
    def __init__(self, state_size, action_size):
        """
        Initialize the DQN agent with two networks and replay buffer.
        Using two networks (policy and target) was a key insight from the DQN paper.
        """
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters - I tuned these through trial and error
        self.gamma = 0.99          # Discount factor (how much we value future rewards)
        self.epsilon = 1.0         # Exploration rate (start exploring a lot)
        self.epsilon_min = 0.01    # Minimum exploration (always explore a little)
        self.epsilon_decay = 0.995 # How fast to reduce exploration
        self.learning_rate = 0.001 # Learning rate for optimizer
        self.batch_size = 64       # How many experiences to learn from at once
        self.update_target_every = 10  # How often to update target network
        
        # Creating the two networks
        # Policy network: actively learning
        # Target network: provides stable Q-value targets
        self.policy_net = DQNNetwork(state_size, action_size)
        self.target_net = DQNNetwork(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network is only for prediction
        
        # Adam optimizer - works better than SGD for this problem
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        
        # Experience replay buffer
        self.memory = ReplayBuffer(capacity=10000)
        
        # Tracking training progress
        self.steps = 0
        
    def select_action(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.
        This balances exploration (random) and exploitation (learned).
        """
        if training and random.random() < self.epsilon:
            # Explore: choose random action
            # Early in training, this happens a lot
            return random.randrange(self.action_size)
        else:
            # Exploit: choose best action according to current policy
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                # Pick action with highest Q-value
                return q_values.argmax().item()
    
    def remember(self, state, action, reward, next_state, done):
        """
        Store experience in replay buffer.
        This lets us learn from past experiences multiple times.
        """
        self.memory.push(state, action, reward, next_state, done)
    
    def train(self):
        """
        Train the agent on a batch of experiences.
        This is where the actual learning happens.
        """
        # Don't train if we don't have enough experiences yet
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample a batch from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Compute current Q-values
        # The network predicts Q-values for all actions
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values using Bellman equation
        # Q(s,a) = r + gamma * max_a' Q(s', a')
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            # If episode ended (done=1), there's no next state value
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss (how wrong our predictions are)
        # I'm using MSE loss which is standard for DQN
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        # Backpropagation - update network weights
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        # This was causing problems until I added it
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        # Update target network periodically
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def save(self, filename):
        """
        Save the trained model.
        Useful for testing later without retraining.
        """
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
        }, filename)
        print(f"Model saved to {filename}")
    
    def load(self, filename):
        """
        Load a trained model.
        """
        checkpoint = torch.load(filename)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        print(f"Model loaded from {filename}")


def train_agent(episodes=500, render=False, save_path='models'):
    """
    Main training loop for the agent.
    This is where we run the actual RL training process.
    """
    # Create the CartPole environment
    # I'm using the latest Gymnasium version
    env = gym.make('CartPole-v1', render_mode='human' if render else None)
    
    # Get environment information
    state_size = env.observation_space.shape[0]  # 4 values: position, velocity, angle, angular velocity
    action_size = env.action_space.n  # 2 actions: push left or push right
    
    print("="*60)
    print("TRAINING BALANCEBOT - CARTPOLE DQN AGENT")
    print("="*60)
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    print(f"Training for {episodes} episodes")
    print("="*60)
    
    # Initialize agent
    agent = DQNAgent(state_size, action_size)
    
    # Tracking metrics
    episode_rewards = []
    episode_losses = []
    moving_avg_rewards = []
    
    # Training loop
    for episode in range(episodes):
        # Reset environment for new episode
        state, _ = env.reset()
        total_reward = 0
        done = False
        episode_loss = []
        
        # Run episode until it ends
        while not done:
            # Agent selects action
            action = agent.select_action(state)
            
            # Execute action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store experience
            agent.remember(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.train()
            if loss > 0:
                episode_loss.append(loss)
            
            # Move to next state
            state = next_state
            total_reward += reward
        
        # Track episode metrics
        episode_rewards.append(total_reward)
        avg_loss = np.mean(episode_loss) if episode_loss else 0
        episode_losses.append(avg_loss)
        
        # Calculate moving average (last 100 episodes)
        if len(episode_rewards) >= 100:
            moving_avg = np.mean(episode_rewards[-100:])
        else:
            moving_avg = np.mean(episode_rewards)
        moving_avg_rewards.append(moving_avg)
        
        # Print progress every 10 episodes
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{episodes} | "
                  f"Reward: {total_reward:.1f} | "
                  f"Avg Reward (100): {moving_avg:.1f} | "
                  f"Epsilon: {agent.epsilon:.3f} | "
                  f"Loss: {avg_loss:.4f}")
        
        # Save model every 100 episodes
        if (episode + 1) % 100 == 0:
            os.makedirs(save_path, exist_ok=True)
            agent.save(f'{save_path}/dqn_cartpole_ep{episode+1}.pth')
    
    # Close environment
    env.close()
    
    # Save final model
    os.makedirs(save_path, exist_ok=True)
    agent.save(f'{save_path}/dqn_cartpole_final.pth')
    
    # Plot training results
    plot_training_results(episode_rewards, moving_avg_rewards, episode_losses)
    
    return agent, episode_rewards, moving_avg_rewards


def plot_training_results(rewards, moving_avg, losses):
    """
    Visualize training progress.
    These plots help understand how well the agent learned.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot rewards
    episodes = range(1, len(rewards) + 1)
    ax1.plot(episodes, rewards, alpha=0.6, color='blue', label='Episode Reward')
    ax1.plot(episodes, moving_avg, color='red', linewidth=2, label='Moving Average (100 episodes)')
    ax1.axhline(y=500, color='green', linestyle='--', label='Goal (500 steps)', linewidth=2)
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Training Progress: Reward per Episode', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(episodes, losses, color='orange', alpha=0.7)
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Average Loss', fontsize=12)
    ax2.set_title('Training Progress: Loss per Episode', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    print("\nTraining plots saved to training_results.png")
    plt.close()


def test_agent(agent, episodes=10, render=True):
    """
    Test the trained agent.
    This shows how well the agent performs after training.
    """
    env = gym.make('CartPole-v1', render_mode='human' if render else None)
    
    print("\n" + "="*60)
    print("TESTING TRAINED AGENT")
    print("="*60)
    
    test_rewards = []
    
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done:
            # Use learned policy (no exploration)
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state = next_state
            total_reward += reward
            steps += 1
        
        test_rewards.append(total_reward)
        print(f"Test Episode {episode + 1}: {total_reward} steps")
    
    env.close()
    
    avg_reward = np.mean(test_rewards)
    print(f"\nAverage Performance: {avg_reward:.1f} steps")
    print(f"Success Rate: {sum(1 for r in test_rewards if r >= 500) / len(test_rewards) * 100:.1f}%")
    
    return test_rewards


def main():
    """
    Main function to run training or testing.
    I added options so you can train new agents or test existing ones.
    """
    print("\nBalanceBot - CartPole DQN Agent")
    print("="*60)
    print("1. Train new agent")
    print("2. Test existing agent")
    print("3. Train and then test")
    
    choice = input("\nChoose option (1-3): ").strip()
    
    if choice == '1':
        # Train new agent
        episodes = int(input("Number of training episodes (default 500): ") or "500")
        agent, rewards, moving_avg = train_agent(episodes=episodes)
        print("\nTraining complete!")
        
    elif choice == '2':
        # Test existing agent
        model_path = input("Model path (default: models/dqn_cartpole_final.pth): ").strip()
        if not model_path:
            model_path = 'models/dqn_cartpole_final.pth'
        
        # Create agent and load model
        env = gym.make('CartPole-v1')
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n
        env.close()
        
        agent = DQNAgent(state_size, action_size)
        agent.load(model_path)
        
        # Test the agent
        test_agent(agent, episodes=10, render=True)
        
    elif choice == '3':
        # Train and test
        episodes = int(input("Number of training episodes (default 500): ") or "500")
        agent, rewards, moving_avg = train_agent(episodes=episodes)
        print("\nTraining complete! Now testing...")
        test_agent(agent, episodes=5, render=True)
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
