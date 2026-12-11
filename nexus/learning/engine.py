"""Canonical dependency-free learning engine and thin compatibility factories."""
from __future__ import annotations

import math, random, threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping

from ..checkpoint import default_store

def softmax(scores):
    peak = max(scores)
    exps = [math.exp(s - peak) for s in scores]
    total = sum(exps)
    return [v / total for v in exps]

def unpack_reset(result):
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], Mapping):
        return result[0], dict(result[1])
    return result, {}

def unpack_step(outcome):
    n = len(outcome)
    if n == 5:
        observation, reward, terminated, truncated, info = outcome
        terminated, truncated = bool(terminated), bool(truncated)
        return observation, float(reward), terminated or truncated, dict(info or {}), terminated, truncated
    if n == 4:
        observation, reward, done, info = outcome
        done = bool(done)
        return observation, float(reward), done, dict(info or {}), done, False
    if n == 3:
        observation, reward, done = outcome
        done = bool(done)
        return observation, float(reward), done, {}, done, False
    raise ValueError("step() must return 3, 4 or 5 values, got %d" % n)

def _mean(values):
    return sum(values) / len(values) if values else 0.0

def _std(values):
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))

def _standardise(values):
    if not values:
        return []
    mean, deviation = _mean(values), _std(values)
    return [v - mean for v in values] if deviation < 1e-8 else [(v - mean) / deviation for v in values]

def _rows(x):
    values = list(x)
    if not values:
        raise ValueError("x must not be empty")
    if all(isinstance(v, (int, float)) for v in values):
        return [[float(v)] for v in values]
    return [[float(v) for v in row] for row in values]

def linear_sgd_step(weights, bias, rows, targets, lr):
    count = len(rows)
    grad_w, grad_b, loss = [0.0] * len(weights), 0.0, 0.0
    for row, target in zip(rows, targets):
        error = sum(w * v for w, v in zip(weights, row)) + bias - float(target)
        loss += error * error
        grad_b += 2 * error / count
        for index, value in enumerate(row):
            grad_w[index] += 2 * error * value / count
    return [w - lr * g for w, g in zip(weights, grad_w)], bias - lr * grad_b, loss / count


class ValueFunction:
    def __init__(self, lr=0.01):
        if lr <= 0:
            raise ValueError("value lr must be positive")
        self.lr, self.weights, self.bias = lr, None, 0.0
    def _ensure(self, size):
        if self.weights is None:
            self.weights = [0.0] * size
        elif len(self.weights) != size:
            raise ValueError("expected %d features, got %d" % (len(self.weights), size))
    def value(self, state):
        self._ensure(len(state))
        return sum(w * v for w, v in zip(self.weights or [], state)) + self.bias
    def fit(self, states, targets, epochs=1):
        if len(states) != len(targets):
            raise ValueError("states and targets must have the same length")
        if not states:
            return
        self._ensure(len(states[0]))
        for _ in range(epochs):
            self.weights, self.bias, _ = linear_sgd_step(self.weights or [], self.bias, states, targets, self.lr)


class MLPPolicy:
    def __init__(self, n_actions, hidden_sizes=(32,), n_features=None, rng=None):
        if n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        hidden = tuple(int(s) for s in hidden_sizes)
        if any(s < 1 for s in hidden):
            raise ValueError("hidden_sizes must contain positive integers")
        self.n_actions, self.hidden_sizes, self.n_features = n_actions, hidden, n_features
        self.rng = rng or random.Random()
        self.layer_sizes = [n_features, *hidden, n_actions] if n_features is not None else None
        self.weights, self.biases = [], []
    def ensure(self, state):
        size = len(state)
        if self.weights:
            if size != self.layer_sizes[0]:
                raise ValueError("expected %d features, got %d" % (self.layer_sizes[0], size))
            return
        if self.layer_sizes is not None and self.layer_sizes[0] != size:
            raise ValueError("expected %d features, got %d" % (self.layer_sizes[0], size))
        self.n_features, self.layer_sizes = size, [size, *self.hidden_sizes, self.n_actions]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(self.layer_sizes, self.layer_sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append([[self.rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)])
            self.biases.append([0.0] * fan_out)
    def _forward(self, state):
        self.ensure(state)
        activations = [[float(v) for v in state]]
        last = len(self.weights) - 1
        for layer, (matrix, bias) in enumerate(zip(self.weights, self.biases)):
            scores = [sum(w * v for w, v in zip(row, activations[layer])) + bias[i] for i, row in enumerate(matrix)]
            activations.append(softmax(scores) if layer == last else [math.tanh(x) for x in scores])
        return activations
    def probs(self, state):
        return self._forward(state)[-1]
    def apply_gradient(self, state, dlogits, lr):
        if len(dlogits) != self.n_actions:
            raise ValueError("expected %d output gradients" % self.n_actions)
        activations, delta = self._forward(state), [float(d) for d in dlogits]
        grad_w, grad_b = [], []
        for layer in range(len(self.weights) - 1, -1, -1):
            previous = activations[layer]
            grad_w.append([[delta[i] * v for v in previous] for i in range(len(self.weights[layer]))])
            grad_b.append(list(delta))
            if layer == 0:
                break
            hidden = activations[layer]
            delta = [sum(delta[i] * self.weights[layer][i][j] for i in range(len(delta))) * (1.0 - hidden[j] * hidden[j]) for j in range(len(hidden))]
        grad_w.reverse()
        grad_b.reverse()
        for layer, (matrix, gradient) in enumerate(zip(self.weights, grad_w)):
            self.weights[layer] = [[w + lr * d for w, d in zip(row, grad)] for row, grad in zip(matrix, gradient)]
            self.biases[layer] = [b + lr * d for b, d in zip(self.biases[layer], grad_b[layer])]
    def state_dict(self):
        return {"n_actions": self.n_actions, "hidden_sizes": list(self.hidden_sizes), "n_features": self.n_features, "layer_sizes": list(self.layer_sizes or []), "weights": self.weights, "biases": self.biases}
    def load_state_dict(self, data):
        if tuple(data["hidden_sizes"]) != self.hidden_sizes or data["n_actions"] != self.n_actions:
            raise ValueError("MLP checkpoint does not match policy architecture")
        self.n_features = data["n_features"]
        self.layer_sizes = list(data["layer_sizes"]) if data["layer_sizes"] else None
        self.weights = [[[float(v) for v in row] for row in layer] for layer in data["weights"]]
        self.biases = [[float(v) for v in layer] for layer in data["biases"]]


@dataclass
class RolloutBatch:
    experiences: List[Dict[str, Any]] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    episodes: int = 0
    truncated: int = 0
    def stats(self):
        tail = self.rewards[-min(10, len(self.rewards)):]
        return {"episodes": self.episodes, "mean_reward": sum(tail) / len(tail) if tail else 0.0, "best_reward": max(self.rewards) if self.rewards else 0.0, "transitions": len(self.experiences), "truncated": self.truncated}
    def update(self, engine):
        return engine.update(self.experiences)

def collect_episode(env, policy, max_steps, *, seed=None, act_lock=None):
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if seed is not None:
        try:
            reset_result = env.reset(seed=seed)
        except TypeError:
            reset_result = env.reset()
    else:
        reset_result = env.reset()
    state, _ = unpack_reset(reset_result)
    experiences, total_reward, truncated_count = [], 0.0, 0
    for step_index in range(max_steps):
        if act_lock is None:
            action = policy.act(state)
        else:
            with act_lock:
                action = policy.act(state)
        observation, reward, done, _, terminated, truncated = unpack_step(env.step(action))
        if step_index == max_steps - 1 and not done:
            truncated = True
        experiences.append({"state": state, "action": action, "reward": reward, "next_state": observation, "done": terminated, "terminated": terminated, "truncated": truncated})
        total_reward += float(reward)
        truncated_count += int(truncated)
        state = observation
        if done:
            break
    return experiences, total_reward, truncated_count

def _make_env(factory, seed):
    attempts = ((lambda: factory(seed=seed),) if seed is not None else ()) + (lambda: factory(), lambda: factory(seed))
    for attempt in attempts:
        try:
            return attempt()
        except TypeError:
            continue
    raise TypeError("env_factory must accept seed=, no arguments, or positional seed")


class ParallelRollout:
    def __init__(self, env_factory, policy, *, workers=2, seed=None):
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.env_factory, self.policy, self.workers, self.seed = env_factory, policy, workers, seed
        self.act_lock = threading.Lock()
    def _collect(self, episodes, max_steps, worker_id):
        batch = RolloutBatch()
        offset = None if self.seed is None else self.seed + worker_id
        env = _make_env(self.env_factory, offset)
        try:
            for episode_index in range(episodes):
                seed = None if offset is None else offset + episode_index
                experiences, reward, truncated = collect_episode(env, self.policy, max_steps, seed=seed, act_lock=self.act_lock)
                batch.experiences.extend(experiences)
                batch.rewards.append(reward)
                batch.truncated += truncated
                batch.episodes += 1
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        return batch
    def collect(self, episodes, max_steps):
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        counts = [episodes // self.workers] * self.workers
        for index in range(episodes % self.workers):
            counts[index] += 1
        active = [(index, count) for index, count in enumerate(counts) if count > 0]
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            batches = list(pool.map(lambda pair: self._collect(pair[1], max_steps, pair[0]), active))
        result = RolloutBatch()
        for batch in batches:
            result.experiences.extend(batch.experiences)
            result.rewards.extend(batch.rewards)
            result.truncated += batch.truncated
            result.episodes += batch.episodes
        return result


class Policy:
    CHECKPOINT_FORMAT = "nexus-ppo-engine-v2"
    LEGACY_FORMAT = "nexus-ppo-engine-v1"
    GRPO_FORMAT = "nexus-grpo-v1"
    PPO_FORMAT = "nexus-ppo-v1"
    _HYPERPARAMETERS = "n_actions n_features lr gamma clip epochs seed mode advantage lam ent_coef beta hidden_sizes value_lr normalize_advantage minibatch_size value_epochs group_size epsilon".split()
    def __init__(self, n_actions, n_features=None, lr=0.01, gamma=0.99, clip=0.2, epochs=4, seed=None, mode="ppo", advantage="gae", lam=0.95, ent_coef=0.0, beta=0.0, hidden_sizes=(), value_lr=None, normalize_advantage=True, minibatch_size=None, *, value_epochs=1, group_size=4, epsilon=1e-8):
        if n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        if lr <= 0 or not 0 <= gamma <= 1 or clip <= 0 or epochs < 1:
            raise ValueError("invalid hyperparameters")
        if mode not in ("ppo", "grpo") or advantage not in ("gae", "mc", "group"):
            raise ValueError("invalid mode or advantage")
        if not 0 <= lam <= 1 or value_epochs < 1 or epsilon <= 0 or group_size < 2 or (minibatch_size is not None and minibatch_size < 0) or ent_coef < 0 or beta < 0 or (value_lr is not None and value_lr <= 0):
            raise ValueError("invalid hyperparameters")
        self.n_actions, self.n_features, self.lr, self.gamma, self.clip, self.epochs, self.seed = int(n_actions), n_features, float(lr), float(gamma), float(clip), int(epochs), seed
        self.mode, self.advantage, self.lam, self.ent_coef, self.beta = mode, advantage, float(lam), float(ent_coef), float(beta)
        self.hidden_sizes = tuple(int(s) for s in hidden_sizes)
        if any(s < 1 for s in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        self.normalize_advantage, self.minibatch_size, self.value_epochs, self.group_size, self.epsilon = bool(normalize_advantage), minibatch_size, int(value_epochs), int(group_size), float(epsilon)
        self.rng, self.weights, self.baseline, self.steps, self.episodes = random.Random(seed), None, 0.0, 0, 0
        self._value_lr = value_lr
        self.value = ValueFunction(lr if value_lr is None else value_lr)
        self._use_critic = advantage == "gae" or value_lr is not None
        self.policy_type = "mlp" if self.hidden_sizes else "linear"
        self._mlp = MLPPolicy(self.n_actions, self.hidden_sizes, n_features, self.rng) if self.hidden_sizes else None
    def rng_state(self):
        return list(self.rng.getstate())
    @staticmethod
    def _decode_rng_state(state):
        def restore(value):
            return tuple(restore(item) for item in value) if isinstance(value, (list, tuple)) else value
        restored = restore(state)
        if not isinstance(restored, tuple) or len(restored) != 3:
            raise ValueError("invalid RNG state in checkpoint")
        return restored
    def load_rng_state(self, state):
        self.rng.setstate(self._decode_rng_state(state))
    def training_state(self):
        return {"steps": self.steps, "episodes": self.episodes}
    def load_training_state(self, state):
        self.steps, self.episodes = int(state.get("steps", 0)), int(state.get("episodes", 0))
    def _ensure_weights(self, state):
        size = len(state)
        if self.n_features is None:
            self.n_features = size
        elif size != self.n_features:
            raise ValueError("expected %d features, got %d" % (self.n_features, size))
        if self.weights is None:
            self.weights = [[self.rng.uniform(-0.1, 0.1) for _ in range(size)] for _ in range(self.n_actions)]
    def _prepare(self, state):
        if self._mlp is not None:
            self._mlp.ensure(state)
            self.n_features = self._mlp.n_features
        else:
            self._ensure_weights(state)
    def probs(self, state):
        if self._mlp is not None:
            result = self._mlp.probs(state)
            self.n_features = self._mlp.n_features
            return result
        self._ensure_weights(state)
        return softmax([sum(w * v for w, v in zip(row, state)) for row in self.weights or []])
    def act(self, state, greedy=False):
        probabilities = self.probs(state)
        if greedy:
            return max(range(len(probabilities)), key=probabilities.__getitem__)
        threshold, cumulative = self.rng.random(), 0.0
        for action, probability in enumerate(probabilities):
            cumulative += probability
            if threshold <= cumulative:
                return action
        return self.n_actions - 1
    def _initialised(self):
        return bool(self._mlp.weights) if self._mlp is not None else self.weights is not None
    def _apply_gradient(self, state, action, old_probability, advantage, reference=None):
        probabilities = self.probs(state)
        ratio = probabilities[action] / old_probability if old_probability > 1e-12 else 1.0
        if (advantage >= 0 and ratio > 1 + self.clip) or (advantage < 0 and ratio < 1 - self.clip):
            return False, 0.0
        scale = advantage * (ratio if old_probability > 1e-12 else 0.0)
        grads = [scale * ((1.0 if i == action else 0.0) - p) for i, p in enumerate(probabilities)]
        if self.ent_coef:
            entropy = -sum(p * math.log(max(p, 1e-12)) for p in probabilities)
            grads = [g - self.ent_coef * p * (math.log(max(p, 1e-12)) + entropy) for g, p in zip(grads, probabilities)]
        kl = 0.0
        if reference is not None and self.beta:
            logs = [math.log(max(p, 1e-12) / max(ref, 1e-12)) for p, ref in zip(probabilities, reference)]
            kl = sum(p * log for p, log in zip(probabilities, logs))
            grads = [g - self.beta * (p * (log + 1.0) - ref) for g, p, ref, log in zip(grads, probabilities, reference, logs)]
        self._prepare(state)
        if self._mlp is not None:
            self._mlp.apply_gradient(state, grads, self.lr)
        else:
            for candidate, gradient in enumerate(grads):
                for index, value in enumerate(state):
                    self.weights[candidate][index] += self.lr * gradient * value
        return True, kl
    def _update(self, transitions, advantages, references=None):
        applied, kl_values = 0, []
        for _ in range(self.epochs):
            for index, ((state, action, old_probability, _), advantage) in enumerate(zip(transitions, advantages)):
                updated, kl = self._apply_gradient(state, action, old_probability, advantage, references[index] if references else None)
                applied += int(updated)
                if updated and self.beta:
                    kl_values.append(kl)
        return applied, kl_values
    @staticmethod
    def _returns(transitions, gamma):
        result, running = [0.0] * len(transitions), 0.0
        for index in range(len(transitions) - 1, -1, -1):
            item = transitions[index]
            terminated = bool(item.get("terminated", item.get("done", False)))
            running = float(item["reward"]) + (0.0 if terminated else gamma * running)
            result[index] = running
        return result
    def _score_advantages(self, scores):
        mean, deviation = _mean(scores), _std(scores)
        return [(score - mean) / (deviation + self.epsilon) if deviation > self.epsilon else 0.0 for score in scores]
    def _flat_advantages(self, transitions, next_states, terminated_flags):
        states, rewards = [t[0] for t in transitions], [t[3] for t in transitions]
        if self.advantage == "gae":
            values = [self.value.value(s) for s in states]
            next_values = [0.0 if done else self.value.value(s) for s, done in zip(next_states, terminated_flags)]
            gae, reversed_advantages = 0.0, []
            for index in range(len(transitions) - 1, -1, -1):
                delta = rewards[index] + self.gamma * next_values[index] - values[index]
                gae = delta + self.gamma * self.lam * (0.0 if terminated_flags[index] else 1.0) * gae
                reversed_advantages.append(gae)
            advantages = list(reversed(reversed_advantages))
            return advantages, [a + v for a, v in zip(advantages, values)]
        result, running = [0.0] * len(transitions), 0.0
        for index in range(len(transitions) - 1, -1, -1):
            # A terminated transition ends its episode: returns must not leak
            # into the previous episode in a multi-episode batch.
            running = rewards[index] + (0.0 if terminated_flags[index] else self.gamma * running)
            result[index] = running
        if self.advantage == "mc":
            advantages = [r - (self.value.value(s) if self._use_critic else self.baseline) for r, s in zip(result, states)]
            return advantages, result
        return self._score_advantages(rewards), result
    def update(self, experiences):
        if not experiences:
            raise ValueError("experiences must not be empty")
        if self.advantage == "group":
            return self.update_groups(experiences)
        transitions, next_states, terminated_flags, truncated_flags = [], [], [], []
        for experience in experiences:
            state, action = tuple(float(v) for v in experience["state"]), int(experience["action"])
            if not 0 <= action < self.n_actions:
                raise ValueError("action out of range: %d" % action)
            transitions.append((state, action, self.probs(state)[action], float(experience["reward"])))
            next_states.append(tuple(float(v) for v in experience.get("next_state", state)))
            terminated_flags.append(bool(experience.get("terminated", experience.get("done", True))))
            truncated_flags.append(bool(experience.get("truncated", False)))
        advantages, returns = self._flat_advantages(transitions, next_states, terminated_flags)
        indices = list(range(len(transitions)))
        self.rng.shuffle(indices)
        self.steps += len(transitions)
        size = self.minibatch_size or len(indices)
        applied = 0
        for start in range(0, len(indices), size):
            batch = indices[start:start + size]
            values = [advantages[index] for index in batch]
            scaled = _standardise(values) if self.normalize_advantage and len(batch) > 1 else values
            applied += self._update([transitions[index] for index in batch], scaled)[0]
        if self._use_critic:
            self.value.fit([t[0] for t in transitions], returns, epochs=self.value_epochs)
        self.baseline += 0.1 * (_mean(returns) - self.baseline)
        return {"updates": applied, "baseline": self.baseline, "mean_return": _mean(returns), "mean_advantage": _mean(advantages), "advantage_std": _std(advantages), "truncated": sum(truncated_flags)}
    def update_groups(self, groups):
        if not groups:
            raise ValueError("groups must not be empty")
        flat, group_scores = [], []
        for group in groups:
            if not group:
                continue
            scored = []
            for trajectory in group:
                experiences = [trajectory] if isinstance(trajectory, Mapping) else trajectory
                if not experiences:
                    continue
                items = []
                for experience in experiences:
                    state, action = tuple(float(v) for v in experience["state"]), int(experience["action"])
                    if not 0 <= action < self.n_actions:
                        raise ValueError("action out of range: %d" % action)
                    items.append({"state": state, "action": action, "reward": float(experience["reward"]), "terminated": bool(experience.get("terminated", experience.get("done", False))), "old_probability": self.probs(state)[action]})
                scored.append((items, sum(self._returns(items, self.gamma))))
            scores = [score for _, score in scored]
            group_scores.extend(scores)
            mean, deviation = _mean(scores), _std(scores)
            for items, score in scored:
                advantage = (score - mean) / (deviation + self.epsilon) if deviation > self.epsilon else 0.0
                flat.extend((item["state"], item["action"], item["old_probability"], advantage) for item in items)
        if not flat:
            raise ValueError("groups must contain at least one transition")
        self.steps += len(flat)
        references = [self.probs(item[0]) for item in flat] if self._initialised() else None
        applied, kl_values = self._update(flat, [item[3] for item in flat], references)
        advantages = [item[3] for item in flat]
        return {"updates": applied, "groups": len(groups), "transitions": len(flat), "mean_advantage": _mean(advantages), "advantage_std": _std(advantages), "mean_reward": _mean(group_scores), "kl": _mean(kl_values)}
    def learn(self, env, episodes=100, max_steps=20):
        if episodes < 1 or max_steps < 1:
            raise ValueError("episodes and max_steps must be >= 1")
        grouped = self.advantage == "group" and self.mode == "grpo"
        rewards, last_stats, total_updates, truncated_total = [], {}, 0, 0
        for _ in range(episodes):
            self.episodes += 1
            trajectories, experiences = [], []
            for _ in range(self.group_size if grouped else 1):
                experiences, reward, truncated = collect_episode(env, self, max_steps)
                trajectories.append(experiences)
                rewards.append(reward)
                truncated_total += truncated
            last_stats = self.update_groups([trajectories]) if grouped else self.update(experiences)
            total_updates += int(last_stats["updates"])
        tail = rewards[-min(10, len(rewards)):]
        result = {"episodes": episodes, "mean_reward": sum(tail) / len(tail), "best_reward": max(rewards), "updates": total_updates, "truncated": truncated_total}
        result.update({k: v for k, v in last_stats.items() if k not in ("updates", "groups", "truncated")})
        return result
    def hyperparameters(self):
        values = (self.n_actions, self.n_features, self.lr, self.gamma, self.clip, self.epochs, self.seed, self.mode, self.advantage, self.lam, self.ent_coef, self.beta, list(self.hidden_sizes), self._value_lr, self.normalize_advantage, self.minibatch_size, self.value_epochs, self.group_size, self.epsilon)
        return dict(zip(self._HYPERPARAMETERS, values))
    def state_dict(self):
        payload = {"format": self.GRPO_FORMAT if self.mode == "grpo" else self.CHECKPOINT_FORMAT, "checkpoint_version": 2, "hyperparameters": self.hyperparameters(), "weights": self.weights, "baseline": self.baseline, "rng_state": self.rng_state(), "training_state": self.training_state()}
        payload.update({"policy": self.policy_type, "use_critic": self._use_critic,
                        "value_weights": self.value.weights, "value_bias": self.value.bias,
                        "mlp": self._mlp.state_dict() if self._mlp is not None else None})
        return payload
    @staticmethod
    def _checkpoint_weights(weights, n_actions, n_features):
        try:
            rows = [[float(value) for value in row] for row in weights]
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint weights are malformed: %s" % exc) from exc
        if len(rows) != n_actions:
            raise ValueError("checkpoint has %d action rows, expected %d" % (len(rows), n_actions))
        if rows:
            width = len(rows[0])
            if any(len(row) != width for row in rows):
                raise ValueError("checkpoint weight rows have inconsistent lengths")
            if n_features is not None and width != int(n_features):
                raise ValueError("checkpoint weight width is %d, expected %d" % (width, n_features))
        return rows
    def load_state_dict(self, data):
        if not isinstance(data, Mapping):
            raise ValueError("policy checkpoint must be a mapping")
        weights = data.get("weights")
        if weights is not None:
            weights = self._checkpoint_weights(weights, self.n_actions, self.n_features)
        use_critic = bool(data["use_critic"]) if "use_critic" in data else self._use_critic
        value_weights = data.get("value_weights")
        if value_weights is not None:
            try:
                value_weights = [float(value) for value in value_weights]
            except (TypeError, ValueError) as exc:
                raise ValueError("checkpoint value weights are malformed: %s" % exc) from exc
            expected = self.n_features if self.n_features is not None else (len(weights[0]) if weights else None)
            if expected is not None and len(value_weights) != expected:
                raise ValueError("checkpoint value weights have width %d, expected %d"
                                 % (len(value_weights), expected))
        mlp = data.get("mlp")
        mlp_state = None
        if mlp:
            if self._mlp is None:
                raise ValueError("checkpoint contains MLP weights for a linear engine")
            if not isinstance(mlp, Mapping):
                raise ValueError("malformed MLP checkpoint: not a mapping")
            try:
                hidden = tuple(int(size) for size in mlp["hidden_sizes"])
                actions = int(mlp["n_actions"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("malformed MLP checkpoint: %s" % exc) from exc
            if hidden != self.hidden_sizes or actions != self.n_actions:
                raise ValueError("MLP checkpoint does not match policy architecture")
            # Load into a throwaway network so a corrupt layer cannot leave the
            # live policy half-updated.
            mlp_state = MLPPolicy(self.n_actions, self.hidden_sizes,
                                  mlp.get("n_features"), self.rng)
            try:
                mlp_state.load_state_dict(mlp)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("malformed MLP checkpoint: %s" % exc) from exc
        try:
            baseline = float(data.get("baseline", 0.0))
            value_bias = float(data.get("value_bias", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint baseline must be numeric: %s" % exc) from exc
        rng_state = self._decode_rng_state(data.get("rng_state", self.rng_state()))
        training = data.get("training_state", {})
        if not isinstance(training, Mapping):
            raise ValueError("training_state must be a mapping")
        steps, episodes = int(training.get("steps", 0)), int(training.get("episodes", 0))
        # Everything is validated; only now mutate the live engine so a bad
        # checkpoint cannot leave it half-loaded.
        self.weights, self.baseline = weights, baseline
        self._use_critic = use_critic
        if value_weights is not None:
            self.value.weights, self.value.bias = value_weights, value_bias
        if mlp_state is not None:
            self._mlp = mlp_state
            self.n_features = mlp_state.n_features
        elif weights and self.n_features is None and weights[0]:
            self.n_features = len(weights[0])
        self.rng.setstate(rng_state)
        self.steps, self.episodes = steps, episodes
    def save(self, path):
        return default_store.save(path, self.state_dict())
    @classmethod
    def load(cls, path):
        data = default_store.load(path)
        fmt = data.get("format")
        grpo = fmt == cls.GRPO_FORMAT
        supported = (cls.CHECKPOINT_FORMAT, cls.LEGACY_FORMAT, cls.GRPO_FORMAT, cls.PPO_FORMAT)
        if fmt not in supported or (cls is not Policy and grpo != (cls.CHECKPOINT_FORMAT == cls.GRPO_FORMAT)):
            raise ValueError("unsupported checkpoint format: %r" % (fmt,))
        hyperparameters = data.get("hyperparameters")
        if not isinstance(hyperparameters, Mapping):
            raise ValueError("checkpoint is missing a hyperparameters mapping")
        defaults = dict(mode="grpo" if grpo else "ppo", advantage="group" if grpo else "gae", lam=0.95, seed=None, ent_coef=0.0, beta=0.0, hidden_sizes=(), value_lr=0.01, normalize_advantage=fmt != cls.LEGACY_FORMAT, minibatch_size=0, value_epochs=1, group_size=4, epsilon=1e-8)
        defaults.update(hyperparameters)
        engine = cls(**defaults)
        engine.load_state_dict(data)
        return engine


class Trainer:
    def __init__(self, lr=0.05, epochs=200):
        if lr <= 0 or epochs < 1:
            raise ValueError("invalid hyperparameters")
        self.lr, self.epochs, self.weights, self.bias, self.history, self._fitted = lr, epochs, [], 0.0, [], False
    def fit(self, x, y):
        rows, targets = _rows(x), [float(v) for v in y]
        if len(rows) != len(targets):
            raise ValueError("x and y must have the same length")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise ValueError("all rows in x must have the same length")
        self.weights, self.bias, self.history, self._fitted = [0.0] * width, 0.0, [], True
        for _ in range(self.epochs):
            self.weights, self.bias, loss = linear_sgd_step(self.weights, self.bias, rows, targets, self.lr)
            self.history.append(loss)
        return {"weights": list(self.weights), "bias": self.bias, "history": list(self.history)}
    def predict(self, x):
        if not self._fitted:
            raise RuntimeError("call fit() before predict()")
        return [sum(w * v for w, v in zip(self.weights, row)) + self.bias for row in _rows(x)]


class BanditEnv:
    n_actions = 3
    def __init__(self, seed=None):
        self.rng, self.state = random.Random(seed), 0.0
    def reset(self):
        self.state = float(self.rng.choice([-1.0, 0.0, 1.0]))
        return [self.state]
    def step(self, action):
        reward = 1.0 if action == int(self.state) + 1 else -0.2
        self.state = 0.0
        return [self.state], reward, True, {}

def _as_features(observation):
    if hasattr(observation, "tolist"):
        observation = observation.tolist()
    if isinstance(observation, (int, float)):
        return [float(observation)]
    if not isinstance(observation, (list, tuple)):
        raise TypeError("unsupported observation type: %s" % type(observation).__name__)
    features = []
    for value in observation:
        if isinstance(value, (list, tuple)):
            features.extend(float(v) for v in value)
        else:
            features.append(float(value))
    return features


class GymEnvAdapter:
    def __init__(self, env_id, seed=None, render_mode=None):
        try:
            import gymnasium as gym  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Gymnasium support requires: python -m pip install -e '.[gym]'") from exc
        self.env = gym.make(env_id, render_mode=render_mode) if render_mode else gym.make(env_id)
        self.seed, self._first_reset = seed, True
        self.action_space, self.observation_space = self.env.action_space, self.env.observation_space
        if not hasattr(self.action_space, "n"):
            raise ValueError("GymEnvAdapter only supports discrete action spaces")
        self.n_actions = int(self.action_space.n)
    def reset(self, *, seed=None, options=None):
        reset_seed = self.seed if seed is None and self._first_reset else seed
        observation, info = unpack_reset(self.env.reset(seed=reset_seed, options=options))
        self._first_reset = False
        return _as_features(observation), dict(info or {})
    def step(self, action):
        observation, reward, _, info, terminated, truncated = unpack_step(self.env.step(int(action)))
        return _as_features(observation), reward, terminated, truncated, info
    def close(self):
        self.env.close()
    def __enter__(self):
        return self
    def __exit__(self, *exc_info):
        self.close()

class PPO(Policy):
    CHECKPOINT_FORMAT = "nexus-ppo-v1"
    def __init__(self, n_actions, n_features=None, lr=0.1, gamma=0.95, clip=0.2, epochs=4, seed=None, **kw):
        defaults = dict(mode="ppo", advantage="mc", normalize_advantage=False)
        defaults.update(kw)
        super().__init__(n_actions, n_features, lr, gamma, clip, epochs, seed, **defaults)

class PPOEngine(Policy):
    CHECKPOINT_FORMAT = "nexus-ppo-engine-v2"
    LEGACY_FORMAT = "nexus-ppo-engine-v1"
    def __init__(self, n_actions, n_features=None, lr=0.1, gamma=0.99, lam=0.95, clip=0.2, epochs=4, minibatch_size=0, value_lr=0.01, value_epochs=1, normalize_advantage=True, ent_coef=0.0, hidden_sizes=(), seed=None, **kw):
        defaults = dict(mode="ppo", advantage="gae", lam=lam, minibatch_size=minibatch_size, value_lr=value_lr, value_epochs=value_epochs, normalize_advantage=normalize_advantage, ent_coef=ent_coef, hidden_sizes=hidden_sizes)
        defaults.update(kw)
        super().__init__(n_actions, n_features, lr, gamma, clip, epochs, seed, **defaults)

class GRPO(Policy):
    CHECKPOINT_FORMAT = "nexus-grpo-v1"
    def __init__(self, n_actions, n_features=None, lr=0.01, gamma=0.95, clip=0.2, epochs=2, group_size=4, beta=0.01, epsilon=1e-8, seed=None, **kw):
        defaults = dict(mode="grpo", advantage="group", group_size=group_size, beta=beta, epsilon=epsilon)
        defaults.update(kw)
        super().__init__(n_actions, n_features, lr, gamma, clip, epochs, seed, **defaults)
