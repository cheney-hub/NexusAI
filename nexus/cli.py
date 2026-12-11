from __future__ import annotations
import argparse
import json
import sys
from typing import Any, Dict, Optional, Sequence
from . import __version__

def _health_graph():
    from .core.graph import Graph
    from .core.node import FunctionNode
    graph = Graph('health')
    graph.add_node(FunctionNode(lambda: 40 + 2, name='self_check'))
    return graph

def cmd_check(args: argparse.Namespace) -> int:
    graph = _health_graph()
    graph.validate()
    result = graph.run()
    payload = {'version': __version__, 'status': 'ok', 'self_check': result['self_check']}
    if getattr(args, 'json', False):
        print(json.dumps(payload, indent=2))
    else:
        print(f"nexus {__version__}: OK (graph self-check -> {payload['self_check']})")
    return 0

def _resolve_env(spec: str):
    if spec == 'toy':
        from .learning.toy_env import BanditEnv
        return (BanditEnv(seed=7), 3)
    if spec.startswith('gym:'):
        from .learning.gym_env import GymEnvAdapter
        env = GymEnvAdapter(spec.split(':', 1)[1], seed=7)
        return (env, env.n_actions)
    raise ValueError("env must be 'toy' or 'gym:<environment-id>'")

def _make_engine(algo: str, n_actions: int, args: argparse.Namespace):
    if args.policy == 'linear':
        # ``--hidden`` describes the MLP; it must never silently upgrade a linear policy.
        hidden_sizes = ()
    else:
        hidden_sizes = tuple(args.hidden) or (32,)
    kwargs: Dict[str, Any] = {'n_actions': n_actions, 'lr': args.lr, 'seed': args.seed}
    if algo == 'grpo':
        kwargs.update(mode='grpo', advantage='group', group_size=args.group_size, beta=args.beta, hidden_sizes=hidden_sizes)
    else:
        kwargs.update(mode='ppo', advantage='gae', gamma=args.gamma, epochs=args.epochs, minibatch_size=args.minibatch, value_lr=args.value_lr, normalize_advantage=not args.no_normalize_advantage, ent_coef=args.ent_coef, hidden_sizes=hidden_sizes)
    try:
        from .learning.engine import Policy
    except ImportError:
        Policy = None
    if Policy is not None:
        try:
            return Policy(**kwargs)
        except TypeError:
            pass
    if algo == 'grpo':
        from .learning.grpo import GRPO
        return GRPO(n_actions=n_actions, lr=args.lr, group_size=args.group_size, beta=args.beta, seed=args.seed, hidden_sizes=hidden_sizes)
    from .learning.ppo_engine import PPOEngine
    return PPOEngine(n_actions=n_actions, lr=args.lr, gamma=args.gamma, epochs=args.epochs, minibatch_size=args.minibatch, value_lr=args.value_lr, normalize_advantage=not args.no_normalize_advantage, ent_coef=args.ent_coef, hidden_sizes=hidden_sizes, seed=args.seed)

def cmd_train(args: argparse.Namespace) -> int:
    try:
        env, n_actions = _resolve_env(args.env)
    except (RuntimeError, ValueError) as exc:
        print(f'nexus train: {exc}')
        return 2
    engine = _make_engine(args.algo, n_actions, args)
    stats = engine.learn(env, episodes=args.episodes, max_steps=args.steps)
    print(json.dumps(stats, indent=2))
    if args.out:
        path = engine.save(args.out)
        print(f'checkpoint saved to {path}')
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='nexus', description='NexusAI runtime utilities')
    parser.add_argument('--version', action='version', version=f'nexus {__version__}')
    subparsers = parser.add_subparsers(dest='command', required=True)
    check = subparsers.add_parser('check', help='validate the installation')
    check.add_argument('--json', action='store_true', help='emit JSON')
    train = subparsers.add_parser('train', help='train a policy on an environment')
    train.add_argument('--algo', choices=('ppo', 'grpo'), default='ppo')
    train.add_argument('--env', default='toy', help="'toy' or 'gym:<environment-id>'")
    train.add_argument('--episodes', type=int, default=200)
    train.add_argument('--steps', type=int, default=20)
    train.add_argument('--lr', type=float, default=0.01)
    train.add_argument('--seed', type=int, default=None)
    train.add_argument('--out', default=None, help='JSON checkpoint path')
    train.add_argument('--gamma', type=float, default=0.99)
    train.add_argument('--epochs', type=int, default=10)
    train.add_argument('--value-lr', type=float, default=0.0005)
    train.add_argument('--ent-coef', type=float, default=0.01)
    train.add_argument('--minibatch', type=int, default=0, help='0 = full batch')
    train.add_argument('--policy', choices=('linear', 'mlp'), default='linear')
    train.add_argument('--hidden', type=int, action='append', default=[], help='hidden units per layer; repeat for multiple layers (used with --policy mlp)')
    train.add_argument('--no-normalize-advantage', action='store_true', help='disable per-minibatch advantage normalization')
    train.add_argument('--group-size', type=int, default=4, help='GRPO group size')
    train.add_argument('--beta', type=float, default=0.01, help='GRPO KL coefficient')
    return parser

def main(argv: Optional[Sequence[str]]=None) -> int:
    args = build_parser().parse_args(argv)
    commands = {'check': cmd_check, 'train': cmd_train}
    try:
        return commands[args.command](args)
    except KeyboardInterrupt:
        print('nexus %s: interrupted' % args.command, file=sys.stderr)
        return 130
    except Exception as exc:
        # A CLI should report actionable failures, not dump a traceback.
        print('nexus %s: %s' % (args.command, exc), file=sys.stderr)
        return 1
if __name__ == '__main__':
    raise SystemExit(main())
