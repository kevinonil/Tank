# Tank Lab — DQN Arena

A browser-based top-down tank arena and reinforcement-learning experiment. The learner begins with a randomly initialized policy and trains against a fixed, rule-based opponent.

## Run
Open `index.html` in a modern browser, or serve this folder with any static HTTP server. No build step or backend is required.

## Features
- Canvas arena with walls, line-of-sight checks, moving projectiles, independent hull/turret orientation and two-hit health.
- Background Web Worker for training independent of rendering.
- Vanilla JavaScript DQN implementation: online and target networks, replay memory, epsilon-greedy exploration and minibatch updates.
- Fast training, live episode watching, rolling metrics, local save, JSON export/import.
- Responsive dashboard.

## Important notes
- Training is stochastic. A high episode count is not a guarantee of a particular win rate; evaluate across fresh episodes.
- Browser storage is local to this browser/device. Export checkpoints to move them elsewhere.
- The compact DQN is intentionally dependency-free. It is an experimental baseline, not a claim of state-of-the-art performance.
- GitHub Pages: enable Pages for the `main` branch / root, or use the included static files with any static host.

## License
MIT
