# NeuroQuest — Project Memory

## Project Overview
NeuroQuest is an Interactive Reinforcement Learning Laboratory where users create environments, train AI agents, understand their decisions and compete against trained agents.

## Core Modules
1. Dashboard
2. Environment Studio
3. Algorithm Studio
4. Training Lab
5. AI Agent Library
6. Human vs AI Arena
7. Research Studio
8. Experiment Management

## Initial Environments
1. Maze Navigation
2. Cliff Walking
3. Reward Collection
4. Obstacle Avoidance
5. CartPole
6. MountainCar

Grid environments support visual customization, rewards, penalties, walls, obstacles, start/goal positions, difficulty presets and random generation.

## Initial Algorithms
- Q-Learning
- SARSA
- Deep Q-Network (DQN)

Algorithm compatibility must be checked for every environment.

## Training Lab
- Start, pause, resume, stop and reset.
- Single-step execution.
- Live simulation and performance graphs.
- Episode, reward and success-rate tracking.
- Explainable AI showing actual Q-values, selected actions, exploration/exploitation and received rewards.
- Replay agent behaviour at different training stages.

## AI Agent Library
- Create and name multiple agents.
- Save and reload actual learned models/Q-tables.
- Continue training.
- View training history and compare agents.

## Human vs AI Arena
- Turn-based competition.
- Select a saved AI agent.
- Generate a fresh randomized challenge.
- Human and AI attempt exactly the same challenge.
- AI must not have trained on the exact competition layout.
- Freeze the trained model during competition.
- Measure generalization and compare performance.

## Research Studio
- Training analytics.
- Algorithm and agent comparisons.
- Human vs AI analytics.
- Route visualization.
- Leaderboards and experiment reports.

## Experiment Management
Save and reopen environment configurations, algorithm settings, trained agents, training progress and analytics.

## Technology Stack
- Frontend: Next.js + TypeScript
- UI: Tailwind CSS + shadcn/ui
- Frontend builder: Lovable
- Backend: Python + FastAPI
- RL: PyTorch + Gymnasium
- Database: Supabase PostgreSQL
- Live updates: WebSockets
- Charts: Recharts
- Version control: GitHub
- Hosting: Vercel + suitable free backend hosting

Prioritize free technologies. Discuss costs before introducing paid services.

## Development Structure
NeuroQuest/
    frontend/
    backend/
        app/
            api/
            core/
            environments/
            algorithms/
            agents/
            training/
            schemas/
            services/
    docs/

## Development Principles
- Build real functionality, not static mockups.
- Keep frontend and backend modular.
- Test every major feature.
- Provide complete code and exact commands.
- Work one verified step at a time.
- Update this document when decisions or progress change.

## Development Phases
Phase 1: Foundation, Maze Navigation, Q-Learning and Explainable AI.
Phase 2: Additional environments and algorithms.
Phase 3: AI Agent Library.
Phase 4: Human vs AI Arena.
Phase 5: Research Studio and Experiment Management.
Phase 6: Integration, testing and deployment.

## Current Progress
- [x] Python, Node.js, npm and Git verified.
- [x] Local Git repository initialized.
- [x] GitHub repository created.
- [x] Local repository connected to GitHub.
- [x] Initial folder structure created.
- [ ] Project documentation created.
- [ ] Backend configured.
- [ ] Frontend initialized.
- [ ] Maze prototype implemented.

## GitHub
https://github.com/psingh45237-collab/NeuroQuest
