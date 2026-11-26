# ASA-Challeng1-Agent

`ASA Challeng1 Agent.js` implements an agent for Deliveroo.js using the `@unitn-asa/deliveroo-js-sdk` client. It keeps a local model of the map and nearby entities, chooses between collecting and delivering parcels or patrolling for new ones, and replans as the world changes.

## Requirements and startup

You need Node.js with npm and a running Deliveroo.js server. The agent is an ES module and depends on `@unitn-asa/deliveroo-js-sdk` and `dotenv`.

Install the dependencies from the repository root:

```bash
npm install @unitn-asa/deliveroo-js-sdk dotenv
```

Create a `.env` file in the repository root, using `.env.example` as a template:

```dotenv
HOST=http://localhost:8080
TOKEN=your_token_here
```

Set `HOST` to the address of your running game server. A `TOKEN` reconnects as an existing agent; Keep credentials private and do not commit `.env`.

Run the agent from the repository root so `dotenv` loads `.env`:

```bash
node "ASA Challeng1 Agent.js"
```

Stop it with `Ctrl+C`. On startup, the agent waits for the map, its identity and position, and the game configuration (or until the configuration timeout expires). It then builds its navigation graph and starts its deliberation and execution loop.

## How the agent works

1. **Builds a map graph.** Walkable tiles become graph nodes. Edges follow the four movement directions and respect arrow tiles that restrict entry. Spawner and delivery tiles are recorded separately.
2. **Plans paths.** Breadth-first search (BFS) computes shortest distances in moves. Distance arrays are cached, and dynamic obstacles can be excluded when constructing an executable path.
3. **Maintains beliefs.** Sensing updates the agent's position, parcels, other agents, and crates. Parcels outside the current view are remembered while their estimated reward remains positive; visible empty tiles and stale observations remove old beliefs.
4. **Scores parcel routes.** The agent evaluates immediate delivery, individual parcels, and combinations of up to three parcels. Route utility is expected reward at delivery divided by the number of moves. Reward decay, competition from nearby agents, carrying capacity, reachability, and delivery cooldowns affect the estimate.
5. **Finds hunting zones.** At startup, candidate positions are scored by the spawners they can observe and the expected return from collecting and delivering parcels. Runtime selection also accounts for distance, crowding, cooldown, and a preference for staying in the current zone.
6. **Chooses and executes an intention.** The agent selects either a parcel route or a hunting patrol. It replans around recently observed agents and crates, picks up or delivers parcels opportunistically, and interrupts a current intention when a sufficiently better plan appears.

## Main parameters

`TUNING` contains agent-specific strategy values such as route hysteresis, the number of parcel candidates, maximum route depth, obstacle observation lifetime, crowd thresholds, and hunting-zone cooldowns.

`CFG` contains game values. Defaults are replaced by values received in the `onConfig` callback. These include movement duration, parcel reward decay and generation intervals, observation radii, parcel capacity, maximum parcel count, and average reward.

The measured movement duration is updated with an exponential moving average. The agent uses it to estimate reward decay and the expected value of hunting.

## Intention and movement behavior

- A `route` intention collects its listed parcels in order and then heads to a reachable delivery tile.
- A `hunt` intention patrols spawners visible from the selected base. If the zone produces no visible parcels for long enough, it enters cooldown and the agent chooses another zone.
- Reconsideration is debounced and uses hysteresis for routes to avoid switching plans due to small score changes.
- Movement paths are recomputed as obstacles change. A stationary blocker can cause the agent to abandon the current route; a temporarily blocked delivery tile is put on cooldown.
- If carrying parcels, the agent may continue hunting only when it estimates that doing so will be more valuable than immediate delivery and the parcels have enough remaining reward.

## Logging

The agent logs received configuration, map dimensions and hunting bases, periodic agent status, path-blocking events, and intention errors to the console.

## AI statement

Generative AI tools were used to assist with the development and documentation of this project. The project authors reviewed and adapted the generated suggestions and remain responsible for the final implementation.
