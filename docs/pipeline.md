# How the bot works, as a pipeline

One coin goes through these stages, from its launch to a fake trade:

```mermaid
flowchart LR
    A[Listen<br/>streams/] --> B[Measure<br/>math_engine/]
    B --> C{Trap?<br/>filters/}
    C -- no --> D[20 bots decide<br/>strategies/]
    C -- yes --> X[skip]
    D --> E[Fake trade on a<br/>copy of the chain<br/>execution/]
    E --> F[(Database<br/>trainer/)]
    F --> G[App<br/>ui/]
    A --> R[Crash radar<br/>radar/]
    R --> P[AI pilot<br/>pilot/]
    P -- buying pays now --> E
    R -. warns .-> G
    A --> S[(Every coin<br/>data/radar)]
    S -- after 500 new coins --> L[Train a new pilot]
    L -- only if it is better --> P
    F -- every night --> H[Replace the<br/>worst bots]
    H --> D
    R -- after 40 new crashes --> T[Train a new radar]
    T -- only if it is better --> R
```

## The stages

| Stage | What comes in | What goes out | What can go wrong |
|---|---|---|---|
| Listen | the free Solana server | every launch and every trade | The internet is too slow. Then the bot stops buying, so it doesn't trade on old prices |
| Measure | trades | numbers about the coin (speed, buyers, biggest holder), at most four times a second | A coin has holes in its data. Then nothing judges it |
| Filter | numbers | yes or no | Fresh wallets nobody has seen before. It catches about half of the bad ones early |
| Decide | numbers | "buy" from the bots whose rules fit | The rules only fit the past. That's why new rules have to work on coins they haven't seen |
| Fake trade | a signal | what a real trade would have brought | A price that has moved on. The order is tested on a copy of the live chain, arrives late, and pays all fees |
| Save | results | the database | Only one process may write, so nothing gets mixed up |

The stages run as separate processes and talk through shared memory (`ipc/bus.py`). Every channel has exactly one writer. When a process crashes or hangs, the supervisor (`main.py`) starts it again.

## The three loops

**Bots.** Every trade is scored. At night the worst bots get replaced by mixes of the best ones. A bot bets a fifth of the normal size until its profit can't be luck.

**Pilot.** This is the AI that trades ([more about it](pilot.md)). It learns from every coin the bot hears, also from the ones nobody bought, and it compares its promises with how its paper trades really end.

**Radar.** Two small models look at every coin, one that knows my recordings and one that also knows a day in October, and the higher warning counts. So every coin gets a chance of a crash after each few trades, and later it sees how the coin ended. After 40 new crashes it trains a new model on your PC. The new one only takes over if it's clearly better on the newest coins and warns of at least as many crashes.

## After a coin graduates

The bot reads the pools of all fresh graduates in one request every 30 seconds, for 20 minutes each (`streams/graduates.py`). That's for the [second crash](../paper/predictions_second_crash.md): 48 of 136 graduates I checked got emptied within 15 minutes, most of them after minute 4. For the first five minutes pump.fun itself buys every graduate, so the price looks better than it is ([what came out](../paper/results.md)).

## Where to start reading

1. `radar/simple.py`, the radar in one function, then `pilot/look.py`, what the AI pilot sees
2. `playground/engine.py`, how a trade is played honestly in about 200 lines
3. `streams/universe.py`, the heart of the live bot (this one is long)
