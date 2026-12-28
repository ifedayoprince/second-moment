# SecondMoment

An attempt at building a small-scale, first-principles physics model that can generalize to unseen environments and eventually the real world.

## Why?
Verification and simulation are becoming a bottleneck in scientific AI: we can generate ideas faster than we can simulate them. The long-term goal here is a fast, general physics model capable of tackling complex, tightly coupled systems (like electromagnetism and hard PDEs) without running full numerical solvers from scratch every time.

## Approach
Rather than jumping straight to a giant model, this is a gradual, bottom-up investigation:
1. 1D collisions *(we are here)*
2. 2D collisions
3. Layering in additional physics domains one at a time
4. Scaling into 3D once the fundamentals hold up

## In this Repo
1. A MuJoCo MJCF file and accompanying Python code to generate 1D collision data [(dataset present)](./data_gen/output/collision/).
2. A from-scratch basic [ml_kit](./experiments/ml_kit/) (ReLU, Sigmoid, BCE, Linear/Dense implemented)

## What this repo is
This is an open lab notebook. Code, datasets, dead ends, braindumps, and polished write-ups are all public here. Feel free to follow along, poke around, or push back on ideas.

## Contact
If you want to chat, share ideas, or follow along:
- X: [@heisifedayo](https://x.com/heisifedayo)
- Email: ifedayoprince@gmail.com
