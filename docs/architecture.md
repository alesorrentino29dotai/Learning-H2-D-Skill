# Architecture

Prototype. The goal is a training environment and a separate place to verify and validate
what was trained, with one interface between a policy and whatever robot is on the other side.

```text
                 src/h2d_skill/sim            shared physics: model, base response, sensors
                        |
        +---------------+------------------+
        |                                  |
 training/  (no ROS)                deploy/  (no ROS)                     ros/
 Gymnasium envs, experts,           contract.py   observation, action     same simulation
 teleop, dataset recording          perturbations.py  what differs        behind ROS 2 topics:
        |                           sim.py   latency, noise, physics      Nav2, slam_toolbox
        v                                  |
 LeRobot dataset -> training               v
        |                           vv/   scenarios, thresholds, report
        +------- checkpoint --------------^
```

## Training environment

`training/envs.py` has the tasks (`pick_place`, `navigate`), with perfect and synchronous
observations, built for speed and for generating demonstrations with the scripted experts.
Seeds below 100000.

## Robot contract

`deploy/contract.py`: a 30-value state and action (28 joint positions, base forward speed,
base turn rate), three cameras, 30 Hz. Training environments, deployment simulation, ROS
bridge and, later, the real robot must all present this to the policy. Changing it changes
every dataset and checkpoint.

## Deployment simulation (sim2sim)

`deploy/sim.py` wraps a task with what the real robot adds: observations that are late and
noisy, actions that take effect late, and physics that differ from training
(`deploy/perturbations.py`). Each perturbation changes one thing; `combined` changes all of
them mildly.

Limits today:

- same physics engine as training (MuJoCo with other parameters); a second engine, such as
  Isaac Sim, would be a stronger test;
- a slow policy is approximated by action latency, not by asynchronous action chunks;
- the ROS bridge exposes the base and the navigation sensors, not yet arms and hands.

## V&V

`vv/scenarios.py` defines suites (task x perturbation x seed) and the thresholds;
`vv/run.py` runs a policy through them and writes the report. Policies are interchangeable
behind `vv/policies.py`: the scripted experts, any LeRobot checkpoint, and later other models
through an adapter.

What the suite guarantees:

- validation scenes never appear in training data (reserved seeds, enforced);
- every result carries its provenance: code commit, checkpoint digest, hashes of suite and
  simulation parameters, package versions;
- a diverged simulation is reported as invalid instead of counting as a policy failure;
- reports are drafts until a person reviews them.

What it does not do: it does not validate the simulation against the real robot. Gains,
joint friction, sensor models and positions are partly assumptions (see the README); the
numbers say how a policy behaves in this simulation, not on an H2-D.
