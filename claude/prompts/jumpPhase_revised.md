* Jump toggle
Let's consider we have a jump toggle. The moment a jump command is given, this switches from 0
to 1. It switches back from 1 to 0 after a hard-coded amount of time has passed. The important point is that it switches from 1 to 0 after a
certain amount of time, rather than having foot contact or phase conditions. In real jump experiments, we can't estimate foot
contact, so I won't relate the jump phases with the jump toggle directly. Once jump command is given, we should be reaching 
successful land within at least 3.25s, since kPushPhaseTimeout_     = 1.25, kLandPhaseTimeout_     = 1.0,
and even a 1.6m jump takes around 0.8s of flight phase. So the jump isn't supposed to exceed 3.05s at max. I think 3s hard coded toggle from 1 to 0 is
appropriate for jump toggle. Let's try 3s for now. So jump toggle switches from 1 to 0 after 3s has passed from stand->push event (=jumpcommand).

* Sinusoidal embedding in jump phase
For the jump phase, I will use a sinusoidal
embedding. Let's say stand has theta=0, push has theta=pi/2, flight has theta=pi, and land has theta=1.5*pi. Then we have
stand{1,0}, push{0,1}, flight{-1,0}, land{0,-1}. We aren't giving theta a continuous value in time. We give two bits for jump
phase, just as we are doing now, but the values become different. I think the new version makes sense because stand and flight
are further apart (-2) than stand and push (1.414...). The phase transition rules are identical to now. We just have
different values.

* RSI with stand phase
For RSI, I want phase_ratio: [0.1, 0.5, 0.3, 0.1]. You can look at 07-14-19-37-02 for
stand-phase-initialization. Jump command timing will be sampled by double jumpCommandDelayMin_
= 0.8 to double jumpCommandDelayMax_ = 1.2. However, if jump toggle is still 1 while phase is stand, we don't count the time elapsing.
We can only give jump commands starting from the point where jump toggle is currently 0 and we are in stand phase.
Change max_time in cfg.yaml to 5s, not 4s.
For stand-phase-initialized or push-from-stand episodes, we count the time starting from when jump command is given, and after 3s, we
switch to 0. For push-from-crouch episodes, 0.35s should already have passed from the moment jump command is given. We count from 0.35, not 0. For
flight-initialized episodes, we start from 0.6s. For land-initialized episodes, we start from time sampled from 1.0 to 2.0s.

Once lim_h starts to advance, we give new phase_ratio: [0.9, 0, 0, 0.1]. With 10% probability, some episodes are not given jump commands until timeout, 
both for stand and land phase intialized episodes.

* Success
For stand-phase-initialized episodes, push or flight intialized episodes, success condition is when jump toggle is switched from 1 to 0.
For land-phase-initialized episodes, switching from stand to push phase is the success condition.
Episodes that are not given jump commands will simply end by timeout, or fail by terminal. There is no success for these episodes.
Currently we terminate by land phase timeout for episodes where land phase exceeds 1s. We don't need this anymore.
success_rate should be evaluated from start-phase-initialized episodes only. h_rate and h_rate_below_ceiling will be evaulated from start-phase-initialized
episodes as well.

* Phase transition
The jump toggle does not always have to match jump phases. For instance, in land phase, due to phase transition conditions, we may switch from land to stand,
but the jump toggle may still be 1.
We can only give jump commands when we are in stand phase and also when jump toggle is currently 0.
Jump toggle can not be switched from 1 to 0 when we are in push or flight phase. This should be blocked in the codes systematically.
If we are in land phase, and jump toggle switches from 1 to 0, this is fine. We don't terminate for this. However, if jump toggle switches to 0, we automatically move on to stand phase.