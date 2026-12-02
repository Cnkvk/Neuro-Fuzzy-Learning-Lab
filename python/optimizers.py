"""Drop-in optimizers: minimize objective(theta); count EVERY fitness call."""
import numpy as np

def _initialize(objective,lower,upper,initial,opts):
    lo=np.asarray(lower); hi=np.asarray(upper); initial=np.asarray(initial)
    N=opts['population']; budget=opts['max_evals']; rng=np.random.default_rng(opts['seed'])
    if N<2 or budget<N or not np.all(hi>lo): raise ValueError('Invalid search configuration')
    pop=lo+rng.random((N,len(lo)))*(hi-lo); pop[0]=np.clip(initial,lo,hi)
    values=np.array([objective(x.copy()) for x in pop])
    if not np.isfinite(values).all(): raise ValueError('Nonfinite objective')
    i=values.argmin(); best=float(values[i]); xbest=pop[i].copy()
    history=np.minimum.accumulate(values).tolist()
    return rng,pop,values,best,xbest,history

def _result(best,xbest,history):
    return dict(best_position=xbest,best_cost=best,history=np.asarray(history),evals=len(history))

def optimizer_ga(objective,lower,upper,initial,opts):
    rng,pop,costs,best,xbest,history=_initialize(objective,lower,upper,initial,opts)
    N,D=pop.shape; budget=opts['max_evals']; span=upper-lower
    while len(history)<budget:
        nxt=pop.copy(); ncost=costs.copy(); nxt[0]=xbest; ncost[0]=best
        for i in range(1,N):
            if len(history)>=budget: break
            a=rng.integers(N,size=2); b=rng.integers(N,size=2)
            p1=pop[a[costs[a].argmin()]];p2=pop[b[costs[b].argmin()]]
            alpha=rng.random(D); child=alpha*p1+(1-alpha)*p2
            mask=rng.random(D)<max(1/D,.05);step=.1*(1-.8*len(history)/budget)
            child=np.clip(child+mask*rng.normal(size=D)*span*step,lower,upper)
            value=float(objective(child.copy()))
            if not np.isfinite(value): raise ValueError('Nonfinite GA objective')
            nxt[i]=child;ncost[i]=value
            if value<best: best=value;xbest=child.copy()
            history.append(best)
        pop,costs=nxt,ncost
    return _result(best,xbest,history)

def optimizer_pso(objective,lower,upper,initial,opts):
    rng,pop,costs,best,xbest,history=_initialize(objective,lower,upper,initial,opts)
    N,D=pop.shape; budget=opts['max_evals']; span=upper-lower
    pbest=pop.copy(); velocity=np.zeros_like(pop)
    while len(history)<budget:
        for i in range(N):
            if len(history)>=budget: break
            velocity[i]=.7*velocity[i]+1.5*rng.random(D)*(pbest[i]-pop[i])+1.5*rng.random(D)*(xbest-pop[i])
            velocity[i]=np.clip(velocity[i],-.2*span,.2*span)
            proposal=pop[i]+velocity[i]; hit=(proposal<lower)|(proposal>upper)
            pop[i]=np.clip(proposal,lower,upper);velocity[i,hit]=0
            value=float(objective(pop[i].copy()))
            if not np.isfinite(value): raise ValueError('Nonfinite PSO objective')
            if value<costs[i]:costs[i]=value;pbest[i]=pop[i].copy()
            if value<best:best=value;xbest=pop[i].copy()
            history.append(best)
    return _result(best,xbest,history)


#Added optimizers
def optimizer_dbo(objective, lower, upper, initial, opts):
    """
    Dung Beetle Optimizer (DBO) drop-in implementation.
    Minimizes objective(theta) while tracking every fitness evaluation
    within opts['max_evals'].
    """
    rng, pop, costs, best, xbest, history = _initialize(
        objective, lower, upper, initial, opts
    )
    N, D = pop.shape
    budget = opts["max_evals"]
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    span = hi - lo

    # Group boundaries: ball-rolling (20%), breeding (20%), foraging (40%), thief (20%)
    ball_end = max(1, int(0.2 * N))
    breed_end = max(ball_end + 1, int(0.4 * N))
    forage_end = max(breed_end + 1, int(0.8 * N))

    while len(history) < budget:
        progress = len(history) / float(budget)
        R = 1.0 - progress  # Shrinking factor over the evaluation budget

        # Sort individuals by cost: pop[0] is best, pop[-1] is worst
        order = np.argsort(costs)
        pop = pop[order]
        costs = costs[order]
        xworst = pop[-1]

        # Symmetric dynamic bounds around xbest (compatible with negative parameters)
        half_box = 0.5 * R * span
        lb_star = np.maximum(xbest - half_box, lo)
        ub_star = np.minimum(xbest + half_box, hi)

        for i in range(N):
            if len(history) >= budget:
                break

            if i < ball_end:
                # Ball-rolling phase: move away from the worst solution
                a = 1.0 if rng.random() < 0.9 else -1.0
                k = 0.1
                b = 0.3
                proposal = pop[i] + a * k * pop[i] + b * np.abs(pop[i] - xworst)
            elif i < breed_end:
                # Breeding phase: local search inside the shrinking region
                b1 = rng.random(D)
                b2 = rng.random(D)
                proposal = xbest + b1 * (pop[i] - lb_star) + b2 * (pop[i] - ub_star)
                proposal = np.clip(proposal, lb_star, ub_star)
            elif i < forage_end:
                # Foraging phase: explore within the dynamic bounding box
                f1 = rng.normal(size=D)
                f2 = rng.random(D)
                proposal = pop[i] + f1 * (pop[i] - lb_star) + f2 * (pop[i] - ub_star)
                proposal = np.clip(proposal, lb_star, ub_star)
            else:
                # Thief phase: local exploitation around the current best solution
                g = rng.normal(size=D)
                S = 0.5
                proposal = xbest + S * g * (
                    np.abs(pop[i] - lb_star) + np.abs(pop[i] - ub_star)
                )

            # Enforce global search space bounds
            proposal = np.clip(proposal, lo, hi)

            # Evaluate candidate and count against the evaluation budget
            value = float(objective(proposal.copy()))
            if not np.isfinite(value):
                raise ValueError("Nonfinite DBO objective")

            # Greedy selection per individual and global best tracking
            if value < costs[i]:
                pop[i] = proposal
                costs[i] = value
                if value < best:
                    best = value
                    xbest = proposal.copy()

            history.append(best)

    return _result(best, xbest, history)



def optimizer_dbogso(objective, lower, upper, initial, opts):
    """
    Hybrid Dung Beetle + Glider Snake Optimizer (DBOGSO) drop-in implementation.
    Base framework: Dung Beetle Optimizer (DBO) with ball-rolling, breeding,
    foraging, and thief roles.
    GSO integration: Incorporates Glider Snake Optimizer (GSO) dual-guided
    sinusoidal gliding (wave/drift) and damped guidance toward xbest and a
    neighboring solution within opts['max_evals'] without extra evaluations.
    """
    rng, pop, costs, best, xbest, history = _initialize(
        objective, lower, upper, initial, opts
    )
    N, D = pop.shape
    budget = opts["max_evals"]
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    span = hi - lo

    # Role boundaries: ball-rolling (20%), breeding (20%), foraging (40%), thief (20%)
    ball_end = max(1, int(0.2 * N))
    breed_end = max(ball_end + 1, int(0.4 * N))
    forage_end = max(breed_end + 1, int(0.8 * N))

    while len(history) < budget:
        progress = len(history) / float(budget)
        R = 1.0 - progress          # DBO dynamic shrinking factor (1 -> 0)
        glide_factor = 2.0 * R      # GSO gliding amplitude factor (2 -> 0)

        # Sort individuals by fitness: pop[0] is best, pop[-1] is worst
        order = np.argsort(costs)
        pop = pop[order]
        costs = costs[order]
        xworst = pop[-1]

        # Symmetric dynamic shrinking bounds around xbest (handles negative bounds)
        half_box = 0.5 * R * span
        lb_star = np.maximum(xbest - half_box, lo)
        ub_star = np.minimum(xbest + half_box, hi)

        for i in range(N):
            if len(history) >= budget:
                break

            prev_snake = xbest if i == 0 else pop[i - 1]

            if i < ball_end:
                # DBO ball-rolling repulsion from xworst + GSO sinusoidal gliding drift
                a = 1.0 if rng.random() < 0.9 else -1.0
                k = 0.1
                b = 0.3
                r1 = rng.random(D)
                r2 = rng.random(D)
                gso_glide = 0.25 * glide_factor * (
                    np.sin(2.0 * np.pi * r1) * (xbest - pop[i])
                    + np.cos(2.0 * np.pi * r2) * (prev_snake - pop[i])
                )
                proposal = (
                    pop[i]
                    + a * k * pop[i]
                    + b * np.abs(pop[i] - xworst)
                    + gso_glide
                )
            elif i < breed_end:
                # DBO breeding inside shrinking box + GSO dual-guided descent
                b1 = rng.random(D)
                b2 = rng.random(D)
                r3 = rng.random(D)
                gso_descent = 0.25 * glide_factor * r3 * (xbest - pop[i])
                proposal = (
                    xbest
                    + b1 * (pop[i] - lb_star)
                    + b2 * (pop[i] - ub_star)
                    + gso_descent
                )
                proposal = np.clip(proposal, lb_star, ub_star)
            elif i < forage_end:
                # DBO foraging inside dynamic box + GSO neighboring snake guidance
                f1 = rng.normal(size=D)
                f2 = rng.random(D)
                r4 = rng.random(D)
                gso_neighbor = 0.25 * glide_factor * r4 * (prev_snake - pop[i])
                proposal = (
                    pop[i]
                    + f1 * (pop[i] - lb_star)
                    + f2 * (pop[i] - ub_star)
                    + gso_neighbor
                )
                proposal = np.clip(proposal, lb_star, ub_star)
            else:
                # DBO thief exploitation around xbest + GSO wave perturbation
                g = rng.normal(size=D)
                S = 0.5
                r5 = rng.random(D)
                gso_wave = 0.15 * glide_factor * np.sin(2.0 * np.pi * r5) * (xbest - pop[i])
                proposal = (
                    xbest
                    + S * g * (np.abs(pop[i] - lb_star) + np.abs(pop[i] - ub_star))
                    + gso_wave
                )

            # Enforce global parameter bounds
            proposal = np.clip(proposal, lo, hi)

            # Evaluate candidate and count every fitness call toward max_evals
            value = float(objective(proposal.copy()))
            if not np.isfinite(value):
                raise ValueError("Nonfinite DBOGSO objective")

            # Greedy selection and global best update
            if value < costs[i]:
                pop[i] = proposal
                costs[i] = value
                if value < best:
                    best = value
                    xbest = proposal.copy()

            history.append(best)

    return _result(best, xbest, history)


def optimizer_dbode(objective, lower, upper, initial, opts):
    """
    Hybrid Dung Beetle + Differential Evolution Optimizer (DBODE) drop-in implementation.
    Base framework: Dung Beetle Optimizer (DBO) with ball-rolling, breeding,
    foraging, and thief roles.
    DE integration: Applies differential mutation (DE/rand/1 and DE/current-to-best/1)
    with binomial crossover to enrich search diversity and local refinement
    within opts['max_evals'] without extra objective evaluations.
    """
    rng, pop, costs, best, xbest, history = _initialize(
        objective, lower, upper, initial, opts
    )
    N, D = pop.shape
    budget = opts["max_evals"]
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    span = hi - lo

    # Role boundaries: ball-rolling (20%), breeding (20%), foraging (40%), DE-enhanced thief (20%)
    ball_end = max(1, int(0.2 * N))
    breed_end = max(ball_end + 1, int(0.4 * N))
    forage_end = max(breed_end + 1, int(0.8 * N))

    F_scale = 0.5  # Differential mutation scaling factor
    CR = 0.8       # Binomial crossover probability

    while len(history) < budget:
        progress = len(history) / float(budget)
        R = 1.0 - progress  # Dynamic shrinking factor over the evaluation budget

        # Sort individuals by cost: pop[0] is best, pop[-1] is worst
        order = np.argsort(costs)
        pop = pop[order]
        costs = costs[order]
        xworst = pop[-1]

        # Symmetric dynamic shrinking bounds around xbest (compatible with negative bounds)
        half_box = 0.5 * R * span
        lb_star = np.maximum(xbest - half_box, lo)
        ub_star = np.minimum(xbest + half_box, hi)

        for i in range(N):
            if len(history) >= budget:
                break

            if i < ball_end:
                # DBO ball-rolling phase: move away from the worst solution
                a = 1.0 if rng.random() < 0.9 else -1.0
                k = 0.1
                b = 0.3
                proposal = pop[i] + a * k * pop[i] + b * np.abs(pop[i] - xworst)
            elif i < breed_end:
                # DBO breeding phase: local search inside the shrinking region
                b1 = rng.random(D)
                b2 = rng.random(D)
                proposal = xbest + b1 * (pop[i] - lb_star) + b2 * (pop[i] - ub_star)
                proposal = np.clip(proposal, lb_star, ub_star)
            elif i < forage_end:
                # DBO foraging phase: explore within the dynamic bounding box
                f1 = rng.normal(size=D)
                f2 = rng.random(D)
                proposal = pop[i] + f1 * (pop[i] - lb_star) + f2 * (pop[i] - ub_star)
                proposal = np.clip(proposal, lb_star, ub_star)
            else:
                # Hybrid DE step on thief group: DE/current-to-best/1 + binomial crossover
                candidates = [idx for idx in range(N) if idx != i]
                if len(candidates) >= 2:
                    r1, r2 = rng.choice(candidates, size=2, replace=False)
                else:
                    r1 = r2 = 0

                mutant = (
                    pop[i]
                    + F_scale * (xbest - pop[i])
                    + F_scale * (pop[r1] - pop[r2])
                )
                cross_mask = rng.random(D) < CR
                # Guarantee at least one dimension is inherited from the mutant vector
                j_rand = int(rng.integers(D))
                cross_mask[j_rand] = True
                proposal = np.where(cross_mask, mutant, pop[i])

            # Enforce global parameter bounds
            proposal = np.clip(proposal, lo, hi)

            # Evaluate candidate and count every fitness call toward max_evals
            value = float(objective(proposal.copy()))
            if not np.isfinite(value):
                raise ValueError("Nonfinite DBODE objective")

            # Greedy selection per individual and global best tracking
            if value < costs[i]:
                pop[i] = proposal
                costs[i] = value
                if value < best:
                    best = value
                    xbest = proposal.copy()

            history.append(best)

    return _result(best, xbest, history)
