"""Bound-constrained, multi-start inverse fitting with separate data and regularization diagnostics."""
from collections import OrderedDict


class IBBudget(RuntimeError):
    pass


def ib_loss(z, options):
    """Return half the robust deviance and psi(z)/z, leaving Gaussian priors unmodified."""
    c = options["threshold"]
    if options["loss"] == "soft_l1":
        root = np.hypot(1., z/c)
        return z*z/(1+root), 1./root
    if options["loss"] == "huber":
        a = np.abs(z)
        return np.where(a <= c, .5*z*z, c*(a-.5*c)), c/np.maximum(a, c)
    return .5*z*z, np.ones_like(z)


class IBEvaluation:
    def __init__(self, study, q, values, prediction, offset=None):
        self.q, self.values = q.copy(), values
        self.z = (prediction[study.fit]-study.y[study.fit])/study.sd[study.fit]
        if offset is not None:
            self.z = self.z-offset
        whitened = study.noise.transform(self.z)
        self.prior = np.asarray(study.parameters.penalty(values), dtype=float)
        deviance, irls = ib_loss(whitened, study.settings)
        weights = study.weights[study.fit]
        self.data_cost = float(weights @ deviance)
        self.cost = self.data_cost + .5*float(self.prior@self.prior)
        self.residual = np.r_[whitened, self.prior]
        self.factor = np.sqrt(np.r_[weights*irls, np.ones(len(self.prior))])
        if not np.isfinite(self.cost):
            raise IBSolveError("Non-finite objective. Check measurement units and scales.")


class IBSearch:
    def __init__(self, study, binary, folder):
        self.study, self.binary, self.folder = study, Path(binary), Path(folder)
        manifest = self.folder/"manifest.json"
        self.manifest_digest = ib_file_sha(manifest) if manifest.is_file() else None
        self.options = study.settings
        self.par = study.parameters
        self.calls = self.failures = self.evaluations = self.iterations = 0
        self.best = None
        self.offset = None
        self.memo = OrderedDict()
        self.run_start = time.monotonic()
        self.cancel = self.folder/"CANCEL"
        self.iterates, self.starts, self.notices = [], [], []
        self.stage = "setup"
        self.start_id = 0
        self.phases = []
        self.last_failure = ""
        self.work = self.folder/"trials"
        self.work.mkdir(exist_ok=False)

    def progress(self, message, state="running", **extra):
        info = dict(state=state, message=message, phase=self.stage, calls=self.calls,
                    evaluations=self.evaluations, failures=self.failures,
                    elapsed=round(time.monotonic()-self.run_start, 2), pid=os.getpid(),
                    start=self.start_id, iteration=self.iterations, updated=time.time(), **extra)
        if self.best is not None:
            info["objective"] = self.best.cost
            info["values"] = {k: self.best.values[k] for k in self.par.names}
        ib_save(self.folder/"status.json", info)

    def guard(self):
        if self.cancel.exists():
            raise IBStopped("Cancelled. Use Restart from Best to continue in a fresh run.")

    def _run(self, case, values, directory, final=False):
        self.guard()
        if not final and self.calls >= self.options["limit"]:
            raise IBBudget("Search solve budget reached. The best estimate may still be the starting point. "
                           "Increase Search Solve Budget and use Restart from Best.")
        self.calls += 1
        self.progress(f"{self.stage}  ·  {case.name}  ·  solve {self.calls}")
        return ib_solve(self.study, case, values, directory, self.binary, self.cancel, preview=final)

    def evaluate(self, q):
        self.guard()
        q = np.asarray(q, dtype=np.float64)
        if not np.isfinite(q).all() or np.any(q < 0.) or np.any(q > 1.):
            raise IBSolveError("Out-of-bounds parameter trial.")
        key = q.tobytes()
        if key in self.memo:
            self.memo.move_to_end(key)
            return self.memo[key]
        self.evaluations += 1
        values = self.par.decode(q)
        record = dict(evaluation=self.evaluations, start=self.start_id, phase=self.stage,
                      values={name: values[name] for name in self.par.names})
        trial = self.work/f"eval_{self.evaluations:06}"
        trial.mkdir()
        keep = False
        try:
            pred = np.full(len(self.study.rows), np.nan)
            for i, case in enumerate(self.study.training):
                state = self._run(case, values, trial/f"case_{i+1:03}")
                self.study.predictions(case, state, pred, True)
            result = IBEvaluation(self.study, q, values, pred, self.offset)
            record.update(cost=result.cost, data_cost=result.data_cost)
            self.memo[key] = result
            if len(self.memo) > 64 or (len(self.memo) > 4 and len(self.memo)*len(result.residual) > 1000000):
                self.memo.popitem(last=False)
            return result
        except (IBSolveError, np.linalg.LinAlgError, FloatingPointError) as exc:
            self.failures += 1
            self.last_failure = str(exc)
            record["rejected"] = str(exc)
            keep = self.failures <= 3
            raise IBSolveError(f"Trial {self.evaluations} failed. {exc}") from exc
        except (IBStopped, IBBudget):
            record["interrupted"] = True
            raise
        except Exception:
            keep = True
            raise
        finally:
            if not keep:
                shutil.rmtree(trial)
            with (self.folder/"evaluations.jsonl").open("a", encoding="utf-8") as log:
                log.write(ib_json(dict(record, solves=self.calls))+"\n")

    def _accept(self, result, local_step):
        save = self.best is None or result.cost < self.best.cost
        if save:
            self.best = result
        item = dict(start=self.start_id, iteration=local_step, solves=self.calls,
                    cost=result.cost, data_cost=result.data_cost, best=self.best.cost,
                    **{k: result.values[k] for k in self.par.names})
        self.iterates.append(item)
        with (self.folder/"history.jsonl").open("a", encoding="utf-8") as log:
            log.write(ib_json(item)+"\n")
        if save:
            best = dict(values=result.values, objective=result.cost, solves=self.calls, start=self.start_id,
                        step=local_step, manifest_digest=self.manifest_digest)
            best["checksum"] = hashlib.sha256(ib_json(best).encode()).hexdigest()
            ib_save(self.folder/"checkpoint.json", best)

    def jacobian(self, pt, *, central=False, fixed=None):
        """Differentiate raw normalized residuals. Robust weights are frozen only for a trial step."""
        columns = []
        for i in range(self.par.count):
            if i == fixed:
                columns.append(np.zeros_like(pt.residual))
                continue
            h = self.options["fd"]
            sign = 1 if pt.q[i] <= .5 else -1
            slopes = []
            for side in (sign, -sign):
                delta = min(h, 1.-pt.q[i] if side > 0 else pt.q[i])
                if delta < h*.99:
                    continue
                for shrink in (1., .25, .0625):
                    q = pt.q.copy()
                    q[i] = np.clip(q[i]+side*delta*shrink, 0., 1.)
                    try:
                        other = self.evaluate(q)
                        slopes.append(((other.residual-pt.residual)/(q[i]-pt.q[i]), delta*shrink))
                        break
                    except IBSolveError:
                        continue
                if slopes and not central:
                    break
            if not slopes:
                raise IBSolveError(f"No valid perturbation for {self.par.names[i]}. {self.last_failure}")
            if len(slopes) == 2:
                (v, a), (w, b) = slopes
                columns.append((b*v+a*w)/(a+b))
            else:
                columns.append(slopes[0][0])
        return np.column_stack(columns)

    def minimize(self, x, fixed=None):
        current = self.evaluate(x)
        if fixed is None and self.offset is None:
            self._accept(current, 0)
        if self.par.count == 1 and fixed == 0:
            return current, "fixed"
        mu = 1.e-3
        tol = self.options["tolerance"]
        for step in range(1, self.options["iterations"]+1):
            self.iterations = step
            if current.cost <= 1.e-18:
                return current, "zero residual"
            jac = self.jacobian(current, fixed=fixed) * current.factor[:, None]
            residual = current.residual*current.factor
            grad = jac.T @ residual
            free = ~(((current.q <= 0.) & (grad > 0)) | ((current.q >= 1.) & (grad < 0)))
            if fixed is not None:
                free[fixed] = False
            norms = np.linalg.norm(jac, axis=0)
            scale = np.maximum(norms, max(1., norms.max())*1.e-7)
            if not np.any(free) or np.max(abs(grad[free])/scale[free]) <= tol*(1+np.linalg.norm(residual)):
                return current, "projected gradient"
            # Solve an augmented least-squares problem to avoid squaring the Jacobian's condition number.
            a = jac[:, free]
            success = False
            for attempt in range(12):
                aug = np.vstack((a, np.diag(np.sqrt(mu)*scale[free])))
                direction = np.linalg.lstsq(aug, np.r_[-residual, np.zeros(a.shape[1])], rcond=None)[0]
                q = current.q.copy()
                q[free] = np.clip(q[free]+direction, 0., 1.)
                change = q-current.q
                delta = float(np.max(abs(change)))
                predicted = -float(grad@change) - .5*float(np.linalg.norm(jac@change)**2)
                if delta < max(1e-12, .01*tol):
                    if attempt == 0:
                        return current, "step tolerance"
                    break
                if predicted > 0.:
                    try:
                        candidate = self.evaluate(q)
                    except IBSolveError:
                        candidate = None
                    if candidate and candidate.cost < current.cost:
                        ratio = (current.cost-candidate.cost)/predicted
                        current = candidate
                        if fixed is None and self.offset is None:
                            self._accept(current, step)
                        mu = min(1.e9, max(1.e-10, mu*(.3 if ratio > .75 else (3. if ratio < .25 else 1.))))
                        success = True
                        break
                mu = min(1.e10, mu*6.)
            if not success:
                return current, "no improving feasible step"
            if delta < tol:
                return current, "step tolerance"
        return current, "iteration limit"

    def optimize(self):
        start = self.par.start
        if self.options["mode"] == "forward":
            return "forward prediction"
        if self.options["mode"] == "sensitivity":
            self.stage = "Evaluating baseline"
            self._accept(self.evaluate(start), 0)
            return "sensitivity only"
        n = self.options["starts"]-1
        rng = np.random.default_rng(self.options["seed"])
        # Reproducible Latin hypercube in the bounded coordinates, plus the user's start.
        design = np.column_stack([(rng.permutation(n)+rng.random(n))/max(n, 1) for _ in start])
        winner = None
        reason = "no successful start"
        for j, x in enumerate([start, *design], 1):
            self.start_id = j
            self.stage = f"Fitting start {j} of {n+1}"
            self.iterations = 0
            try:
                result, stop = self.minimize(x)
                self.starts.append(dict(index=j, initial=self.par.decode(x), final=result.values,
                                        objective=result.cost, reason=stop))
                if winner is None or result.cost < winner.cost:
                    winner, reason = result, stop
            except IBSolveError as exc:
                self.starts.append(dict(index=j, initial=self.par.decode(x), failure=str(exc)))
                self.notices.append(f"Start {j} could not finish. {str(exc)[:220]}")
            except IBBudget as exc:
                self.notices.append(str(exc))
                reason = "solve budget"
                break
        if self.best is None or (winner is None and reason != "solve budget"):
            raise IBSolveError("No fit completed. " + str(self.starts[-1].get("failure", self.last_failure)
                                                          if self.starts else self.last_failure))
        if winner is not None and self.best.cost < winner.cost:
            reason = "interrupted best start"
        if reason in ("iteration limit", "no improving feasible step", "interrupted best start"):
            self.notices.append("Inspect the best feasible estimate. Search stopped at "+reason+".")
        return reason

    def diagnose(self):
        if self.best is None:
            return {}
        self.stage = "Measuring parameter sensitivity"
        try:
            matrix = self.jacobian(self.best, central=True)[:int(self.study.fit.sum())]
        except (IBBudget, IBSolveError) as exc:
            if self.options["mode"] == "sensitivity":
                raise IBSolveError("Sensitivity incomplete. "+str(exc)) from exc
            self.notices.append("Sensitivity incomplete. "+str(exc))
            return {}
        # Information from measured data only. Priors, balancing and robust weights are excluded.
        n = self.par.count
        u, s, vt = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < n)
        cutoff = max(1e-7, s[0]*1e-5)
        rank = int((s > cutoff).sum())
        cond = float(s[0]/s[-1]) if rank == n else None
        weak = {name: float(v) for name, v in zip(self.par.names, vt[-1])}
        if rank < n:
            self.notices.append(f"Only {rank} of {n} local parameter directions are distinguishable. "
                                "Fix a coefficient or add independent measurements.")
        elif cond > 1000:
            self.notices.append("Ill-conditioned sensitivities. Check correlated parameters and other loads.")
        change = self.par.width.copy()
        for i, name in enumerate(self.par.names):
            if self.par.logs[i]:
                change[i] *= self.best.values[name]
            if min(self.best.q[i], 1.-self.best.q[i]) < 1e-4:
                self.notices.append(f"{name} is on or near a bound. Its uncertainty may be one-sided.")
        result = dict(rank=rank, normalized_condition=cond, singular_values=s.tolist(), weakest=weak,
                      sensitivity=np.linalg.norm(matrix, axis=0).tolist())
        if rank == n:
            # Local precision proxy in physical coordinates, conditional on the specified Gaussian error model.
            w = (change[:, None]*vt.T)/s[None, :]
            covariance = w @ w.T
            sd = np.sqrt(np.diag(covariance))
            corr = covariance/np.outer(sd, sd)
            result.update(local_sd=sd.tolist(), correlation=corr.tolist())
            for i, j in zip(*np.nonzero(np.triu(abs(corr) > .95, 1))):
                self.notices.append(f"High local correlation between {self.par.names[i]} and {self.par.names[j]}.")
        # Absolute training-row derivatives are saved for reanalysis and experiment design.
        np.savez_compressed(self.folder/"sensitivity.npz", normalized=matrix, physical=(
            self.study.noise.transform(matrix, inverse=True)*self.study.sd[self.study.fit, None]/change), names=np.asarray(self.par.names),
            rows=np.flatnonzero(self.study.fit))
        rows = [r for r in self.study.rows if r["role"] == "fit"]
        contribution = {}
        for i, row in enumerate(rows):
            key = (row["case"], row["channel"])
            if key not in contribution:
                contribution[key] = np.zeros(n)
            contribution[key] += matrix[i]**2
        result["by_experiment"] = [dict(case=k[0], channel=k[1], sensitivities=np.sqrt(v).tolist())
                                   for k, v in contribution.items()]
        return result

    def profile(self):
        if not self.options["profile"] or self.best is None:
            return []
        idx = self.options["profile"]-1
        self.stage = "Profiling "+self.par.names[idx]
        sweep = []
        grid = np.unique(np.r_[np.linspace(0., 1., self.options["steps"]), self.best.q[idx]])
        for v in grid:
            x = self.best.q.copy()
            x[idx] = v
            row = dict(parameter=self.par.names[idx], value=self.par.decode(x)[self.par.names[idx]])
            try:
                point, why = self.minimize(x, fixed=idx)
                row.update(objective=point.cost, data_cost=point.data_cost, stop=why)
                if point.cost < self.best.cost - 1e-5*(1+self.best.cost):
                    self.notices.append("A profile found a lower objective. Increase the number of starts.")
            except IBSolveError as exc:
                row["stop"] = str(exc)
            except IBBudget:
                self.notices.append("The profile reached the solve budget.")
                break
            sweep.append(row)
        return sweep


    def noise_refits(self):
        """Parametric bootstrap around the fitted training predictions. Never update the main solution."""
        requested = self.options["noise_runs"]
        if not requested or self.best is None:
            return None
        rng = np.random.default_rng(np.random.SeedSequence([self.options["seed"], 923]))
        good, records = [], []
        limited = False
        try:
            for i in range(1, requested+1):
                self.stage = f"Noise refit {i} of {requested}"
                self.memo.clear()
                self.offset = self.best.z+self.study.noise.draw(rng)
                record = dict(draw=i, accepted=False)
                before = self.calls
                try:
                    point, stop = self.minimize(self.best.q.copy())
                    ok = stop in ("step tolerance", "projected gradient", "zero residual")
                    record.update(stop=stop, accepted=ok, objective=point.cost,
                                  **{k:point.values[k] for k in self.par.names})
                    if ok:
                        good.append([point.values[k] for k in self.par.names])
                except IBSolveError as exc:
                    record.update(stop=str(exc))
                except IBBudget:
                    record.update(stop="solve budget")
                    limited = True
                record["solves"] = self.calls-before
                records.append(record)
                if limited:
                    break
        finally:
            self.memo.clear()
            self.offset = None
        ib_csv(self.folder/"noise_refits.csv", records,
               keys=("draw", "accepted", "solves", "stop", "objective", *self.par.names))
        if limited:
            self.notices.append("Noise refits reached the search budget. Increase it for more draws.")
        if len(good) < len(records):
            self.notices.append(f"{len(records)-len(good)} noise refits were incomplete or failed. "
                                "Inspect noise_refits.csv for selection bias.")
        if len(good) < 20:
            self.notices.append("Fewer than 20 noise refits finished. Treat the spread as exploratory.")
        summary = []
        if len(good) >= 2:
            for i, name in enumerate(self.par.names):
                values = np.array(good)[:,i]
                low, high = self.par.bounds[i]
                near = np.minimum(values-low, high-values)/(high-low) < 1.e-4
                q = np.quantile(values,[.1,.5,.9]).tolist()
                summary.append(dict(name=name, sd=float(values.std(ddof=1)), p10=q[0], median=q[1], p90=q[2],
                                    near_bound=int(near.sum())))
            ib_csv(self.folder/"noise_summary.csv", summary)
        return dict(requested=requested, attempted=len(records), successful=len(good), summary=summary)
