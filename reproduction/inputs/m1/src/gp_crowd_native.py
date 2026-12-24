import time,warnings,numpy as np
from scipy.special import expit
import torch
from botorch.models.pairwise_gp import PairwiseGP,PairwiseLaplaceMarginalLogLikelihood
from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
from botorch.fit import fit_gpytorch_mll
from botorch.optim.fit import fit_gpytorch_mll_scipy
class NativeGP:
    def __init__(self,X):self.X=np.asarray(X);self.model=None;self.fit_log=[]
    def fit(self,pairs,labels,seed):
        before=time.perf_counter();np_state=np.random.get_state();attempts=[]
        def optimizer(mll,**kw):
            result=fit_gpytorch_mll_scipy(mll,**kw)
            attempts.append(dict(status=result.status.name,message=str(result.message),steps=int(result.step),fval=float(result.fval)))
            return result
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            try:
                np.random.seed(seed)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    ids=np.array(sorted(set(np.asarray(pairs).ravel())),int)
                    local={int(x):i for i,x in enumerate(ids)}
                    wins=[[local[int(i if y==1 else j)],local[int(j if y==1 else i)]] for (i,j),y in zip(pairs,labels)]
                    # X already frozen in [0,1]; native model, kernel and likelihood defaults unmodified.
                    self.model=PairwiseGP(torch.tensor(self.X[ids],dtype=torch.float64),torch.tensor(wins,dtype=torch.long))
                    self.mll=PairwiseLaplaceMarginalLogLikelihood(self.model.likelihood,self.model)
                    fit_gpytorch_mll(self.mll,optimizer=optimizer) # default optimizer options + default shared 5-attempt policy
                    self.model.eval()
                    if self.mll.training:raise RuntimeError('native GP fit did not reach eval mode')
            finally:np.random.set_state(np_state)
        with torch.no_grad():
            residual=self.model._grad_posterior_f(self.model.utility,self.model.datapoints,self.model.D,self.model.covar_chol,self.model.covar_inv)
            map_residual=float(residual.abs().max())
        seconds=time.perf_counter()-before
        self.last_fit=dict(fit_seconds=seconds,optimizer_attempts=attempts,converged=bool(attempts and attempts[-1]['status']=='SUCCESS'),map_gradient_maxabs=map_residual,warnings=[str(w.message) for w in ws],training_items=len(ids),target_records=len(pairs))
        self.fit_log.append(self.last_fit);return self.last_fit
    def pair_scores(self,pairs):
        with torch.no_grad():
            acq=AnalyticExpectedUtilityOfBestOption(pref_model=self.model)
            out=acq(torch.tensor(self.X[np.asarray(pairs)],dtype=torch.float64)).detach().cpu().numpy()
        if not np.isfinite(out).all():raise FloatingPointError('native EUBO nonfinite')
        return out
    def scores(self,ids=None):
        if ids is None:ids=np.arange(len(self.X))
        with torch.no_grad():out=self.model.posterior(torch.tensor(self.X[ids],dtype=torch.float64)).mean.squeeze(-1).cpu().numpy()
        if not np.isfinite(out).all():raise FloatingPointError('native GP mean nonfinite')
        return out
    def borda_scores(self,ids):
        from scipy.special import ndtr
        with torch.no_grad():p=self.model.posterior(torch.tensor(self.X[ids],dtype=torch.float64));mu=p.mean.squeeze(-1).cpu().numpy();cov=p.covariance_matrix.cpu().numpy()
        # Native pairwise probit noise uses sqrt(2) latent-difference scaling.
        var=np.diag(cov)[:,None]+np.diag(cov)[None,:]-2*cov
        probs=ndtr((mu[:,None]-mu[None,:])/np.sqrt(np.maximum(2+var,1e-12)))
        return (probs.sum(axis=1)-.5)/(len(ids)-1)

class KernelPairwiseGP(NativeGP):
    """Native BoTorch PairwiseGP fitted with explicit RBF or Matern-5/2 kernel.
    These are additional GP preference learner variants. Acquisition remains native EUBO.
    """
    def __init__(self,X,kernel):
        super().__init__(X)
        if kernel not in ('rbf','matern'):raise ValueError(kernel)
        self.kernel=kernel
    def fit(self,pairs,labels,seed):
        from gpytorch.kernels import RBFKernel,MaternKernel,ScaleKernel
        before=time.perf_counter();np_state=np.random.get_state();attempts=[]
        def optimizer(mll,**kw):
            result=fit_gpytorch_mll_scipy(mll,**kw)
            attempts.append(dict(status=result.status.name,message=str(result.message),steps=int(result.step),fval=float(result.fval)))
            return result
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always')
            try:
                np.random.seed(seed)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    ids=np.array(sorted(set(np.asarray(pairs).ravel())),int)
                    local={int(x):i for i,x in enumerate(ids)}
                    wins=[[local[int(i if y==1 else j)],local[int(j if y==1 else i)]] for (i,j),y in zip(pairs,labels)]
                    # COFEI_KERNEL_STABILITY_V2
                    # Keep RBF / Matern kernel identities unchanged.
                    # Add lengthscale prior and bounded outputscale.
                    from gpytorch.priors import GammaPrior, SmoothedBoxPrior
                    from gpytorch.constraints import GreaterThan, Interval

                    ls_prior = GammaPrior(2.4, 2.7)
                    ls_mode = (
                        (ls_prior.concentration - 1)
                        / ls_prior.rate
                    )

                    kernel_args = dict(
                        ard_num_dims=self.X.shape[1],
                        lengthscale_prior=ls_prior,
                        lengthscale_constraint=GreaterThan(
                            lower_bound=1e-4,
                            transform=None,
                            initial_value=ls_mode,
                        ),
                    )

                    if self.kernel == 'rbf':
                        base = RBFKernel(**kernel_args)
                    else:
                        base = MaternKernel(
                            nu=2.5,
                            **kernel_args,
                        )

                    covar = ScaleKernel(
                        base,
                        outputscale_prior=SmoothedBoxPrior(
                            a=1e-2,
                            b=1e2,
                        ),
                        outputscale_constraint=Interval(
                            lower_bound=5e-3,
                            upper_bound=2e2,
                            initial_value=1.0,
                        ),
                    )

                    self.model = PairwiseGP(
                        torch.tensor(
                            self.X[ids],
                            dtype=torch.float64,
                        ),
                        torch.tensor(
                            wins,
                            dtype=torch.long,
                        ),
                        covar_module=covar,
                    )
                    self.mll=PairwiseLaplaceMarginalLogLikelihood(self.model.likelihood,self.model)
                    fit_gpytorch_mll(self.mll,optimizer=optimizer)
                    self.model.eval()
            finally:np.random.set_state(np_state)
        result=dict(fit_seconds=time.perf_counter()-before,optimizer_attempts=attempts,converged=bool(attempts and attempts[-1]['status']=='SUCCESS'),warnings=[str(w.message) for w in ws],training_items=len(ids),target_records=len(pairs),kernel=self.kernel)
        self.fit_log.append(result);return result
