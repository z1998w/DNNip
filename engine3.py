from settings import ROOT, NAMES, SEEDS, ABS_DELTA, BUDGET, ALPHA_SCALE
from pathlib import Path
from contextlib import ExitStack
import csv, gc, hashlib, json, math, os, random, tempfile, time, zipfile
import numpy as np
import torch
import torch.nn as nn

# ================= 所有参数在这里修改 =================
EXAMPLE = 3
INPUT_DIM = 2
TRUTH_SEED = 111
NOISE_SEED = 111
INIT_SEEDS = SEEDS
DELTAS = ABS_DELTA[EXAMPLE]
N_PATTERNS = 4                      # 1、4、8可选，默认只跑4输入
PDE_SOLVER = 'sparse_adjoint'        # SciPy稀疏LU+显式伴随；torch_dense作等价校验
N_GRID = 51
N_TEST = 101
N_START = 2
SMALL_WIDTHS = (2, 5, 10, 20, 30, 40)
N_COARSE_START = 50
N_STEP = 20
N_MAX = 500

LR = 0.001                        # 固定学习率，沿用你最新实际运行值
EPOCHS = dict.fromkeys(('ENN1','ENN2','Tikhonov-NN'), BUDGET[EXAMPLE])
TAU = 1.001
C0 = 0.1
A_REG = 0.01
THETA = 0.5
BETA_POWER = THETA / 2            # beta_n=C0*n^(-BETA_POWER)
ETA = 0.8                       # alpha=(delta+1/n)^ETA
B_ENN1 = 30.0
ENN2_RADIUS_FACTOR = 4.0
TIKHONOV_RADIUS = None             # 保留原Tik无显式a上限

INIT_MODE = 'repair_dead'          # 'original'恢复原随机初始化
INIT_REPAIR_EPS = 1e-3
PRESERVE_WARM_FUNCTION = True       # False恢复原参数复制；正式实验固定一种
ENFORCE_POSITIVITY = True
M0 = 0.2
POSITIVE_ANCHOR = 1.0
FEASIBILITY_EPS = 1e-10
MAX_FEASIBILITY_BACKTRACKS = 24

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CPU_THREADS = 1                   # CPU小矩阵/网络避免线程启动开销；可调整
DTYPE = torch.float64
OUTPUT_DIR = ROOT / NAMES[EXAMPLE]
SKIP_COMPLETED_SEEDS = True
PRINT_EVERY_WIDTH = True
SAVE_EPOCH_LOSS = True
RUN_FIXED_WIDTH_COMPARISON = False # 可选，三个算法均有匹配Adam次数的对照
PLOT_ERROR_LOG = True
RECONSTRUCTION_DELTA_INDICES = (0, 2, 4)
# ======================================================
METHODS = ('ENN1', 'ENN2', 'Tikhonov-NN')
device = torch.device(DEVICE)
if device.type=='cpu':torch.set_num_threads(CPU_THREADS)

def exact_solution(x,ell=None,phi=None):
    return 1.0+.8*torch.sin(torch.pi*x[:,0])*torch.sin(torch.pi*x[:,1])


def truth_description():
    return dict(kind='positive sinusoidal conductivity',formula='1+0.8*sin(pi*x)*sin(pi*y)',truth_seed_used=False)



def radius_for(n,method):
    if method=='ENN1':return float(B_ENN1)*n/(n+1.0)
    if method=='ENN2':return float(ENN2_RADIUS_FACTOR)*math.sqrt(n)
    return float('inf') if TIKHONOV_RADIUS is None else float(TIKHONOV_RADIUS)

def set_seed(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def make_widths():
    integers=(N_START,N_COARSE_START,N_STEP,N_MAX)+tuple(SMALL_WIDTHS)
    if any(isinstance(v,bool) or not isinstance(v,int) for v in integers):
        raise ValueError('宽度设置均须为整数。')
    if N_START<1 or N_COARSE_START<N_START or N_STEP<1 or N_MAX<N_START:
        raise ValueError('检查N_START、N_COARSE_START、N_STEP、N_MAX。')
    if any(n<1 for n in SMALL_WIDTHS):raise ValueError('SMALL_WIDTHS均须为正整数。')
    widths={N_START,N_MAX}
    widths.update(n for n in SMALL_WIDTHS if N_START<=n<N_COARSE_START and n<=N_MAX)
    widths.update(range(N_COARSE_START,N_MAX+1,N_STEP))
    return np.asarray(sorted(widths),dtype=np.int64)


def kernel_matrix(s, t):
    s = s.unsqueeze(1); t = t.unsqueeze(0)
    return torch.where(s <= t, s * (1.0 - t), t * (1.0 - s))


def np_array(t):
    return t.detach().cpu().numpy().copy()


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64)**2)))


def fn_signature(fn):
    c = fn.__code__
    import dis
    return dict(instructions=[(item.opname,str(item.argval)) for item in dis.get_instructions(fn)])


def result_path(problem,label,extension='.npz'):
    name=(label.replace('initSeed_', 's')+extension)
    if len(os.fsencode(name))>255:
        raise ValueError('结果文件名超过系统长度限制；请缩短初始化种子列表。')
    return problem['out']/name


def ensure_current_configuration(problem):
    current=json.dumps(configuration(),sort_keys=True,ensure_ascii=False)
    if current!=problem['config_json']:
        raise RuntimeError('当前参数与本次数据配置不同。请先运行顶部参数单元再启动实验；并行Notebook请使用独立内核。')



def filename_tag():
    text=repr(float(LR)).replace('.','p').replace('-','m').replace('+','plus')
    seeds='-'.join(str(int(s)) for s in INIT_SEEDS)
    eit=f'_P{N_PATTERNS}_G{N_GRID}' if EXAMPLE==3 else ''
    return f'Ex{EXAMPLE}{eit}_LR{text}_Truth{TRUTH_SEED}_Noise{NOISE_SEED}_Init{seeds}'


def configuration():
    cfg=dict(version='three_independent_examples_v2_stream',example=EXAMPLE,input_dim=INPUT_DIM,methods=METHODS,
        truth_seed=int(TRUTH_SEED),noise_seed=int(NOISE_SEED),init_seeds=list(INIT_SEEDS),
        truth=truth_description(),deltas=list(DELTAS),widths=make_widths().tolist(),lr=LR,epochs=EPOCHS,
        alpha_scale=ALPHA_SCALE,tau=TAU,c0=C0,a_reg=A_REG,theta=THETA,beta_power=BETA_POWER,eta=ETA,
        b_enn1=B_ENN1,enn2_radius_factor=ENN2_RADIUS_FACTOR,tikhonov_radius=TIKHONOV_RADIUS,
        init_mode=INIT_MODE,init_repair_eps=INIT_REPAIR_EPS,preserve_warm_function=PRESERVE_WARM_FUNCTION,
        positivity=ENFORCE_POSITIVITY,m0=M0,positive_anchor=POSITIVE_ANCHOR,
        feasibility_eps=FEASIBILITY_EPS,max_backtracks=MAX_FEASIBILITY_BACKTRACKS,
        dtype=str(DTYPE),device=str(device),cpu_threads=CPU_THREADS,torch_version=str(torch.__version__),save_epoch_loss=SAVE_EPOCH_LOSS,
        truth_signature=fn_signature(exact_solution),radius_signature=fn_signature(radius_for),
        warm_start='Scale/split within radius, zero unused output coefficients, explicit fallback' if PRESERVE_WARM_FUNCTION else 'Original parameter copy',
        error_convention='plain relative solution test error; no sign folding',
        test_grid='shifted uniform midpoints, disjoint from training vertices')
    if EXAMPLE<3:cfg.update(n_train=N_TRAIN,n_test=N_TEST,m_ex1=M_EX1)
    else:cfg.update(n_grid=N_GRID,n_test_axis=N_TEST,n_patterns=N_PATTERNS,pde_solver=PDE_SOLVER,
        stencil='original expanded central difference; corrected h=1/(N_GRID-1)',
        noise_bank='all deltas x 8 patterns x 4*N_GRID; use first N_PATTERNS',
        no_additional_common_W1inf_constraint=True)
    return cfg


def check_parameters():
    if not math.isfinite(LR) or LR<=0 or not math.isfinite(TAU) or TAU<=1:raise ValueError('LR须为正，TAU须大于1。')
    if any(not isinstance(EPOCHS[m],int) or EPOCHS[m]<1 for m in METHODS):raise ValueError('每个算法步数须为正整数。')
    if not INIT_SEEDS or len(set(INIT_SEEDS))!=len(INIT_SEEDS):raise ValueError('初始化种子须非空且不重复。')
    for s in (TRUTH_SEED,NOISE_SEED)+tuple(INIT_SEEDS):
        if not isinstance(s,int) or not 0<=s<2**32:raise ValueError('种子须为[0,2**32)内整数。')
    ds=np.asarray(DELTAS,dtype=float)
    if not len(ds) or not np.all(np.isfinite(ds)&(ds>0)) or np.any(np.diff(ds)<=0):raise ValueError('DELTAS须为递增的不同正数。')
    if ENFORCE_POSITIVITY and (M0<=0 or POSITIVE_ANCHOR<=M0+FEASIBILITY_EPS):raise ValueError('正性常数与可行初值不相容。')
    if not math.isfinite(B_ENN1) or B_ENN1<=0 or ENN2_RADIUS_FACTOR<=0:raise ValueError('检查系数半径。')
    return ds


def finish_problem(p):
    if not (torch.isfinite(p['f_true_train']).all() and torch.isfinite(p['f_true_test']).all()) or float(torch.norm(p['f_true_test']))==0:
        raise ValueError('真解须有限且非零。')
    if B_ENN1<=p['truth_cost_bound']:raise ValueError(f"ENN1需要B大于真解表示代价上界{p['truth_cost_bound']:.8g}，请修改顶部B_ENN1。")
    ref = PDESolver(101)
    voltages, _ = boundary_patterns(101)
    g = ref.response(exact_solution(ref.grid), voltages).reshape(N_PATTERNS,4,101)[:,:,::2].reshape(N_PATTERNS,-1)
    rng=torch.Generator(device='cpu').manual_seed(NOISE_SEED)
    if EXAMPLE==3:
        bank=2*torch.rand((len(p['deltas']),8,g.shape[-1]),generator=rng,dtype=DTYPE)-1
        p['xi_master']=bank.to(device);xi=p['xi_master'][:,:N_PATTERNS]
    else:xi=torch.stack([2*torch.rand(len(g),generator=rng,dtype=DTYPE)-1 for _ in p['deltas']]).to(device)
    scale=torch.as_tensor(p['deltas'],device=device,dtype=DTYPE).reshape((-1,)+(1,)*g.ndim)
    p.update(g_exact=g,xi=xi,g_noisy=g[None,...]+scale*xi)
    text=json.dumps(configuration(),sort_keys=True,ensure_ascii=False)
    p['config_json']=text;p['config_id']=hashlib.sha256(text.encode()).hexdigest()[:10]
    p['file_prefix']=filename_tag()+'_Cfg'+p['config_id'];p['out']=OUTPUT_DIR
    return p



def S_of_f(model):
    bnorm=model.b.abs() if INPUT_DIM==1 else model.b.abs().sum(dim=1)
    return (1.0/model.n)*torch.sum(model.a.abs()*(bnorm+model.c.abs()))


def objective(model,p,y,delta,method):
    f=model(p['x_train']);difference=forward_operator(f,p)-y
    mse=torch.mean(difference**2);residual=torch.sqrt(mse)
    if method=='ENN1':regularization=residual*0.;loss=residual
    elif method=='ENN2':
        regularization=C0*model.n**(-BETA_POWER)*h1_penalty(f,p,A_REG);loss=residual+regularization
    else:
        regularization=ALPHA_SCALE*(delta+1/model.n)**ETA*S_of_f(model)**2;loss=mse+regularization
    return loss,residual,regularization



class SparseLinearSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx,values,rhs,rows,cols,size):
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import splu
        matrix=coo_matrix((values.detach().cpu().numpy(),(rows.cpu().numpy(),cols.cpu().numpy())),shape=(size,size)).tocsc()
        factor=splu(matrix)
        solution=factor.solve(np.ascontiguousarray(rhs.detach().cpu().numpy()))
        out=torch.as_tensor(solution,device=rhs.device,dtype=rhs.dtype)
        ctx.factor=factor;ctx.save_for_backward(out,rows,cols)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,grad_output):
        solution,rows,cols=ctx.saved_tensors
        adjoint=ctx.factor.solve(np.ascontiguousarray(grad_output.detach().cpu().numpy()),trans='T')
        adjoint=torch.as_tensor(adjoint,device=grad_output.device,dtype=grad_output.dtype)
        grad_values=-torch.sum(adjoint[rows]*solution[cols],dim=1)
        return grad_values,adjoint,None,None,None


class PDESolver:
    def __init__(self,N,backend=None):
        self.N=int(N);self.backend=PDE_SOLVER if backend is None else backend
        if self.N<3:raise ValueError('N_GRID至少为3。')
        if self.backend not in ('sparse_adjoint','torch_dense'):raise ValueError('PDE_SOLVER选sparse_adjoint或torch_dense。')
        t=torch.linspace(0,1,N,device=device,dtype=DTYPE);Y,X=torch.meshgrid(t,t,indexing='ij')
        self.grid=torch.stack([X.T.ravel(),Y.T.ravel()],dim=1);self.h=1/(N-1)
        k=torch.arange(N*N,device=device);i=k%N;j=k//N
        self.interior=k[(i>0)&(i<N-1)&(j>0)&(j<N-1)];m=len(self.interior)
        self.neighbors=torch.cat([self.interior,self.interior-1,self.interior+1,self.interior-N,self.interior+N])
        self.rows=torch.arange(m,device=device).repeat(5)
        local=torch.full((N*N,),-1,device=device,dtype=torch.long);local[self.interior]=torch.arange(m,device=device)
        self.boundary_mask=local[self.neighbors]<0;self.interior_mask=~self.boundary_mask
        self.local_cols=local[self.neighbors[self.interior_mask]]
        self.local_rows=self.rows[self.interior_mask]

    def solve(self,f,H):
        k=self.interior;h2=self.h**2;a=f[k]
        dy=f[k+1]-f[k-1];dx=f[k+self.N]-f[k-self.N]
        values=torch.cat([-4*a/h2,a/h2-dy/(4*h2),a/h2+dy/(4*h2),a/h2-dx/(4*h2),a/h2+dx/(4*h2)])
        m=len(k);rhs=torch.zeros((m,H.shape[1]),device=device,dtype=DTYPE)
        rhs.index_add_(0,self.rows[self.boundary_mask],values[self.boundary_mask,None]*H[self.neighbors[self.boundary_mask]])
        rhs=-rhs;inside_values=values[self.interior_mask]
        if self.backend=='sparse_adjoint':
            inside=SparseLinearSolve.apply(inside_values,rhs,self.local_rows,self.local_cols,m)
        else:
            matrix=torch.sparse_coo_tensor(torch.stack([self.local_rows,self.local_cols]),inside_values,(m,m),check_invariants=True).coalesce().to_dense()
            inside=torch.linalg.solve(matrix,rhs)
        u=H.clone();u[k]=inside
        return u

    def response(self,f,H):
        u=self.solve(f,H);N=self.N;ug=u.reshape(N,N,H.shape[1]).transpose(0,1);fg=f.reshape(N,N).T
        return torch.cat([
            fg[:,0,None]*(1.5*ug[:,0]-2*ug[:,1]+.5*ug[:,2])/self.h,
            fg[:,-1,None]*(1.5*ug[:,-1]-2*ug[:,-2]+.5*ug[:,-3])/self.h,
            fg[0,:,None]*(1.5*ug[0]-2*ug[1]+.5*ug[2])/self.h,
            fg[-1,:,None]*(1.5*ug[-1]-2*ug[-2]+.5*ug[-3])/self.h],dim=0).T


def boundary_patterns(N):
    t=torch.linspace(0,1,N,device=device,dtype=DTYPE);hg=torch.zeros((N,N,8),device=device,dtype=DTYPE)
    labels=[]
    for harmonic in (1,2):
        value=torch.sin(harmonic*torch.pi*t)/harmonic;value[0]=value[-1]=0.;k=4*(harmonic-1)
        hg[0,:,k]=value;hg[-1,:,k+1]=value;hg[:,0,k+2]=value;hg[:,-1,k+3]=value
        labels.extend([f'bottom_sin{harmonic}',f'top_sin{harmonic}',f'left_sin{harmonic}',f'right_sin{harmonic}'])
    return hg.transpose(0,1).reshape(N*N,8)[:,:N_PATTERNS],labels[:N_PATTERNS]


def prepare_problem():
    ds=check_parameters()
    if N_PATTERNS not in (1,4,8):raise ValueError('N_PATTERNS选1、4或8。')
    if N_GRID<3 or N_TEST<2:raise ValueError('检查PDE网格和测试网格。')
    solver=PDESolver(N_GRID);H,labels=boundary_patterns(N_GRID)
    t=(torch.arange(N_TEST,device=device,dtype=DTYPE)+.5+.5/(N_GRID-1))/N_TEST
    training_axis=torch.linspace(0,1,N_GRID,device=device,dtype=DTYPE)
    if torch.min(torch.abs(t[:,None]-training_axis[None,:]))<16*torch.finfo(DTYPE).eps:raise ValueError('测试点与训练点重合，请调整N_TEST或偏移。')
    Y,X=torch.meshgrid(t,t,indexing='ij');xt=torch.stack([X.T.ravel(),Y.T.ravel()],dim=1)
    p=dict(example=3,x_train=solver.grid,x_test=xt,s_grid=solver.grid.new_empty((0,2)),
        K_mat=solver.grid.new_empty((0,0)),dt=solver.h,solver=solver,boundary_voltages=H,
        pattern_labels=labels,f_true_train=exact_solution(solver.grid),f_true_test=exact_solution(xt),
        ell=solver.grid.new_empty(0),phi=solver.grid.new_empty(0),deltas=ds,
        truth_cost_bound=1+8.8*math.pi,covering_distance=float(torch.diff(training_axis).max())/math.sqrt(2))
    return finish_problem(p)


def forward_operator(f,p):
    return p['solver'].response(f,p['boundary_voltages'])


def h1_penalty(f,p,weight):
    # IP.zip原H1实现已经使用正确h；保持其差分、求和和边界处理。
    h=p['dt'];grid=f.reshape(N_GRID,N_GRID).T
    dy,dx=torch.gradient(grid,spacing=(h,h),edge_order=2)
    return weight*torch.sqrt(torch.sum(grid**2)*h*h+torch.sum(dx**2+dy**2)*h*h+1e-30)

def warm_atoms(old,compress_affine=False):
    aa=np_array(old.a).astype(float);bb=np_array(old.b).astype(float);cc=np_array(old.c).astype(float)
    groups={};slope=np.zeros(INPUT_DIM);intercept=0.
    def add(b,c,w):
        key=tuple(map(float,b))+(float(c),)
        if w!=0:groups[key]=groups.get(key,0.)+float(w)
    for a,b,c in zip(aa,bb,cc):
        w=a/old.n;low=c+np.minimum(b,0).sum();high=c+np.maximum(b,0).sum()
        if high<=0:continue
        if compress_affine and low>=0:intercept+=w*c;slope+=w*b
        else:add(b,c,w)
    if compress_affine:
        size=float(np.abs(slope).sum()+abs(intercept));low=intercept+np.minimum(slope,0).sum();high=intercept+np.maximum(slope,0).sum()
        if size>0 and low>=0:add(slope/size,intercept/size,size)
        elif size>0 and high<=0:add(-slope/size,-intercept/size,-size)
        elif size>0:
            add(np.zeros(INPUT_DIM),1.,intercept)
            for k in range(INPUT_DIM):
                b=np.zeros(INPUT_DIM);b[k]=1.;add(b,0.,slope[k])
    return [(np.asarray(key[:-1]),key[-1],w) for key,w in groups.items() if w!=0]


def allocate_warm_atoms(atoms,n,radius):
    plan=[]
    for b,c,w in atoms:
        quota=0. if not math.isfinite(radius) else n*abs(w)/radius
        tolerance=4*torch.finfo(DTYPE).eps*max(1.,quota)
        count=1 if not math.isfinite(radius) else max(1,int(math.ceil(quota-tolerance)))
        plan.append((b,c,w,count))
    return plan if sum(a[3] for a in plan)<=n else None


class TwoLayerNet(nn.Module):
    def __init__(self, n_neurons, method):
        super().__init__()
        self.n = int(n_neurons); self.method = method
        self.radius = radius_for(self.n, method)
        if self.radius <= 0 or math.isnan(self.radius):raise ValueError('r(n)必须为正数或正无穷。')
        a = torch.rand(self.n, dtype=DTYPE, device=device)
        b = torch.randn(self.n, INPUT_DIM, dtype=DTYPE, device=device)
        c = torch.randn(self.n, dtype=DTYPE, device=device)
        if INIT_MODE == 'repair_dead':
            # 只处理在[0,1]上完全不活跃的单元，其余随机初始化保持原样。
            dead = c + b.clamp_min(0).sum(dim=1) <= 0
            c[dead] = torch.abs(c[dead]) + INIT_REPAIR_EPS
        elif INIT_MODE != 'original':
            raise ValueError("INIT_MODE只能是'original'或'repair_dead'。")
        self.a = nn.Parameter(a); self.b = nn.Parameter(b); self.c = nn.Parameter(c)
        self._project_parameters()

    @torch.no_grad()
    def _clamp_a(self):
        if math.isfinite(self.radius):self.a.clamp_(-self.radius, self.radius)

    @torch.no_grad()
    def _project_parameters(self):
        norm = self.b.abs().sum(dim=1)+self.c.abs()
        norm = torch.where(norm==0, torch.ones_like(norm), norm)
        self.b.copy_(self.b/norm[:,None]); self.c.copy_(self.c/norm)
        self._clamp_a()

    def forward(self, x):
        return torch.relu(x@self.b.T+self.c) @ self.a / self.n

    @classmethod
    def from_smaller(cls, old, n_new):
        if n_new<=old.n:raise ValueError('扩展宽度必须增加。')
        new=cls(n_new,old.method)
        count=n_new-old.n
        # 仍消耗原脚本新增a的随机数，保留可复现的随机流。
        fresh_a=new.a[old.n:].detach().clone()
        new.warm_preserved=False;new.warm_bound_clipped=0
        if PRESERVE_WARM_FUNCTION:
            scaled=old.a.detach()*(n_new/old.n)
            direct=not math.isfinite(new.radius) or bool((scaled.abs()<=new.radius).all())
            plan=[] if direct else allocate_warm_atoms(warm_atoms(old),n_new,new.radius)
            # 仅当直接缩放超界且复制计划放不下时，合并等价仿射部分。
            if plan is None:plan=allocate_warm_atoms(warm_atoms(old,True),n_new,new.radius)
            with torch.no_grad():
                new.a.zero_()
                if direct:
                    new.a[:old.n].copy_(scaled)
                    new.b[:old.n].copy_(old.b);new.c[:old.n].copy_(old.c)
                    new.warm_preserved=True
                elif plan is not None:
                    pos=0
                    for b,c,w,copies in plan:
                        new.b[pos:pos+copies]=torch.as_tensor(b,device=device,dtype=DTYPE);new.c[pos:pos+copies]=c
                        new.a[pos:pos+copies]=n_new*w/copies;pos+=copies
                    new.warm_preserved=True
                else:
                    # 一般的有界系数类不一定逐宽度严格嵌套；无法精确保留时不伪称成功。
                    new.b[:old.n].copy_(old.b);new.c[:old.n].copy_(old.c)
                    proposed=old.a*(n_new/old.n)
                    new.a[:old.n].copy_(proposed)
                    if math.isfinite(new.radius):new.warm_bound_clipped=int((proposed.abs()>new.radius).sum())
            new._project_parameters()
            if plan is None:
                print(f'提示：n={n_new}未找到容量足够的精确参数转移计划，已做有界近似；请看warm_jump和warm_preserved。')
            return new
        # False时恢复IP.zip例1的原参数复制方式。
        with torch.no_grad():
            new.a[:old.n].copy_(old.a);new.b[:old.n].copy_(old.b);new.c[:old.n].copy_(old.c)
            new.a[old.n:].copy_(fresh_a)
        new._project_parameters()
        return new



@torch.no_grad()
def certificate(model,p):
    norms=model.b.abs() if INPUT_DIM==1 else torch.linalg.vector_norm(model.b,dim=1)
    lip=float(torch.sum(model.a.abs()*norms)/model.n)
    f=model(p['x_train'])
    return float(f.min())-p['covering_distance']*lip,lip


@torch.no_grad()
def feasible(model,p):
    return not ENFORCE_POSITIVITY or certificate(model,p)[0]>=M0+FEASIBILITY_EPS


@torch.no_grad()
def restore_feasible_initialization(model,p):
    if feasible(model,p):return 1.
    if model.radius<POSITIVE_ANCHOR:raise ValueError('r(n)不足以容纳设置的正性初值。')
    proposal=[q.detach().clone() for q in model.parameters()]
    anchor=[torch.full_like(model.a,POSITIVE_ANCHOR),torch.zeros_like(model.b),torch.ones_like(model.c)]
    for power in range(1,MAX_FEASIBILITY_BACKTRACKS+1):
        fraction=2.**(-power)
        for q,a,b in zip(model.parameters(),anchor,proposal):q.copy_(a+fraction*(b-a))
        model._project_parameters()
        if feasible(model,p):return fraction
    for q,a in zip(model.parameters(),anchor):q.copy_(a)
    model._project_parameters()
    if not feasible(model,p):raise RuntimeError('无法建立可行初值。')
    return 0.



@torch.no_grad()
def evaluate_model(model,p,y,delta,method):
    if not feasible(model,p):raise RuntimeError('禁止在不满足正性证书的电导率上求解PDE。')
    loss,residual,reg=objective(model,p,y,delta,method)
    ftr=model(p['x_train']);fte=model(p['x_test']);lower,lip=certificate(model,p)
    bc=model.b.abs() if INPUT_DIM==1 else model.b.abs().sum(dim=1)
    scalars=dict(error_train=float(torch.norm(ftr-p['f_true_train'])/torch.norm(p['f_true_train'])),
        error_test=float(torch.norm(fte-p['f_true_test'])/torch.norm(p['f_true_test'])),
        residual=float(residual),objective=float(loss),regularization=float(reg),S=float(S_of_f(model)),
        h1_norm=float(h1_penalty(ftr,p,1.0)),min_f_train=float(ftr.min()),max_f_train=float(ftr.max()),
        max_abs_a=float(model.a.abs().max()),bc_norm_error=float((bc+model.c.abs()-1).abs().max()),
        active_neurons=float((model.c+(model.b.clamp_min(0) if INPUT_DIM==1 else model.b.clamp_min(0).sum(1))>0).sum()),
        positivity_margin=lower,lipschitz_bound=lip)
    if not np.isfinite(list(scalars.values())).all():raise FloatingPointError('出现非有限训练结果。')
    arrays=dict(f_train=np_array(ftr),f_test=np_array(fte),g_pred=np_array(forward_operator(ftr,p).reshape(-1)),
        point_error_test=np_array(fte-p['f_true_test']))
    return scalars,arrays



def train_one_width(model,p,y,delta,method,opt=None,epochs=None):
    if not feasible(model,p):raise RuntimeError('训练初值不满足正性。')
    if opt is None: opt=torch.optim.Adam(model.parameters(),lr=LR)
    if epochs is None: epochs=EPOCHS[method]
    trace=torch.empty(epochs,device=device,dtype=DTYPE) if SAVE_EPOCH_LOSS else None
    backtracks=rejected=0
    if device.type=='cuda':torch.cuda.synchronize(device)
    tic=time.perf_counter()
    for epoch in range(epochs):
        previous=[q.detach().clone() for q in model.parameters()] if ENFORCE_POSITIVITY else None
        opt.zero_grad();loss,_,_=objective(model,p,y,delta,method)
        if trace is not None:trace[epoch]=loss.detach()
        loss.backward();opt.step();model._project_parameters()
        if previous is not None and not feasible(model,p):
            backtracks+=1;proposal=[q.detach().clone() for q in model.parameters()];accepted=False
            with torch.no_grad():
                for power in range(1,MAX_FEASIBILITY_BACKTRACKS+1):
                    for q,a,b in zip(model.parameters(),previous,proposal):q.copy_(a+2.**(-power)*(b-a))
                    model._project_parameters()
                    if feasible(model,p):accepted=True;break
                if not accepted:
                    rejected+=1
                    for q,a in zip(model.parameters(),previous):q.copy_(a)
    if device.type=='cuda':torch.cuda.synchronize(device)
    model.last_backtracks=backtracks;model.last_rejected_steps=rejected
    return (np_array(trace) if trace is not None else None),time.perf_counter()-tic

def atomic_save(path,arrays):
    # 临时文件与最终文件位于同一目录。硬链接原子发布且不替换已有文件。
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:
        temporary=Path(f.name)
        try:
            np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno());f.close()
            try:
                os.link(temporary,path)
            except FileExistsError:
                # 完全相同配置的并发任务只保留先完成者，不后写覆盖。
                with np.load(path,allow_pickle=False) as old:
                    for key in ('config_id','init_seed','init_seeds'):
                        if key in arrays and (key not in old or not np.array_equal(old[key],arrays[key])):
                            raise FileExistsError(f'已有文件身份不同，拒绝覆盖：{path}')
                    if 'comparison_processed' in arrays:
                        if not bool(old['comparison_processed']):raise FileExistsError(f'已有对照文件不完整：{path}')
                    elif 'run_completed' in arrays and not bool(old['run_completed'].all()):
                        raise FileExistsError(f'已有种子文件不完整：{path}')
                print('同配置文件已由另一次运行完成，保留原文件：',path.name)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.csv',mode='w',newline='',encoding='utf-8-sig',delete=False) as f:
        temporary=Path(f.name)
        try:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            f.flush();os.fsync(f.fileno());f.close()
            try:os.link(temporary,path)
            except FileExistsError:
                if temporary.read_bytes()!=path.read_bytes():raise FileExistsError(f'已有CSV内容不同，拒绝覆盖：{path}')
        finally:temporary.unlink(missing_ok=True)


def mean_and_sample_sd(values):
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1) if len(values)>1 else np.full(mean.shape, np.nan)
    return mean, sd



SCALAR_FIELDS=('error_train','error_test','residual','objective','regularization','S','h1_norm',
    'min_f_train','max_f_train','max_abs_a','bc_norm_error','active_neurons','positivity_margin','lipschitz_bound')
EXTRA_FIELDS=('seconds','warm_jump','warm_jump_abs','warm_preserved','warm_bound_clipped',
    'initial_error_test','initial_residual','feasibility_fraction','backtracks','rejected_steps')
FUNCTION_FIELDS=('f_train','f_test','g_pred','point_error_test')


def fixed_data_arrays(p):
    keys=('x_train','x_test','s_grid','K_mat','f_true_train','f_true_test','g_exact','xi','g_noisy','ell','phi')
    out={k:np_array(p[k]) for k in keys}
    for k in ('g_exact_analytic','xi_master','boundary_voltages'):
        if k in p:out[k]=np_array(p[k])
    out.update(config_json=np.array(p['config_json']),config_id=np.array(p['config_id']),file_prefix=np.array(p['file_prefix']),
        example=np.array(EXAMPLE),input_dim=np.array(INPUT_DIM),truth_seed=np.array(TRUTH_SEED),noise_seed=np.array(NOISE_SEED),
        init_seeds=np.asarray(INIT_SEEDS,dtype=np.int64),lr=np.array(LR),methods=np.asarray(METHODS),n_values=WIDTHS.copy(),
        deltas=p['deltas'].copy(),discrepancy_threshold=TAU*p['deltas'],truth_cost_bound=np.array(p['truth_cost_bound']),
        noise_RMS=np.asarray([rms(np_array(y-p['g_exact'])) for y in p['g_noisy']]),
        clean_data_RMS=np.array(rms(np_array(p['g_exact']))),selection_rule=np.asarray(['discrepancy','discrepancy','maximum_width']))
    out['relative_noise_percent']=100*out['noise_RMS']/out['clean_data_RMS']
    if EXAMPLE<3:out.update(base_u=np.array(p['base_u']),base_v=np.array(p['base_v']))
    if EXAMPLE==1:
        out.update(affine_u=np.array(p['base_u']),affine_v=np.array(p['base_v']),affine_cost=np.array(p['truth_cost_bound']),
            true_L2_continuous=np.array(math.sqrt(p['base_u']**2/3+p['base_u']*p['base_v']+p['base_v']**2)))
    if EXAMPLE==3:out.update(pattern_labels=np.asarray(p['pattern_labels']),n_grid=np.array(N_GRID),n_test_axis=np.array(N_TEST),n_patterns=np.array(N_PATTERNS))
    return out


def empty_seed_arrays(p,seed):
    shape=(len(METHODS),len(p['deltas']),len(WIDTHS))
    out=fixed_data_arrays(p)
    for key in SCALAR_FIELDS+EXTRA_FIELDS:out[key]=np.full(shape,np.nan)
    lengths=dict(f_train=len(p['x_train']),f_test=len(p['x_test']),g_pred=p['g_exact'].numel(),point_error_test=len(p['x_test']))
    for key in FUNCTION_FIELDS:out[key]=np.full(shape+(lengths[key],),np.nan,dtype=np_array(p['x_train']).dtype)
    for key in ('a','b','c'):
        tail=(int(WIDTHS[-1]),INPUT_DIM) if key=='b' and INPUT_DIM>1 else (int(WIDTHS[-1]),)
        out['params_'+key]=np.full(shape+tail,np.nan,dtype=np_array(p['x_train']).dtype)
    out['radius']=np.full(shape,np.nan);out['alpha']=np.zeros(shape);out['beta']=np.zeros(shape)
    for key in ('stop_n','stop_index','selected_width','selected_index'):out[key]=np.full(shape[:2],-1,dtype=np.int64)
    out['stop_found']=np.zeros(shape[:2],dtype=bool);out['run_completed']=np.zeros(shape[:2],dtype=bool)
    out['cumulative_adam_updates']=np.zeros(shape,dtype=np.int64);out['init_seed']=np.array(seed)
    if SAVE_EPOCH_LOSS:out['epoch_loss_before_step']=np.full(shape+(max(EPOCHS.values()),),np.nan,dtype=np_array(p['x_train']).dtype)
    return out


def add_selected_arrays(data):
    for key in SCALAR_FIELDS+FUNCTION_FIELDS:
        value=data[key];selected=np.full(value.shape[:2]+value.shape[3:],np.nan,dtype=value.dtype)
        for mi in range(len(METHODS)):
            for di in range(len(data['deltas'])):
                wi=int(data['selected_index'][mi,di])
                if wi>=0:selected[mi,di]=value[mi,di,wi]
        data['selected_'+key]=selected


def run_one_seed(p,seed):
    ensure_current_configuration(p)
    path=result_path(p,f'initSeed_{seed}')
    if path.exists():
        if not SKIP_COMPLETED_SEEDS:raise FileExistsError('原始文件已存在；完全重跑请另设OUTPUT_DIR。')
        with np.load(path,allow_pickle=False) as z:
            if z['config_id'].item()!=p['config_id'] or not z['run_completed'].all():raise ValueError('旧文件配置不符或未完成。')
        print('已完成，复用:',path.name);return path
    data=empty_seed_arrays(p,seed)
    for mi,method in enumerate(METHODS):
        for di,delta in enumerate(p['deltas']):
            set_seed(seed);model=None;y=p['g_noisy'][di]
            for wi,n in enumerate(WIDTHS):
                n=int(n)
                previous=model(p['x_train']).detach().clone() if model is not None else None
                model=TwoLayerNet(n,method) if model is None else TwoLayerNet.from_smaller(model,n)
                fraction=restore_feasible_initialization(model,p)
                with torch.no_grad():
                    jump_abs=0. if previous is None else float(torch.sqrt(torch.mean((model(p['x_train'])-previous)**2)))
                    jump=0. if previous is None else float(torch.norm(model(p['x_train'])-previous)/torch.norm(previous).clamp_min(1e-30))
                initial,_=evaluate_model(model,p,y,float(delta),method)
                trace,seconds=train_one_width(model,p,y,float(delta),method)
                metrics,functions=evaluate_model(model,p,y,float(delta),method);ix=(mi,di,wi)
                for key,value in metrics.items():data[key][ix]=value
                extra=dict(seconds=seconds,warm_jump=jump,warm_jump_abs=jump_abs,
                    warm_preserved=float(previous is None or (getattr(model,'warm_preserved',False) and fraction==1 and jump_abs<1e-5)),
                    warm_bound_clipped=float(getattr(model,'warm_bound_clipped',0)),
                    initial_error_test=initial['error_test'],initial_residual=initial['residual'],feasibility_fraction=fraction,
                    backtracks=model.last_backtracks,rejected_steps=model.last_rejected_steps)
                for key,value in extra.items():data[key][ix]=value
                for key,value in functions.items():data[key][ix]=value
                for key in ('a','b','c'):data['params_'+key][ix][:n]=np_array(getattr(model,key))
                data['radius'][ix]=model.radius
                data['alpha'][ix]=ALPHA_SCALE*(delta+1/n)**ETA if method=='Tikhonov-NN' else 0.
                data['beta'][ix]=C0*n**(-BETA_POWER) if method=='ENN2' else 0.
                data['cumulative_adam_updates'][ix]=(wi+1)*EPOCHS[method]
                if trace is not None:data['epoch_loss_before_step'][ix][:len(trace)]=trace
                if method!='Tikhonov-NN' and not data['stop_found'][mi,di] and metrics['residual']<=TAU*delta:
                    data['stop_found'][mi,di]=True;data['stop_n'][mi,di]=n;data['stop_index'][mi,di]=wi
                    print(f'seed={seed} {method} delta={delta:g}: 首次满足阈值，n={n}')
                if PRINT_EVERY_WIDTH:
                    print(f'Ex{EXAMPLE} seed={seed} {method:12s} delta={delta:g} n={n:4d} residual={metrics["residual"]:.5g} error_test={metrics["error_test"]:.5g} warm_jump={jump:.2g}')
            data['run_completed'][mi,di]=True
            selected=len(WIDTHS)-1 if method=='Tikhonov-NN' else int(data['stop_index'][mi,di])
            if selected>=0:data['selected_index'][mi,di]=selected;data['selected_width'][mi,di]=WIDTHS[selected]
            del model;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    add_selected_arrays(data)
    ensure_current_configuration(p);atomic_save(path,data)
    print('本种子全部算法、噪声和宽度已完成并保存:',path.resolve())
    return path


def field_mean_sd(files, key):
    # Stream one seed at a time, retaining the original missing-value convention.
    mean = files[0][key].astype(np.float64)
    m2 = np.zeros_like(mean)
    for count, archive in enumerate(files[1:], 2):
        field = archive[key]
        delta = field - mean
        mean += delta/count
        m2 += delta*(field-mean)
    sd = np.sqrt(np.maximum(m2,0)/(len(files)-1)) if len(files)>1 else np.full_like(mean,np.nan)
    return mean, sd

def summarize_experiment(p):
    ensure_current_configuration(p)
    paths=[result_path(p,f'initSeed_{seed}') for seed in INIT_SEEDS]
    missing=[path.name for path in paths if not path.exists()]
    if missing:raise FileNotFoundError('尚未完成全部指定种子:'+str(missing))
    result=fixed_data_arrays(p)
    result.update(sample_count=np.array(len(INIT_SEEDS)),sd_ddof=np.array(1))
    with ExitStack() as stack:
        files=[stack.enter_context(np.load(path,allow_pickle=False)) for path in paths]
        if any(z['config_id'].item()!=p['config_id'] or not z['run_completed'].all() for z in files):raise ValueError('数据配置不符或未完成。')
        for field in SCALAR_FIELDS+EXTRA_FIELDS+FUNCTION_FIELDS:
            result[field+'_mean'],result[field+'_std']=field_mean_sd(files,field)
        for field in SCALAR_FIELDS+FUNCTION_FIELDS:
            result['selected_'+field+'_mean'],result['selected_'+field+'_std']=field_mean_sd(files,'selected_'+field)
        stops=np.stack([z['stop_n'] for z in files]);found=np.stack([z['stop_found'] for z in files])
        result['stop_n_by_seed']=stops;result['stop_found_by_seed']=found;result['stop_success_count']=found.sum(axis=0)
        result['stop_n_mean'],result['stop_n_std']=mean_and_sample_sd(np.where(found,stops.astype(float),np.nan))
        result['selected_width_by_seed']=np.stack([z['selected_width'] for z in files])
        result['selected_index_by_seed']=np.stack([z['selected_index'] for z in files])
    path=result_path(p,f'summary_{len(INIT_SEEDS)}seeds');atomic_save(path,result)
    rows=[]
    for mi,method in enumerate(METHODS):
        for di,delta in enumerate(p['deltas']):
            rows.append(dict(method=method,delta=float(delta),relative_noise_percent=float(result['relative_noise_percent'][di]),
                init_runs=len(INIT_SEEDS),lr=LR,truth_seed=TRUTH_SEED,noise_seed=NOISE_SEED,
                init_seeds='-'.join(map(str,INIT_SEEDS)),config_id=p['config_id'],
                stopping_successes=int(result['stop_success_count'][mi,di]) if mi<2 else '',
                stopping_mean=float(result['stop_n_mean'][mi,di]),stopping_sample_SD=float(result['stop_n_std'][mi,di]),
                selected_error_test_mean=float(result['selected_error_test_mean'][mi,di]),
                selected_error_test_sample_SD=float(result['selected_error_test_std'][mi,di]),
                selection_rule='each_run_discrepancy' if mi<2 else 'n_max'))
    atomic_csv(result_path(p,f'summary_{len(INIT_SEEDS)}seeds','.csv'),rows)
    print('全部指定种子的均值和样本标准差已保存:',path.resolve())
    return path


def run_experiment():
    global device,WIDTHS,PROBLEM
    device=torch.device(DEVICE);WIDTHS=make_widths();PROBLEM=prepare_problem()
    for seed in INIT_SEEDS:
        print(f'\n========== Ex{EXAMPLE} / 初始化种子 {seed} ==========')
        run_one_seed(PROBLEM,seed)
    return summarize_experiment(PROBLEM)
WIDTHS=make_widths()
