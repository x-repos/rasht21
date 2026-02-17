#This code uses Physics-Informed Neural Networks PINNs (Raissi et al., 2019) to solve the inverse
#acoustic problem for an elliposidal low velocity anomaly in the domain with a point source (Synthetic Crosswell).
#See Case study 3 from our paper Rasht-Behesht et al., 2021 for a full description of all parameters involved
#Note we use input data from SPECFEM2D (Komatitsch  and  Tromp,  1999;  Tromp  et  al.,  2008) for training the PINN
#
# JAX port (optimized) of PINNs_Inversion_Acoustic.py (originally TensorFlow 1.x)
#
# Optimizations vs PINNs_Inversion_Acoustic_JAX.py:
#   1. Forward-over-reverse AD (jvp of grad) for Hessian diagonal — ~2-3x fewer passes
#   2. Scalar functions take (3,) / (2,) arrays — no reshape(1,3) overhead inside vmap
#   3. Batched (N,3) data arrays — fewer arguments, cleaner data flow
#   4. Dedicated pressure_batch for BC — skips phi_tt (2 jvp calls instead of 3)
#   5. Batched alpha evaluation without vmap for plotting

import pickle
import jax
import jax.numpy as jnp
from jax import grad, vmap, jit, value_and_grad
import optax
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import timeit
from SALib.sample import sobol_sequence
import scipy.interpolate as interpolate
import os

jax.config.update("jax_enable_x64", True)


nx=100#number of nodes along x axis. used here to remove the specfem's absorbing regions from PINN's computational domain
nz=100

n_abs=10#  # of nodes for absorbing B.C in both directions from specfem
n_absx=n_abs# nodes from left side of the domain
n_absz=n_abs#the top boundary is not absorbing


ax_spec=1.5#domain size in specfem before removing absorbing regions
az_spec=0.5
xsf=1.3#x location of all the seismometers in specfem

dx=ax_spec/nx
dz=az_spec/nz
rho=1.0
ax=xsf-n_absx*dx#dimension of the domain in the x direction for PINNs training. Note
#we just need to remove the thickness of the absorbing B.C on the left since
#xsf is (must be) smaller than where the right side absorbing B.C starts
az=az_spec-n_absz*dz#dimension of the domain in the z direction
t_m=0.5#total time for PDE training.
t_st=0.1#this is when we take the first I.C from specfem
t_s=0.5#total time series used from the seismograms

s_spec=5e-5#specfem time stepsize
t01=2000*s_spec#initial disp. input at this time from spec
t02=2300*s_spec#sec "initial" disp. input at this time from spec instead of enforcing initial velocity
t_la=5000*s_spec# test data for comparing specfem and trained PINNs



n_event=1# number of seismic events
n_seis=20#number of input seismometers from SPECFEM; if events have different
#numbers of seismometers, you have to change the lines containing n_seis accordingly
z0_s=az# z location of the first seismometer from SPECFEM in PINN's refrence frame.Here it must
# be in km while in SPECFEM it's in meters. Note here we assume seismometers are
# NOT all on the surface and they are on a vertical line with the same x; the first
#seismometers is at the surface and the next one goes deeper

zl_s=0.06-n_absz*dz# z location of the last seismometer at depth. this doesn't have
#to be zero and can be higher especially if you have absorbing B.C at the bottom, change
#this accordingly based on what you used from specfem



Lx=3;#this is for scaling the wavespeed in the PDE via saling x coordinate
Lz=3;#this is for scaling the wavespeed in the PDE via scaling z coordinate


#Here we define the true ground velocity
def g(x,z,a,b,c,d):
  return ((x-c)**2/a**2+(z-d)**2/b**2)

def compute_alpha_true(x_arr, z_arr):
    return 3-0.25*(1+jnp.tanh(100*(1-g(x_arr*Lx,z_arr*Lz,0.18,0.1,1.0-n_absx*dx,0.3-n_absz*dz))))



# Normalization constants as 1D arrays for scalar functions (broadcast with (N,D) for batched)
ub_jnp = jnp.array([ax/Lx, az/Lz, (t_m-t_st)])   # (3,)
ub0_jnp = jnp.array([ax/Lx, az/Lz])                # (2,)
# Keep 2D versions for reference/compatibility
ub = ub_jnp.reshape(1, -1)     # (1, 3)
ub0 = ub0_jnp.reshape(1, -1)   # (1, 2)


def xavier_init(key, shape):
    in_dim, out_dim = shape
    xavier_stddev = np.sqrt(2.0/(in_dim + out_dim))
    return jax.random.truncated_normal(key, -2.0, 2.0, shape, dtype=jnp.float64) * xavier_stddev

def init_params(key, layers):
    params = []
    for l in range(len(layers)-1):
        key, subkey = jax.random.split(key)
        w = xavier_init(subkey, (layers[l], layers[l+1]))
        b = jnp.zeros((1, layers[l+1]), dtype=jnp.float64)
        params.append({'w': w, 'b': b})
    return params

key = jax.random.PRNGKey(0)

layers=[3]+[30]*3+[1] # layers for the NN approximating the scalar acoustic potential
key, subkey = jax.random.split(key)
phi_params = init_params(subkey, layers)

num_epoch = 10000001

layers0=[2]+[20]*5+[1] # layers for the second NN to approximate the wavespeed
key, subkey = jax.random.split(key)
alpha_params = init_params(subkey, layers0)

params = {'phi_net': phi_params, 'alpha_net': alpha_params}

learning_rate = 1.e-4


#Choose the box within which you are doing the inversion
z_st=0.1-n_absz*dz#We are removing the absorbing layer from z_st to make it with reference to PINN's coordinate
z_fi=0.45-n_absz*dz
x_st=0.7-n_absx*dx
x_fi=1.25-n_absx*dx
lld=1000

# Unit vectors for Hessian diagonal computation (forward-over-reverse)
_e0 = jnp.array([1.0, 0.0, 0.0])
_e1 = jnp.array([0.0, 1.0, 0.0])
_e2 = jnp.array([0.0, 0.0, 1.0])


# --- Neural network forward passes ---

def phi_scalar(params_phi, xzt):
    """Forward pass for single point. xzt: (3,) -> scalar."""
    H = 2.0 * (xzt / ub_jnp) - 1.0  # (3,)
    for layer in params_phi[:-1]:
        H = jnp.tanh(H @ layer['w'] + layer['b'][0])  # (hidden,)
    return (H @ params_phi[-1]['w'] + params_phi[-1]['b'][0])[0]  # scalar

def alpha_scalar(params_alpha, xz):
    """Forward pass for single point. xz: (2,) -> scalar."""
    H = 2.0 * (xz / ub0_jnp) - 1.0  # (2,)
    for layer in params_alpha[:-1]:
        H = jnp.tanh(H @ layer['w'] + layer['b'][0])  # (hidden,)
    return (H @ params_alpha[-1]['w'] + params_alpha[-1]['b'][0])[0]  # scalar

def compute_alpha_scalar(params_alpha, xz):
    """Compute alpha with spatial mask for single point. xz: (2,) -> scalar."""
    x_s, z_s = xz[0], xz[1]
    alpha_star = jnp.tanh(alpha_scalar(params_alpha, xz))
    alpha_bound = (0.5*(1+jnp.tanh(lld*(z_s-z_st/Lz))) *
                   0.5*(1+jnp.tanh(lld*(-z_s+z_fi/Lz))) *
                   0.5*(1+jnp.tanh(lld*(x_s-x_st/Lx))) *
                   0.5*(1+jnp.tanh(lld*(-x_s+x_fi/Lx))))
    return 3 + 2*alpha_star*alpha_bound

# Batched alpha evaluation (direct, no vmap needed — for plotting only)
def alpha_batch_direct(params_alpha, X0):
    """Batched alpha evaluation. X0: (N, 2) -> (N,)."""
    H = 2.0 * (X0 / ub0) - 1.0  # (N, 2)
    for layer in params_alpha[:-1]:
        H = jnp.tanh(H @ layer['w'] + layer['b'])  # (N, hidden)
    alpha_star = jnp.tanh((H @ params_alpha[-1]['w'] + params_alpha[-1]['b'])[:, 0])  # (N,)
    x_arr, z_arr = X0[:, 0], X0[:, 1]
    alpha_bound = (0.5*(1+jnp.tanh(lld*(z_arr-z_st/Lz))) *
                   0.5*(1+jnp.tanh(lld*(-z_arr+z_fi/Lz))) *
                   0.5*(1+jnp.tanh(lld*(x_arr-x_st/Lx))) *
                   0.5*(1+jnp.tanh(lld*(-x_arr+x_fi/Lx))))
    return 3 + 2*alpha_star*alpha_bound


# --- Automatic differentiation for physics (forward-over-reverse) ---

def pde_residual_single(params, xzt):
    """Compute PDE residual, ux, uz, P for single point using forward-over-reverse.
    xzt: (3,) -> (eq, ux, uz, P) all scalars."""
    def phi_fn(xzt_):
        return phi_scalar(params['phi_net'], xzt_)

    grad_fn = jax.grad(phi_fn)

    # First jvp: get gradient (primals) + Hessian column 0 (tangents)
    g, Hv0 = jax.jvp(grad_fn, (xzt,), (_e0,))
    # Second jvp: Hessian column 1
    _, Hv1 = jax.jvp(grad_fn, (xzt,), (_e1,))
    # Third jvp: Hessian column 2
    _, Hv2 = jax.jvp(grad_fn, (xzt,), (_e2,))

    ux, uz = g[0], g[1]
    phi_xx = Hv0[0]
    phi_zz = Hv1[1]
    phi_tt = Hv2[2]

    alpha = compute_alpha_scalar(params['alpha_net'], xzt[:2])
    P = (1/Lx)**2 * phi_xx + (1/Lz)**2 * phi_zz
    eq = phi_tt - alpha**2 * P

    return eq, ux, uz, P

pde_residual_batch = vmap(pde_residual_single, in_axes=(None, 0))

def ux_uz_single(params_phi, xzt):
    """Compute ux, uz for single point (just one reverse pass).
    xzt: (3,) -> (ux, uz) both scalars."""
    def phi_fn(xzt_):
        return phi_scalar(params_phi, xzt_)
    g = jax.grad(phi_fn)(xzt)
    return g[0], g[1]

ux_uz_batch = vmap(ux_uz_single, in_axes=(None, 0))

def pressure_single(params_phi, xzt):
    """Compute P = phi_xx/Lx^2 + phi_zz/Lz^2 for single point.
    Only 2 jvp calls (no phi_tt needed for BC)."""
    def phi_fn(xzt_):
        return phi_scalar(params_phi, xzt_)

    grad_fn = jax.grad(phi_fn)
    _, Hv0 = jax.jvp(grad_fn, (xzt,), (_e0,))
    _, Hv1 = jax.jvp(grad_fn, (xzt,), (_e1,))

    phi_xx = Hv0[0]
    phi_zz = Hv1[1]
    return (1/Lx)**2 * phi_xx + (1/Lz)**2 * phi_zz

pressure_batch = vmap(pressure_single, in_axes=(None, 0))


# --- Data loading (all NumPy/SciPy, no changes from original) ---

### PDE residuals
batch_size=40000
n_pde=batch_size*2000
print('batch_size',':',batch_size)
X_pde = sobol_sequence.sample(n_pde+1, 3)[1:,:]
X_pde[:,0] = X_pde[:,0] * ax/Lx
X_pde[:,1] = X_pde[:,1] * az/Lz
X_pde[:,2] = X_pde[:,2] * (t_m-t_st)



###initial conditions for all events
X0=np.loadtxt('event1/wavefields/wavefield_grid_for_dumps_000.txt')# coordinates on which the wavefield output is recorded on specfem. It's the same for all the runs with the same meshing system in specfem

X0=X0/1000#specfem works with meters unit so we need to convert them to Km
X0[:,0:1]=X0[:,0:1]/Lx#scaling the spatial domain
X0[:,1:2]=X0[:,1:2]/Lz#scaling the spatial domain
xz=np.concatenate((X0[:,0:1],X0[:,1:2]),axis=1)


n_ini=40

xx, zz = np.meshgrid(np.linspace(0,ax/Lx,n_ini),np.linspace(0,az/Lz,n_ini))
xxzz = np.concatenate((xx.reshape((-1,1)), zz.reshape((-1,1))),axis=1)
X_init1 = np.concatenate((xx.reshape((-1,1)),zz.reshape((-1,1)),0.0*np.ones((n_ini**2,1),dtype=np.float64)),axis=1)#for enforcing the disp I.C
X_init2 = np.concatenate((xx.reshape((-1,1)),zz.reshape((-1,1)),(t02-t01)*np.ones((n_ini**2,1),dtype=np.float64)),axis=1)#for enforcing the sec I.C, another snapshot of specfem


#interpolationg specfem results in the non-absrobing part of the domain only
xf=n_absx*dx#start of the nonabsorbing part of the domain in specfem
zf=n_absz*dz
xxs, zzs = np.meshgrid(np.linspace(xf/Lx,xsf/Lx,n_ini),np.linspace(zf/Lz,az_spec/Lz,n_ini))
xxzzs = np.concatenate((xxs.reshape((-1,1)), zzs.reshape((-1,1))),axis=1)



u_scl=1/3640 #scaling the output data to cover [-1 1] interval


#uploading the wavefields from specfem
wfs = sorted(os.listdir('event1/wavefields/.'))
U0 = [np.loadtxt('event1/wavefields/'+f) for f in wfs]

U_ini1 = interpolate.griddata(xz, U0[0], xxzzs, fill_value=0.0)
U_ini1x=U_ini1[:,0:1]/u_scl
U_ini1z=U_ini1[:,1:2]/u_scl


U_ini2 = interpolate.griddata(xz, U0[1], xxzzs, fill_value=0.0)
U_ini2x=U_ini2[:,0:1]/u_scl
U_ini2z=U_ini2[:,1:2]/u_scl

U_spec = interpolate.griddata(xz, U0[2], xxzzs, fill_value=0.0)#Test data
U_specx=U_spec[:,0:1]/u_scl
U_specz=U_spec[:,1:2]/u_scl


#the first event's data has been uploaded above and below
#the rest of the n-1 events will be added
for ii in range(n_event-1):
    wfs = sorted(os.listdir('event'+str(ii+2)+'/wavefields/.'))
    U0 = [np.loadtxt('event'+str(ii+2)+'/wavefields/'+f) for f in wfs]

    U_ini1 = interpolate.griddata(xz, U0[0], xxzzs, fill_value=0.0)
    U_ini1x +=U_ini1[:,0:1]/u_scl
    U_ini1z +=U_ini1[:,1:2]/u_scl


    U_ini2 = interpolate.griddata(xz, U0[1], xxzzs, fill_value=0.0)
    U_ini2x +=U_ini2[:,0:1]/u_scl
    U_ini2z +=U_ini2[:,1:2]/u_scl

    U_spec = interpolate.griddata(xz, U0[2], xxzzs, fill_value=0.0)
    U_specx +=U_spec[:,0:1]/u_scl
    U_specz +=U_spec[:,1:2]/u_scl



################### plots of inputs for sum of the events
fig = plt.figure()
plt.contourf(xx*Lx, zz*Lz, np.sqrt(U_ini1x**2+U_ini1z**2).reshape(xx.shape),100, cmap='jet')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Scaled I.C total disp. input specfem t='+str(t01))
plt.colorbar()
plt.axis('scaled')
plt.savefig('Ini_total_disp_spec_sumEvents.png', dpi=400)
plt.close(fig)



fig = plt.figure()
plt.contourf(xx*Lx, zz*Lz, np.sqrt(U_ini2x**2+U_ini2z**2).reshape(xx.shape),100, cmap='jet')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Scaled sec I.C total disp. input specfem t='+str(round(t02, 4)))
plt.colorbar()
plt.axis('scaled')
plt.savefig('sec_wavefield_input_spec_sumEvents.png', dpi=400)
plt.close(fig)



fig = plt.figure()
plt.contourf(xx*Lx, zz*Lz, np.sqrt(U_specx**2+U_specz**2).reshape(xx.shape),100, cmap='jet')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Test data: Total displacement specfem t='+str(round((t_la-t01), 4)))
plt.colorbar()
plt.axis('scaled')
plt.savefig('total_disp_spec_testData_sumEvents.png', dpi=400)
plt.close(fig)
###############################################################



################# ----Z component seismograms
#################input seismograms for the first event

sms = sorted(os.listdir('event1/seismograms/.'))
smsz = [f for f in sms if f[-6]=='Z']#Z cmp seismos
seismo_listz = [np.loadtxt('event1/seismograms/'+f) for f in smsz]#Z cmp seismos

t_spec=-seismo_listz[0][0,0]+seismo_listz[0][:,0]#specfem's time doesn't start from zero for the seismos, so we shift it forward to zero
cut_u=t_spec>t_s#here we include only part of the seismograms from specfem that are within PINNs' training time domain which is [t_st t_m]
cut_l=t_spec<t_st#Cutting the seismograms to only after the time the first snapshot from specfem is used for PINNs
l_su=len(cut_u)-sum(cut_u)#this is the index of the time axis in specfem after which t>t_m
l_sl=sum(cut_l)




l_f=100#subsampling seismograms from specfem
index = np.arange(l_sl,l_su,l_f) #subsampling every l_s time steps from specfem in the training interval
l_sub=len(index)
t_spec_sub=t_spec[index].reshape((-1,1))#subsampled time axis of specfem for the seismograms

t_spec_sub=t_spec_sub-t_spec_sub[0]#shifting the time axis back to zero. length of t_spec_sub must be equal to t_m-t_st




for ii in range(len(seismo_listz)):
    seismo_listz[ii]=seismo_listz[ii][index]



Sz=seismo_listz[0][:,1].reshape(-1,1)
for ii in range(len(seismo_listz)-1):
    Sz=np.concatenate((Sz,seismo_listz[ii+1][:,1].reshape(-1,1)),axis=0)


#################################################################
#######input seismograms for the rest of the events added to the first event

for ii in range(n_event-1):
    sms = sorted(os.listdir('event'+str(ii+2)+'/seismograms/.'))
    smsz = [f for f in sms if f[-6]=='Z']#Z cmp seismos
    seismo_listz = [np.loadtxt('event'+str(ii+2)+'/seismograms/'+f) for f in smsz]

    for jj in range(len(seismo_listz)):
        seismo_listz[jj]=seismo_listz[jj][index]


    Sze=seismo_listz[0][:,1].reshape(-1,1)
    for jj in range(len(seismo_listz)-1):
       Sze=np.concatenate((Sze,seismo_listz[jj+1][:,1].reshape(-1,1)),axis=0)

    Sz +=Sze
###########################################################


Sz=Sz/u_scl #scaling the sum of all seismogram inputs


#X_S is the training collection of input coordinates in space-time for all seismograms
X_S=np.empty([int(np.size(Sz)), 3])


d_s=np.abs((zl_s-z0_s))/(n_seis-1)#the distance between seismometers

for i in range(len(seismo_listz)):
  X_S[i*l_sub:(i+1)*l_sub,]=np.concatenate((ax/Lx*np.ones((l_sub,1),dtype=np.float64), \
                               (z0_s-i*d_s)/Lz*np.ones((l_sub,1),dtype=np.float64),t_spec_sub),axis=1)






################# ----X component seismograms
#################input seismograms for the first event

sms = sorted(os.listdir('event1/seismograms/.'))
smsx = [f for f in sms if f[-6]=='X']#X cmp seismos
seismo_listx = [np.loadtxt('event1/seismograms/'+f) for f in smsx]#X cmp seismos


for ii in range(len(seismo_listx)):
    seismo_listx[ii]=seismo_listx[ii][index]



Sx=seismo_listx[0][:,1].reshape(-1,1)
for ii in range(len(seismo_listx)-1):
    Sx=np.concatenate((Sx,seismo_listx[ii+1][:,1].reshape(-1,1)),axis=0)

#################################################################
#######input seismograms for the rest of the events added to the first event

for ii in range(n_event-1):
    sms = sorted(os.listdir('event'+str(ii+2)+'/seismograms/.'))
    smsx = [f for f in sms if f[-6]=='X']#X cmp seismos
    seismo_listx = [np.loadtxt('event'+str(ii+2)+'/seismograms/'+f) for f in smsx]

    for jj in range(len(seismo_listx)):
        seismo_listx[jj]=seismo_listx[jj][index]



    Sxe=seismo_listx[0][:,1].reshape(-1,1)
    for jj in range(len(seismo_listx)-1):
       Sxe=np.concatenate((Sxe,seismo_listx[jj+1][:,1].reshape(-1,1)),axis=0)

    Sx +=Sxe
###########################################################


Sx=Sx/u_scl #scaling the sum of all seismogram inputs



####  BCs: Free stress on top and no BC for other sides (absorbing)
bcxn=100
bctn=50
x_vec = np.random.rand(bcxn,1)*ax/Lx
t_vec = np.random.rand(bctn,1)*(t_m-t_st)
xxb, ttb = np.meshgrid(x_vec, t_vec)
X_BC_t = np.concatenate((xxb.reshape((-1,1)),az/Lz*np.ones((xxb.reshape((-1,1)).shape[0],1)),ttb.reshape((-1,1))),axis=1)



N1 = batch_size
N2 = X_init1.shape[0]
N3 = X_init2.shape[0]
N4 = X_S.shape[0]


# --- Loss function (batched (N,3) inputs) ---

def compute_loss(params, X_pde, X_ic1, X_ic2, X_seis, X_bc,
                 U_ini1x_t, U_ini1z_t, U_ini2x_t, U_ini2z_t, Sx_t, Sz_t):
    # PDE residual (forward-over-reverse, 3 jvp calls per point)
    eq_pde, _, _, _ = pde_residual_batch(params, X_pde)
    loss_pde = jnp.mean(eq_pde**2)

    # IC1: displacement at t=0
    ux_ic1, uz_ic1 = ux_uz_batch(params['phi_net'], X_ic1)
    loss_ic1 = jnp.mean((ux_ic1 - U_ini1x_t)**2) + jnp.mean((uz_ic1 - U_ini1z_t)**2)

    # IC2: displacement at t=(t02-t01)
    ux_ic2, uz_ic2 = ux_uz_batch(params['phi_net'], X_ic2)
    loss_ic2 = jnp.mean((ux_ic2 - U_ini2x_t)**2) + jnp.mean((uz_ic2 - U_ini2z_t)**2)

    # Seismogram loss
    ux_seis, uz_seis = ux_uz_batch(params['phi_net'], X_seis)
    loss_seism = jnp.mean((ux_seis - Sx_t)**2) + jnp.mean((uz_seis - Sz_t)**2)

    # BC: free stress P=0 (only 2 jvp calls per point, no phi_tt needed)
    P_bc = pressure_batch(params['phi_net'], X_bc)
    loss_bc = jnp.mean(P_bc**2)

    total_loss = 1e-1*loss_pde + loss_ic1 + loss_ic2 + loss_seism + 1e-1*loss_bc
    return total_loss, (loss_pde, loss_ic1, loss_ic2, loss_seism, loss_bc)

loss_and_grad_fn = value_and_grad(compute_loss, has_aux=True)


# --- Optimizer ---

optimizer = optax.adam(learning_rate)
opt_state = optimizer.init(params)


# --- JIT-compiled training step ---

@jax.jit
def train_step(params, opt_state, X_pde, X_ic1, X_ic2, X_seis, X_bc,
               U_ini1x_t, U_ini1z_t, U_ini2x_t, U_ini2z_t, Sx_t, Sz_t):
    (loss_val, aux), grads = loss_and_grad_fn(
        params, X_pde, X_ic1, X_ic2, X_seis, X_bc,
        U_ini1x_t, U_ini1z_t, U_ini2x_t, U_ini2z_t, Sx_t, Sz_t)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss_val, aux


# --- Evaluation helpers (JIT-compiled) ---

@jax.jit
def evaluate_ux_uz(params_phi, X):
    """X: (N, 3) -> (ux, uz) each (N,)"""
    return ux_uz_batch(params_phi, X)

@jax.jit
def evaluate_alpha(params_alpha, X0):
    """X0: (N, 2) -> (N,) — direct batched, no vmap"""
    return alpha_batch_direct(params_alpha, X0)


# --- Pre-training data preparation ---

xx0, zz0 = xx.reshape((-1,1)), zz.reshape((-1,1))

X_eval01=np.concatenate((xx0,zz0,0*np.ones((xx0.shape[0],1))),axis=1)#evaluating PINNs at time=0
X_eval02=np.concatenate((xx0,zz0,(t02-t01)*np.ones((xx0.shape[0],1))),axis=1)#evaluating PINNs at time when the second input from specfem is provided
X_evalt=np.concatenate((xx0,zz0,(t_la-t01)*np.ones((xx0.shape[0],1))),axis=1)#evaluating PINNs at a later time>0

# Convert to JAX arrays (N, 3) and (N, 2)
X_eval01_j = jnp.array(X_eval01)
X_eval02_j = jnp.array(X_eval02)
X_evalt_j = jnp.array(X_evalt)
X_S_j = jnp.array(X_S)
X_eval_xz = jnp.array(X_eval01[:, :2])  # (N, 2) for alpha evaluation


# --- Pre-training plots ---

# True velocity plot
alpha_true0 = np.array(compute_alpha_true(jnp.array(xx0[:,0]), jnp.array(zz0[:,0]))).reshape(xx.shape)

fig = plt.figure()
plt.contourf(Lx*xx, Lz*zz, alpha_true0.reshape((xx.shape)), 100, cmap='jet')
plt.xlabel('x')
plt.ylabel('z')
plt.title(r'True acoustic wavespeed ($\alpha$)')
plt.colorbar()
plt.axis('scaled')
plt.plot(Lx*0.99*X_S[:,0],Lz*X_S[:,1],'r*',markersize=5)
plt.savefig('True_wavespeed.png', dpi=400)
plt.close(fig)

# Initial guess plot
alpha_plot = np.array(evaluate_alpha(params['alpha_net'], X_eval_xz)).reshape(xx.shape)

fig = plt.figure()
plt.contourf(xx*Lx, zz*Lz, alpha_plot.reshape((xx.shape)), 100, cmap='jet')
plt.xlabel('x')
plt.ylabel('z')
plt.title(r'Initial guess ($\alpha$)')
plt.colorbar()
plt.axis('scaled')
plt.savefig('Ini_guess_wavespeed.png', dpi=400)
plt.close(fig)


# --- Convert static training data to JAX arrays ---

# IC data as (N, 3) arrays
X_ic1_j = jnp.array(X_init1)
X_ic2_j = jnp.array(X_init2)
U_ini1x_j = jnp.array(U_ini1x[:,0])
U_ini1z_j = jnp.array(U_ini1z[:,0])
U_ini2x_j = jnp.array(U_ini2x[:,0])
U_ini2z_j = jnp.array(U_ini2z[:,0])

# Seismogram data
Sx_j = jnp.array(Sx[:,0])
Sz_j = jnp.array(Sz[:,0])

i=int(-1)
loss_eval=np.zeros((1,7))
loss_rec=np.empty((0,7))


# --- Training loop ---

bbn=0

# Prepare initial batch data as (N, 3) arrays
X_pde_j = jnp.array(X_pde[bbn*batch_size:(bbn+1)*batch_size])
X_bc_j = jnp.array(X_BC_t)

print(f'Total training epochs: {num_epoch}')
start = timeit.default_timer()
step_start = start
for epoch in range(num_epoch):

    params, opt_state, loss_val, aux = train_step(
        params, opt_state,
        X_pde_j, X_ic1_j, X_ic2_j, X_S_j, X_bc_j,
        U_ini1x_j, U_ini1z_j, U_ini2x_j, U_ini2z_j, Sx_j, Sz_j)

    if epoch % 200 == 0:
        stop = timeit.default_timer()
        print(f'Elapsed: {stop - start:.1f}s | Step time: {stop - step_start:.1f}s')
        step_start = stop

        loss_pde_val, loss_init_disp1_val, loss_init_disp2_val, loss_seism_val, loss_BC_val = aux
        loss_val_f = float(loss_val)
        loss_pde_val_f = float(loss_pde_val)
        loss_init_disp1_val_f = float(loss_init_disp1_val)
        loss_init_disp2_val_f = float(loss_init_disp2_val)
        loss_seism_val_f = float(loss_seism_val)
        loss_BC_val_f = float(loss_BC_val)

        print ('Epoch: ', epoch, ', Loss: ', loss_val_f, ', Loss_pde: ', loss_pde_val_f, ', Loss_init_disp1: ', loss_init_disp1_val_f)
        print (', Loss_init_disp2: ', loss_init_disp2_val_f,'Loss_seism: ', loss_seism_val_f,'Loss_stress: ', loss_BC_val_f)

        # Evaluate at different time snapshots
        ux01, uz01 = evaluate_ux_uz(params['phi_net'], X_eval01_j)
        ux02, uz02 = evaluate_ux_uz(params['phi_net'], X_eval02_j)
        uxt, uzt = evaluate_ux_uz(params['phi_net'], X_evalt_j)
        ux_seism_pred_val, uz_seism_pred_val = evaluate_ux_uz(params['phi_net'], X_S_j)
        alpha0 = evaluate_alpha(params['alpha_net'], X_eval_xz)

        # Convert to numpy for plotting
        ux01_np = np.array(ux01)
        uz01_np = np.array(uz01)
        ux02_np = np.array(ux02)
        uz02_np = np.array(uz02)
        uxt_np = np.array(uxt)
        uzt_np = np.array(uzt)
        ux_seism_np = np.array(ux_seism_pred_val)
        uz_seism_np = np.array(uz_seism_pred_val)
        alpha0_np = np.array(alpha0)

        i=i+1
        loss_eval[0,0],loss_eval[0,1],loss_eval[0,2],loss_eval[0,3],loss_eval[0,4],loss_eval[0,5],loss_eval[0,6]\
        =epoch,loss_val_f, loss_pde_val_f, loss_init_disp1_val_f,loss_init_disp2_val_f,loss_seism_val_f,loss_BC_val_f

        loss_rec= np.concatenate((loss_rec,loss_eval),axis=0)

        #####Defining a new training batch for both PDE and B.C input data
        x_vec = np.random.rand(bcxn,1)*ax/Lx
        t_vec = np.random.rand(bctn,1)*(t_m-t_st)
        xxb, ttb = np.meshgrid(x_vec, t_vec)
        X_BC_t = np.concatenate((xxb.reshape((-1,1)),az/Lz*np.ones((xxb.reshape((-1,1)).shape[0],1)),ttb.reshape((-1,1))),axis=1)

        bbn=bbn+1
        X_pde_j = jnp.array(X_pde[bbn*batch_size:(bbn+1)*batch_size])
        X_bc_j = jnp.array(X_BC_t)

        U_PINN01=((ux01_np.reshape(xx.shape))**2+(uz01_np.reshape(xx.shape))**2)**0.5
        U_PINN02=((ux02_np.reshape(xx.shape))**2+(uz02_np.reshape(xx.shape))**2)**0.5
        U_PINNt=((uxt_np.reshape(xx.shape))**2+(uzt_np.reshape(xx.shape))**2)**0.5
        U_diff=np.sqrt(U_specx**2+U_specz**2).reshape(xx.shape)-U_PINNt
        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lz, U_PINN01,100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r'PINNs $U(x,z,t=$'+str(0)+r'$)$')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('Total_Predicted_dispfield_t='+str(0)+'.png',dpi=400)
        plt.close(fig)
        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lz, U_PINN02,100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r'PINNs $U(x,z,t=$'+str(round(t02-t01, 4))+r'$)$')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('Total_Predicted_dispfield_t='+str(round(t02-t01, 4))+'.png',dpi=400)
        plt.close(fig)
        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lz, U_PINNt,100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r'PINNs $U(x,z,t=$'+str(round((t_la-t01), 4))+r'$)$')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('Total_Predicted_dispfield_t='+str(round((t_la-t01), 4))+'.png',dpi=400)
        plt.close(fig)

        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lz, U_diff,100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r'Total disp. Specfem-PINNs ($t=$'+str(round((t_la-t01), 4))+r'$)$')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('pointwise_Error_spec_minus_PINNs_t='+str(round((t_la-t01), 4))+'.png',dpi=400)
        plt.close(fig)

        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lz, alpha0_np.reshape(xx.shape),100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r'Inverted $\alpha$')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('inverted_alpha.png',dpi=400)
        plt.close(fig)

        fig = plt.figure()
        plt.contourf(xx*Lx, zz*Lx, alpha_true0-(alpha0_np.reshape(xx.shape)),100, cmap='jet')
        plt.xlabel('x')
        plt.ylabel('z')
        plt.title(r' $\alpha$ misfit (true-inverted)')
        plt.colorbar()
        plt.axis('scaled')
        plt.savefig('alpha_misfit.png',dpi=400)
        plt.close(fig)

        fig = plt.figure()
        plt.plot(loss_rec[0:,0], loss_rec[0:,4],'g',label='ini_disp2')
        plt.plot(loss_rec[0:,0], loss_rec[0:,6],'black',label='B.C')
        plt.plot(loss_rec[0:,0], loss_rec[0:,1],'--y',label='Total')
        plt.plot(loss_rec[0:,0], loss_rec[0:,2],'r',label='PDE')
        plt.plot(loss_rec[0:,0], loss_rec[0:,3],'b',label='ini_disp1')
        plt.plot(loss_rec[0:,0], loss_rec[0:,5],'c',label='Seism')
        plt.yscale("log")
        plt.xlabel('epoch')
        plt.ylabel('misfit')
        plt.legend()
        plt.savefig('misfit.png',dpi=400)
        plt.close(fig)


        fig = plt.figure()
        plt.plot(X_S[600:750,2],Sz[600:750],'ok',mfc='none',label='Input')
        plt.plot(X_S[600:750,2],uz_seism_np[600:750],'r',label='PINNs')
        plt.legend()
        plt.title(r' Vertical Seismogram z='+str(round(az-d_s, 4)))
        plt.savefig('ZSeismograms_compare_z='+str(round(az-d_s, 4))+'.png',dpi=400)
        plt.close(fig)



        fig = plt.figure()
        plt.plot(X_S[600:750,2],Sx[600:750],'ok',mfc='none',label='Input')
        plt.plot(X_S[600:750,2],ux_seism_np[600:750],'r',label='PINNs')
        plt.legend()
        plt.title(r' Horizontal Seismogram z='+str(round(az-d_s, 4)))
        plt.savefig('XSeismograms_compare_z='+str(round(az-d_s, 4))+'.png',dpi=400)
        plt.close(fig)


        # Save weights
        w_f = [np.array(layer['w']) for layer in params['phi_net']]
        b_f = [np.array(layer['b']) for layer in params['phi_net']]
        w_alph = [np.array(layer['w']) for layer in params['alpha_net']]
        b_alph = [np.array(layer['b']) for layer in params['alpha_net']]
        with open('recorded_weights.pickle', 'wb') as f:
             pickle.dump(['The first tensor contains weights, the second biases and the third losses',w_f,b_f,w_alph,b_alph,loss_rec], f)
