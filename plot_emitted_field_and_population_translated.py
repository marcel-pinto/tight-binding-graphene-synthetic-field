# NMAX = 131
# OMEGA_0 = 0.79
# G = 0.025
import sys
import numpy as np
import matplotlib.pyplot as plt
from utils import plot_graphene, draw_basis_vectors

from lattices import Graphene
from simulation import System, Eletric_field, Leg, add_atom_to_hamiltonian
from scipy.sparse.linalg import expm_multiply


from datetime import datetime
start_time = datetime.now()
# do your work here


NUM_POINTS = 100

NMAX = int(sys.argv[1])
DELTA = float(sys.argv[2])
E0 = float(sys.argv[3])
THETA_DEG = float(sys.argv[4])
PHI_DEG = float(sys.argv[5])
TF = float(sys.argv[6])



OMEGA_0 = DELTA * np.sqrt(3/2)
G = (OMEGA_0 - DELTA) * 0.5
PHI = np.deg2rad(PHI_DEG)

THETA = np.deg2rad(THETA_DEG)

LINE = "="*50
PARAMS = f"nmax={NMAX}_omega_0={OMEGA_0}_g={G}_delta={DELTA}_epsilon_0={E0}_theta={THETA_DEG}_phi={PHI_DEG}"

OUTPUT_FILENAME = f"evolved_wavefunction_atom_translated_log_{PARAMS}"
OUTPUT_PLOT_TYPE = ".pdf"
OUTPUT_PLOT_NAME = OUTPUT_FILENAME + OUTPUT_PLOT_TYPE


print(LINE)
print("Starting the simulation with the parameters:")
print(f"""
NMAX       = {NMAX}
omega_0    = {OMEGA_0}
g          = {G}
delta      = {DELTA}
epsilon_0  = {E0}
theta      = {THETA_DEG}
phi        = {PHI_DEG}
final time = {TF}
""")
print(LINE)

FIRST_LEG_POS = (-(NMAX//2 - int(NMAX * 0.3)), -(NMAX//2 - int(NMAX * 0.3)))
SECOND_LEG_POS = (-(NMAX//2 - int(NMAX * 0.3)), -(NMAX//2 - int(NMAX * 0.3)) - 1)

sys=System(
            lattice=Graphene(
                nmax=NMAX,
                onsite_energy=(DELTA,-DELTA),
                pbc=False,
                eletric_field_params=Eletric_field(modulus=E0, theta=THETA)
            ),
            omega_0=OMEGA_0,
            g=G,
            legs=[
              Leg(site="B", pos=FIRST_LEG_POS),
              Leg(site="B", pos=SECOND_LEG_POS, phase=PHI),
            ]
    )

nx = range(- (NMAX // 2), NMAX // 2 + 1)
ny = range(- (NMAX // 2), NMAX // 2 + 1)

Nx, Ny = np.meshgrid(nx, ny)

H = add_atom_to_hamiltonian(sys)
dim = H.shape[0]

t = np.linspace(0, TF, NUM_POINTS)

psi = np.zeros(dim, dtype=np.cdouble)
psi[-1] = 1. # Atom starts on excited state
psi = expm_multiply(-1j * H, psi, start=0, stop=TF, num=NUM_POINTS)

np.savez_compressed(f"{OUTPUT_FILENAME}.npz", psi=psi, t=t)

psi_atom = psi[:, -1]
psi_latt = psi[:,:-1]

psi_a = psi_latt[:,:sys.lattice.la]
psi_b = psi_latt[:,sys.lattice.la:]

psi_a = psi_a.reshape((NUM_POINTS, NMAX, NMAX))
psi_b = psi_b.reshape((NUM_POINTS, NMAX, NMAX))

Cna = np.abs(psi_a) ** 2
Cnb = np.abs(psi_b) ** 2
pe = np.abs(psi_atom) ** 2

FIG_SIZE = (16, 6)
FILL = True
LOG_SCALE = True
VMAX = None
VMIN = -6

fig, axs = plt.subplots(ncols=2, figsize=FIG_SIZE)
im = plot_graphene(Nx, Ny, Cna[-1], Cnb[-1], axs[0], s=5, vmax=VMAX, vmin=VMIN, logscale=LOG_SCALE)

fig.colorbar(im, ax=axs[0])

if FILL:
    axs[0].set_facecolor("black")

axs[0].set_title("Photon Density (Log scale)")
axs[0].set_xlabel('x')
axs[0].set_ylabel('y')

a1 = sys.lattice.a1
a2 = sys.lattice.a2

draw_basis_vectors(axs[0], [a1, a2])
# annotate_electric_field_text(axs[0], sys)


OMEGA_0 = "\\delta \\sqrt{3/2}"
G= "(\\omega_0 - \\delta)/2"

axs[1].plot(t, pe)

axs[1].set_xlabel("t")
axs[1].set_ylabel("Atomic Population (Log scale)")
fig.suptitle(f"Parameters: $\\omega_0={OMEGA_0}$, $\\delta={DELTA}$, $g={G}$, $\\epsilon_0={E0}$")

fig.savefig(OUTPUT_PLOT_NAME)

end_time = datetime.now()

print("Done")
print('The Execution time was: {}'.format(end_time - start_time))

print(f"The output was saved on: {OUTPUT_PLOT_NAME}")
