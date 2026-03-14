import networkx as nx
import matplotlib.pyplot as plt
import numba as nb

import numpy as np
from scipy.sparse import bmat, diags, block_diag


class Graphene:

  def __init__(self, nmax, onsite_energy=(0,0), J = 1., a = 1, pbc=False, eletric_field_params=False, dissipation_strength=0.):
    self.nmax = nmax
    self.mid_point = np.array([nmax - 1, nmax-1], dtype=int) / 2
    self.la = self.lb = nmax ** 2
    self.onsite_energy = {"A": onsite_energy[0], "B": onsite_energy[1]}
    self.J = J
    self.a = 1.
    self.pbc = pbc

    self.a1 = 0.5 * np.array([np.sqrt(3.), 3.])
    self.a2 = 0.5 * np.array([-np.sqrt(3.), 3.])

    self.eletric_field_params = eletric_field_params
    self.coord_map = self._create_coordinates_map(shape=(nmax, nmax))


  # def __str__(self):
  #   return "test"

  def _generate_block_Hamiltonian_pbc(self):
    # Generating the block diagonal matrix
    ks = [0, -1]

    diagonals = [np.full(self.nmax, - self.J) for k in ks]
    block = diags(diagonals, ks).todok()
    block[0,-1] = - self.J
    block_diagonal = block_diag([block] * self.nmax)


    ks = [self.la - self.nmax, - self.nmax]
    diagonals = [
        np.full(self.nmax, - self.J),
        np.full(self.la - self.nmax, - self.J)
    ]

    # Generating the other diagonal values of the matrix
    other_diagonal = diags(diagonals, ks, shape=(self.la, self.la))

    return block_diagonal + other_diagonal


  def _generate_block_Hamiltonian_non_pbc(self):
    ks = [0, 1, self.nmax]

    diagonals = [np.full(self.la, -self.J) for k in ks]
    diagonals[1][self.nmax - 1 :: self.nmax] = 0.

    return diags(diagonals, ks)


  def num_sites(self, kind="all"):
    match kind.upper():
      case "A":
        return self.la
      case "B":
        return self.lb
      case "ALL":
        return self.la + self.lb
      case _:
        return None


  def _compute_linear_potential(self, params):
    na, nb = self.n_real_pos
    n = np.vstack([na.T, nb.T]).T

    epsilon_0 = params.modulus
    theta = params.theta
    u = np.array([np.cos(theta), np.sin(theta)])

    self.U = - epsilon_0 * n.T @ u

  @property
  def hamiltonian(self):
    if self.pbc:
      Hab = self._generate_block_Hamiltonian_pbc().T
    else:
      Hab = self._generate_block_Hamiltonian_non_pbc()

    if self.eletric_field_params:
      self._compute_linear_potential(self.eletric_field_params)
      eletric_field = {
        "A": self.U[:self.la],
        "B": self.U[self.la:]
      }

      diagonal = {
          "A" : eletric_field["A"] + np.full(self.la, self.onsite_energy["A"]),
          "B" : eletric_field["B"] + np.full(self.lb, self.onsite_energy["B"])
      }
    else:
     diagonal = {
          "A" : np.full(self.la, self.onsite_energy["A"]),
          "B" : np.full(self.lb, self.onsite_energy["B"])
      }


    block = {
        "A": diags(diagonal["A"]),
        "B": diags(diagonal["B"])
    }

    return bmat([
        [block["A"], Hab],
        [Hab.T, block["B"]]
      ]).todok()


  @staticmethod
  def _create_coordinates_map(shape):
    x, y = shape
    total_size = x * y

    a = np.arange(total_size).reshape(shape)

    b = total_size + a

    avg_x = int(x / 2)
    avg_y = int(y / 2)

    return {
        "A": {(i - avg_x, j - avg_y) : a[j,i] for i in range(x) for j in range(y)},
        "B": {(i - avg_x, j - avg_y) : b[j,i] for i in range(x) for j in range(y)},
      }

  @property
  def n_real_pos(self):
    coord_map = self.coord_map
    inv_mapA = {value : key for key, value in coord_map['A'].items()}

    m = np.array([(nx, ny) for _, (nx,ny) in sorted(inv_mapA.items())])

    Ma = np.array([self.a1, self.a2]).T

    na = Ma @ m.T

    nb = na.copy()
    # assuming lattice constant a = 1
    nb[1] = nb[1] - self.a

    return na, nb

  @property
  def edge_points(self):
    x_max, y_max = max(self.coord_map["A"].keys())
    x_min, y_min = min(self.coord_map["A"].keys())

    return x_max, y_max, x_min, y_min


  @property
  def graph(self):
    adj_matrix = self.hamiltonian.todense() / (-self.J)

    return nx.from_numpy_array(adj_matrix)


  def _graphene_layout(self, a=1):
    a_positions = self.coord_map["A"].keys()
    b_positions = self.coord_map["B"].keys()

    a1 = 0.5 * a * np.array([np.sqrt(3.), 1.])
    a2 = 0.5 * a * np.array([np.sqrt(3.), -1.])

    delta = a * np.array([-1./np.sqrt(3.),0.])

    Ma = np.array([a1, a2]).T

    a_pos_plot = [Ma @ np.array([n1,n2]) for n1, n2 in a_positions]
    b_pos_plot = [(Ma @ np.array([n1,n2])) + delta for n1, n2 in b_positions]

    a_nodes_pos = {node: position for node, position in enumerate(a_pos_plot)}
    b_nodes_pos = {node: position for node, position in enumerate(b_pos_plot, start=self.la)}

    return a_nodes_pos | b_nodes_pos


  def plot(self, with_labels=False):
    G = self.graph

    node_size = 60
    fig, ax = plt.subplots(figsize=(15,9))

    pos = self._graphene_layout()

    a_nodes = range(self.la)
    b_nodes = range(self.la, self.la + self.lb)

    nx.draw_networkx_edges(G, pos=pos, ax=ax)
    nx.draw_networkx_nodes(G, node_size=node_size, pos=pos, nodelist=a_nodes,ax=ax).set_edgecolor('black')
    nx.draw_networkx_nodes(G, node_size=node_size, node_color="darkorange", pos=pos, nodelist=b_nodes, ax=ax).set_edgecolor('black')

    offset = np.array([0.,0.2])

    labels_pos = {node: position + offset for node, position in pos.items()}

    if with_labels:
      nx.draw_networkx_labels(G, pos=labels_pos)

    plt.box(False)
    plt.show()

    return fig, ax
  
if __name__ == '__main__':
    lat = Graphene(nmax=31)

    print(lat.edge_points)