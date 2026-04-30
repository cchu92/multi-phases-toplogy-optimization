from __future__ import annotations

import os
import sys
from pathlib import Path

import jax.numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jax_fem.generate_mesh import Mesh, get_meshio_cell_type, rectangle_mesh
from jax_fem.problem import Problem
from jax_fem.solver import solver
from jax_fem.utils import save_sol


class Poisson(Problem):
    def get_tensor_map(self):
        return lambda x: x

    def get_mass_map(self):
        def mass_map(u, x):
            return -np.array(
                [10.0 * np.exp(-((x[0] - 0.5) ** 2 + (x[1] - 0.5) ** 2) / 0.02)]
            )

        return mass_map


def main() -> int:
    import basix
    import gmsh
    import jax_fem
    import meshio
    from petsc4py import PETSc

    print("imports ok")
    print(f"jax_fem: {jax_fem.__file__}")
    print(f"basix: {basix.__file__}")
    print(f"meshio: {meshio.__file__}")
    print(f"gmsh: {gmsh.__file__}")
    print(f"petsc4py PETSc shim: {PETSc.__module__}")

    ele_type = "QUAD4"
    cell_type = get_meshio_cell_type(ele_type)
    meshio_mesh = rectangle_mesh(Nx=16, Ny=16, domain_x=1.0, domain_y=1.0)
    mesh = Mesh(meshio_mesh.points, meshio_mesh.cells_dict[cell_type])

    def left(point):
        return np.isclose(point[0], 0.0, atol=1e-5)

    def right(point):
        return np.isclose(point[0], 1.0, atol=1e-5)

    def bottom(point):
        return np.isclose(point[1], 0.0, atol=1e-5)

    def top(point):
        return np.isclose(point[1], 1.0, atol=1e-5)

    def dirichlet_val(point):
        return 0.0

    dirichlet_bc_info = [[left, right, bottom, top], [0, 0, 0, 0], [dirichlet_val] * 4]

    problem = Poisson(
        mesh=mesh,
        vec=1,
        dim=2,
        ele_type=ele_type,
        dirichlet_bc_info=dirichlet_bc_info,
    )
    sol = solver(problem)
    field = sol[0]

    print(f"solution shape: {field.shape}")
    print(f"solution min: {float(np.min(field)):.8f}")
    print(f"solution max: {float(np.max(field)):.8f}")
    print(f"solution norm: {float(np.linalg.norm(field)):.8f}")

    out_path = PROJECT_ROOT / "results" / "smoke" / "jax_fem_poisson.vtu"
    save_sol(problem.fes[0], field, os.fspath(out_path))
    print(f"wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
