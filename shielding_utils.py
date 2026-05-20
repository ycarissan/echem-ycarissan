"""
Utility functions for magnetic shielding calculations with PySCF-GIAO.

This module provides tools for setting up NICS (Nucleus-Independent Chemical
Shift) and GIAO (Gauge-Including Atomic Orbitals) shielding calculations using
PySCF. It covers molecule construction with ghost atoms, numerical grid
generation, shielding tensor analysis, first-order density matrix computation
via the CPHF equations, and 3D visualization.

Public API
----------
build_molecule_with_ghosts(atom_str, points_ang, basis, ghost_basis)
    Build a PySCF Mole object with real atoms and ghost atoms at given grid points.

analyze_shielding(shielding_tensor)
    Compute derived quantities from a 3x3 magnetic shielding tensor.

get_molecule_coords(atom_str)
    Parse atomic coordinates from a PySCF atom string.

get_bond_pairs(atoms, max_dist_ang=1.7)
    Detect covalent bonds between atoms based on a distance threshold.

generate_grid_2d(xrange, yrange, z=0.0, spacing=0.5)
    Generate a 2D grid of points in a plane z = const.

generate_grid_3d(xrange, yrange, zrange, spacing=0.5)
    Generate a 3D grid of points within a rectangular box.

generate_grid_around_atoms(geom, radius=1.0, spacing=0.2, margin=2.0)
    Generate a 3D grid of points on the outer shell of the molecular surface.

nics_to_hex(nics_val, vmax=20)
    Convert a NICS value to an RGB hex color string using a diverging colormap.

visualize_molecule_with_points(atoms_mol, bonds, results, sigma_iso_values,
                                show_labels=None, sphere_radius=None,
                                opacity_grid=0.85, cmap='RdBu', vmax=20)
    Display the molecule in 3D with py3Dmol and color-coded shielding spheres.

shielding_at_point(mol, dm0, dm10_oo, dm10_vo, R_ang)
    Compute the GIAO magnetic shielding tensor at an arbitrary point in space.

solve_CPHF(mf_ng)
    Solve the CPHF equations and return the first-order density matrices needed
    for shielding calculations.
"""

import numpy as np
import matplotlib.cm as mcm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pyscf import gto


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

# Conversion factor
ANG2BOHR = 1.8897259886

# Classic CPK colors for atoms
CPK_COLORS = {
    'C': '#404040', 'N': '#3050F8', 'O': '#FF0D0D',
    'H': '#CCCCCC', 'S': '#FFFF30', 'F': '#90E050',
    'Cl': '#1FF01F', 'default': '#FF69B4'
}

# Van der Waals radii (in Angströms)
ATOM_RADIUS = {
    'C': 0.15, 'N': 0.14, 'O': 0.13, 'H': 0.08, 'default': 0.15
}


# ═══════════════════════════════════════════════════════════════════════════════
# MOLECULE BUILDING
# ═══════════════════════════════════════════════════════════════════════════════

def build_molecule_with_ghosts(atom_str, points_ang, basis, ghost_basis):
    """
    Build a PySCF Mole object containing real atoms and ghost atoms (Ghost-H)
    at the requested positions.

    Ghost atoms carry a basis set but no electrons: they do not affect the
    electronic density but allow PySCF to evaluate the shielding tensor at
    their positions.

    Parameters
    ----------
    atom_str : str
        Real-atom definition in PySCF format (``"symbol x y z\\n..."``).
    points_ang : array-like, shape (N, 3)
        Cartesian coordinates of the ghost atoms in Angströms.
    basis : str
        Basis set for the real atoms (e.g., ``'6-311+G(d,p)'``).
    ghost_basis : str
        Basis set for the ghost atoms (e.g., ``'sto-3g'``).

    Returns
    -------
    mol : pyscf.gto.Mole
        PySCF molecule object with real and ghost atoms, ready for SCF.

    Examples
    --------
    >>> import numpy as np
    >>> from shielding_utils import build_molecule_with_ghosts
    >>> atom_str = "C  0.0  0.0  0.0\\nH  1.089  0.0  0.0"
    >>> points = np.array([[0.0, 0.0, 1.0]])
    >>> mol = build_molecule_with_ghosts(atom_str, points, '6-31g', 'sto-3g')
    """
    ghost_lines = '\n'.join([
        f'Ghost-H  {p[0]:.8f}  {p[1]:.8f}  {p[2]:.8f}'
        for p in points_ang
    ])

    mol = gto.Mole()
    mol.atom = atom_str + '\n' + ghost_lines
    mol.basis = basis

    mol.basis = {}

    real_symbols = set()
    for line in atom_str.strip().split('\n'):
        if line.strip():
            sym = line.split()[0]
            real_symbols.add(sym)

    for sym in real_symbols:
        mol.basis[sym] = basis
    mol.basis['Ghost-H'] = ghost_basis

    mol.unit = 'Angstrom'
    mol.symmetry = False
    mol.verbose = 3
    mol.build()

    return mol


# ═══════════════════════════════════════════════════════════════════════════════
# SHIELDING ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_shielding(shielding_tensor):
    """
    Compute derived quantities from a 3x3 magnetic shielding tensor.

    The symmetric part of the tensor is diagonalized to obtain the principal
    components. Isotropic shielding, NICS indices, and the shielding anisotropy
    are derived from these components.

    Parameters
    ----------
    shielding_tensor : array, shape (3, 3)
        Magnetic shielding tensor in ppm.

    Returns
    -------
    dict
        Dictionary containing:

        - ``'sigma_iso'``   : isotropic shielding (trace / 3)
        - ``'sigma_xx'``    : tensor component xx
        - ``'sigma_yy'``    : tensor component yy
        - ``'sigma_zz'``    : tensor component zz (perpendicular component)
        - ``'NICS'``        : nucleus-independent chemical shift (-sigma_iso)
        - ``'NICS_zz'``     : zz-component of NICS (-sigma_zz)
        - ``'anisotropy'``  : shielding anisotropy (sigma_33 - 0.5*(sigma_11 + sigma_22))
        - ``'tensor'``      : original tensor (input, unmodified)

    Examples
    --------
    >>> import numpy as np
    >>> from shielding_utils import analyze_shielding
    >>> sigma = np.diag([-10.0, -10.0, -30.0])
    >>> result = analyze_shielding(sigma)
    >>> round(result['sigma_iso'], 4)
    -16.6667
    >>> result['NICS_zz']
    30.0
    """
    # Symmetric part
    sigma_sym = 0.5 * (shielding_tensor + shielding_tensor.T)

    # Eigenvalues (principal components)
    eigenvalues = np.linalg.eigvalsh(sigma_sym)
    sigma_11, sigma_22, sigma_33 = np.sort(eigenvalues)  # σ11 ≤ σ22 ≤ σ33

    sigma_iso = np.trace(shielding_tensor) / 3.0
    sigma_zz  = shielding_tensor[2, 2]   # component perpendicular to the molecular plane
    aniso     = sigma_33 - 0.5 * (sigma_11 + sigma_22)  # anisotropy

    return {
        'sigma_iso': sigma_iso,
        'sigma_xx':  shielding_tensor[0, 0],
        'sigma_yy':  shielding_tensor[1, 1],
        'sigma_zz':  sigma_zz,
        'NICS':     -sigma_iso,
        'NICS_zz':  -sigma_zz,
        'anisotropy': aniso,
        'tensor':   shielding_tensor,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GEOMETRY PARSING
# ═══════════════════════════════════════════════════════════════════════════════

def get_molecule_coords(atom_str):
    """
    Parse atomic coordinates from a PySCF atom string.

    Parameters
    ----------
    atom_str : str
        Atom definition in PySCF format (``"symbol x y z\\n..."``).

    Returns
    -------
    list of dict
        List of dictionaries with keys ``{'symbol', 'x', 'y', 'z'}``,
        one entry per atom.

    Examples
    --------
    >>> from shielding_utils import get_molecule_coords
    >>> atoms = get_molecule_coords("C  0.0  0.0  0.0\\nH  1.089  0.0  0.0")
    >>> atoms[0]['symbol']
    'C'
    >>> atoms[1]['x']
    1.089
    """
    atoms = []
    for line in atom_str.strip().split('\n'):
        parts = line.split()
        if len(parts) >= 4:
            sym = parts[0]
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            atoms.append({'symbol': sym, 'x': x, 'y': y, 'z': z})
    return atoms


def get_bond_pairs(atoms, max_dist_ang=1.7):
    """
    Detect covalent bonds between atoms based on a distance threshold.

    Parameters
    ----------
    atoms : list of dict
        Atom list with coordinate entries, as returned by
        :func:`get_molecule_coords`.
    max_dist_ang : float, optional
        Distance threshold for bond detection in Angströms. Default is 1.7.

    Returns
    -------
    list of tuple
        List of ``(i, j)`` index pairs for atoms whose distance is strictly
        less than ``max_dist_ang``.

    Examples
    --------
    >>> from shielding_utils import get_molecule_coords, get_bond_pairs
    >>> atoms = get_molecule_coords("C  0.0  0.0  0.0\\nH  1.089  0.0  0.0")
    >>> get_bond_pairs(atoms)
    [(0, 1)]
    """
    bonds = []
    for i in range(len(atoms)):
        for j in range(i+1, len(atoms)):
            a, b = atoms[i], atoms[j]
            d = np.sqrt((a['x']-b['x'])**2 + (a['y']-b['y'])**2 + (a['z']-b['z'])**2)
            if d < max_dist_ang:
                bonds.append((i, j))
    return bonds


# ═══════════════════════════════════════════════════════════════════════════════
# GRID GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def generate_grid_2d(xrange, yrange, z=0.0, spacing=0.5):
    """
    Generate a 2D grid of points in the plane z = const.

    Parameters
    ----------
    xrange : tuple of float
        ``(xmin, xmax)`` in Angströms.
    yrange : tuple of float
        ``(ymin, ymax)`` in Angströms.
    z : float, optional
        Height of the plane in Angströms. Default is 0.0.
    spacing : float, optional
        Grid step size in Angströms. Default is 0.5.

    Returns
    -------
    points : ndarray, shape (N, 3)
        Grid point coordinates in Angströms.

    Examples
    --------
    >>> from shielding_utils import generate_grid_2d
    >>> pts = generate_grid_2d((-1, 1), (-1, 1), z=1.0, spacing=1.0)
    >>> pts.shape
    (9, 3)
    """
    xs = np.arange(xrange[0], xrange[1] + spacing / 2, spacing)
    ys = np.arange(yrange[0], yrange[1] + spacing / 2, spacing)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, z)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def generate_grid_3d(xrange, yrange, zrange, spacing=0.5):
    """
    Generate a 3D grid of points within a rectangular box.

    Parameters
    ----------
    xrange : tuple of float
        ``(xmin, xmax)`` in Angströms.
    yrange : tuple of float
        ``(ymin, ymax)`` in Angströms.
    zrange : tuple of float
        ``(zmin, zmax)`` in Angströms.
    spacing : float, optional
        Grid step size in Angströms. Default is 0.5.

    Returns
    -------
    points : ndarray, shape (N, 3)
        Grid point coordinates in Angströms.

    Examples
    --------
    >>> from shielding_utils import generate_grid_3d
    >>> pts = generate_grid_3d((-1, 1), (-1, 1), (-1, 1), spacing=1.0)
    >>> pts.shape
    (27, 3)
    """
    xs = np.arange(xrange[0], xrange[1] + spacing / 2, spacing)
    ys = np.arange(yrange[0], yrange[1] + spacing / 2, spacing)
    zs = np.arange(zrange[0], zrange[1] + spacing / 2, spacing)
    xx, yy, zz = np.meshgrid(xs, ys, zs)
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def generate_grid_around_atoms(geom, radius=1.0, spacing=0.2, margin=2.0):
    """
    Generate a 3D grid of points on the outer shell of the molecular surface.

    Each atom defines an exclusion sphere of radius ``radius``. The grid covers
    the bounding box of the molecule extended by ``margin`` Å in every direction,
    and retains only points whose minimum distance to any atom falls in the
    interval [``radius``, ``radius`` + ``spacing``).

    Parameters
    ----------
    geom : str
        Atomic geometry in PySCF atom string format (``"symbol x y z\\n..."``).
        Same format as the ``atom_str`` parameter of
        :func:`build_molecule_with_ghosts`.
    radius : float, optional
        Exclusion radius around each atom in Angströms. Default is 1.0.
        Must be > 0.
    spacing : float, optional
        Grid step size in Angströms. Default is 0.2. Must be > 0.
    margin : float, optional
        Extension of the bounding box beyond the outermost atoms in Angströms.
        Default is 2.0. Must be >= 0.

    Returns
    -------
    grid_points : numpy.ndarray, shape (N, 3)
        Grid points in Angströms satisfying
        ``radius <= min_dist_to_atoms < radius + spacing``
        (a shell of thickness one grid step around the molecular surface).

    Examples
    --------
    >>> from shielding_utils import generate_grid_around_atoms, get_molecule_coords
    >>> import numpy as np
    >>> benzene_atom_str = "C  0.0  1.4  0.0\\n..."  # abbreviated
    >>> grid = generate_grid_around_atoms(benzene_atom_str, radius=1.0,
    ...                                   spacing=0.2, margin=2.0)
    >>> grid.shape   # (N, 3), N depends on molecule size

    >>> # Verify that all points satisfy the distance constraint:
    >>> coords = get_molecule_coords(benzene_atom_str)
    >>> atom_pos = np.array([[a['x'], a['y'], a['z']] for a in coords])
    >>> diff = grid[:, np.newaxis, :] - atom_pos[np.newaxis, :, :]
    >>> min_dist = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    >>> assert (min_dist >= radius).all(), "Distance constraint violated"
    """
    if radius <= 0:
        raise ValueError(f"radius must be > 0, got {radius}")
    if spacing <= 0:
        raise ValueError(f"spacing must be > 0, got {spacing}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")

    coords = get_molecule_coords(geom)
    atom_pos = np.array([[a['x'], a['y'], a['z']] for a in coords])  # (M, 3)

    lo = atom_pos.min(axis=0) - margin
    hi = atom_pos.max(axis=0) + margin

    axes = [np.arange(lo[i], hi[i] + spacing * 0.5, spacing) for i in range(3)]
    xx, yy, zz = np.meshgrid(*axes, indexing='ij')
    grid = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])  # (N_total, 3)

    # Distance from each grid point to each atom: (N_total, M, 3) → (N_total, M)
    diff = grid[:, np.newaxis, :] - atom_pos[np.newaxis, :, :]
    min_dist = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)  # (N_total,)

    mask = (min_dist >= radius) & (min_dist < radius + spacing)
    return grid[mask]


# ═══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════

def nics_to_hex(nics_val, vmax=20):
    """
    Convert a NICS value to an RGB hex color string using a diverging colormap.

    The mapping uses a two-slope normalization centered at zero with the
    ``'RdBu'`` colormap.

    Parameters
    ----------
    nics_val : float
        NICS value in ppm.
    vmax : float or None, optional
        Maximum absolute value for color normalization. If ``None``, uses
        ``max(abs(nics_val), 1.0)``. Default is 20.

    Returns
    -------
    str
        Hex color string in the form ``'#RRGGBB'``.

    Examples
    --------
    >>> from shielding_utils import nics_to_hex
    >>> color = nics_to_hex(0.0)
    >>> color.startswith('#') and len(color) == 7
    True
    """
    if vmax is None:
        vmax = max(abs(nics_val), 1.0)

    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = mcm.get_cmap('RdBu')
    rgba = cmap(norm(nics_val))
    return mcolors.to_hex(rgba)


def visualize_molecule_with_points(atoms_mol, bonds, results, sigma_iso_values,
                                   show_labels=None, sphere_radius=None, opacity_grid=0.85,
                                   cmap='RdBu', vmax=20):
    """
    Display the molecule in 3D with py3Dmol and color-coded shielding spheres.

    For dense grids (more than 20 points), labels are hidden and sphere radii
    are reduced automatically.

    Parameters
    ----------
    atoms_mol : list of dict
        Atom list with coordinate entries, as returned by
        :func:`get_molecule_coords`.
    bonds : list of tuple
        Bonded atom index pairs, as returned by :func:`get_bond_pairs`.
    results : list of dict
        Per-point results; each entry must contain keys ``'x'``, ``'y'``,
        ``'z'``, and ``'sigma_iso'``.
    sigma_iso_values : array
        Array of sigma_iso values used to normalize the colormap.
    show_labels : bool or None, optional
        Whether to display sigma_iso labels on each sphere. ``None`` enables
        auto-mode: labels are shown when the grid has 20 points or fewer.
        Default is ``None``.
    sphere_radius : float or None, optional
        Sphere radius in Angströms. ``None`` enables auto-mode: 0.3 for grids
        with 20 points or fewer, 0.15 otherwise. Default is ``None``.
    opacity_grid : float, optional
        Opacity of the shielding spheres, in the range [0, 1].
        Default is 0.85.
    cmap : str or Colormap, optional
        Matplotlib colormap for sigma_iso values. Default is ``'RdBu'``.
    vmax : float or None, optional
        Upper bound of the color scale in ppm. ``None`` uses
        ``max(|sigma_iso|)``. Default is 20.

    Returns
    -------
    None
        Displays an interactive py3Dmol viewer and a matplotlib colorbar
        in the current notebook environment.

    Examples
    --------
    >>> from shielding_utils import get_molecule_coords, get_bond_pairs
    >>> from shielding_utils import visualize_molecule_with_points
    >>> import numpy as np
    >>> atom_str = "C  0.0  0.0  0.0"
    >>> atoms = get_molecule_coords(atom_str)
    >>> bonds = get_bond_pairs(atoms)
    >>> results = [{'x': 0.0, 'y': 0.0, 'z': 1.0, 'sigma_iso': -10.0}]
    >>> sigma_vals = np.array([-10.0])
    >>> visualize_molecule_with_points(atoms, bonds, results, sigma_vals)
    """
    import py3Dmol

    n = len(results)
    if show_labels is None:
        show_labels = (n <= 20)
    if sphere_radius is None:
        sphere_radius = 0.3 if n <= 20 else 0.15

    # ── sigma_iso colormap ─────────────────────────────────────────────────────
    if vmax is None:
        vmax = max(abs(sigma_iso_values).max(), 1.0)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = mcm.get_cmap(cmap) if isinstance(cmap, str) else cmap

    def sigma_iso_to_rgb(val):
        r, g, b, _ = cmap(norm(val))
        return f'0x{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}'

    # ── Viewer construction ────────────────────────────────────────────────────
    view = py3Dmol.view(width=800, height=600)

    xyz_str = f"{len(atoms_mol)}\nmolecule\n"
    for a in atoms_mol:
        xyz_str += f"{a['symbol']}  {a['x']:.6f}  {a['y']:.6f}  {a['z']:.6f}\n"

    view.addModel(xyz_str, 'xyz')
    view.setStyle({'model': 0}, {
        'stick': {'radius': 0.12, 'color': 'gray'},
        'sphere': {'scale': 0.25}
    })

    # ── sigma_iso-colored spheres ──────────────────────────────────────────────
    for r in results:
        color = sigma_iso_to_rgb(r['sigma_iso'])
        view.addSphere({
            'center': {'x': r['x'], 'y': r['y'], 'z': r['z']},
            'radius': sphere_radius,
            'color': color,
            'opacity': opacity_grid
        })
        if show_labels:
            view.addLabel(
                f"σ_iso={r['sigma_iso']:.1f}",
                {
                    'position': {'x': r['x'], 'y': r['y'], 'z': r['z']},
                    'fontSize': 10,
                    'fontColor': 'black',
                    'backgroundOpacity': 0.4,
                    'backgroundColor': 'white'
                }
            )

    view.zoomTo()
    view.show()

    # ── Matplotlib colorbar ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 0.5))
    fig.subplots_adjust(bottom=0.5)
    cb = plt.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=ax, orientation='horizontal'
    )
    cb.set_label('σ_iso (ppm)', fontsize=10)
    plt.show()

def shielding_at_point(mol, dm0, dm10_oo, dm10_vo, R_ang):
    """
    Compute the GIAO magnetic shielding tensor at an arbitrary point in space.

    The point R is treated as the gauge origin without placing basis functions
    there. This reproduces the ``dia()`` and ``para()`` functions of
    ``pyscf.prop.nmr.rhf`` exactly, but uses ``mol.set_rinv_origin(R)``
    with the target point R instead of an atomic center.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        PySCF molecule object used to evaluate one-electron integrals.
    dm0 : ndarray, shape (nao, nao)
        Ground-state (zero-order) one-particle density matrix in the AO basis.
    dm10_oo : ndarray, shape (3, nao, nao)
        Occupied-occupied block of the first-order density matrix for the
        three Cartesian components of the external magnetic field.
    dm10_vo : ndarray, shape (3, nao, nao)
        Virtual-occupied block of the first-order density matrix for the
        three Cartesian components of the external magnetic field.
    R_ang : array-like, shape (3,)
        Cartesian coordinates of the target point in Angströms.

    Returns
    -------
    sigma : ndarray, shape (3, 3)
        GIAO magnetic shielding tensor at point R, in ppm.

    Examples
    --------
    >>> # Assuming mf is a converged RHF object:
    >>> from shielding_utils import solve_CPHF, shielding_at_point
    >>> mo10, dm10_oo, dm10_vo, dm0 = solve_CPHF(mf)
    >>> sigma = shielding_at_point(mf.mol, dm0, dm10_oo, dm10_vo, [0.0, 0.0, 1.0])
    >>> sigma.shape
    (3, 3)
    """
    R_bohr = np.array(R_ang) * ANG2BOHR

    # ── Paramagnetic term ──────────────────────────────────────────────────────
    # ⟨μ| ∇(1/r_R) × p |ν⟩  =  ⟨μ| -r_R/r_R³ × p |ν⟩  =  -Im[H^{01}]
    mol.set_rinv_origin(R_bohr)
    h01i = mol.intor_asymmetric('int1e_prinvxp', 3)   # (3, nao, nao)

    sigma_para = (np.einsum('xji,yij->xy', dm10_oo, h01i) * 2
                + np.einsum('xji,yij->xy', dm10_vo, h01i) * 2)

    # ── Diamagnetic term (GIAO, gauge_orig=None) ───────────────────────────────
    with mol.with_rinv_origin(R_bohr):
        # GIAO integral A11 part: -1/2 (r_N/r_N³) r
        h11 = mol.intor('int1e_giao_a11part', comp=9)
        e11 = np.einsum('xij,ij->x', h11, dm0).reshape(3, 3)
        e11 -= np.eye(3) * e11.trace()

        # GIAO A01 correction: ⟨gμ| r_N/r_N³ |ν⟩ + h.c.
        h11 = mol.intor('int1e_a01gp', comp=9)
        e11 += np.einsum('xij,ij->x', h11, dm0).reshape(3, 3)

    from pyscf.data import nist
    return (sigma_para + e11) * nist.ALPHA**2 * 1e6

def solve_CPHF(mf_ng):
    """
    Solve the CPHF equations and build the first-order density matrices needed
    for GIAO shielding calculations.

    Wraps ``pyscf.prop.nmr.rhf.NMR.solve_mo1()`` and constructs the
    occupied-occupied and virtual-occupied blocks of the first-order density
    matrix in the AO basis from the resulting first-order MO coefficients.

    Parameters
    ----------
    mf_ng : pyscf.scf.hf.RHF
        Converged RHF mean-field object, typically built on a molecule that
        includes ghost atoms for NICS calculations.

    Returns
    -------
    mo10 : ndarray, shape (3, nmo, nocc)
        First-order MO coefficients for the three Cartesian components of the
        external magnetic field.
    dm10_oo : ndarray, shape (3, nao, nao)
        Occupied-occupied block of the first-order AO density matrix,
        scaled by 2 for double occupation.
    dm10_vo : ndarray, shape (3, nao, nao)
        Virtual-occupied block of the first-order AO density matrix,
        scaled by 2 for double occupation.
    dm0_ng : ndarray, shape (nao, nao)
        Ground-state one-particle density matrix in the AO basis.

    Examples
    --------
    >>> from pyscf import gto, scf
    >>> from shielding_utils import solve_CPHF
    >>> mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', unit='Angstrom')
    >>> mf = scf.RHF(mol).run()
    >>> mo10, dm10_oo, dm10_vo, dm0 = solve_CPHF(mf)
    >>> dm10_oo.shape   # (3, nao, nao)
    (3, 2, 2)
    """
    from functools import reduce
    from pyscf.prop.nmr import rhf as nmr_rhf
    nmr_ng = nmr_rhf.NMR(mf_ng)
    mo10, mo_e10 = nmr_ng.solve_mo1()   # mo10 : (3, nmo, nocc)

    mo_coeff_ng = mf_ng.mo_coeff
    mo_occ_ng   = mf_ng.mo_occ
    occidx = mo_occ_ng > 0
    viridx = mo_occ_ng == 0
    orbo = mo_coeff_ng[:, occidx]   # (nao, nocc)
    orbv = mo_coeff_ng[:, viridx]   # (nao, nvir)

    # Occupied-occupied and virtual-occupied blocks of the first-order density matrix
    # (×2 for double occupation)
    dm10_oo = np.asarray([reduce(np.dot, (orbo, x[occidx] * 2, orbo.T.conj())) for x in mo10])
    dm10_vo = np.asarray([reduce(np.dot, (orbv, x[viridx] * 2, orbo.T.conj())) for x in mo10])
    dm0_ng  = mf_ng.make_rdm1()

    return mo10, dm10_oo, dm10_vo, dm0_ng
