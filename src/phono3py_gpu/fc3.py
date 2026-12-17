"""Traditional FC3 operations with batched CPU solves and optional GPU cutoff."""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from phono3py.phonon3 import fc3 as upstream

from phono3py_gpu.backend import backend_name, kernel

reference_constrained_fc2 = upstream._get_constrained_fc2
reference_solve_fc3 = upstream._solve_fc3
reference_cutoff = upstream._cutoff_fc3_for_cutoff_pairs
reference_translational = upstream._set_translational_invariance_fc3_per_index
reference_drift = upstream.get_drift_fc3

_WORK_BYTES = 64 * 2**20
# Small tensors do not amortize CUDA initialization and host/device transfers.
_GPU_MIN_BYTES = 2 * 2**30
_PERMUTATIONS = ((0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (2, 1, 0))


@lru_cache(maxsize=1)
def _available_cupy():
    """Probe CUDA lazily, falling back for missing devices or incompatible drivers."""
    try:
        import cupy as cp
    except ModuleNotFoundError as exc:
        if exc.name != "cupy":
            raise
        return None
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            return None
        cp.cuda.runtime.memGetInfo()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        # cudaErrorInsufficientDriver / NoDevice / SystemDriverMismatch /
        # CompatNotSupportedOnDevice: handle probe failures, not computation errors.
        if exc.status not in (35, 100, 803, 804):
            raise
        return None
    return cp


def _gpu(work_bytes):
    # The cutoff path uses CuPy's device allocator and its bounded transfers.
    cp = _available_cupy()
    if cp is None:
        return None
    try:
        if backend_name() != "cuda":
            return None
    except RuntimeError:
        return None
    free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
    return cp if work_bytes < free * 0.8 else None


def _identity(rotations):
    return np.array_equal(rotations, np.eye(3, dtype=int)[None])


def _solve_fc2(atom, disps, forces, supercell, site_symmetry, symprec, lang):
    """Batch FC2 solves over force atoms using the upstream rotation mappings."""
    lattice = supercell.cell.T
    positions = supercell.scaled_positions
    positions -= positions[atom].copy()
    mapping = upstream.get_positions_sent_by_rot_inv(
        lattice,
        positions,
        site_symmetry,
        symprec,
        supercell.permutation_types,
        lang=lang,
    )
    rotations = np.array(
        [upstream.similarity_transformation(lattice, sym) for sym in site_symmetry]
    )
    inverse = np.linalg.pinv(upstream.get_rotated_displacement(disps, rotations))
    result = np.empty((len(supercell), 3, 3))
    width = max(1, _WORK_BYTES // (len(disps) * len(rotations) * 3 * 8))
    for start in range(0, len(supercell), width):
        stop = min(start + width, len(supercell))
        rotated = np.einsum(
            "dsic,sac->dsia", forces[:, mapping[:, start:stop]], rotations
        )
        value = -inverse @ rotated.reshape(len(disps) * len(rotations), -1)
        result[start:stop] = value.reshape(3, stop - start, 3).transpose(1, 0, 2)
    return result


def constrained_fc2(
    supercell,
    dataset_second_atoms,
    atom1,
    forces1,
    reduced_site_sym,
    symprec,
    lang="Rust",
):
    """Fit FC2 under the first displacement, grouping atoms by displacement count."""
    lang = upstream.resolve_lang(lang)
    n = len(supercell)
    fc2 = np.zeros((n, n, 3, 3))
    by_atom = {}
    for row in dataset_second_atoms:
        by_atom.setdefault(row["number"], []).append(row)
    atoms = sorted(by_atom)
    if _identity(reduced_site_sym):
        by_count = {}
        for atom in atoms:
            by_count.setdefault(len(by_atom[atom]), []).append(atom)
        for count, group in by_count.items():
            width = max(1, _WORK_BYTES // (count * n * 3 * 8))
            for start in range(0, len(group), width):
                selected = group[start : start + width]
                disps = np.array(
                    [[row["displacement"] for row in by_atom[a]] for a in selected],
                    dtype="double",
                )
                forces = np.array(
                    [[row["forces"] for row in by_atom[a]] for a in selected],
                    dtype="double",
                )
                forces -= forces1
                inverse = np.linalg.pinv(disps)
                value = -inverse @ forces.reshape(len(selected), count, n * 3)
                fc2[selected] = value.reshape(-1, 3, n, 3).transpose(0, 2, 1, 3)
        return fc2

    lattice = supercell.cell.T
    positions = supercell.scaled_positions
    for atom in atoms:
        rows = by_atom[atom]
        disps = [row["displacement"] for row in rows]
        forces = np.array([row["forces"] for row in rows], dtype="double") - forces1
        bond_sym = upstream.get_bond_symmetry(
            reduced_site_sym, lattice, positions, atom1, atom, symprec
        )
        fc2[atom] = _solve_fc2(atom, disps, forces, supercell, bond_sym, symprec, lang)
    positions -= positions[atom1].copy()
    rotations = np.array(reduced_site_sym, dtype="int64", order="C")
    permutations = upstream.compute_all_sg_permutations(
        positions,
        rotations,
        np.zeros((len(rotations), 3)),
        lattice,
        symprec,
        supercell.permutation_types,
        lang=lang,
    )
    upstream.distribute_force_constants(
        fc2, atoms, lattice, rotations, permutations, lang=lang
    )
    return fc2


def solve_fc3(
    first_atom_num,
    supercell,
    site_symmetry,
    displacements_first,
    delta_fc2s,
    symprec,
    pinv_solver="numpy",
    verbose=False,
    lang="Rust",
):
    """Batch identity-symmetry solves; retain upstream C/Rust for other rotations."""
    if not _identity(site_symmetry) or pinv_solver != "numpy":
        return reference_solve_fc3(
            first_atom_num,
            supercell,
            site_symmetry,
            displacements_first,
            delta_fc2s,
            symprec,
            pinv_solver=pinv_solver,
            verbose=verbose,
            lang=lang,
        )
    upstream.resolve_lang(lang)
    if verbose:
        print(
            f"Computing fc3[ {first_atom_num + 1}, x, x ] "
            "using batched finite differences."
        )
    inverse = np.linalg.pinv(displacements_first)
    n = len(supercell)
    values = inverse @ delta_fc2s.reshape(len(displacements_first), -1)
    return np.ascontiguousarray(values.reshape(3, n, n, 3, 3).transpose(1, 2, 0, 3, 4))


def _permutation_average_cpu(fc3, done, width=24):
    """Read all six permutations before writing each unordered block triple."""
    n = len(fc3)
    for starts in combinations_with_replacement(range(0, n, width), 3):
        sections = [slice(s, min(s + width, n)) for s in starts]
        shape = tuple(s.stop - s.start for s in sections)
        total = np.zeros(shape + (3, 3, 3))
        count = np.zeros(shape, dtype=int)
        for perm in _PERMUTATIONS:
            source = tuple(sections[p] for p in perm)
            inverse = tuple(np.argsort(perm))
            axes = inverse + tuple(p + 3 for p in inverse)
            weight = done[source[0], source[1], None]
            weight = np.broadcast_to(weight, tuple(shape[p] for p in perm)).transpose(
                inverse
            )
            total += fc3[source].transpose(axes) * weight[..., None, None, None]
            count += weight
        total /= np.maximum(count, 1)[..., None, None, None]
        for perm in _PERMUTATIONS:
            target = tuple(sections[p] for p in perm)
            fc3[target] = total.transpose(perm + tuple(p + 3 for p in perm))


def cutoff_fc3(fc3, supercell, disp_dataset, symmetry, verbose=False):
    """Average FC3 permutations using the displacement-pair cutoff mask."""
    if verbose:
        print("Building atom mapping table...")
    n = len(supercell)
    # Each pair has the same mask along the third axis; avoid an N^3 allocation.
    done = np.ascontiguousarray(
        upstream._get_fc3_done(supercell, disp_dataset, symmetry, (n, n, 1))[:, :, 0],
        dtype=np.int8,
    )
    cp = (
        _gpu(fc3.nbytes + done.nbytes + _WORK_BYTES)
        if fc3.nbytes >= _GPU_MIN_BYTES
        and fc3.shape == (n, n, n, 3, 3, 3)
        and fc3.dtype == np.float64
        and fc3.flags.c_contiguous
        else None
    )
    if cp is None:
        _permutation_average_cpu(fc3, done)
        return
    device = None
    try:
        device = cp.empty(fc3.shape, dtype=cp.float64)
        mask = cp.asarray(done)
    except cp.cuda.memory.OutOfMemoryError:
        # Allocation can still fail after the probe; FC3 is unchanged at this point.
        del device
        cp.get_default_memory_pool().free_all_blocks()
        _permutation_average_cpu(fc3, done)
        return
    try:
        width = max(1, _WORK_BYTES // fc3[0].nbytes)
        for start in range(0, n, width):
            device[start : start + width].set(fc3[start : start + width])
        kernel("fc3.cu", "cutoff_average")(
            ((fc3.size + 255) // 256,),
            (256,),
            (device, mask, np.int32(n), np.int64(fc3.size)),
        )
        for start in range(0, n, width):
            device[start : start + width].get(out=fc3[start : start + width])
    finally:
        # Release the large allocation before transport sizes its GPU workspaces.
        del device, mask
        cp.get_default_memory_pool().free_all_blocks()


def _slabs(fc3, axis):
    # Split a different axis so each sum covers the full reduction axis.
    split = 1 if axis == 0 else 0
    width = max(1, _WORK_BYTES // (fc3.size // fc3.shape[split] * 8))
    for start in range(0, fc3.shape[split], width):
        section = [slice(None)] * 6
        section[split] = slice(start, start + width)
        yield fc3[tuple(section)]


def translational_invariance(fc3, index=0):
    for block in _slabs(fc3, index):
        block -= block.sum(axis=index, keepdims=True) / fc3.shape[index]


def _drift(fc3, axis):
    maximum = 0.0
    xyz = [0, 0, 0]
    for block in _slabs(fc3, axis):
        values = block.sum(axis=axis).reshape(-1)
        index = int(np.argmax(np.abs(values)))
        if abs(values[index]) > abs(maximum):
            maximum = float(values[index])
            xyz = [int(v) for v in np.unravel_index(index % 27, (3, 3, 3))]
    return maximum, xyz


def drift_fc3(fc3, primitive=None, lang="Rust"):
    """Return signed maximum drifts and directions, preserving first-match ties."""
    lang = upstream.resolve_lang(lang)
    if fc3.shape[0] == fc3.shape[1]:
        first = _drift(fc3, 0)
    else:
        if primitive is None:
            raise RuntimeError(
                "Primitive cell is required to get drift of compact fc3."
            )
        permutations = primitive.atomic_permutations
        s2pp, nsym = upstream.get_nsym_list_and_s2pp(
            primitive.s2p_map, primitive.p2p_map, permutations
        )
        if lang == "Rust":
            import phonors

            transpose = phonors.transpose_compact_fc3
        else:
            import phono3py._phono3py as phono3c

            transpose = phono3c.transpose_compact_fc3
        args = (fc3, permutations, s2pp, primitive.p2s_map, nsym, 0)
        transpose(*args)
        try:
            first = _drift(fc3, 1)
        finally:
            transpose(*args)
    second, third = _drift(fc3, 1), _drift(fc3, 2)
    return first[0], second[0], third[0], first[1], second[1], third[1]


def install():
    """Install FC3 operations without importing CuPy or creating a CUDA context."""
    upstream._get_constrained_fc2 = constrained_fc2
    upstream._solve_fc3 = solve_fc3
    upstream._cutoff_fc3_for_cutoff_pairs = cutoff_fc3
    upstream._set_translational_invariance_fc3_per_index = translational_invariance
    upstream.get_drift_fc3 = drift_fc3
