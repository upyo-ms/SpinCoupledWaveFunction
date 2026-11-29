"""Project a saved SCGVB state between AO bases and, optionally, geometries."""
import json
from pathlib import Path
from copy import deepcopy
from collections.abc import Mapping
import numpy as np
from pyscf import gto
from scgvb.spin.primitive import generate_branch_diagrams


class _ProjectionRankError(ValueError):
    """The saved orbital space does not span the required target dimensions."""


def restart_orbitals(mol, space, path, *, allow_geometry_change=True,
                     project_relaxable_core=False):
    if isinstance(path, Mapping):
        data, source = path, 'in_memory'
    else:
        path = Path(path).resolve()
        data, source = json.loads(path.read_text()), str(path)
    try:
        spec = data['molecule']
        old = gto.M(atom=spec['atoms'], basis=spec['basis'], unit=spec['coordinate_unit'],
                    charge=spec['charge'], spin=spec['multiplicity']-1, verbose=0)
        if (old.natm != mol.natm or old.charge != mol.charge or old.spin != mol.spin
                or [old.atom_symbol(i) for i in range(old.natm)] != [mol.atom_symbol(i) for i in range(mol.natm)]):
            raise ValueError('Restart requires the same atoms, order, charge and multiplicity')
        geometry_changed = not np.allclose(old.atom_coords(), mol.atom_coords(), atol=1e-7, rtol=0)
        if geometry_changed and not allow_geometry_change:
            raise ValueError('Restart geometry differs and allow_geometry_change=False forbids projection')
        ne = mol.nelectron if space is None else space.electrons
        diagrams = generate_branch_diagrams((ne+mol.spin)//2, (ne-mol.spin)//2)
        if not np.array_equal(diagrams, data['spin_branch_diagrams']):
            raise ValueError('Restart active electron count or spin basis does not match')
        def array(key, columns):
            a = np.asarray(data[key], dtype=float)
            if a.shape != (old.nao_nr(), columns) or not np.isfinite(a).all():
                raise ValueError(f'Invalid restart {key} shape or values')
            return a
        c_old = array('orbital_coefficients', ne)
        ncore = 0 if space is None else space.inactive.shape[1]
        core_old = array('inactive_orbital_coefficients', ncore)
        cs = np.asarray(data['spin_coefficients'], dtype=float)
        if cs.shape != (len(diagrams),) or not np.isfinite(cs).all() or np.linalg.norm(cs) == 0:
            raise ValueError('Invalid restart spin coefficients')
        nf = 0 if space is None else int(space.metadata.get('frozen_inactive_orbitals', 0))
        if data['active_space'].get('frozen_inactive_orbitals', 0) != nf:
            raise ValueError('Restart frozen core partition does not match')
        s = mol.intor_symmetric('int1e_ovlp')
        cross = gto.intor_cross('int1e_ovlp', mol, old)
        # Least-squares projection: S_new C_new = S_new,old C_old.
        transform = np.linalg.solve(s, cross)
        c = np.einsum('ij,ja->ia', transform, c_old)
        def orthonormalize(a):
            gram = np.einsum('ia,ij,jb->ab', a, s, a)
            w, v = np.linalg.eigh(gram)
            if len(w) and w.min() < 1e-10:
                raise _ProjectionRankError('Restart projection loses orbital rank in the target basis')
            return np.einsum('ia,ak,k,bk->ib', a, v, 1/np.sqrt(w), v)

        def complement(orbitals, occupied):
            return orbitals - np.einsum('ia,ja,jk,kb->ib', occupied, occupied, s, orbitals)

        def project_space():
            core = np.einsum('ij,ja->ia', transform, core_old)
            # At a displaced geometry the target F orbitals define the fixed
            # subspace. Only the I orbitals may follow the relaxed old state.
            frozen = space.inactive[:, :nf] if geometry_changed else orthonormalize(core[:, :nf])
            core = np.column_stack((frozen, orthonormalize(complement(core[:, nf:], frozen))))
            if geometry_changed and 'optimization_basis_coefficients' not in data:
                return core, orthonormalize(complement(space.basis, core))
            source_dimension = np.asarray(data['optimization_basis_coefficients']).shape[1]
            if source_dimension > space.basis.shape[1]:
                raise _ProjectionRankError('Restart active orbital dimension exceeds the target dimension')
            basis_old = array('optimization_basis_coefficients', source_dimension)
            basis = orthonormalize(complement(np.einsum('ij,ja->ia', transform, basis_old), core))
            missing = space.basis.shape[1] - basis.shape[1]
            if missing:
                occupied = np.column_stack((core, basis))
                # Fill added dimensions with the new selection's complement.
                extra = complement(space.basis, occupied)
                gram = np.einsum('ia,ij,jb->ab', extra, s, extra)
                w, v = np.linalg.eigh(gram)
                if w[-missing] < 1e-10:
                    raise _ProjectionRankError('Cannot extend the projected restart active space')
                extra = np.einsum('ia,ab,b->ib', extra, v[:, -missing:], 1/np.sqrt(w[-missing:]))
                basis = np.column_stack((basis, extra))
            return core, basis

        core_projected = False
        projection_fallback = None
        target_space_retained = False
        if space is not None:
            space = deepcopy(space)
            target_space_retained = geometry_changed
            if geometry_changed and not all(np.isfinite(a).all() for a in (space.basis, s, c)):
                raise FloatingPointError('Non-finite input to restart active-space projection')
            if not geometry_changed or (project_relaxable_core and ncore > nf):
                try:
                    space.inactive, space.basis = project_space()
                except _ProjectionRankError as exc:
                    if not geometry_changed:
                        raise
                    projection_fallback = str(exc)
                else:
                    target_space_retained = False
                    core_projected = geometry_changed
            # Preserve the SCGVB orbitals' mutual nonorthogonality. Expansion
            # in the orthonormal active basis removes only excluded components.
            projector = np.einsum('ia,ij->aj', space.basis, s)
            c = np.einsum('ai,ij->aj', projector, c)
            if geometry_changed and not np.isfinite(c).all():
                raise FloatingPointError('Non-finite result from restart active-space projection')
            space.metadata.update(restart_source=source, initial_space_from_restart=not target_space_retained)
        info = dict(method='json', source=source, source_basis=spec['basis'],
                    projection='AO overlap least squares', perturbation=0.,
                    geometry_changed=geometry_changed,
                    target_geometry_retained=True,
                    geometry_policy='project_to_input' if allow_geometry_change else 'require_matching_geometry',
                    target_space_retained=target_space_retained,
                    relaxable_core_projected=core_projected)
        if projection_fallback is not None:
            info['core_projection_fallback'] = projection_fallback
        return space, c, cs, info
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f'Incomplete or invalid restart JSON: {exc}') from exc
