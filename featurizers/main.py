import warnings
from typing import Dict, List, Optional

import numpy as np
import torch
from Bio.PDB import Atom, MMCIFParser, Model, PDBParser, Residue, Structure
from scipy.spatial import cKDTree
from torch_geometric.data import Data

from .chemistry import ChemicalPeriodicTable

warnings.filterwarnings("ignore", category=UserWarning, module="Bio.PDB")

_AA_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLU": "E", "GLN": "Q", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U", "PYL": "O",
}

EXCLUDED_LIGANDS = {
    "HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "PG4", "PGE", "ACT",
    "ACE", "TRS", "MES", "HEP", "EPE", "MPD", "DMS", "DMSO", "FMT", "IMD",
    "CIT", "MSE",
}

BACKBONE_ATOMS = {"N", "CA", "C", "O"}

ELEMENTS = [
    "H", "C", "N", "O", "F", "S", "P", "CL", "BR", "I",
    "FE", "ZN", "MG", "CA", "MN", "CU",
]
ELEMENT_TO_IDX = {e: i for i, e in enumerate(ELEMENTS)}

AA_LIST = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLU", "GLN", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "LIG", "UNK",
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

HBOND_DONORS = {
    ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ"),
    ("HIS", "ND1"), ("HIS", "NE2"), ("TRP", "NE1"), ("ASN", "ND2"),
    ("GLN", "NE2"), ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("CYS", "SG"),
}
HBOND_ACCEPTORS = {
    ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"),
    ("ASN", "OD1"), ("GLN", "OE1"), ("HIS", "ND1"), ("HIS", "NE2"),
    ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"), ("MET", "SD"), ("CYS", "SG"),
}
AROMATIC_RESIDUES = {"PHE", "TYR", "TRP", "HIS"}
AROMATIC_ATOMS = {
    "CG", "CD1", "CD2", "CE1", "CE2", "CZ",
    "ND1", "NE2", "CE3", "CZ2", "CZ3", "CH2",
}
POSITIVE_ATOMS = {
    ("LYS", "NZ"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ARG", "NE"), ("HIS", "ND1"), ("HIS", "NE2"),
}
NEGATIVE_ATOMS = {
    ("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2"),
}
HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "PHE", "TRP", "MET", "PRO"}


def _get_element(atom: Atom) -> str:
    """Extract normalized uppercase element symbol from a Bio.PDB Atom."""
    elem = (atom.element or "").strip().upper()
    if not elem:
        name = atom.get_name().strip().upper()
        if name.startswith("CL"):
            return "CL"
        if name.startswith("BR"):
            return "BR"
        return name[0] if name else "C"
    return elem


def _is_standard_aa(residue: Residue) -> bool:
    """Return True if residue is a standard polymer amino acid."""
    return residue.id[0].strip() == "" and residue.get_resname().strip().upper() in _AA_3TO1


class GaussianRBF:
    """20-basis Gaussian Radial Basis Function expansion for interatomic distances."""

    def __init__(self, start: float = 0.0, stop: float = 10.0, num_basis: int = 20):
        self.centers = np.linspace(start, stop, num_basis, dtype=np.float32)
        self.gamma = 1.0 / (((stop - start) / num_basis) ** 2)

    def __call__(self, dists: np.ndarray) -> np.ndarray:
        return np.exp(-self.gamma * (dists[:, None] - self.centers[None, :]) ** 2).astype(np.float32)


class CompletePDFeaturizer:
    """
    SE(3)-Invariant Protein-Ligand Featurizer.

    Features:
    - Whole-residue pocket cropping within `pocket_cutoff` Å of any ligand heavy atom
    - Node features (51D):
        * Element one-hot (17D: 16 common elements + other)
        * Periodic properties (4D: atomic_number, covalent_radius, electronegativity, polarizability)
        * Pharmacophoric flags (6D: HBD, HBA, aromatic, cation, anion, hydrophobic)
        * Structural role (2D: is_backbone, is_ligand)
        * Residue context one-hot (22D: 20 standard AAs + LIG + UNK)
    - Edge features (26D):
        * Gaussian RBF distance expansion (20D)
        * Edge type one-hot (6D: intra_protein_cov, intra_ligand_cov, spatial_bridge,
          pl_hbond, pl_ionic, pl_contact)
    - Attaches `residue_ids` [N] (0..R-1) for hierarchical atom -> residue pooling in MultiScaleEGNN
    """

    def __init__(
        self,
        pocket_cutoff: float = 10.0,
        edge_cutoff: float = 5.5,
        max_edges_per_node: int = 64,
        minimal_features: bool = True,
    ):
        self.pocket_cutoff = pocket_cutoff
        self.edge_cutoff = edge_cutoff
        self.max_edges_per_node = max_edges_per_node
        self.minimal_features = minimal_features

        self.pdb_parser = PDBParser(QUIET=True)
        self.cif_parser = MMCIFParser(QUIET=True)
        self.rbf = GaussianRBF(start=0.0, stop=max(10.0, edge_cutoff * 1.5), num_basis=20)

    def _load_structure(self, path: str) -> Structure.Structure:
        if path.lower().endswith(".cif"):
            return self.cif_parser.get_structure("complex", path)
        return self.pdb_parser.get_structure("complex", path)

    def _extract_ligand_info(self, model: Model.Model) -> List[Dict]:
        ligands = []
        for chain in model.get_chains():
            for residue in chain.get_residues():
                if not residue.id[0].strip().startswith("H_"):
                    continue
                resname = residue.get_resname().strip().upper()
                if resname in EXCLUDED_LIGANDS:
                    continue
                heavy_coords = [
                    a.get_coord() for a in residue.get_atoms() if _get_element(a) != "H"
                ]
                if not heavy_coords:
                    continue
                coords = np.asarray(heavy_coords, dtype=np.float32)
                ligands.append({
                    "chain_id": chain.id,
                    "residue": residue,
                    "resname": resname,
                    "centroid": coords.mean(axis=0),
                    "coords": coords,
                })
        return ligands

    def _extract_protein_residues(self, model: Model.Model) -> List[Dict]:
        residues = []
        for chain in model.get_chains():
            for residue in chain.get_residues():
                if not _is_standard_aa(residue) or "CA" not in residue:
                    continue
                residues.append({
                    "chain_id": chain.id,
                    "residue": residue,
                    "resname": residue.get_resname().strip().upper(),
                    "ca_coord": residue["CA"].get_coord(),
                    "res_id": residue.id[1],
                })
        return residues

    def _select_pocket_residues(
        self, protein_residues: List[Dict], ligand_info: Dict
    ) -> List[Dict]:
        """Keep complete residues that have at least one heavy atom within `pocket_cutoff` Å of the ligand."""
        lig_tree = cKDTree(ligand_info["coords"])
        pocket = []
        for pres in protein_residues:
            heavy_coords = np.asarray(
                [a.get_coord() for a in pres["residue"].get_atoms() if _get_element(a) != "H"],
                dtype=np.float32,
            )
            if len(heavy_coords) == 0:
                continue
            dists, _ = lig_tree.query(heavy_coords, k=1)
            if np.any(dists <= self.pocket_cutoff):
                pocket.append(pres)
        return pocket

    def _featurize_atom(self, atom: Atom, is_ligand: bool, resname: str) -> np.ndarray:
        elem = _get_element(atom)
        aname = atom.get_name().strip().upper()

        # 1. Element one-hot (17D)
        elem_idx = ELEMENT_TO_IDX.get(elem, len(ELEMENTS))
        elem_oh = np.zeros(len(ELEMENTS) + 1, dtype=np.float32)
        elem_oh[elem_idx] = 1.0

        # 2. Periodic chemical properties (4D, normalized)
        pdata = ChemicalPeriodicTable.get_element_features(elem)
        chem_props = np.array([
            pdata["atomic_number"] / 100.0,
            pdata["covalent_radius"] / 2.5,
            pdata["electronegativity"] / 4.0,
            pdata["polarizability"] / 50.0,
        ], dtype=np.float32)

        # 3. Pharmacophoric flags (6D: HBD, HBA, aromatic, cation, anion, hydrophobic)
        if not is_ligand:
            is_hbd = float((resname, aname) in HBOND_DONORS or (aname == "N" and resname != "PRO"))
            is_hba = float((resname, aname) in HBOND_ACCEPTORS or aname == "O")
            is_arom = float(resname in AROMATIC_RESIDUES and aname in AROMATIC_ATOMS)
            is_cat = float((resname, aname) in POSITIVE_ATOMS)
            is_ani = float((resname, aname) in NEGATIVE_ATOMS)
            is_hyd = float(aname not in BACKBONE_ATOMS and resname in HYDROPHOBIC_RESIDUES and elem == "C")
        else:
            is_hbd = float(elem in {"N", "O", "S"})
            is_hba = float(elem in {"N", "O", "S", "F"})
            is_arom = float(elem == "C")
            is_cat = float(elem == "N")
            is_ani = float(elem in {"O", "P", "S"})
            is_hyd = float(elem in {"C", "CL", "BR", "I", "F"})
        pharm = np.array([is_hbd, is_hba, is_arom, is_cat, is_ani, is_hyd], dtype=np.float32)

        # 4. Structural role flags (2D: is_backbone, is_ligand)
        role = np.array([
            float((not is_ligand) and (aname in BACKBONE_ATOMS)),
            float(is_ligand),
        ], dtype=np.float32)

        # 5. Residue context one-hot (22D: 20 AA + LIG + UNK)
        res_idx = AA_TO_IDX["LIG"] if is_ligand else AA_TO_IDX.get(resname, AA_TO_IDX["UNK"])
        res_oh = np.zeros(len(AA_LIST), dtype=np.float32)
        res_oh[res_idx] = 1.0

        return np.concatenate([elem_oh, chem_props, pharm, role, res_oh])  # 51D

    def featurize_pair(
        self,
        structure_path: str,
        ligand_name: Optional[str] = None,
        source_pdb: str = "",
        affinity: Optional[float] = None,
    ) -> Optional[Data]:
        """Featurize a single protein-ligand structure into a PyG Data object."""
        try:
            structure = self._load_structure(structure_path)
            model = structure[0]

            ligands = self._extract_ligand_info(model)
            if not ligands:
                return None

            if ligand_name is not None:
                target_ligand = next((l for l in ligands if l["resname"] == ligand_name), None)
            else:
                target_ligand = ligands[0]
                ligand_name = target_ligand["resname"]

            if target_ligand is None:
                return None

            protein_residues = self._extract_protein_residues(model)
            pocket_residues = self._select_pocket_residues(protein_residues, target_ligand)
            if not pocket_residues:
                return None

            coords_list, feats_list, res_ids, is_lig_list = [], [], [], []

            # Protein pocket atoms
            for r_idx, pres in enumerate(pocket_residues):
                for atom in pres["residue"].get_atoms():
                    if _get_element(atom) == "H":
                        continue
                    coords_list.append(atom.get_coord())
                    feats_list.append(
                        self._featurize_atom(atom, is_ligand=False, resname=pres["resname"])
                    )
                    res_ids.append(r_idx)
                    is_lig_list.append(False)

            # Ligand atoms
            lig_res_idx = len(pocket_residues)
            for atom in target_ligand["residue"].get_atoms():
                if _get_element(atom) == "H":
                    continue
                coords_list.append(atom.get_coord())
                feats_list.append(
                    self._featurize_atom(atom, is_ligand=True, resname=ligand_name)
                )
                res_ids.append(lig_res_idx)
                is_lig_list.append(True)

            n_nodes = len(coords_list)
            if n_nodes < 2:
                return None

            coords = np.asarray(coords_list, dtype=np.float32)
            x = np.stack(feats_list, axis=0)
            is_lig_arr = np.asarray(is_lig_list, dtype=bool)
            res_id_arr = np.asarray(res_ids, dtype=np.int64)

            # Build spatial + covalent edges via KDTree up to edge_cutoff
            tree = cKDTree(coords)
            pairs = tree.query_pairs(r=self.edge_cutoff, output_type="ndarray")
            if len(pairs) == 0:
                return None

            # Make bidirectional
            src = np.concatenate([pairs[:, 0], pairs[:, 1]])
            dst = np.concatenate([pairs[:, 1], pairs[:, 0]])
            dists = np.linalg.norm(coords[src] - coords[dst], axis=1)

            # Cap neighbors per target node if needed
            if self.max_edges_per_node is not None and self.max_edges_per_node > 0:
                keep_mask = np.zeros(len(src), dtype=bool)
                order = np.argsort(dists)
                counts = np.zeros(n_nodes, dtype=np.int32)
                for idx in order:
                    d_node = dst[idx]
                    if counts[d_node] < self.max_edges_per_node:
                        keep_mask[idx] = True
                        counts[d_node] += 1
                src, dst, dists = src[keep_mask], dst[keep_mask], dists[keep_mask]

            # Edge type encoding (6D):
            # 0: intra_protein_cov, 1: intra_ligand_cov, 2: spatial_bridge,
            # 3: pl_hbond, 4: pl_ionic, 5: pl_contact
            edge_types = np.zeros((len(src), 6), dtype=np.float32)
            same_comp = is_lig_arr[src] == is_lig_arr[dst]
            same_res = res_id_arr[src] == res_id_arr[dst]
            is_cov = same_comp & same_res & (dists <= 1.95)

            edge_types[is_cov & (~is_lig_arr[src]), 0] = 1.0
            edge_types[is_cov & is_lig_arr[src], 1] = 1.0
            edge_types[same_comp & (~is_cov), 2] = 1.0  # spatial bridge across cut chains

            # Protein-ligand cross interactions
            cross = ~same_comp
            # Node feature indices: HBD=21, HBA=22, cat=24, ani=25
            hbd_hba = ((x[src, 21] > 0.5) & (x[dst, 22] > 0.5)) | (
                (x[src, 22] > 0.5) & (x[dst, 21] > 0.5)
            )
            ionic = ((x[src, 24] > 0.5) & (x[dst, 25] > 0.5)) | (
                (x[src, 25] > 0.5) & (x[dst, 24] > 0.5)
            )

            pl_hb = cross & hbd_hba & (dists <= 3.5)
            pl_ion = cross & (~pl_hb) & ionic & (dists <= 4.5)
            pl_other = cross & (~pl_hb) & (~pl_ion)

            edge_types[pl_hb, 3] = 1.0
            edge_types[pl_ion, 4] = 1.0
            edge_types[pl_other, 5] = 1.0

            rbf_feats = self.rbf(dists)  # [E, 20]
            edge_attr = np.concatenate([rbf_feats, edge_types], axis=1).astype(np.float32)  # [E, 26]
            edge_index = np.stack([src, dst], axis=0).astype(np.int64)

            data = Data(
                x=torch.from_numpy(x),
                pos=torch.from_numpy(coords),
                edge_index=torch.from_numpy(edge_index),
                edge_attr=torch.from_numpy(edge_attr),
                ligand_mask=torch.from_numpy(is_lig_arr),
                residue_ids=torch.from_numpy(res_id_arr),
                ligand_name=ligand_name,
                source_pdb=source_pdb,
            )
            if affinity is not None:
                data.affinity = torch.tensor([affinity], dtype=torch.float32)
            return data

        except Exception as e:
            print(f"Error featurizing {structure_path}: {e}")
            return None

    def get_pyg_data(self, structure_path: str, ligand_name: Optional[str] = None) -> Dict:
        """Convenience wrapper returning a dict compatible with model_from_featurizer()."""
        data = self.featurize_pair(structure_path=structure_path, ligand_name=ligand_name)
        if data is None:
            raise ValueError(f"Failed to featurize {structure_path}")
        return {
            "x": data.x,
            "edge_index": data.edge_index,
            "edge_attr": data.edge_attr,
            "pos": data.pos,
            "ligand_mask": data.ligand_mask,
            "residue_ids": data.residue_ids,
            "num_nodes": int(data.x.size(0)),
            "node_feature_dim": int(data.x.size(-1)),
            "edge_feature_dim": int(data.edge_attr.size(-1)),
        }        