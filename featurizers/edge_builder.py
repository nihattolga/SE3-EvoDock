import numpy as np
from typing import List, Dict, Tuple, Union
from collections import defaultdict
from scipy.spatial import cKDTree

from .definitions import BondType
from .chemistry import ChemicalPeriodicTable

from biotite.structure import AtomArray, AtomArrayStack, get_residue_starts


class ProteinLigandEdgeBuilder:
    """
    Complete edge builder for protein-ligand complexes.
    
    Builds all types of edges:
    - Intra-protein: covalent bonds, peptide bonds, disulfide bridges
    - Intra-ligand: covalent bonds within ligand molecules
    - Protein-ligand: covalent bonds, H-bonds, hydrophobic, ionic, pi-stacking
    - Metal coordination: protein-metal, ligand-metal, water-metal
    - Water-mediated: water bridges between protein and ligand
    """
    
    def __init__(self, 
                 covalent_cutoff_scale: float = 1.15,
                 hbond_distance_range: Tuple[float, float] = (2.5, 3.5),
                 hbond_angle_min: float = 120.0,
                 hydrophobic_distance_range: Tuple[float, float] = (3.0, 4.5),
                 ionic_distance_cutoff: float = 4.5,
                 pi_stack_distance_range: Tuple[float, float] = (3.5, 5.5),
                 halogen_distance_range: Tuple[float, float] = (2.5, 3.5),
                 metal_coordination_distances: Dict[str, Tuple[float, float]] = None,
                 include_water_bridges: bool = True,
                 water_bridge_distance: float = 3.2):
        
        self.covalent_cutoff_scale = covalent_cutoff_scale
        self.hbond_distance_range = hbond_distance_range
        self.hbond_angle_min = hbond_angle_min
        self.hydrophobic_distance_range = hydrophobic_distance_range
        self.ionic_distance_cutoff = ionic_distance_cutoff
        self.pi_stack_distance_range = pi_stack_distance_range
        self.halogen_distance_range = halogen_distance_range
        self.include_water_bridges = include_water_bridges
        self.water_bridge_distance = water_bridge_distance
        
        # Metal coordination distances (min, max) in Å
        self.metal_coordination_distances = metal_coordination_distances or {
            'MG': (1.8, 2.5), 'CA': (2.0, 2.8), 'ZN': (1.8, 2.5),
            'FE': (1.8, 2.6), 'MN': (1.8, 2.6), 'CU': (1.8, 2.6),
            'CO': (1.8, 2.5), 'NI': (1.8, 2.5), 'NA': (2.0, 3.0),
            'K': (2.5, 3.5), 'CD': (2.0, 2.8), 'HG': (2.0, 2.8),
        }
        
        # Covalent bond thresholds by element pair (in Å)
        self.covalent_thresholds = {
            ('C', 'C'): 1.65, ('C', 'N'): 1.55, ('C', 'O'): 1.55,
            ('C', 'S'): 1.90, ('C', 'P'): 1.95, ('C', 'F'): 1.45,
            ('C', 'Cl'): 1.85, ('C', 'Br'): 2.05, ('C', 'I'): 2.25,
            ('N', 'N'): 1.55, ('N', 'O'): 1.55, ('N', 'S'): 1.85,
            ('N', 'P'): 1.85, ('O', 'O'): 1.55, ('O', 'S'): 1.80,
            ('O', 'P'): 1.75, ('S', 'S'): 2.20, ('S', 'P'): 2.20,
            ('P', 'P'): 2.30, ('P', 'F'): 1.65, ('P', 'Cl'): 2.10,
            ('C', 'H'): 1.20, ('N', 'H'): 1.15, ('O', 'H'): 1.10,
            ('S', 'H'): 1.45, ('P', 'H'): 1.55,
        }
        
        # H-bond donor definitions
        self.hbond_donors = {
            'ARG': {'NE': 0.9, 'NH1': 1.0, 'NH2': 1.0},
            'LYS': {'NZ': 1.0},
            'HIS': {'ND1': 0.7, 'NE2': 0.7},
            'TRP': {'NE1': 0.8},
            'ASN': {'ND2': 0.8},
            'GLN': {'NE2': 0.8},
            'SER': {'OG': 0.6},
            'THR': {'OG1': 0.6},
            'TYR': {'OH': 0.8},
            'CYS': {'SG': 0.3},
            # Backbone NH
            '*': {'N': 0.5},
        }
        
        # H-bond acceptor definitions
        self.hbond_acceptors = {
            'ASP': {'OD1': 1.0, 'OD2': 1.0},
            'GLU': {'OE1': 1.0, 'OE2': 1.0},
            'ASN': {'OD1': 0.8},
            'GLN': {'OE1': 0.8},
            'HIS': {'ND1': 0.7, 'NE2': 0.7},
            'SER': {'OG': 0.6},
            'THR': {'OG1': 0.6},
            'TYR': {'OH': 0.6},
            'MET': {'SD': 0.3},
            'CYS': {'SG': 0.3},
            # Backbone C=O
            '*': {'O': 0.7},
        }
        
        # Standard amino acids
        self.standard_amino_acids = {
            'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY',
            'HIS', 'ILE', 'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER',
            'THR', 'TRP', 'TYR', 'VAL'
        }
        
        # Metal atoms
        self.metal_elements = {
            'MG', 'CA', 'ZN', 'FE', 'MN', 'CU', 'CO', 'NI', 'CD', 'HG',
            'NA', 'K', 'LI', 'RB', 'CS', 'BA', 'SR', 'PT', 'AU', 'AG',
            'MO', 'W', 'V', 'CR', 'AL',
        }

        self.solvents = {'HOH', 'WAT', 'H2O', 'DOD', 'D2O', 'SOL', 'OH2'}
        self.buffers = {
            'TRS', 'TRIS', 'HEPES', 'MES', 'PIPES', 'MOPS', 'PEG',
            'GOL', 'EDO', 'ACT', 'ACM', 'SO4', 'PO4', 'NO3', 'CL', 'BR',
            'IOD', 'FMT', 'ACY', 'BME', 'BOG', 'C8E', 'DMS', 'EOH',
            'GAI', 'IPA', 'LDA', 'MOH', 'MPD', 'MRD', 'MYR', 'OCT',
            'OLA', 'OLC', 'P6G', 'PE3', 'PE4', 'PE5', 'PE8', 'PG0',
            'PG4', 'PG6', 'PGE', 'SDS', 'SPM', 'TAM', 'TME', 'UND',
        }
        self.cofactors = {
            'ATP', 'ADP', 'AMP', 'ANP', 'GTP', 'GDP', 'GNP',
            'NAD', 'NAI', 'NDP', 'NAP', 'NAH', 'NPH',
            'FAD', 'FDA', 'FMN',
            'HEM', 'HEA', 'HEB', 'HEC', 'HED', 'HEE', 'HEO',
            'PLP', 'PMP', 'P2P', 'P3P',
            'TPP', 'THD', 'TDP',
            'COA', 'COI', 'COB', 'COZ',
            'SAM', 'SAH', 'MTA',
            'FES', 'F3S', 'F4S', 'SF4', 'CFS',
            'CLA', 'CL0', 'BCL', 'BCB', 'BPB', 'BPH',
            'RET', 'RAL',
        }
        # Pre-index symmetric covalent thresholds by uppercase element pair
        self._covalent_threshold_map = {}
        for (e1, e2), threshold in self.covalent_thresholds.items():
            k1, k2 = e1.upper(), e2.upper()
            self._covalent_threshold_map[(k1, k2)] = threshold
            self._covalent_threshold_map[(k2, k1)] = threshold
        
        # Coordination-capable atoms
        self.coordination_atoms = {
            'O', 'OD1', 'OD2', 'OE1', 'OE2', 'OG', 'OG1', 'OH',
            'N', 'ND1', 'NE2', 'NZ', 'NH1', 'NH2',
            'S', 'SD', 'SG',
        }
        
        # Hydrophobic residue classification
        self.hydrophobic_residues = {
            'ALA', 'VAL', 'LEU', 'ILE', 'PHE', 'TRP', 'MET', 'PRO', 'CYS'
        }
        
        # Aromatic residues
        self.aromatic_residues = {'PHE', 'TYR', 'TRP', 'HIS'}
        
        # Aromatic ring atoms
        self.aromatic_atoms = {
            'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'ND1', 'NE2', 'CE3', 'CZ2', 'CZ3', 'CH2'
        }
        
        # Charged residues
        self.positive_residues = {'LYS', 'ARG', 'HIS'}
        self.negative_residues = {'ASP', 'GLU'}
        
        # Halogen elements (uppercase for Biotite element compatibility)
        self.halogen_elements = {'F', 'CL', 'BR', 'I', 'AT'}
        
        # Halogen bond acceptors
        self.halogen_acceptors = {'O', 'N', 'S'}
    
    def build_complete_edge_graph(self, atoms: Union[AtomArray, AtomArrayStack]) -> Dict[str, List[Dict]]:
        """
        Build complete edge graph for protein-ligand complex.
        
        Parameters:
        -----------
        atoms : AtomArray or AtomArrayStack
            Complete structure with protein, ligands, metals, water
            
        Returns:
        --------
        Dict[str, List[Dict]]
            Categorized edges:
            - covalent: Intra-residue covalent bonds
            - peptide: Protein backbone peptide bonds
            - disulfide: Cysteine disulfide bridges
            - aromatic: Aromatic ring bonds
            - intra_ligand: Bonds within ligand molecules
            - ligand_covalent: Covalent bonds between protein and ligand
            - metal_coordination: Metal coordination bonds
            - hydrogen_bond: All hydrogen bonds
            - ionic: Ionic interactions
            - pi_stacking: pi-pi stacking interactions
            - hydrophobic: Hydrophobic contacts
            - halogen_bond: Halogen bonds
            - van_der_waals: Van der Waals contacts
        """
        # Handle AtomArrayStack by taking first model
        if isinstance(atoms, AtomArrayStack):
            if len(atoms) > 1:
                print(f"AtomArrayStack with {len(atoms)} models, using model 0")
            atoms = atoms[0]
        
        n_atoms = len(atoms)
        
        # Initialize edge categories
        edges = {
            'covalent': [],
            'peptide': [],
            'disulfide': [],
            'aromatic': [],
            'intra_ligand': [],
            'ligand_covalent': [],
            'metal_coordination': [],
            'hydrogen_bond': [],
            'ionic': [],
            'pi_stacking': [],
            'hydrophobic': [],
            'halogen_bond': [],
            'van_der_waals': [],
        }
        
        # Get residue boundaries
        residue_starts = get_residue_starts(atoms)
        
        # Classify residues
        residue_info = self._classify_residues(atoms, residue_starts)
        
        # Build a mapping from global atom index to residue info
        atom_to_residue = self._build_atom_to_residue_map(atoms, residue_starts, residue_info)
        
        # 1. Build intra-residue covalent bonds
        self._build_intra_residue_bonds(atoms, residue_starts, residue_info, edges)
        
        # 2. Build peptide bonds between consecutive protein residues
        self._build_peptide_bonds(atoms, residue_starts, residue_info, edges)
        
        # 3. Build disulfide bonds
        self._build_disulfide_bonds(atoms, residue_starts, residue_info, edges)
        
        # 4. Build intra-ligand bonds
        self._build_intra_ligand_bonds(atoms, residue_starts, residue_info, edges)
        
        # 5. Detect protein-ligand covalent bonds
        self._build_protein_ligand_covalent_bonds(atoms, residue_starts, residue_info, edges)
        
        # 6. Build metal coordination
        self._build_metal_coordination(atoms, residue_starts, residue_info, edges)
        
        # 7. Build non-covalent interactions
        self._build_non_covalent_interactions(atoms, residue_starts, residue_info, edges)
        
        return edges
    
    def _classify_residues(self, atoms: AtomArray, residue_starts: np.ndarray) -> Dict[str, List[Dict]]:
        """Classify all residues into categories."""
        categories = {
            'protein': [],
            'metal': [],
            'cofactor': [],
            'ligand': [],
            'water': [],
            'buffer': [],
            'modified_residue': [],
        }
        
        for i, start_idx in enumerate(residue_starts):
            # Get end index
            if i < len(residue_starts) - 1:
                end_idx = residue_starts[i + 1]
            else:
                end_idx = len(atoms)
            
            res_name = str(atoms.res_name[start_idx]).upper().strip()
            res_id = atoms.res_id[start_idx]
            chain_id = atoms.chain_id[start_idx]
            res_atoms = atoms[start_idx:end_idx]
            
            # Check for backbone atoms
            atom_names = set(res_atoms.atom_name)
            backbone_atoms = {'N', 'CA', 'C', 'O'}
            has_backbone = len(backbone_atoms & atom_names) >= 3
            
            # Classify
            if res_name in self.standard_amino_acids:
                category = 'protein'
            elif res_name in self.metal_elements:
                category = 'metal'
            elif res_name in self.solvents:
                category = 'water'
            elif res_name in self.buffers:
                category = 'buffer'
            elif res_name in self.cofactors:
                category = 'cofactor'
            elif has_backbone:
                category = 'modified_residue'
            else:
                # Check if single atom (likely ion/metal)
                if len(res_atoms) == 1:
                    elem = str(res_atoms.element[0]).upper().strip()
                    if elem in self.metal_elements:
                        category = 'metal'
                    else:
                        category = 'ligand'
                else:
                    category = 'ligand'
            
            categories[category].append({
                'residue_name': res_name,
                'residue_id': res_id,
                'chain_id': chain_id,
                'start_index': start_idx,
                'end_index': end_idx,
                'num_atoms': len(res_atoms),
            })
        
        return categories
    
    def _build_atom_to_residue_map(self, atoms: AtomArray, residue_starts: np.ndarray,
                                   residue_info: Dict[str, List[Dict]]) -> List[Dict]:
        """Build mapping from global atom index to residue info."""
        atom_map = [None] * len(atoms)
        
        for category, residues in residue_info.items():
            for res_info in residues:
                for idx in range(res_info['start_index'], res_info['end_index']):
                    atom_map[idx] = {
                        'category': category,
                        'residue_name': res_info['residue_name'],
                        'residue_id': res_info['residue_id'],
                        'chain_id': res_info['chain_id'],
                        'start_index': res_info['start_index'],
                    }
        
        return atom_map
    
    def _build_intra_residue_bonds(self, atoms: AtomArray, residue_starts: np.ndarray,
                                   residue_info: Dict[str, List[Dict]],
                                   edges: Dict[str, List[Dict]]):
        """Build covalent bonds within residues."""
        for category in ['protein', 'modified_residue']:
            for res_info in residue_info.get(category, []):
                start_idx = res_info['start_index']
                end_idx = res_info['end_index']
                res_atoms = atoms[start_idx:end_idx]
                
                self._detect_covalent_bonds_in_group(
                    res_atoms, start_idx, res_info, 'covalent', edges, 
                    is_aromatic=(res_info['residue_name'] in self.aromatic_residues)
                )
    
    def _build_intra_ligand_bonds(self, atoms: AtomArray, residue_starts: np.ndarray,
                                  residue_info: Dict[str, List[Dict]],
                                  edges: Dict[str, List[Dict]]):
        """Build covalent bonds within ligand molecules."""
        for category in ['ligand', 'cofactor']:
            for res_info in residue_info.get(category, []):
                start_idx = res_info['start_index']
                end_idx = res_info['end_index']
                res_atoms = atoms[start_idx:end_idx]
                
                self._detect_covalent_bonds_in_group(
                    res_atoms, start_idx, res_info, 'intra_ligand', edges,
                    is_aromatic=False
                )
    
    def _detect_covalent_bonds_in_group(self, group_atoms: AtomArray, start_idx: int,
                                        res_info: Dict, category: str,
                                        edges: Dict[str, List[Dict]],
                                        is_aromatic: bool = False):
        """Detect covalent bonds within a group of atoms."""
        atom_names = group_atoms.atom_name
        elements = [str(e).upper().strip() for e in group_atoms.element]
        coords = group_atoms.coord
        n_atoms = len(group_atoms)
        if n_atoms < 2:
            return

        # Compute pairwise distance matrix for the group
        diff = coords[:, None, :] - coords[None, :, :]
        dist_mat = np.linalg.norm(diff, axis=-1)

        for i in range(n_atoms):
            elem1 = elements[i]
            for j in range(i + 1, n_atoms):
                dist = float(dist_mat[i, j])
                # Skip overlapping alternate-conformation atoms
                if dist < 0.4 or atom_names[i] == atom_names[j] and dist < 1.0:
                    continue

                elem2 = elements[j]
                threshold = self._covalent_threshold_map.get((elem1, elem2))
                if threshold is not None:
                    max_dist = threshold * self.covalent_cutoff_scale
                else:
                    # Sum of covalent radii fallback
                    r1 = ChemicalPeriodicTable.get_element_features(elem1)['covalent_radius']
                    r2 = ChemicalPeriodicTable.get_element_features(elem2)['covalent_radius']
                    max_dist = (r1 + r2) * self.covalent_cutoff_scale

                if dist <= max_dist:
                    # Determine bond type deterministically
                    if is_aromatic and self._is_aromatic_bond(atom_names[i], atom_names[j]):
                        bond_type = BondType.AROMATIC_DOUBLE if (i + j) % 2 == 0 else BondType.AROMATIC_SINGLE
                    elif elem1 == 'H' or elem2 == 'H':
                        bond_type = BondType.SINGLE
                    elif dist < 1.20:
                        bond_type = BondType.TRIPLE
                    elif dist < 1.30:
                        bond_type = BondType.DOUBLE
                    else:
                        bond_type = BondType.SINGLE

                    edge = {
                        'atom1': f"{res_info['residue_name']}{res_info['residue_id']}_{atom_names[i]}",
                        'atom2': f"{res_info['residue_name']}{res_info['residue_id']}_{atom_names[j]}",
                        'atom1_name': atom_names[i],
                        'atom2_name': atom_names[j],
                        'atom1_element': group_atoms.element[i],
                        'atom2_element': group_atoms.element[j],
                        'atom1_index': int(start_idx + i),
                        'atom2_index': int(start_idx + j),
                        'atom1_local_index': int(i),
                        'atom2_local_index': int(j),
                        'chain': res_info['chain_id'],
                        'res_id': res_info['residue_id'],
                        'res1_id': res_info['residue_id'],
                        'res2_id': res_info['residue_id'],
                        'res1_chain': res_info['chain_id'],
                        'res2_chain': res_info['chain_id'],
                        'res_name': res_info['residue_name'],
                        'bond_type': bond_type,
                        'bond_type_value': int(bond_type),
                        'bond_type_name': bond_type.name,
                        'distance': dist,
                        'bond_order': bond_type.bond_order,
                        'is_covalent': True,
                        'edge_category': category,
                    }

                    if bond_type.is_aromatic:
                        edges['aromatic'].append(edge)
                    else:
                        edges[category].append(edge)
    
    def _is_aromatic_bond(self, atom_name1: str, atom_name2: str) -> bool:
        """Check if two atom names form an aromatic bond."""
        aromatic_pairs = {
            ('CG', 'CD1'), ('CG', 'CD2'), ('CD1', 'CE1'), ('CD2', 'CE2'),
            ('CE1', 'CZ'), ('CE2', 'CZ'), ('CG', 'ND1'), ('ND1', 'CE1'),
            ('CE1', 'NE2'), ('CD2', 'NE2'), ('CD2', 'CE2'), ('CD2', 'CE3'),
            ('CE2', 'CZ2'), ('CE3', 'CZ3'), ('CZ2', 'CH2'), ('CZ3', 'CH2'),
            ('NE1', 'CE2'), ('CG', 'CD2'),
        }
        return (atom_name1, atom_name2) in aromatic_pairs or (atom_name2, atom_name1) in aromatic_pairs
    
    def _build_peptide_bonds(self, atoms: AtomArray, residue_starts: np.ndarray,
                             residue_info: Dict[str, List[Dict]],
                             edges: Dict[str, List[Dict]]):
        """Build peptide bonds between consecutive protein residues."""
        protein_residues = residue_info.get('protein', [])
        
        # Sort by start index
        protein_residues = sorted(protein_residues, key=lambda x: x['start_index'])
        
        for i in range(len(protein_residues) - 1):
            res1 = protein_residues[i]
            res2 = protein_residues[i + 1]
            
            # Check same chain and consecutive residue IDs
            if res1['chain_id'] != res2['chain_id']:
                continue
            
            # Get C from res1 and N from res2
            atoms1 = atoms[res1['start_index']:res1['end_index']]
            atoms2 = atoms[res2['start_index']:res2['end_index']]
            
            c_mask = (atoms1.atom_name == 'C')
            n_mask = (atoms2.atom_name == 'N')
            
            if np.any(c_mask) and np.any(n_mask):
                c_idx = np.where(c_mask)[0][0]
                n_idx = np.where(n_mask)[0][0]
                
                dist = np.linalg.norm(atoms1.coord[c_idx] - atoms2.coord[n_idx])
                
                # Peptide bond length ~1.33 Å
                if dist < 1.6:
                    edge = {
                        'atom1': f"{res1['residue_name']}{res1['residue_id']}_C",
                        'atom2': f"{res2['residue_name']}{res2['residue_id']}_N",
                        'atom1_name': 'C',
                        'atom2_name': 'N',
                        'atom1_element': 'C',
                        'atom2_element': 'N',
                        'atom1_index': int(res1['start_index'] + c_idx),
                        'atom2_index': int(res2['start_index'] + n_idx),
                        'prev_res_name': res1['residue_name'],
                        'curr_res_name': res2['residue_name'],
                        'prev_res_id': res1['residue_id'],
                        'curr_res_id': res2['residue_id'],
                        'res1_id': res1['residue_id'],
                        'res2_id': res2['residue_id'],
                        'res1_chain': res1['chain_id'],
                        'res2_chain': res2['chain_id'],
                        'bond_type': BondType.PEPTIDE,
                        'bond_type_value': int(BondType.PEPTIDE),
                        'bond_type_name': BondType.PEPTIDE.name,
                        'distance': float(dist),
                        'bond_order': BondType.PEPTIDE.bond_order,
                        'is_covalent': True,
                        'edge_category': 'peptide',
                        'description': f"Peptide bond: {res1['residue_name']}{res1['residue_id']}-{res2['residue_name']}{res2['residue_id']}",
                    }
                    edges['peptide'].append(edge)
    
    def _build_disulfide_bonds(self, atoms: AtomArray, residue_starts: np.ndarray,
                               residue_info: Dict[str, List[Dict]],
                               edges: Dict[str, List[Dict]]):
        """Build disulfide bonds between cysteine residues."""
        protein_residues = residue_info.get('protein', [])
        cys_residues = [r for r in protein_residues if r['residue_name'] == 'CYS']
        
        for i in range(len(cys_residues)):
            for j in range(i + 1, len(cys_residues)):
                res1 = cys_residues[i]
                res2 = cys_residues[j]
                
                atoms1 = atoms[res1['start_index']:res1['end_index']]
                atoms2 = atoms[res2['start_index']:res2['end_index']]
                
                sg1_mask = (atoms1.atom_name == 'SG')
                sg2_mask = (atoms2.atom_name == 'SG')
                
                if np.any(sg1_mask) and np.any(sg2_mask):
                    sg1_idx = np.where(sg1_mask)[0][0]
                    sg2_idx = np.where(sg2_mask)[0][0]
                    
                    dist = np.linalg.norm(atoms1.coord[sg1_idx] - atoms2.coord[sg2_idx])
                    
                    if 1.8 <= dist <= 2.2:
                        edge = {
                            'atom1': f"CYS{res1['residue_id']}_SG",
                            'atom2': f"CYS{res2['residue_id']}_SG",
                            'atom1_name': 'SG',
                            'atom2_name': 'SG',
                            'atom1_element': 'S',
                            'atom2_element': 'S',
                            'atom1_index': int(res1['start_index'] + sg1_idx),
                            'atom2_index': int(res2['start_index'] + sg2_idx),
                            'res1_id': res1['residue_id'],
                            'res2_id': res2['residue_id'],
                            'res1_chain': res1['chain_id'],
                            'res2_chain': res2['chain_id'],
                            'bond_type': BondType.DISULFIDE,
                            'bond_type_value': int(BondType.DISULFIDE),
                            'bond_type_name': BondType.DISULFIDE.name,
                            'distance': float(dist),
                            'bond_order': BondType.DISULFIDE.bond_order,
                            'is_covalent': True,
                            'edge_category': 'disulfide',
                            'description': f"Disulfide: CYS{res1['residue_id']}-CYS{res2['residue_id']}",
                        }
                        edges['disulfide'].append(edge)
    
    def _build_protein_ligand_covalent_bonds(self, atoms: AtomArray, residue_starts: np.ndarray,
                                             residue_info: Dict[str, List[Dict]],
                                             edges: Dict[str, List[Dict]]):
        """Detect covalent bonds between protein and ligand using spatial indexing."""
        protein_residues = residue_info.get('protein', []) + residue_info.get('modified_residue', [])
        ligand_residues = residue_info.get('ligand', []) + residue_info.get('cofactor', [])
        if not protein_residues or not ligand_residues:
            return

        prot_indices = []
        prot_res_lookup = {}
        for r in protein_residues:
            for idx in range(r['start_index'], r['end_index']):
                prot_indices.append(idx)
                prot_res_lookup[idx] = r

        lig_indices = []
        lig_res_lookup = {}
        for r in ligand_residues:
            for idx in range(r['start_index'], r['end_index']):
                lig_indices.append(idx)
                lig_res_lookup[idx] = r

        if not prot_indices or not lig_indices:
            return

        max_possible = max(self._covalent_threshold_map.values(), default=2.3) * self.covalent_cutoff_scale
        prot_tree = cKDTree(atoms.coord[prot_indices])
        lig_tree = cKDTree(atoms.coord[lig_indices])
        pairs = prot_tree.query_ball_tree(lig_tree, r=max_possible)

        for pi_local, lig_matches in enumerate(pairs):
            if not lig_matches:
                continue
            p_global = prot_indices[pi_local]
            prot_res = prot_res_lookup[p_global]
            elem1 = str(atoms.element[p_global]).upper().strip()
            p_coord = atoms.coord[p_global]
            for li_local in lig_matches:
                l_global = lig_indices[li_local]
                elem2 = str(atoms.element[l_global]).upper().strip()
                threshold = self._covalent_threshold_map.get((elem1, elem2))
                if threshold is None:
                    continue
                dist = float(np.linalg.norm(p_coord - atoms.coord[l_global]))
                if dist <= threshold * self.covalent_cutoff_scale:
                    lig_res = lig_res_lookup[l_global]
                    edge = {
                        'atom1': f"{prot_res['residue_name']}{prot_res['residue_id']}_{atoms.atom_name[p_global]}",
                        'atom2': f"{lig_res['residue_name']}_{atoms.atom_name[l_global]}",
                        'atom1_name': atoms.atom_name[p_global],
                        'atom2_name': atoms.atom_name[l_global],
                        'atom1_element': atoms.element[p_global],
                        'atom2_element': atoms.element[l_global],
                        'atom1_index': int(p_global),
                        'atom2_index': int(l_global),
                        'res1_name': prot_res['residue_name'],
                        'res2_name': lig_res['residue_name'],
                        'res1_id': prot_res['residue_id'],
                        'res2_id': lig_res['residue_id'],
                        'res1_chain': prot_res['chain_id'],
                        'res2_chain': lig_res['chain_id'],
                        'bond_type': BondType.LIGAND_COVALENT,
                        'bond_type_value': int(BondType.LIGAND_COVALENT),
                        'bond_type_name': BondType.LIGAND_COVALENT.name,
                        'distance': dist,
                        'bond_order': BondType.LIGAND_COVALENT.bond_order,
                        'is_covalent': True,
                        'edge_category': 'ligand_covalent',
                        'description': f"Covalent: {prot_res['residue_name']}-{lig_res['residue_name']}",
                    }
                    edges['ligand_covalent'].append(edge)
    
    def _build_metal_coordination(self, atoms: AtomArray, residue_starts: np.ndarray,
                                  residue_info: Dict[str, List[Dict]],
                                  edges: Dict[str, List[Dict]]):
        """Build metal coordination bonds using spatial indexing."""
        metal_residues = residue_info.get('metal', [])
        if not metal_residues:
            return

        other_indices = []
        other_res_lookup = {}
        for cat in ['protein', 'modified_residue', 'ligand', 'cofactor', 'water']:
            for r in residue_info.get(cat, []):
                r_with_cat = dict(r)
                r_with_cat['category'] = cat
                for idx in range(r['start_index'], r['end_index']):
                    other_indices.append(idx)
                    other_res_lookup[idx] = r_with_cat

        if not other_indices:
            return

        other_tree = cKDTree(atoms.coord[other_indices])
        for metal_res in metal_residues:
            metal_name = str(metal_res['residue_name']).upper().strip()
            min_dist, max_dist = self.metal_coordination_distances.get(metal_name, (1.8, 2.8))
            for m_global in range(metal_res['start_index'], metal_res['end_index']):
                metal_coord = atoms.coord[m_global]
                metal_elem = atoms.element[m_global]
                metal_atom_name = atoms.atom_name[m_global]
                neighbors = other_tree.query_ball_point(metal_coord, r=max_dist)
                for oi_local in neighbors:
                    o_global = other_indices[oi_local]
                    other_res = other_res_lookup[o_global]
                    if other_res['start_index'] == metal_res['start_index']:
                        continue
                    dist = float(np.linalg.norm(metal_coord - atoms.coord[o_global]))
                    if dist < min_dist:
                        continue
                    other_elem = str(atoms.element[o_global]).upper().strip()
                    other_name = atoms.atom_name[o_global]
                    if other_name in self.coordination_atoms or other_elem in {'O', 'N', 'S'}:
                        edge = {
                            'atom1': f"{metal_name}_{metal_atom_name}",
                            'atom2': f"{other_res['residue_name']}_{other_name}",
                            'atom1_name': metal_atom_name,
                            'atom2_name': other_name,
                            'atom1_element': metal_elem,
                            'atom2_element': atoms.element[o_global],
                            'atom1_index': int(m_global),
                            'atom2_index': int(o_global),
                            'res1_name': metal_name,
                            'res2_name': other_res['residue_name'],
                            'res1_id': metal_res['residue_id'],
                            'res2_id': other_res['residue_id'],
                            'res1_chain': metal_res['chain_id'],
                            'res2_chain': other_res['chain_id'],
                            'res1_category': 'metal',
                            'res2_category': other_res.get('category', 'unknown'),
                            'bond_type': BondType.METAL_COORDINATION,
                            'bond_type_value': int(BondType.METAL_COORDINATION),
                            'bond_type_name': BondType.METAL_COORDINATION.name,
                            'distance': dist,
                            'bond_order': 0.0,
                            'is_covalent': False,
                            'edge_category': 'metal_coordination',
                            'description': f"Metal coord: {metal_name}-{other_res['residue_name']}({other_name})",
                        }
                        edges['metal_coordination'].append(edge)
    
    def _build_non_covalent_interactions(self, atoms: AtomArray, residue_starts: np.ndarray,
                                         residue_info: Dict[str, List[Dict]],
                                         edges: Dict[str, List[Dict]]):
        """Build all non-covalent interactions using spatial indexing."""
        all_residues = []
        atom_to_res_idx = np.full(len(atoms), -1, dtype=np.int64)
        for cat in ['protein', 'modified_residue', 'ligand', 'cofactor', 'metal']:
            for res in residue_info.get(cat, []):
                res['category'] = cat
                r_idx = len(all_residues)
                all_residues.append(res)
                atom_to_res_idx[res['start_index']:res['end_index']] = r_idx

        if len(all_residues) < 2:
            return

        # Spatial filter for atom-atom non-covalent interactions (H-bond, ionic, hydrophobic, halogen)
        max_atom_cutoff = max(
            self.hbond_distance_range[1],
            self.ionic_distance_cutoff,
            self.hydrophobic_distance_range[1],
            self.halogen_distance_range[1],
        )

        active_mask = atom_to_res_idx >= 0
        active_atom_indices = np.where(active_mask)[0]
        if len(active_atom_indices) == 0:
            return

        tree = cKDTree(atoms.coord[active_atom_indices])
        atom_pairs = tree.query_pairs(r=max_atom_cutoff, output_type='ndarray')

        candidate_res_pairs = set()
        if len(atom_pairs) > 0:
            r1_arr = atom_to_res_idx[active_atom_indices[atom_pairs[:, 0]]]
            r2_arr = atom_to_res_idx[active_atom_indices[atom_pairs[:, 1]]]
            diff_mask = r1_arr != r2_arr
            r1_arr = r1_arr[diff_mask]
            r2_arr = r2_arr[diff_mask]
            lo = np.minimum(r1_arr, r2_arr)
            hi = np.maximum(r1_arr, r2_arr)
            candidate_res_pairs = set(zip(lo.tolist(), hi.tolist()))

        # Separate spatial filter for aromatic ring centroid pi-stacking
        arom_res_indices = []
        arom_centroids = []
        for idx, res in enumerate(all_residues):
            if res['residue_name'] in self.aromatic_residues:
                res_atoms = atoms[res['start_index']:res['end_index']]
                ring_mask = np.isin(res_atoms.atom_name, list(self.aromatic_atoms))
                if np.sum(ring_mask) >= 3:
                    arom_res_indices.append(idx)
                    arom_centroids.append(res_atoms.coord[ring_mask].mean(axis=0))

        pi_pairs = set()
        if len(arom_centroids) >= 2:
            arom_tree = cKDTree(np.asarray(arom_centroids))
            raw_pi = arom_tree.query_pairs(r=self.pi_stack_distance_range[1], output_type='ndarray')
            for a_i, a_j in raw_pi:
                r_i, r_j = arom_res_indices[a_i], arom_res_indices[a_j]
                pi_pairs.add((min(r_i, r_j), max(r_i, r_j)))
            candidate_res_pairs |= pi_pairs

        # Cache residue slices for candidate pairs only
        res_slices = {}
        for i, j in sorted(candidate_res_pairs):
            res1 = all_residues[i]
            res2 = all_residues[j]

            # Skip adjacent protein residues (within 2 sequence positions on same chain)
            if (res1['category'] == 'protein' and res2['category'] == 'protein' and
                res1['chain_id'] == res2['chain_id'] and
                abs(int(res1['residue_id']) - int(res2['residue_id'])) <= 2):
                continue

            if i not in res_slices:
                res_slices[i] = atoms[res1['start_index']:res1['end_index']]
            if j not in res_slices:
                res_slices[j] = atoms[res2['start_index']:res2['end_index']]
            atoms1 = res_slices[i]
            atoms2 = res_slices[j]

            self._detect_hydrogen_bonds(atoms1, atoms2, res1, res2, edges)
            self._detect_ionic_interactions(atoms1, atoms2, res1, res2, edges)
            self._detect_hydrophobic_contacts(atoms1, atoms2, res1, res2, edges)
            if (i, j) in pi_pairs:
                self._detect_pi_stacking(atoms1, atoms2, res1, res2, edges)
            self._detect_halogen_bonds(atoms1, atoms2, res1, res2, edges)
    
    def _detect_hydrogen_bonds(self, atoms1: AtomArray, atoms2: AtomArray,
                               res1: Dict, res2: Dict, edges: Dict[str, List[Dict]]):
        """Detect hydrogen bonds between two residues."""
        min_dist, max_dist = self.hbond_distance_range
        
        # Get donors and acceptors
        donors1 = self._get_donors(atoms1, res1)
        acceptors1 = self._get_acceptors(atoms1, res1)
        donors2 = self._get_donors(atoms2, res2)
        acceptors2 = self._get_acceptors(atoms2, res2)
        
        # Check donor1-acceptor2
        for d_idx, d_name, d_elem in donors1:
            d_coord = atoms1.coord[d_idx]
            for a_idx, a_name, a_elem in acceptors2:
                a_coord = atoms2.coord[a_idx]
                dist = np.linalg.norm(d_coord - a_coord)
                
                if min_dist <= dist <= max_dist:
                    is_ligand_involved = (
                        res1.get('category') in ['ligand', 'cofactor'] or
                        res2.get('category') in ['ligand', 'cofactor']
                    )
                    
                    edge = self._make_non_covalent_edge(
                        atoms1, atoms2, d_idx, a_idx, res1, res2, dist,
                        BondType.LIGAND_HYDROGEN if is_ligand_involved else BondType.HYDROGEN,
                        'hydrogen_bond',
                        f"H-bond: {res1['residue_name']}({d_name})···{res2['residue_name']}({a_name})"
                    )
                    edges['hydrogen_bond'].append(edge)
        
        # Check donor2-acceptor1
        for d_idx, d_name, d_elem in donors2:
            d_coord = atoms2.coord[d_idx]
            for a_idx, a_name, a_elem in acceptors1:
                a_coord = atoms1.coord[a_idx]
                dist = np.linalg.norm(d_coord - a_coord)
                
                if min_dist <= dist <= max_dist:
                    is_ligand_involved = (
                        res1.get('category') in ['ligand', 'cofactor'] or
                        res2.get('category') in ['ligand', 'cofactor']
                    )
                    
                    edge = self._make_non_covalent_edge(
                        atoms2, atoms1, d_idx, a_idx, res2, res1, dist,
                        BondType.LIGAND_HYDROGEN if is_ligand_involved else BondType.HYDROGEN,
                        'hydrogen_bond',
                        f"H-bond: {res2['residue_name']}({d_name})···{res1['residue_name']}({a_name})"
                    )
                    edges['hydrogen_bond'].append(edge)
    
    def _get_donors(self, atoms: AtomArray, res_info: Dict) -> List[Tuple[int, str, str]]:
        """Get H-bond donor atoms from residue."""
        donors = []
        res_name = res_info['residue_name']
        
        # Check pre-defined donors
        donor_dict = self.hbond_donors.get(res_name, {})
        universal_donors = self.hbond_donors.get('*', {})
        all_donors = {**donor_dict, **universal_donors}
        
        for idx, atom_name in enumerate(atoms.atom_name):
            if atom_name == 'N' and res_name == 'PRO':
                continue
            if atom_name in all_donors:
                donors.append((idx, atom_name, atoms.element[idx]))
            elif res_info.get('category') in ['ligand', 'cofactor'] and str(atoms.element[idx]).upper().strip() in {'N', 'O', 'S'}:
                donors.append((idx, atom_name, atoms.element[idx]))
        
        return donors
    
    def _get_acceptors(self, atoms: AtomArray, res_info: Dict) -> List[Tuple[int, str, str]]:
        """Get H-bond acceptor atoms from residue."""
        acceptors = []
        res_name = res_info['residue_name']
        
        # Check pre-defined acceptors
        acceptor_dict = self.hbond_acceptors.get(res_name, {})
        universal_acceptors = self.hbond_acceptors.get('*', {})
        all_acceptors = {**acceptor_dict, **universal_acceptors}
        
        for idx, atom_name in enumerate(atoms.atom_name):
            if atom_name in all_acceptors:
                acceptors.append((idx, atom_name, atoms.element[idx]))
            # Ligand heteroatoms
            elif res_info.get('category') in ['ligand', 'cofactor'] and atoms.element[idx] in {'O', 'N', 'S'}:
                acceptors.append((idx, atom_name, atoms.element[idx]))
        
        return acceptors
    
    def _detect_ionic_interactions(self, atoms1: AtomArray, atoms2: AtomArray,
                                   res1: Dict, res2: Dict, edges: Dict[str, List[Dict]]):
        """Detect ionic interactions between charged residues."""
        res1_name = res1['residue_name']
        res2_name = res2['residue_name']
        
        # Check if opposite charges
        is_ionic = (
            (res1_name in self.positive_residues and res2_name in self.negative_residues) or
            (res1_name in self.negative_residues and res2_name in self.positive_residues)
        )
        
        if not is_ionic:
            return
        
        # Get charged atoms
        positive_atoms = {'NZ', 'NH1', 'NH2', 'NE', 'ND1', 'NE2'}
        negative_atoms = {'OD1', 'OD2', 'OE1', 'OE2'}
        
        if res1_name in self.positive_residues:
            pos_atoms1 = [(i, n, atoms1.element[i]) for i, n in enumerate(atoms1.atom_name) if n in positive_atoms]
            neg_atoms2 = [(i, n, atoms2.element[i]) for i, n in enumerate(atoms2.atom_name) if n in negative_atoms]
        else:
            neg_atoms1 = [(i, n, atoms1.element[i]) for i, n in enumerate(atoms1.atom_name) if n in negative_atoms]
            pos_atoms2 = [(i, n, atoms2.element[i]) for i, n in enumerate(atoms2.atom_name) if n in positive_atoms]
        
        # Check distances
        if res1_name in self.positive_residues:
            for pi, pn, pe in pos_atoms1:
                for ni, nn, ne in neg_atoms2:
                    dist = np.linalg.norm(atoms1.coord[pi] - atoms2.coord[ni])
                    if dist <= self.ionic_distance_cutoff:
                        edge = self._make_non_covalent_edge(
                            atoms1, atoms2, pi, ni, res1, res2, dist,
                            BondType.IONIC, 'ionic',
                            f"Ionic: {res1_name}({pn})-{res2_name}({nn})"
                        )
                        edges['ionic'].append(edge)
        else:
            for ni, nn, ne in neg_atoms1:
                for pi, pn, pe in pos_atoms2:
                    dist = np.linalg.norm(atoms1.coord[ni] - atoms2.coord[pi])
                    if dist <= self.ionic_distance_cutoff:
                        edge = self._make_non_covalent_edge(
                            atoms1, atoms2, ni, pi, res1, res2, dist,
                            BondType.IONIC, 'ionic',
                            f"Ionic: {res1_name}({nn})-{res2_name}({pn})"
                        )
                        edges['ionic'].append(edge)
    
    def _detect_hydrophobic_contacts(self, atoms1: AtomArray, atoms2: AtomArray,
                                     res1: Dict, res2: Dict, edges: Dict[str, List[Dict]]):
        """Detect hydrophobic contacts between non-polar atoms."""
        res1_name = res1['residue_name']
        res2_name = res2['residue_name']
        
        # Check if either residue is hydrophobic
        is_hydrophobic = (
            res1_name in self.hydrophobic_residues or 
            res2_name in self.hydrophobic_residues or
            res1.get('category') in ['ligand', 'cofactor'] or
            res2.get('category') in ['ligand', 'cofactor']
        )
        
        if not is_hydrophobic:
            return
        
        # Get carbon atoms (hydrophobic)
        carbon1 = [(i, atoms1.element[i]) for i, e in enumerate(atoms1.element) if e == 'C']
        carbon2 = [(i, atoms2.element[i]) for i, e in enumerate(atoms2.element) if e == 'C']
        
        min_dist, max_dist = self.hydrophobic_distance_range
        
        # Count contacts
        contacts = 0
        contact_pairs = []
        
        for c1_idx, _ in carbon1:
            for c2_idx, _ in carbon2:
                dist = np.linalg.norm(atoms1.coord[c1_idx] - atoms2.coord[c2_idx])
                if min_dist <= dist <= max_dist:
                    contacts += 1
                    contact_pairs.append((c1_idx, c2_idx, dist))
        
        # Only create edge if significant contacts (>= 3)
        if contacts >= 3:
            # Representative closest contact atom pair + average distance
            closest_pair = min(contact_pairs, key=lambda x: x[2])
            c1_best, c2_best, _ = closest_pair
            avg_dist = np.mean([d for _, _, d in contact_pairs])
            
            is_ligand = (
                res1.get('category') in ['ligand', 'cofactor'] or
                res2.get('category') in ['ligand', 'cofactor']
            )
            
            edge = {
                'atom1': f"{res1['residue_name']}{res1.get('residue_id', '')}_{atoms1.atom_name[c1_best]}",
                'atom2': f"{res2['residue_name']}{res2.get('residue_id', '')}_{atoms2.atom_name[c2_best]}",
                'atom1_name': atoms1.atom_name[c1_best],
                'atom2_name': atoms2.atom_name[c2_best],
                'atom1_element': atoms1.element[c1_best],
                'atom2_element': atoms2.element[c2_best],
                'atom1_index': int(res1['start_index'] + c1_best),
                'atom2_index': int(res2['start_index'] + c2_best),
                'res1_name': res1['residue_name'],
                'res2_name': res2['residue_name'],
                'res1_id': res1.get('residue_id', ''),
                'res2_id': res2.get('residue_id', ''),
                'res1_chain': res1.get('chain_id', ''),
                'res2_chain': res2.get('chain_id', ''),
                'res1_category': res1.get('category', 'unknown'),
                'res2_category': res2.get('category', 'unknown'),
                'bond_type': BondType.LIGAND_HYDROPHOBIC if is_ligand else BondType.HYDROPHOBIC,
                'bond_type_value': int(BondType.LIGAND_HYDROPHOBIC if is_ligand else BondType.HYDROPHOBIC),
                'bond_type_name': (BondType.LIGAND_HYDROPHOBIC if is_ligand else BondType.HYDROPHOBIC).name,
                'distance': float(avg_dist),
                'bond_order': 0.0,
                'contact_count': contacts,
                'is_covalent': False,
                'edge_category': 'hydrophobic',
                'description': f"Hydrophobic: {res1['residue_name']}-{res2['residue_name']} ({contacts} contacts)",
            }
            edges['hydrophobic'].append(edge)
    
    def _detect_pi_stacking(self, atoms1: AtomArray, atoms2: AtomArray,
                            res1: Dict, res2: Dict, edges: Dict[str, List[Dict]]):
        """Detect pi-pi stacking between aromatic residues."""
        res1_name = res1['residue_name']
        res2_name = res2['residue_name']
        
        # Both must be aromatic
        if not (res1_name in self.aromatic_residues and res2_name in self.aromatic_residues):
            return
        
        # Get aromatic ring atoms
        arom1 = [(i, atoms1.coord[i]) for i, n in enumerate(atoms1.atom_name) if n in self.aromatic_atoms]
        arom2 = [(i, atoms2.coord[i]) for i, n in enumerate(atoms2.atom_name) if n in self.aromatic_atoms]
        
        if len(arom1) < 3 or len(arom2) < 3:
            return
        
        # Compute ring centroids
        centroid1 = np.mean([c for _, c in arom1], axis=0)
        centroid2 = np.mean([c for _, c in arom2], axis=0)
        
        dist = np.linalg.norm(centroid1 - centroid2)
        min_dist, max_dist = self.pi_stack_distance_range
        
        if min_dist <= dist <= max_dist:
            # Representative ring atoms closest to respective ring centroids
            rep1_idx = min(arom1, key=lambda x: np.linalg.norm(x[1] - centroid1))[0]
            rep2_idx = min(arom2, key=lambda x: np.linalg.norm(x[1] - centroid2))[0]

            is_ligand = (
                res1.get('category') in ['ligand', 'cofactor'] or
                res2.get('category') in ['ligand', 'cofactor']
            )
            
            edge = {
                'atom1': f"{res1['residue_name']}{res1.get('residue_id', '')}_{atoms1.atom_name[rep1_idx]}",
                'atom2': f"{res2['residue_name']}{res2.get('residue_id', '')}_{atoms2.atom_name[rep2_idx]}",
                'atom1_name': atoms1.atom_name[rep1_idx],
                'atom2_name': atoms2.atom_name[rep2_idx],
                'atom1_element': atoms1.element[rep1_idx],
                'atom2_element': atoms2.element[rep2_idx],
                'atom1_index': int(res1['start_index'] + rep1_idx),
                'atom2_index': int(res2['start_index'] + rep2_idx),
                'res1_name': res1['residue_name'],
                'res2_name': res2['residue_name'],
                'res1_id': res1.get('residue_id', ''),
                'res2_id': res2.get('residue_id', ''),
                'res1_chain': res1.get('chain_id', ''),
                'res2_chain': res2.get('chain_id', ''),
                'res1_category': res1.get('category', 'unknown'),
                'res2_category': res2.get('category', 'unknown'),
                'bond_type': BondType.LIGAND_PI_STACKING if is_ligand else BondType.PI_STACKING,
                'bond_type_value': int(BondType.LIGAND_PI_STACKING if is_ligand else BondType.PI_STACKING),
                'bond_type_name': (BondType.LIGAND_PI_STACKING if is_ligand else BondType.PI_STACKING).name,
                'distance': float(dist),
                'bond_order': 0.0,
                'is_covalent': False,
                'edge_category': 'pi_stacking',
                'description': f"Pi-stack: {res1['residue_name']}-{res2['residue_name']} ({dist:.2f} Å)",
            }
            edges['pi_stacking'].append(edge)
    
    def _detect_halogen_bonds(self, atoms1: AtomArray, atoms2: AtomArray,
                              res1: Dict, res2: Dict, edges: Dict[str, List[Dict]]):
        """Detect halogen bonds (C-X···O/N)."""
        min_dist, max_dist = self.halogen_distance_range
        
        # Find halogen atoms
        halogen1 = [(i, atoms1.element[i], atoms1.atom_name[i]) 
                   for i, e in enumerate(atoms1.element) if str(e).upper().strip() in self.halogen_elements]
        halogen2 = [(i, atoms2.element[i], atoms2.atom_name[i]) 
                   for i, e in enumerate(atoms2.element) if str(e).upper().strip() in self.halogen_elements]
        
        # Find acceptor atoms
        acceptors1 = [(i, atoms1.element[i]) for i, e in enumerate(atoms1.element) if str(e).upper().strip() in self.halogen_acceptors]
        acceptors2 = [(i, atoms2.element[i]) for i, e in enumerate(atoms2.element) if str(e).upper().strip() in self.halogen_acceptors]
        
        # Check halogen1-acceptor2
        for hi, he, hn in halogen1:
            for ai, ae in acceptors2:
                dist = np.linalg.norm(atoms1.coord[hi] - atoms2.coord[ai])
                if min_dist <= dist <= max_dist:
                    edge = self._make_non_covalent_edge(
                        atoms1, atoms2, hi, ai, res1, res2, dist,
                        BondType.HALOGEN, 'halogen_bond',
                        f"Halogen: {res1['residue_name']}({hn})-{res2['residue_name']}"
                    )
                    edges['halogen_bond'].append(edge)
        
        # Check halogen2-acceptor1
        for hi, he, hn in halogen2:
            for ai, ae in acceptors1:
                dist = np.linalg.norm(atoms2.coord[hi] - atoms1.coord[ai])
                if min_dist <= dist <= max_dist:
                    edge = self._make_non_covalent_edge(
                        atoms2, atoms1, hi, ai, res2, res1, dist,
                        BondType.HALOGEN, 'halogen_bond',
                        f"Halogen: {res2['residue_name']}({hn})-{res1['residue_name']}"
                    )
                    edges['halogen_bond'].append(edge)
    
    def _make_non_covalent_edge(self, atoms1: AtomArray, atoms2: AtomArray,
                                idx1: int, idx2: int,
                                res1: Dict, res2: Dict,
                                distance: float, bond_type: BondType,
                                category: str, description: str) -> Dict:
        """Create a non-covalent edge dictionary."""
        return {
            'atom1': f"{res1['residue_name']}_{atoms1.atom_name[idx1]}",
            'atom2': f"{res2['residue_name']}_{atoms2.atom_name[idx2]}",
            'atom1_name': atoms1.atom_name[idx1],
            'atom2_name': atoms2.atom_name[idx2],
            'atom1_element': atoms1.element[idx1],
            'atom2_element': atoms2.element[idx2],
            'atom1_index': int(res1['start_index'] + idx1),
            'atom2_index': int(res2['start_index'] + idx2),
            'res1_name': res1['residue_name'],
            'res2_name': res2['residue_name'],
            'res1_id': res1.get('residue_id', ''),
            'res2_id': res2.get('residue_id', ''),
            'res1_chain': res1.get('chain_id', ''),
            'res2_chain': res2.get('chain_id', ''),
            'res1_category': res1.get('category', 'unknown'),
            'res2_category': res2.get('category', 'unknown'),
            'bond_type': bond_type,
            'bond_type_value': int(bond_type),
            'bond_type_name': bond_type.name,
            'distance': float(distance),
            'bond_order': 0.0,
            'is_covalent': False,
            'edge_category': category,
            'description': description,
        }
    
    def get_edge_statistics(self, edges: Dict[str, List[Dict]]) -> Dict:
        """Get statistics about the edge graph."""
        stats = {
            'total_edges': sum(len(v) for v in edges.values()),
            'categories': {k: len(v) for k, v in edges.items()},
            'bond_types': defaultdict(int),
        }
        
        for category, edge_list in edges.items():
            for edge in edge_list:
                stats['bond_types'][edge['bond_type_name']] += 1
        
        return dict(stats)
    
    def print_statistics(self, edges: Dict[str, List[Dict]]):
        """Print formatted edge statistics."""
        stats = self.get_edge_statistics(edges)
        
        print(f"\n{'='*60}")
        print("EDGE GRAPH STATISTICS")
        print(f"{'='*60}")
        
        print(f"\nTotal edges: {stats['total_edges']}")
        
        print(f"\nBy category:")
        for category, count in sorted(stats['categories'].items()):
            if count > 0:
                print(f"  {category:25s}: {count:6d}")
        
        print(f"\nBy bond type:")
        for bond_type, count in sorted(stats['bond_types'].items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                print(f"  {bond_type:25s}: {count:6d}")
                