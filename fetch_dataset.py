import gc
import json
import os
import shutil
import string
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
from Bio.PDB import (
    Chain,
    MMCIFIO,
    MMCIFParser,
    PDBIO,
    PDBParser,
    Residue,
    Structure,
    Model,
    Superimposer,
)
from requests.adapters import HTTPAdapter
from scipy.spatial import cKDTree
from tqdm import tqdm
from urllib3.util.retry import Retry

# Configuration parameters
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
CLUSTER_URL = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-100.txt"
RCSB_DOWNLOAD_URL = "https://files.rcsb.org/download"

EXCLUDED_LIGANDS = {
    "HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "PG4", "PGE", "ACT",
    "ACE", "TRS", "MES", "HEP", "EPE", "MPD", "DMS", "DMSO", "FMT", "IMD",
    "CIT", "MSE",
}

METADATA_COLUMNS = [
    "pdb_id",
    "entity_id",
    "cluster_id",
    "chains",
    "sequence",
    "description",
    "resolution",
    "ligands",
    "affinities_json",  # New: per-comp_id affinity map as JSON
]

_AA_3TO1 = {**protein_letters_3to1_extended, **protein_letters_3to1}

_CHAIN_ID_CANDIDATES = ["L"] + [
    c for c in (string.ascii_uppercase + string.digits + string.ascii_lowercase)
    if c != "L"
]

# Unit conversion to molar
AFFINITY_UNIT_TO_MOLAR = {
    "M": 1.0,
    "MM": 1e-3,
    "UM": 1e-6,
    "NM": 1e-9,
    "PM": 1e-12,
    "FM": 1e-15,
    "µM": 1e-6,
}


def _build_retry_session(pool_maxsize=16):
    """Create a requests Session configured with retry/backoff for RCSB endpoints."""
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=pool_maxsize)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _parse_affinity_value(value: float, unit: str) -> Optional[float]:
    """Convert affinity value to pAff = -log10(molar). Returns None if invalid."""
    unit_upper = unit.strip().upper() if unit else ""
    if unit_upper not in AFFINITY_UNIT_TO_MOLAR:
        return None
    if value is None or value <= 0:
        return None
    molar = value * AFFINITY_UNIT_TO_MOLAR[unit_upper]
    if molar <= 0:
        return None
    return -np.log10(molar)


class FetchDataPDBPipeline:
    """Pipeline for querying, downloading, aligning, and saving 1:1 protein-ligand pairs."""

    def __init__(
        self, 
        output_dir="dataset",
        max_workers=10,
        min_aligned_ca=10,
        max_rmsd=2.5,
        max_ligand_distance=8.0,
        keep_raw_files=True,
        skip_existing=False,
        pocket_cutoff: float = 10.0,  # for featurizer later
    ):
        self.output_dir = output_dir
        self.max_workers = max(1, int(max_workers))
        self.min_aligned_ca = min_aligned_ca
        self.max_rmsd = max_rmsd
        self.max_ligand_distance = max_ligand_distance
        self.keep_raw_files = keep_raw_files
        self.skip_existing = skip_existing
        self.pocket_cutoff = pocket_cutoff

        self.pdb_parser = PDBParser(QUIET=True)
        self.cif_parser = MMCIFParser(QUIET=True)
        self._thread_local = threading.local()
        self._aligner = self._create_aligner()

        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _create_aligner():
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        return aligner

    def _get_session(self):
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = _build_retry_session(pool_maxsize=max(10, self.max_workers))
            self._thread_local.session = session
        return session

    def fetch_all_pdb_ids(self, rows=1000):
        """Search RCSB for all Homo sapiens protein entries containing non-polymer entities."""
        print("\n[Step 1] Querying RCSB for human protein-ligand entries...")
        entries = []
        start = 0
        session = self._get_session()

        while True:
            query = {
                "query": {
                    "type": "group",
                    "logical_operator": "and",
                    "nodes": [
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_entry_info.selected_polymer_entity_types",
                                "operator": "exact_match",
                                "value": "Protein (only)",
                            },
                        },
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_entity_source_organism.taxonomy_lineage.name",
                                "operator": "contains_phrase",
                                "value": "Homo sapiens",
                            },
                        },
                        {
                            "type": "terminal",
                            "service": "text",
                            "parameters": {
                                "attribute": "rcsb_entry_info.nonpolymer_entity_count",
                                "operator": "greater",
                                "value": 0,
                            },
                        },
                    ],
                },
                "return_type": "entry",
                "request_options": {
                    "results_verbosity": "minimal",
                    "paginate": {"start": start, "rows": rows},
                },
            }

            response = session.post(SEARCH_URL, json=query, timeout=60)
            response.raise_for_status()
            if response.status_code == 204 or not response.content:
                break

            data = response.json()
            result_set = data.get("result_set") or []
            if not result_set:
                break

            entries.extend(x["identifier"] for x in result_set if "identifier" in x)
            if len(result_set) < rows:
                break
            start += rows

        unique_entries = list(dict.fromkeys(entries))
        print(f"Found {len(unique_entries):,} matching PDB IDs.")
        return unique_entries

    def load_clusters(self, target_pdb_ids=None):
        """Load RCSB 100% sequence identity clusters mapping entity_id -> cluster_id."""
        print("\n[Step 2] Downloading 100% identity sequence clusters...")
        session = self._get_session()
        response = session.get(CLUSTER_URL, stream=True, timeout=120)
        response.raise_for_status()

        target_set = {p.upper() for p in target_pdb_ids} if target_pdb_ids is not None else None
        cluster_map = {}
        for cluster_idx, line in enumerate(response.iter_lines(decode_unicode=True)):
            if not line:
                continue
            members = line.strip().split()
            if not members:
                continue
            cluster_id = f"cluster100_{cluster_idx}"
            for member in members:
                if target_set is not None and member.split("_", 1)[0].upper() not in target_set:
                    continue
                cluster_map[member] = cluster_id

        print(f"Processed sequence mappings for {len(cluster_map):,} cluster members.")
        return cluster_map

    def fetch_metadata_and_filter(self, pdb_ids, cluster_map, batch_size=100, human_only=True):
        """Retrieve entity metadata, ligands, AND binding affinities via GraphQL batch queries."""
        print("\n[Step 3] Fetching entity metadata, ligands & binding affinities via GraphQL...")
        unique_pdb_ids = list(dict.fromkeys(pdb_ids))
        
        # Corrected: Query rcsb_binding_affinity under the main entry block, or extract correctly
        query_template = """
        query getBatchData($ids: [String!]!) {
          entries(entry_ids: $ids) {
            rcsb_id
            rcsb_entry_info { resolution_combined }
            rcsb_binding_affinity { comp_id type value unit }
            nonpolymer_entities {
              pdbx_entity_nonpoly { comp_id }
            }
            polymer_entities {
              rcsb_id
              rcsb_polymer_entity { pdbx_description }
              rcsb_polymer_entity_container_identifiers { auth_asym_ids }
              rcsb_entity_source_organism { ncbi_taxonomy_id }
              entity_poly {
                pdbx_seq_one_letter_code_can
                type
              }
            }
          }
        }
        """
        session = self._get_session()
        parsed_rows = []

        for i in tqdm(range(0, len(unique_pdb_ids), batch_size), desc="Querying GraphQL"):
            batch_ids = unique_pdb_ids[i : i + batch_size]
            try:
                response = session.post(
                    GRAPHQL_URL,
                    json={"query": query_template, "variables": {"ids": batch_ids}},
                    timeout=60,
                )
                response.raise_for_status()
                payload = response.json()
                entries_data = (payload.get("data") or {}).get("entries") or []
            except Exception as exc:
                print(f"Batch query failed for batch starting at {i}: {exc}")
                continue

            for entry in entries_data:
                if not entry:
                    continue

                pdb_id = entry.get("rcsb_id")
                if not pdb_id:
                    continue

                res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined")
                resolution = res_list[0] if (res_list and res_list[0] is not None) else None

                # Ligands + affinities per comp_id
                lig_affinity_map: Dict[str, List[float]] = {}  # comp_id -> list of pAff
                ligands = set()

                for nonpoly in entry.get("nonpolymer_entities") or []:
                    comp_id = (nonpoly.get("pdbx_entity_nonpoly") or {}).get("comp_id")
                    if not comp_id:
                        continue
                    comp_upper = comp_id.strip().upper()
                    if not comp_upper or comp_upper in EXCLUDED_LIGANDS:
                        continue
                    ligands.add(comp_upper)

                # Fetch binding affinities from corrected entry level
                for ba in (entry.get("rcsb_binding_affinity") or []):
                    comp_id = ba.get("comp_id")
                    if not comp_id:
                        continue
                    comp_upper = comp_id.strip().upper()
                    pAff = _parse_affinity_value(
                        (ba.get("value") or {}).get("value") if isinstance(ba.get("value"), dict) else ba.get("value"),
                        ba.get("unit", ""),
                    )
                    if pAff is not None:
                        lig_affinity_map.setdefault(comp_upper, []).append(pAff)

                # Average pAff per ligand
                avg_affinities = {
                    comp: float(np.mean(vals)) for comp, vals in lig_affinity_map.items() if vals
                }
                affinities_json = json.dumps(avg_affinities)

                if not ligands:
                    continue
                ligands_str = ", ".join(sorted(ligands))

                for entity in entry.get("polymer_entities") or []:
                    if not entity:
                        continue
                    entity_poly = entity.get("entity_poly") or {}
                    if entity_poly.get("type") != "polypeptide(L)":
                        continue

                    if human_only:
                        organisms = entity.get("rcsb_entity_source_organism") or []
                        tax_ids = {
                            org.get("ncbi_taxonomy_id")
                            for org in organisms
                            if org and org.get("ncbi_taxonomy_id") is not None
                        }
                        if tax_ids and 9606 not in tax_ids:
                            continue

                    entity_id = entity.get("rcsb_id")
                    cluster_id = cluster_map.get(entity_id)
                    if not cluster_id:
                        continue

                    auth_chains = (
                        entity.get("rcsb_polymer_entity_container_identifiers") or {}
                    ).get("auth_asym_ids") or []

                    parsed_rows.append(
                        {
                            "pdb_id": pdb_id,
                            "entity_id": entity_id,
                            "cluster_id": cluster_id,
                            "chains": ",".join(auth_chains),
                            "sequence": entity_poly.get("pdbx_seq_one_letter_code_can"),
                            "description": (entity.get("rcsb_polymer_entity") or {}).get(
                                "pdbx_description"
                            ),
                            "resolution": resolution,
                            "ligands": ligands_str,
                            "affinities_json": affinities_json,
                        }
                    )

        metadata_df = pd.DataFrame(parsed_rows, columns=METADATA_COLUMNS)
        csv_path = os.path.join(self.output_dir, "filtered_metadata.csv")
        metadata_df.to_csv(csv_path, index=False)
        print(f"Saved metadata CSV to: {csv_path} with {len(metadata_df):,} entries.")
        return metadata_df

    @staticmethod
    def _find_local_structure(pdb_id, directory):
        pdb_lower = pdb_id.lower()
        candidates = (
            f"{pdb_lower}.pdb",
            f"pdb{pdb_lower}.ent",
            f"{pdb_lower}.cif",
            f"pdb{pdb_lower}.cif",
        )
        for filename in candidates:
            path = os.path.join(directory, filename)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path
        return None

    def _download_single_file(self, pdb_id, folder_path):
        os.makedirs(folder_path, exist_ok=True)
        existing = self._find_local_structure(pdb_id, folder_path)
        if existing:
            return pdb_id, "Cached", existing

        session = self._get_session()
        pdb_upper = pdb_id.upper()
        pdb_lower = pdb_id.lower()
        last_error = None

        for ext in ("pdb", "cif"):
            url = f"{RCSB_DOWNLOAD_URL}/{pdb_upper}.{ext}"
            target_path = os.path.join(folder_path, f"{pdb_lower}.{ext}")
            tmp_path = f"{target_path}.tmp.{threading.get_ident()}"
            try:
                response = session.get(url, timeout=60)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                if not response.content:
                    continue
                with open(tmp_path, "wb") as handle:
                    handle.write(response.content)
                os.replace(tmp_path, target_path)
                return pdb_id, "Downloaded", target_path
            except Exception as exc:
                last_error = exc
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        detail = str(last_error) if last_error else "Not found in PDB or mmCIF format"
        return pdb_id, f"Failed: {detail}", None

    def bulk_download(self, cluster_id, cluster_pdb_ids, target_directory):
        os.makedirs(target_directory, exist_ok=True)
        unique_pdbs = list(dict.fromkeys(cluster_pdb_ids))
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_pdb = {
                executor.submit(self._download_single_file, pdb, target_directory): pdb
                for pdb in unique_pdbs
            }
            for future in as_completed(future_to_pdb):
                pdb_id = future_to_pdb[future]
                try:
                    _, status, _ = future.result()
                    results[pdb_id] = status
                except Exception as exc:
                    results[pdb_id] = f"Failed: {exc}"
        return results

    def bulk_download_only(self, metadata_df):
        if metadata_df.empty:
            print("No metadata rows to download.")
            return []

        os.makedirs(self.output_dir, exist_ok=True)
        pdb_to_clusters = (
            metadata_df.groupby("pdb_id")["cluster_id"]
            .apply(lambda s: list(dict.fromkeys(str(c) for c in s)))
            .to_dict()
        )
        print(f"Total unique PDB structures to download: {len(pdb_to_clusters):,}")

        def download_and_distribute(pdb_id, cluster_ids):
            primary_dir = os.path.join(self.output_dir, cluster_ids[0])
            _, status, src_path = self._download_single_file(pdb_id, primary_dir)
            statuses = [(pdb_id, cluster_ids[0], status)]

            for cluster_id in cluster_ids[1:]:
                cluster_dir = os.path.join(self.output_dir, cluster_id)
                os.makedirs(cluster_dir, exist_ok=True)
                if self._find_local_structure(pdb_id, cluster_dir):
                    statuses.append((pdb_id, cluster_id, "Cached"))
                elif src_path and os.path.isfile(src_path):
                    dest_path = os.path.join(cluster_dir, os.path.basename(src_path))
                    shutil.copy2(src_path, dest_path)
                    statuses.append((pdb_id, cluster_id, "Copied"))
                else:
                    statuses.append((pdb_id, cluster_id, status))
            return statuses

        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(download_and_distribute, pdb_id, clusters): pdb_id
                for pdb_id, clusters in pdb_to_clusters.items() 
            }
            for future in as_completed(futures):
                pdb_id = futures[future]
                try:
                    results.extend(future.result())
                except Exception as exc:
                    print(f"Download task failed for {pdb_id}: {exc}")

        print(f"\nFinished downloading process. Total cluster-structure entries processed: {len(results):,}")
        return results

    def _load_structure(self, pdb_id, path):
        try:
            if path.lower().endswith(".cif"):
                return self.cif_parser.get_structure(pdb_id, path)
            return self.pdb_parser.get_structure(pdb_id, path)
        except Exception:
            # Try PDB fallback
            pdb_path = path.replace(".cif", ".pdb")
            if os.path.isfile(pdb_path):
                try:
                    return self.pdb_parser.get_structure(pdb_id, pdb_path)
                except Exception:
                    return None
            return None

    @staticmethod
    def _extract_chain_ca_sequence(chain):
        seq_chars = []
        ca_atoms = []
        for residue in chain.get_residues():
            resname = residue.get_resname().strip().upper()
            hetflag = residue.id[0]
            if hetflag != " " and resname not in _AA_3TO1:
                continue
            if "CA" not in residue:
                continue
            seq_chars.append(_AA_3TO1.get(resname, "X"))
            ca_atoms.append(residue["CA"])
        return "".join(seq_chars), ca_atoms

    @staticmethod
    def _parse_chain_list(chains_value):
        if not chains_value or (isinstance(chains_value, float) and np.isnan(chains_value)):
            return []
        return [c.strip() for c in str(chains_value).split(",") if c.strip()]

    def _select_reference_chain(self, model, preferred_chains=None):
        chain_data = {}
        for chain in model.get_chains():
            seq, cas = self._extract_chain_ca_sequence(chain)
            if len(cas) >= self.min_aligned_ca:
                chain_data[chain.id] = (chain, seq, cas)

        if not chain_data:
            return None, "", []

        for cid in preferred_chains or []:
            if cid in chain_data:
                return chain_data[cid]

        best_cid = max(chain_data, key=lambda cid: len(chain_data[cid][2]))
        return chain_data[best_cid]

    def _match_mobile_chain_cas(self, ref_seq, ref_cas, mob_model, preferred_chains=None):
        candidates = []
        preferred_set = set(preferred_chains or [])

        for chain in mob_model.get_chains():
            mob_seq, mob_cas = self._extract_chain_ca_sequence(chain)
            if len(mob_cas) < self.min_aligned_ca:
                continue
            candidates.append((chain.id in preferred_set, chain, mob_seq, mob_cas))

        if not candidates:
            return None, [], []

        preferred_candidates = [c for c in candidates if c[0]]
        pool = preferred_candidates if preferred_candidates else candidates

        best_score = float("-inf")
        best_result = (None, [], [])

        for _, chain, mob_seq, mob_cas in pool:
            alignment = self._aligner.align(ref_seq, mob_seq)[0]
            ref_blocks, mob_blocks = alignment.aligned
            matched_ref = []
            matched_mob = []
            exact_matches = 0
            for (r_start, r_end), (m_start, m_end) in zip(ref_blocks, mob_blocks):
                for offset in range(min(r_end - r_start, m_end - m_start)):
                    r_idx = r_start + offset
                    m_idx = m_start + offset
                    if ref_seq[r_idx] == mob_seq[m_idx]:
                        exact_matches += 1
                    matched_ref.append(ref_cas[r_idx])
                    matched_mob.append(mob_cas[m_idx])

            if len(matched_ref) < self.min_aligned_ca or exact_matches < self.min_aligned_ca:
                continue

            if alignment.score > best_score:
                best_score = alignment.score
                best_result = (chain, matched_ref, matched_mob)

        return best_result

    @staticmethod
    def _pick_unused_chain_id(model):
        existing = {chain.id for chain in model.get_chains()}
        for candidate in _CHAIN_ID_CANDIDATES:
            if candidate not in existing:
                return candidate
        idx = 1
        while f"L{idx}" in existing:
            idx += 1
        return f"L{idx}"

    @staticmethod
    def _chain_heavy_coords(chain):
        coords = []
        for residue in chain.get_residues():
            resname = residue.get_resname().strip().upper()
            if residue.id[0] != " " and resname not in _AA_3TO1:
                continue
            for atom in residue.get_unpacked_list():
                if (atom.element or "").strip().upper() != "H":
                    coords.append(atom.get_coord())
        return np.asarray(coords, dtype=np.float64) if coords else np.empty((0, 3), dtype=np.float64)

    @staticmethod
    def _ligand_within_distance(residue, target_coords, max_distance):
        if max_distance is None or len(target_coords) == 0:
            return True
        lig_coords = [
            atom.get_coord()
            for atom in residue.get_unpacked_list()
            if (atom.element or "").strip().upper() != "H"
        ]
        if not lig_coords:
            lig_coords = [atom.get_coord() for atom in residue.get_unpacked_list()]
        if not lig_coords:
            return False

        lig_arr = np.asarray(lig_coords, dtype=np.float64)
        diff = lig_arr[:, None, :] - target_coords[None, :, :]
        min_sq_dist = np.min(np.sum(diff * diff, axis=-1))
        return bool(min_sq_dist <= max_distance * max_distance)

    @staticmethod
    def _save_unified_structure(structure, base_out_path):
        pdb_path = f"{base_out_path}.pdb"
        try:
            io = PDBIO()
            io.set_structure(structure)
            io.save(pdb_path)
            return pdb_path
        except Exception:
            if os.path.exists(pdb_path):
                os.remove(pdb_path)
            cif_path = f"{base_out_path}.cif"
            cif_io = MMCIFIO()
            cif_io.set_structure(structure)
            cif_io.save(cif_path)
            return cif_path

    @staticmethod
    def _find_unified_output(cluster_dir, rep_pdb_id):
        base = os.path.join(cluster_dir, f"unified_{rep_pdb_id}_integrated")
        for ext in (".pdb", ".cif"):
            candidate = f"{base}{ext}"
            if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                return candidate
        return None

    def _build_protein_only_copy(self, structure: Structure.Structure) -> Structure.Structure:
        """Deep-copy structure and strip all HETATM residues (ligands, waters, buffers)."""
        new_structure = Structure.Structure(structure.id)
        for model in structure:
            new_model = Model.Model(model.id)
            for chain in model:
                new_chain = Chain.Chain(chain.id)
                for residue in chain:
                    hetflag = residue.id[0]
                    if hetflag == " " or residue.get_resname().strip().upper() in _AA_3TO1:
                        new_chain.add(residue.copy())
                if len(new_chain) > 0:
                    new_model.add(new_chain)
            if len(new_model) > 0:
                new_structure.add(new_model)
        return new_structure

    def _get_ligand_residues(self, model) -> List[Tuple[Chain.Chain, Residue.Residue, str, np.ndarray]]:
        """Return list of (chain, residue, ligand_name, residue_coord) for valid ligands."""
        results = []
        for chain in model.get_chains():
            for residue in chain.get_residues():
                if not residue.id[0].startswith("H_"):
                    continue
                lig_name = residue.get_resname().strip().upper()
                if not lig_name or lig_name in EXCLUDED_LIGANDS:
                    continue
                # centroid
                lig_coords = np.array([atom.get_coord() for atom in residue.get_atoms()])
                centroid = lig_coords.mean(axis=0)
                results.append((chain, residue, lig_name, centroid))
        return results

    def _select_ligands_for_protein(
        self, ref_model, mobile_model, protein_coords: np.ndarray
    ) -> List[Tuple[Chain.Chain, Residue.Residue, str, np.ndarray, float]]:
        """Select ligands within max_ligand_distance of protein heavy atoms.
        Returns list of (chain, residue, lig_name, centroid, dist_to_protein)."""
        if len(protein_coords) == 0:
            return []
        protein_tree = cKDTree(protein_coords)
        selected = []
        for chain, residue, lig_name, centroid in self._get_ligand_residues(mobile_model):
            dist, _ = protein_tree.query(centroid, k=1)
            if dist <= self.max_ligand_distance:
                selected.append((chain, residue, lig_name, centroid, float(dist)))
        return selected

    def align_and_integrate_cluster(self, cluster_id, group_df, keep_raw_files=None):
        """Align cluster members to reference; save ONE file per valid ligand (not merged)."""
        if group_df.empty:
            print(f"Skip: Cluster {cluster_id} has no rows.")
            return None

        keep_raw = self.keep_raw_files if keep_raw_files is None else bool(keep_raw_files)
        cluster_dir = os.path.join(self.output_dir, str(cluster_id))
        os.makedirs(cluster_dir, exist_ok=True)

        # Representative: lowest resolution
        ranked = group_df.copy()
        ranked["_res_num"] = pd.to_numeric(ranked.get("resolution"), errors="coerce")
        ranked = ranked.sort_values(
            by=["_res_num", "pdb_id"], ascending=[True, True], na_position="last"
        )
        rep_row = ranked.iloc[0]
        rep_pdb_id = str(rep_row["pdb_id"])
        rep_chains = self._parse_chain_list(rep_row.get("chains"))

        if self.skip_existing:
            manifest_path = os.path.join(cluster_dir, "pairs_manifest.csv")
            if os.path.exists(manifest_path):
                print(f"[Skipping Cluster {cluster_id}] pairs_manifest.csv exists.")
                return {
                    "cluster_id": str(cluster_id),
                    "representative_pdb": rep_pdb_id,
                    "representative_chain": rep_chains[0] if rep_chains else None,
                    "output_manifest": manifest_path,
                    "skipped_existing": True,
                }

        unique_pdbs = list(dict.fromkeys(str(p) for p in ranked["pdb_id"]))
        mobile_pdbs = [p for p in unique_pdbs if p != rep_pdb_id]

        pdb_chains_map = {}
        if "chains" in ranked.columns:
            for pdb_id, sub in ranked.groupby("pdb_id"):
                chains = []
                for val in sub["chains"]:
                    chains.extend(self._parse_chain_list(val))
                pdb_chains_map[str(pdb_id)] = list(dict.fromkeys(chains))

        temp_ctx = None if keep_raw else tempfile.TemporaryDirectory(prefix=f"{cluster_id}_")
        work_dir = cluster_dir if keep_raw else temp_ctx.name

        try:
            if keep_raw:
                print(f"\n[Processing Cluster {cluster_id}] Ensuring {len(unique_pdbs)} structures...")
                self.bulk_download(cluster_id, unique_pdbs, work_dir)
                ref_path = self._find_local_structure(rep_pdb_id, work_dir)
            else:
                print(
                    f"\n[Processing Cluster {cluster_id}] Streaming {len(unique_pdbs)} "
                    f"temporary structures..."
                )
                _, _, ref_path = self._download_single_file(rep_pdb_id, work_dir)

            if not ref_path:
                print(f"Skip: Representative {rep_pdb_id} could not be resolved.")
                return None

            ref_structure = self._load_structure(rep_pdb_id, ref_path)
            if ref_structure is None:
                print(f"Skip: Representative {rep_pdb_id} could not be parsed.")
                return None
            ref_model = ref_structure[0]

            ref_chain, ref_seq, ref_cas = self._select_reference_chain(
                ref_model, preferred_chains=rep_chains
            )
            if ref_chain is None:
                print(f"Skip: Representative {rep_pdb_id} has insufficient CA atoms.")
                return None

            # Reference protein heavy atoms for ligand filtering
            ref_protein_coords = self._chain_heavy_coords(ref_chain)

            # Build reference protein-only template (strip all ligands)
            ref_protein_only = self._build_protein_only_copy(ref_structure)
            ref_protein_model = ref_protein_only[0]

            # Collect all valid ligands: from reference + aligned mobiles
            all_ligands = []  # (source_pdb, source_chain, residue, lig_name, centroid, dist_to_protein, rmsd)

            # 1) Reference structure's own ligands
            for chain, residue, lig_name, centroid in self._get_ligand_residues(ref_model):
                dist = float(cKDTree(ref_protein_coords).query(centroid, k=1)[0]) if len(ref_protein_coords) > 0 else 0.0
                if dist <= self.max_ligand_distance:
                    all_ligands.append((rep_pdb_id, chain.id, residue, lig_name, centroid, dist, 0.0))

            # 2) Mobile structures
            superimposer = Superimposer()
            aligned_pdbs = []
            skipped_pdbs = {}

            def process_mobile(pdb_id, mob_path):
                mob_structure = self._load_structure(pdb_id, mob_path)
                if mob_structure is None:
                    skipped_pdbs[pdb_id] = "invalid structure file"
                    return
                mob_model = mob_structure[0]

                mob_chain, matched_ref_cas, matched_mob_cas = self._match_mobile_chain_cas(
                    ref_seq, ref_cas, mob_model, preferred_chains=pdb_chains_map.get(pdb_id)
                )
                if mob_chain is None:
                    skipped_pdbs[pdb_id] = "no alignable protein chain"
                    return

                superimposer.set_atoms(matched_ref_cas, matched_mob_cas)
                if self.max_rmsd is not None and superimposer.rms > self.max_rmsd:
                    skipped_pdbs[pdb_id] = f"RMSD {superimposer.rms:.2f} > {self.max_rmsd:.2f}"
                    return

                superimposer.apply(mob_model.get_atoms())
                rmsd_val = round(float(superimposer.rms), 3)
                aligned_pdbs.append((pdb_id, rmsd_val, len(matched_ref_cas)))

                # Mobile protein heavy atoms
                mob_protein_coords = self._chain_heavy_coords(mob_chain)

                # Select ligands near this mobile protein
                for chain, residue, lig_name, centroid, dist in self._select_ligands_for_protein(
                    ref_model, mob_model, mob_protein_coords
                ):
                    all_ligands.append((pdb_id, chain.id, residue, lig_name, centroid, dist, rmsd_val))

            if keep_raw:
                for pdb_id in mobile_pdbs:
                    mob_path = self._find_local_structure(pdb_id, work_dir)
                    if not mob_path:
                        skipped_pdbs[pdb_id] = "missing structure file"
                        continue
                    process_mobile(pdb_id, mob_path)
            else:
                chunk_size = max(1, self.max_workers * 2)
                for start in range(0, len(mobile_pdbs), chunk_size):
                    chunk = mobile_pdbs[start : start + chunk_size]
                    self.bulk_download(cluster_id, chunk, work_dir)
                    for pdb_id in chunk:
                        mob_path = self._find_local_structure(pdb_id, work_dir)
                        if not mob_path:
                            skipped_pdbs[pdb_id] = "missing structure file"
                            continue
                        try:
                            process_mobile(pdb_id, mob_path)
                        finally:
                            if os.path.exists(mob_path):
                                os.remove(mob_path)

            # Deduplicate ligands by (source_pdb, lig_name, rounded centroid)
            unique_ligands = {}
            for src_pdb, src_chain, residue, lig_name, centroid, dist, rmsd in all_ligands:
                key = (src_pdb, lig_name, tuple(np.round(centroid, 3)))
                if key not in unique_ligands or rmsd < unique_ligands[key][-1]:
                    unique_ligands[key] = (src_pdb, src_chain, residue, lig_name, centroid, dist, rmsd)

            # Save ONE file per ligand
            manifest_rows = []
            for idx, (src_pdb, src_chain, residue, lig_name, centroid, dist, rmsd) in enumerate(unique_ligands.values()):
                # Copy protein-only template
                pair_structure = self._build_protein_only_copy(ref_structure)
                pair_model = pair_structure[0]

                # Add ligand on fresh chain
                ligand_chain_id = self._pick_unused_chain_id(pair_model)
                ligand_chain = Chain.Chain(ligand_chain_id)
                new_res = Residue.Residue(residue.id, residue.get_resname(), " ")
                for atom in residue.get_atoms():
                    new_res.add(atom.copy())
                ligand_chain.add(new_res)
                pair_model.add(ligand_chain)

                # Save
                safe_lig = lig_name.replace("/", "_")
                base_name = f"pair_{rep_pdb_id}_{src_pdb}_{safe_lig}_{idx:03d}"
                base_out_path = os.path.join(cluster_dir, base_name)

                if len(ligand_chain_id) > 1 or idx > 9999:
                    out_path = f"{base_out_path}.cif"
                    cif_io = MMCIFIO()
                    cif_io.set_structure(pair_structure)
                    cif_io.save(out_path)
                else:
                    out_path = self._save_unified_structure(pair_structure, base_out_path)

                # Affinity lookup from metadata
                affinity = None
                for _, row in ranked[ranked["pdb_id"] == src_pdb].iterrows():
                    try:
                        aff_map = json.loads(row.get("affinities_json", "{}"))
                        if lig_name in aff_map:
                            affinity = aff_map[lig_name]
                            break
                    except Exception:
                        pass

                manifest_rows.append({
                    "cluster_id": str(cluster_id),
                    "ref_pdb": rep_pdb_id,
                    "source_pdb": src_pdb,
                    "source_chain": src_chain,
                    "ligand_name": lig_name,
                    "rmsd": rmsd,
                    "dist_to_protein": dist,
                    "affinity_paff": affinity if affinity is not None else "",
                    "pair_path": out_path,
                })

            if manifest_rows:
                manifest_df = pd.DataFrame(manifest_rows)
                manifest_path = os.path.join(cluster_dir, "pairs_manifest.csv")
                manifest_df.to_csv(manifest_path, index=False)
                print(f"Saved {len(manifest_rows)} ligand pairs to {cluster_dir}")
                print(f"Manifest: {manifest_path}")
            else:
                print(f"No valid ligands found for cluster {cluster_id}")

            return {
                "cluster_id": str(cluster_id),
                "representative_pdb": rep_pdb_id,
                "representative_chain": ref_chain.id,
                "output_manifest": manifest_path if manifest_rows else None,
                "aligned_pdbs": aligned_pdbs,
                "skipped_pdbs": skipped_pdbs,
                "num_pairs": len(manifest_rows),
            }

        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()
            if not keep_raw:
                gc.collect()

    def _prepare_metadata(self):
        all_pdbs = self.fetch_all_pdb_ids()
        clusters_map = self.load_clusters(target_pdb_ids=all_pdbs)
        metadata_df = self.fetch_metadata_and_filter(all_pdbs, clusters_map)
        del all_pdbs, clusters_map
        gc.collect()
        return metadata_df

    def run_download_first(self, max_clusters=None):
        metadata_df = self._prepare_metadata()
        if metadata_df.empty:
            print("No entries matched filtering criteria.")
            return metadata_df, []

        self.bulk_download_only(metadata_df)

        results = []
        for idx, (cluster_id, group_df) in enumerate(metadata_df.groupby("cluster_id", sort=False)):
            if max_clusters is not None and idx >= max_clusters:
                break
            res = self.align_and_integrate_cluster(cluster_id, group_df, keep_raw_files=True)
            if res is not None:
                results.append(res)
        return metadata_df, results

    def run_temporary_integrated(self, max_clusters=None):
        metadata_df = self._prepare_metadata()
        if metadata_df.empty:
            print("No entries matched filtering criteria.")
            return metadata_df, []

        results = []
        for idx, (cluster_id, group_df) in enumerate(metadata_df.groupby("cluster_id", sort=False)):
            if max_clusters is not None and idx >= max_clusters:
                break
            res = self.align_and_integrate_cluster(cluster_id, group_df, keep_raw_files=False)
            if res is not None:
                results.append(res)
        return metadata_df, results

    def run(self, max_clusters=None, integrate=True, download_only=False, mode=None):
        selected_mode = mode or ("download_first" if self.keep_raw_files else "temp_unified")

        if download_only:
            metadata_df = self._prepare_metadata()
            if not metadata_df.empty:
                self.bulk_download_only(metadata_df)
            return metadata_df, []

        if not integrate:
            return self._prepare_metadata(), []

        if selected_mode == "temp_unified":
            return self.run_temporary_integrated(max_clusters=max_clusters)
        if selected_mode == "download_first":
            return self.run_download_first(max_clusters=max_clusters)
        raise ValueError(f"Unsupported pipeline mode: {selected_mode!r}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch PDB protein-ligand pairs with binding affinities")
    parser.add_argument("--output-dir", type=str, default="dataset")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-clusters", type=int, default=100)
    parser.add_argument("--keep-raw-files", action="store_true", default=False)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--mode", type=str, default="download_first", choices=["download_first", "temp_unified"])

    # Use parse_known_args to avoid throwing errors in interactive environments like Jupyter/Colab
    args, unknown = parser.parse_known_args()

    pipeline = FetchDataPDBPipeline(
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        keep_raw_files=args.keep_raw_files,
        skip_existing=args.skip_existing,
    )

    metadata_df = pd.read_csv(os.path.join(args.output_dir, "filtered_metadata.csv")) if os.path.exists(os.path.join(args.output_dir, "filtered_metadata.csv")) else pipeline._prepare_metadata()
    # metadata_df.to_csv(os.path.join(args.output_dir, "filtered_metadata.csv"), index=False)
    # print(f"Saved filtered_metadata.csv with {len(metadata_df)} entries")

    results = []
    for idx, (cluster_id, group_df) in enumerate(metadata_df.groupby("cluster_id", sort=False)):
        if args.max_clusters is not None and idx >= args.max_clusters:
            break
        res = pipeline.align_and_integrate_cluster(cluster_id, group_df, keep_raw_files=args.keep_raw_files)
        if res is not None:
            results.append(res)