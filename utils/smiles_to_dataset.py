import argparse
import csv
import shutil
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdmolfiles


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a SMILES CSV into an MGT dataset folder."
    )
    parser.add_argument(
        "--input_csv",
        required=True,
        help="Path to the source CSV file containing a SMILES column.",
    )
    parser.add_argument(
        "--output_root",
        required=True,
        help="Directory to create the MGT dataset in.",
    )
    parser.add_argument(
        "--smiles_column",
        default="smiles",
        help="Name of the CSV column containing SMILES strings.",
    )
    parser.add_argument(
        "--target_columns",
        nargs="*",
        default=[],
        help="Optional target columns to include in id_prop.csv.",
    )
    parser.add_argument(
        "--id_column",
        default=None,
        help="Optional CSV column to use as structure ID. Defaults to the SMILES string.",
    )
    parser.add_argument(
        "--atom_init",
        default=None,
        help="Optional atom_init.json path. Defaults to examples/example_data/atom_init.json.",
    )
    parser.add_argument(
        "--skip_invalid",
        action="store_true",
        help="Skip rows that fail SMILES parsing or 3D generation instead of stopping.",
    )
    return parser.parse_args()


def sanitize_id(value, fallback):
    text = str(value).strip() if value is not None else ""
    if not text:
        return str(fallback)

    cleaned = []
    for char in text:
        if char.isalnum() or char in ("-", "_"):
            cleaned.append(char)
        else:
            cleaned.append("_")
    return "".join(cleaned)


def build_3d_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("SMILES parsing failed")

    mol = Chem.AddHs(mol)
    embed_status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    if embed_status != 0:
        raise ValueError("3D embedding failed")

    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        try:
            AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            pass

    return mol


def write_xyz(mol, output_path):
    xyz_block = rdmolfiles.MolToXYZBlock(mol)
    output_path.write_text(xyz_block, encoding="utf-8")


def main():
    args = parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    default_atom_init = repo_root / "examples" / "example_data" / "atom_init.json"
    atom_init_path = Path(args.atom_init) if args.atom_init else default_atom_init

    if not atom_init_path.exists():
        raise FileNotFoundError(f"atom_init.json not found: {atom_init_path}")

    input_csv = Path(args.input_csv)
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    output_root = Path(args.output_root)
    raw_dir = output_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(atom_init_path, output_root / "atom_init.json")

    rows_written = 0
    rows_skipped = 0
    seen_ids = set()

    with input_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Input CSV is missing a header row")
        if args.smiles_column not in reader.fieldnames:
            raise ValueError(
                f"SMILES column '{args.smiles_column}' not found. "
                f"Available columns: {reader.fieldnames}"
            )
        for column in args.target_columns:
            if column not in reader.fieldnames:
                raise ValueError(
                    f"Target column '{column}' not found. Available columns: {reader.fieldnames}"
                )
        if args.id_column and args.id_column not in reader.fieldnames:
            raise ValueError(
                f"ID column '{args.id_column}' not found. Available columns: {reader.fieldnames}"
            )

        id_prop_rows = []
        for row_index, row in enumerate(reader):
            smiles = (row.get(args.smiles_column) or "").strip()
            source_id = row.get(args.id_column) if args.id_column else smiles
            structure_id = sanitize_id(source_id, row_index)
            if structure_id in seen_ids:
                structure_id = f"{structure_id}_{row_index}"
            seen_ids.add(structure_id)

            try:
                if not smiles:
                    raise ValueError("SMILES value is empty")
                mol = build_3d_molecule(smiles)
                write_xyz(mol, raw_dir / f"{structure_id}.xyz")
            except Exception as exc:
                if not args.skip_invalid:
                    raise RuntimeError(
                        f"Failed on row {row_index} with ID '{structure_id}': {exc}"
                    ) from exc
                rows_skipped += 1
                continue

            id_prop_row = [structure_id]
            for column in args.target_columns:
                id_prop_row.append((row.get(column) or "").strip())
            id_prop_rows.append(id_prop_row)
            rows_written += 1

    with (output_root / "id_prop.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(id_prop_rows)

    print(f"Wrote dataset to: {output_root}")
    print(f"Structures written: {rows_written}")
    print(f"Rows skipped: {rows_skipped}")


if __name__ == "__main__":
    main()
