"""
Corrige máscaras que contêm labels múltiplos para formato binário (0 e 1).

Problema: Máscaras têm valores [0, 1, 2, ...] mas nnU-Net espera apenas [0, 1]

Solução: Converte qualquer valor > 0 para exatamente 1

Uso:
    python fix_binary_masks.py /caminho/para/labelsTr
    python fix_binary_masks.py --dataset-id 1
"""

import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Tuple


def fix_binary_mask(mask_path: Path) -> Tuple[bool, str]:
    """
    Carrega máscara, converte para binária (0 e 1), salva de volta.
    
    Args:
        mask_path: Path para arquivo .nii.gz
    
    Returns:
        (sucesso, mensagem)
    """
    try:
        # Carrega a máscara
        nimg = nib.load(mask_path)
        mask_data = nimg.get_fdata()
        
        # Detecta valores únicos
        unique_vals = np.unique(mask_data)
        
        # Se já é binária, pula
        if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1}):
            return True, f"✅ {mask_path.name}: já é binária"
        
        # Converte para binária: tudo > 0 vira 1
        mask_binary = (mask_data > 0).astype(np.uint8)
        
        # Verifica o resultado
        unique_after = np.unique(mask_binary)
        
        # Salva de volta com mesmo dtype e affine
        nimg_out = nib.Nifti1Image(mask_binary, affine=nimg.affine, header=nimg.header)
        nib.save(nimg_out, mask_path)
        
        return True, f"✅ {mask_path.name}: {unique_vals} → {unique_after}"
        
    except Exception as e:
        return False, f"❌ {mask_path.name}: {str(e)}"


def fix_dataset_masks(labels_dir: Path) -> None:
    """
    Corrige todas as máscaras em um diretório labelsTr.
    
    Args:
        labels_dir: Path para pasta labelsTr (ex: Dataset001_BoneLesions/labelsTr)
    """
    if not labels_dir.exists():
        print(f"❌ Pasta não encontrada: {labels_dir}")
        return
    
    mask_files = sorted(labels_dir.glob("*.nii.gz"))
    if not mask_files:
        mask_files = sorted(labels_dir.glob("*.nii"))
    
    if not mask_files:
        print(f"❌ Nenhum arquivo .nii.gz ou .nii encontrado em {labels_dir}")
        return
    
    print(f"🔧 Corrigindo {len(mask_files)} máscaras em {labels_dir.name}...")
    print()
    
    erros = []
    for mask_path in mask_files:
        sucesso, msg = fix_binary_mask(mask_path)
        print(msg)
        if not sucesso:
            erros.append(msg)
    
    print(f"\n{'='*60}")
    if erros:
        print(f"⚠️  {len(erros)} erro(s):")
        for err in erros:
            print(f"   {err}")
    else:
        print(f"✨ Todas as máscaras foram corrigidas para binário!")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Corrige máscaras com múltiplos labels para formato binário"
    )
    parser.add_argument(
        "labels_dir",
        nargs="?",
        type=Path,
        help="Caminho para pasta labelsTr (ex: data/nnunet/Dataset001_BoneLesions/labelsTr)"
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        help="Se não passar labels_dir, usa Dataset{id:03d}_BoneLesions/labelsTr"
    )
    
    args = parser.parse_args()
    
    if args.labels_dir:
        labels_path = args.labels_dir
    elif args.dataset_id:
        script_dir = Path(__file__).parent.resolve()
        project_root = script_dir.parent.parent
        labels_path = project_root / "data" / "nnunet" / f"Dataset{args.dataset_id:03d}_BoneLesions" / "labelsTr"
    else:
        parser.print_help()
        exit(1)
    
    fix_dataset_masks(labels_path)
